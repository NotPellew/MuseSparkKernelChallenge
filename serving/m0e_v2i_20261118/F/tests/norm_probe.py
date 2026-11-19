"""Compare full and row-sharded pre-expert RMSNorm in the pinned serving image."""
import argparse
import hashlib
import importlib.util
import json
import statistics
from pathlib import Path

import torch

WIDTH = 4096
TP = 8
EPS = 1e-5
SOURCE = Path("/tree/python/sglang/srt/layers/muse_spark/muse_spark_layers.py")
DEVICE = torch.device("cuda", 0)
BF16 = torch.bfloat16


def load_norm():
    spec = importlib.util.spec_from_file_location("applied_muse_layers", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module._is_cpu
    return module.MuseSpark1xRMSNorm


def make_norm(cls, dtype):
    layer = cls(WIDTH, eps=EPS, has_weight=True, zero_centered_gamma=True,
                residual_id=2).to(device=DEVICE, dtype=dtype)
    layer.weight.normal_(0, 0.25)
    layer.weight[0] = -1
    layer.precompute_effective_weight()
    return layer


def check(layer, rows):
    part = (rows + TP - 1) // TP
    data = torch.randn((part * TP, WIDTH), dtype=BF16, device=DEVICE)
    data[0].zero_()
    data[1].mul_(1e-5)
    data[2].mul_(4096)
    data[rows:].zero_()
    full = layer(data[:rows])
    assert full.dtype == BF16
    weight = layer._get_effective_weight().double()
    squared_errors = torch.zeros((3,), dtype=torch.float64, device=DEVICE)
    matched = 0
    for rank in range(TP):
        start = rank * part
        end = min(start + part, rows)
        local = layer(data[start:start + part])
        if end < start + part:
            assert torch.count_nonzero(local[end - start:]).item() == 0
        local = local[:end - start]
        reference = full[start:end]
        assert torch.equal(local.view(torch.int16), reference.view(torch.int16)), (rows, rank)
        matched += local.numel()
        for offset in range(0, end - start, 128):
            count = min(128, end - start - offset)
            part_slice = slice(offset, offset + count)
            x = data[start + offset:start + offset + count].double()
            oracle = x * (x.square().mean(dim=1, keepdim=True) + EPS).rsqrt() * weight
            squared_errors += torch.stack((
                (reference[part_slice].double() - oracle).square().sum(),
                (local[part_slice].double() - oracle).square().sum(),
                oracle.square().sum(),
            ))
    error_e, error_f, denom = squared_errors.tolist()
    assert 0 < error_e and error_f <= 1.25**2 * error_e and denom > 0
    assert matched == rows * WIDTH
    return {
        "rows": rows, "rank_rows": part, "matched_bf16_elements": matched,
        "E_fp64_relative_l2": (error_e / denom) ** 0.5,
        "F_fp64_relative_l2": (error_f / denom) ** 0.5,
        "F_over_E_error_ratio": (error_f / error_e) ** 0.5,
    }


def profile_once(layer, data, work, label):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        layer(data)
        torch.cuda.synchronize()
    trace = work / f"{label}.json"
    prof.export_chrome_trace(str(trace))
    kernels = sorted((event for event in json.loads(trace.read_text())["traceEvents"]
                      if event.get("cat") == "kernel"), key=lambda e: e["ts"])
    assert kernels
    origin = kernels[0]["ts"]
    return [{"kernel": event["name"], "stream": event["args"]["stream"],
             "start_us": event["ts"] - origin, "duration_us": event["dur"],
             "gap_before_us": (None if i == 0 else
                               event["ts"] - kernels[i - 1]["ts"] - kernels[i - 1]["dur"])}
            for i, event in enumerate(kernels)]


def bench(layer, rows, evict, work):
    data = torch.randn((rows, WIDTH), dtype=BF16, device=DEVICE)
    block = rows // TP
    inputs = {"E": data, "F": data[3 * block:4 * block]}
    graphs, outputs = {}, {}
    cells = {}
    for arm, operand in inputs.items():
        for _ in range(3):
            layer(operand)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        output = layer(operand)
        peak = torch.cuda.max_memory_allocated() - baseline
        del output
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[arm] = layer(operand)
        graphs[arm] = graph
        cells[arm] = {"rows": len(operand), "eager_peak_extra_bytes": peak, "times_ms": []}

    # Update the fixed storage after capture. Both graphs must see the new input.
    for _ in range(2):
        data.normal_()
        graphs["E"].replay()
        graphs["F"].replay()
        expected = layer(inputs["F"]).view(torch.int16)
        assert torch.equal(outputs["E"][3*block:4*block].view(torch.int16), expected)
        assert torch.equal(outputs["F"].view(torch.int16), expected)

    for order in ("EFFE", "FEEF") * 3:
        for arm in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            # Same-stream sweep before each timed replay keeps repeated small inputs
            # from getting an artificial advantage through reuse in the local L2.
            evict.add_(1)
            start.record()
            graphs[arm].replay()
            end.record()
            end.synchronize()
            cells[arm]["times_ms"].append(start.elapsed_time(end))
    for arm, cell in cells.items():
        cell["median_ms"] = statistics.median(cell["times_ms"])
        cell["eager_kernel_trace"] = profile_once(layer, inputs[arm], work, f"{arm}-{rows}")
    return {"tokens": rows, "rank": 3, "arms": cells,
            "median_delta_ms": cells["E"]["median_ms"] - cells["F"]["median_ms"]}


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("patch_md5")
    args = cli.parse_args()
    props = torch.cuda.get_device_properties(DEVICE)
    torch.cuda.set_per_process_memory_fraction(min(1, 8 * 2**30 / props.total_memory))
    torch.manual_seed(20261119)
    norm = load_norm()
    checks = []
    for dtype, counts in ((BF16, [4096, 4099, 8192, 16384]), (torch.float32, [4101])):
        layer = make_norm(norm, dtype)
        for rows in counts:
            checks.append(dict(weight_dtype=str(dtype), **check(layer, rows)))
    layer = make_norm(norm, BF16)
    evict = torch.zeros(128 * 1024**2, dtype=torch.uint8, device=DEVICE)
    timings = [bench(layer, rows, evict, args.work) for rows in (4096, 8192, 16384)]
    result = {"patch_md5": args.patch_md5, "norm_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "device": props.name, "torch": torch.__version__, "tp": TP, "width": WIDTH,
              "eps": EPS, "checks": checks, "timings": timings, "L2_sweep_bytes": evict.numel(),
              "scope": "Single-GPU norm, synthetic BF16 inputs and weights. Communication excluded."}
    (args.work / "norm_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print("NORM_PROBE_PASS", args.patch_md5, [(r["tokens"], r["median_delta_ms"]) for r in timings])


if __name__ == "__main__":
    main()
