"""Run one isolated arm of the Muse Spark expert-operation benchmark."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from score import CASES, EXPERT_BYTES, calls_per_graph

HIDDEN, LOCAL, GLOBAL, TOP_K, LO = 4096, 32, 256, 8, 64
ARMS = ("wgs", "wgs-aa", "marlin", "humming")
LAYOUTS = {
    "wgs": "wgs_prmt",
    "wgs-aa": "wgs_prmt",
    "marlin": "marlin",
    "humming": "humming_indexed",
}


def make_weights(fmt="prmt"):
    gen = torch.Generator(device="cuda").manual_seed(1729)
    low = {"lut": 0x00, "prmt": 0x08, "sc6": 0x40}[fmt]

    def projection(rows):
        codes = torch.randint(
            0,
            256,
            (LOCAL, rows, HIDDEN // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=gen,
        )
        scale = torch.randint(
            low,
            0x7F,
            (LOCAL, rows, HIDDEN // 16),
            device="cuda",
            dtype=torch.uint8,
            generator=gen,
        )
        scale[:, 0, : 0x7F - low] = torch.arange(low, 0x7F, device="cuda")
        return codes, scale.view(torch.float8_e4m3fn)

    w13, s13 = projection(2 * HIDDEN)
    w2, s2 = projection(HIDDEN)
    e = torch.arange(LOCAL, device="cuda", dtype=torch.float32)
    gate = (129 + 4 * e) * 2.0**-22
    up_column = (130 + 4 * e.flip(0)) * 2.0**-21
    down = (131 + 4 * e.flip(0)) * 2.0**-20
    norm = (
        torch.randint(-96, 65, (HIDDEN,), device="cuda", generator=gen) / 256
    ).bfloat16()
    return SimpleNamespace(
        gate_up_proj=w13,
        gate_up_proj_weight_scale=s13,
        down_proj=w2,
        down_proj_weight_scale=s2,
        gate_up_proj_weight_scale_2=torch.stack((gate, up_column), dim=1),
        down_proj_weight_scale_2=down,
        norm_weight=norm,
    )


def make_batch(t, *, dense=False, random_routes=False, offset=0):
    gen = torch.Generator(device="cuda").manual_seed(2000 + t)
    x = torch.randn((t, HIDDEN), device="cuda", generator=gen).bfloat16()
    if random_routes:
        scores, ids = torch.rand((t, GLOBAL), device="cuda", generator=gen).topk(TOP_K)
        return x, ids.int().contiguous(), scores / scores.sum(-1, keepdim=True)
    row = torch.arange(t, device="cuda")[:, None]
    slot = torch.arange(TOP_K, device="cuda")[None, :]
    local = LO + (row * 5 + slot * 11) % LOCAL
    outside = (LO + LOCAL + (row * 5 + slot * 17) % (GLOBAL - LOCAL)) % GLOBAL
    # One local route per token on average; the local slot rotates.
    ids = (
        local
        if dense
        else torch.where(slot == row % TOP_K, LO + (row * 5 + offset) % LOCAL, outside)
    )
    scores = torch.rand((t, TOP_K), device="cuda", generator=gen) + 0.1
    return x, ids.int().contiguous(), scores / scores.sum(-1, keepdim=True)


def packed_weights(raw):
    from sglang.kernels.ops.moe.muse_spark_wgs.packing import pack_weights

    return pack_weights(
        raw.gate_up_proj,
        raw.gate_up_proj_weight_scale,
        raw.down_proj,
        raw.down_proj_weight_scale,
        raw.gate_up_proj_weight_scale_2[:, 0].contiguous(),
        raw.down_proj_weight_scale_2,
        raw.norm_weight,
    )


def prepare(arm):
    raw = make_weights()
    if arm in ("wgs", "wgs-aa"):
        from sglang.kernels.ops.moe.muse_spark_wgs.runner import allocate_workspace
        from sglang.kernels.selector import get_kernel

        packed = packed_weights(raw)
        assert packed.scale_format.value == "prmt"
        workspace = allocate_workspace(
            packed.gate_up.device, scale_format=packed.scale_format
        )
        forward = get_kernel("moe.muse_spark_wgs")
        assert forward.__module__ == "sglang.kernels.ops.moe.muse_spark_wgs.runner"
        return lambda x, ids, tw: forward(
            x, ids, tw, packed, workspace=workspace, local_start=LO
        )

    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    layer = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    torch.nn.Module.__init__(layer)
    layer.params_dtype = torch.bfloat16
    layer.hidden_size = layer.intermediate_size_per_partition = HIDDEN
    layer.num_local_experts, layer.global_num_experts = LOCAL, GLOBAL
    layer._expert_map = torch.full((GLOBAL,), -1, device="cuda", dtype=torch.int32)
    layer._expert_map[LO : LO + LOCAL] = torch.arange(
        LOCAL, device="cuda", dtype=torch.int32
    )
    norm = MuseSpark1xRMSNormWithInputScale(HIDDEN, eps=1e-8).to(
        device="cuda", dtype=torch.bfloat16
    )
    norm.weight.copy_(1 + raw.norm_weight)
    layer.set_post_expert_norm(norm)
    assert layer._post_expert_norm_weight_first and layer._post_expert_norm_eps == 1e-8
    if arm == "marlin":
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_nvfp4_layer_for_marlin,
        )

        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        for name, tensor in (
            ("w13_weight", raw.gate_up_proj),
            ("w13_weight_scale", raw.gate_up_proj_weight_scale),
            ("w13_weight_scale_2", raw.gate_up_proj_weight_scale_2[:, 0].contiguous()),
            ("w2_weight", raw.down_proj),
            ("w2_weight_scale", raw.down_proj_weight_scale),
            ("w2_weight_scale_2", raw.down_proj_weight_scale_2),
        ):
            setattr(layer, name, torch.nn.Parameter(tensor, requires_grad=False))
        prepare_moe_nvfp4_layer_for_marlin(layer, group_size=16)
        assert (
            layer.w13_weight.dtype == torch.int32
            and layer.w2_weight.dtype == torch.int32
        )
        return lambda x, ids, tw: layer._forward_marlin(x, tw, ids, norm)

    from sglang.srt.layers.muse_spark.muse_spark_humming_moe import (
        prepare_humming_experts,
    )

    for name, tensor in vars(raw).items():
        if name != "norm_weight":
            setattr(layer, name, torch.nn.Parameter(tensor, requires_grad=False))
    layer.use_humming = True
    layer.humming_tuning = prepare_humming_experts(layer)
    assert set(layer.humming_tuning.tables) == {"w13", "w2"}
    return lambda x, ids, tw: layer._forward_w4a16(x, tw, ids, norm)


def batches_for(case):
    t = CASES[case]
    batches = tuple(
        make_batch(t, random_routes=case == "128-random", offset=offset)
        for offset in range(calls_per_graph(case))
    )
    ids = torch.cat([batch[1] for batch in batches])
    local = (ids >= LO) & (ids < LO + LOCAL)
    distinct_experts = torch.unique(ids[local]).numel()
    # Logical PRMT code/scale bytes. Check the actual device capacity too.
    assert distinct_experts >= 8
    l2_bytes = torch.cuda.get_device_properties().L2_cache_size
    assert distinct_experts * EXPERT_BYTES >= 4 * l2_bytes
    if case == "128-random":
        assert bool((local.sum(1) == 0).any() and (local.sum(1) > 1).any())
    return batches, local, distinct_experts


def capture(forward, batches):
    for batch in batches:
        out = forward(*batch)
        assert out.shape == batch[0].shape and out.dtype == torch.bfloat16
        assert bool(torch.isfinite(out).all() and out.abs().amax() > 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [forward(*batch) for batch in batches]
    graph.replay()
    torch.cuda.synchronize()
    return graph, outputs


def digest(batch):
    sha = hashlib.sha256()
    for tensor in batch:
        sha.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return sha.hexdigest()


def timing(graph, replays, calls):
    samples = []
    for _ in range(9):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(replays):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(1e3 * a.elapsed_time(b) / (replays * calls))
    return samples


def exercise_until(graph, stop):
    while time.monotonic() < stop:
        for _ in range(8):
            graph.replay()
        torch.cuda.synchronize()


def write_record(path, arm, shapes):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"arm": arm, "path": LAYOUTS[arm], "shapes": shapes}))
    tmp.replace(path)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("mode", choices=("warm", "time", "profile"))
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    assert "H200" in torch.cuda.get_device_name()
    forward = prepare(args.arm)

    first = make_batch(1)
    assert bool(torch.isfinite(forward(*first)).all())
    no_local = forward(first[0], torch.full_like(first[1], -1), first[2])
    assert bool((no_local == 0).all())
    layout = LAYOUTS[args.arm]
    print(f"[path] {args.arm} {layout}", flush=True)

    records = {}
    if args.mode == "profile":
        # Hold inputs and outputs alive for every captured graph.
        captured = []
        for case in CASES:
            batches, _, _ = batches_for(case)
            graph, outputs = capture(forward, batches)
            captured.append((case, graph, batches, outputs))
        torch.cuda.profiler.start()
        try:
            for case, graph, _, _ in captured:
                time.sleep(0.15)
                start = time.time_ns()
                torch.cuda.nvtx.range_push(f"shape:{case}")
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                records[case] = {"clock_ns": [start, time.time_ns()]}
                write_record(args.output, args.arm, records)
        finally:
            torch.cuda.profiler.stop()
        return

    for case, t in CASES.items():
        batches, local, distinct_experts = batches_for(case)
        graph, outputs = capture(forward, batches)
        item = {
            "digest": digest(v for batch in batches for v in batch),
            "calls_per_graph": len(batches),
            "unique_experts": distinct_experts,
            "local_routes": int(local.sum()),
        }
        if args.mode == "time":
            replays = 200 // len(batches) if t <= 256 else 20 if t <= 1024 else 5
            # Condition clocks with this workload before its observation window.
            # The unmeasured load afterwards supplies busy 100-ms samples.
            exercise_until(graph, time.monotonic() + 0.25)
            start = time.time_ns()
            observe_until = time.monotonic() + 0.70
            item["us"] = timing(graph, replays, len(batches))
            exercise_until(graph, observe_until)
            item["clock_ns"] = [start, time.time_ns()]
        else:
            out = torch.cat(outputs)
            sample = torch.linspace(
                0, out.shape[0] - 1, min(out.shape[0], 8), device="cuda"
            ).long()
            weights = torch.cat([batch[2] for batch in batches])
            item["rows"] = out.index_select(0, sample).float().cpu().tolist()
            item["weight"] = (weights * local).sum(1)[sample].cpu().tolist()
        records[case] = item
        write_record(args.output, args.arm, records)
        if args.mode == "time":
            time.sleep(0.15)  # P4's last 100-ms sample belongs to this case.
        del graph, outputs


if __name__ == "__main__":
    main()
