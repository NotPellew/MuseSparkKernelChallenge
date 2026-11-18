"""One fresh process and independently constructed layer for one arm in one block."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import spec

sys.path.insert(0, str(spec.REPO / "serving/m0e_20261116_v28/box"))
import v2e_probe as v28


@contextlib.contextmanager
def clock_log(path):
    fields = ("timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu,power.draw")
    with path.open("x") as stream:
        proc = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=" + fields, "--format=csv,noheader",
                                 "-lms", "100"], stdout=stream)
        try:
            yield
            spec.require(proc.poll() is None, "clock logger exited")
        finally:
            proc.terminate()
            proc.wait(timeout=10)


class ExtensionTrace:
    def __init__(self, orig, torch, ranges=False, owners=False):
        self.orig, self.torch, self.ranges = orig, torch, ranges
        self.legacy, self.grouped = [], []
        self.collect_owners, self.owners = owners, []

    def read_owners(self):
        # Read only after an untimed, unprofiled forward has completed. No
        # pointer readback or clone takes place inside graph capture or tracing.
        result = []
        for tensor, capacity in self.owners:
            values = tensor.cpu().tolist()
            n = values[-1]
            spec.require(len(values) == capacity+1 and 0 <= n <= capacity, "invalid leaf tile count")
            result.append(values[:n])
        return result

    def __getattr__(self, name):
        return getattr(self.orig, name)

    def wgs_moe_forward(self, *args):
        n = int(args[2].shape[0])
        self.legacy.append(n)
        label = self.torch.cuda.nvtx.range(f"legacy-{n}") if self.ranges else contextlib.nullcontext()
        with label:
            return self.orig.wgs_moe_forward(*args)

    def wgs_grouped_forward(self, *args):
        n = int(args[3].shape[0])
        self.grouped.append(n)
        if self.collect_owners:
            self.owners.append((args[1],int(args[-2])))
        label = self.torch.cuda.nvtx.range(f"grouped-{len(self.grouped)-1}-{n}") if self.ranges else contextlib.nullcontext()
        with label:
            return self.orig.wgs_grouped_forward(*args)


@contextlib.contextmanager
def observe(fast, torch, ranges=False, owners=False):
    orig = fast.ext
    trace = ExtensionTrace(orig, torch, ranges, owners)
    fast.ext = trace
    try:
        yield trace
    finally:
        fast.ext = orig


def p4_readback(path, wanted):
    sys.path.insert(0, str(spec.REPO / "dev/research/timing_table/tools"))
    from p4_validity import verdict
    v = verdict(path)
    spec.require(v["verdict"] == "VALID" and (v["sm_min"], v["mem_min"]) == tuple(wanted),
                 f"{path.name}: {v['reason']}, wanted {wanted}")
    return v


def now_us(fn, torch):
    # Host time includes submission, the eager graph break and completion. CUDA
    # events bracket all stream activity, including idle holes between launches.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    start.record()
    fn()
    end.record()
    end.synchronize()
    wall = (time.perf_counter_ns() - begin) / 1000
    return wall, 1000 * start.elapsed_time(end)


def model(tree, arm):
    import torch
    import sglang
    torch.set_grad_enabled(False)
    spec.require(torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(), "one H200 required")
    root = Path(sglang.__file__).resolve().parents[2]
    spec.require(root == tree.resolve(), f"unexpected import origin {root}")
    rp = v28.load_rp()
    cfg = rp.publish_judge()
    spec.require("marlin" in cfg["moe_runner_backend"].lower() and
                 not any(cfg[k] for k in ("enable_two_batch_overlap", "enable_single_batch_overlap","enable_pdmux")),
                 "backend/overlap flags")
    tc, q = rp.official_configs()
    scratch = v28.Scratch()
    layer, norm, sec = v28.build_layer(rp, scratch, tc, rp.quant_config(q), spec.ITEM)
    row = dict(arm=arm, item=spec.ITEM, device=torch.cuda.get_device_name(),
               sm_count=torch.cuda.get_device_properties(0).multi_processor_count, hook_s=sec, cells={})
    if arm == "stock":
        spec.require(v28.fast_of(layer) is None, "stock used fast path")
    else:
        row.update(files=spec.installed_hashes(root, arm), patch=hashlib.md5(spec.patch_for(arm).read_bytes()).hexdigest())
        spec.check_identity(row, arm)
        spec.require(v28.fast_of(layer) is not None and v28.V2E().regroup_failed() == [], "prepare fallback")
    print("[path]", arm, root, cfg["moe_runner_backend"], "hook", sec, flush=True)
    return scratch, layer, norm, row


def make_refs(a, scratch, layer, norm, row):
    """Generate each input once. Every arm re-reads the exact same raw bytes."""
    import torch
    from types import SimpleNamespace
    rp = v28.load_rp()
    oracle = rp.m0box()
    small = rp.load_small(scratch, spec.ITEM["layer"])
    native = SimpleNamespace(**{k: v.cuda() for k,v in rp.rank_tensors(scratch, spec.ITEM["layer"], 0, small).items()})
    for t in spec.SIZES:
        x = v28.x_input(t)
        v28.save(x, a.work / f"x-{t}")
        x = x.cuda()
        for rs in spec.SETS:
            k = f"{t}-{rs}"
            if rs == "R":
                ids, weights, _ = v28.route_R(t, spec.ITEM["layer"], scratch)
            elif rs == "S":
                ids, weights = v28.route_S(t, 0)
            else:
                ids, weights = v28.route_U(t)
            row["cells"][k] = dict(
                x=hashlib.md5((a.work / f"x-{t}").read_bytes()).hexdigest(),
                ids=v28.save(ids, a.work / f"ids-{k}"),
                tw=v28.save(weights, a.work / f"tw-{k}"), counts=v28.local_counts(ids, 0))
            # Span the full token axis with 128 evenly spaced locally routed tokens.
            active = torch.where(((ids >= 0) & (ids < 32)).any(1))[0]
            spec.require(active.numel() >= 128, "too few routed rows for the FP64 check")
            pick = active[torch.arange(128) * (active.numel()-1) // 127].cuda()
            row["cells"][k]["sample"] = pick.tolist()
            ids, weights = ids.cuda(), weights.cuda()
            fp64 = oracle.ref_reference(native, norm._get_effective_weight().to(torch.bfloat16), x[pick],
                                        ids[pick], weights[pick], 0, torch.float64, stock_first=True)
            row["cells"][k]["fp64"] = v28.save(fp64, a.work / f"fp64-{k}")
            spec.require(torch.isfinite(fp64).all().item(), "nonfinite FP64 reference")
            y = layer.forward(x, weights, ids, norm)
            spec.require(torch.isfinite(y).all().item(), "nonfinite stock output")
            row["cells"][k]["stock"] = v28.save(y, a.work / f"stock-{k}")


def cell(a, layer, norm, size, rs):
    import torch
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import enable_breakable_cuda_graph
    k = f"{size}-{rs}"
    read = lambda fname, dtype, shape: v28.load_t(a.work / fname, dtype, shape, "cuda")
    x, hx = read(f"x-{size}", torch.bfloat16, (size, 4096))
    ids, hi = read(f"ids-{k}", torch.int32, (size, 8))
    tw, ht = read(f"tw-{k}", torch.float32, (size, 8))
    stock, hs = read(f"stock-{k}", torch.bfloat16, (size, 4096))
    rec = dict(x=hx, ids=hi, tw=ht, stock=hs, counts=v28.local_counts(ids, 0))
    fast = layer.fast_moe
    graph_out = torch.empty_like(x)
    api = v28.V2E()
    eager = lambda: layer.forward(x, tw, ids, norm)
    origin_live = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with observe(fast, torch, owners=True) as trace:
        y = eager()
    v28.sync()
    g, _ = v28.bcg_capture(layer, norm, x, tw, ids, graph_out, torch.cuda.graph_pool_handle(), api)
    rec["path"] = dict(eligible=layer._fast_moe_eligible, admitted=fast is not None,
                       regroup_failed=api.regroup_failed(), node=api.takes_node(layer, size), local_start=fast.local_start,
                       segments=len(g._segments), breaks=len(g._break_fns),
                       legacy_rows=trace.legacy, grouped_rows=trace.grouped, grouped_owners=trace.read_owners())
    spec.check_path(a.arm, k, rec)
    def replay():
        with enable_breakable_cuda_graph():
            g.replay()
    replay()
    v28.sync()
    rec["prepare_replay_peak_delta"] = torch.cuda.max_memory_allocated() - origin_live
    print("[path]", a.mode, a.arm, k, rec["path"], flush=True)
    if a.mode == "warm" and a.arm == "A":
        v28.save(y, a.work / f"ref-{k}")
    ref, rec["ref"] = read(f"ref-{k}", torch.bfloat16, (size, 4096))
    pick = json.loads((a.result / "stock.json").read_text())["cells"][k]["sample"]
    rec["sample"] = pick
    target, rec["fp64"] = read(f"fp64-{k}", torch.bfloat16, (128, 4096))
    indices = torch.tensor(pick, device=x.device)
    rec["num"] = {name: {"fp64": v28.pair_stats(out[indices], target), "stock": v28.pair_stats(out, stock), "baseline": v28.pair_stats(out, ref),
                         "zero": v28.zero_route_record(out, ids, 0)}
                  for name, out in (("graph", graph_out), ("eager", y))}
    den = target.double().square().sum(1)
    rec["fp64_row_den"] = den.tolist()
    for name, out in (("graph", graph_out), ("eager", y)):
        num = (out[indices].double() - target.double()).square().sum(1)
        rec["num"][name]["fp64_row_num"] = num.tolist()
    def profile_pass(keep_graph_output=graph_out):
        # The captured trailing copy writes into this externally allocated
        # tensor. Keep its storage live while all three sets await profiling.
        for _ in range(24):
            replay()
        v28.sync()
        clk = a.result / f"{a.tag}-{k}.clk.csv"
        with clock_log(clk):
            # Give the same clock gate >=1 second of busy samples at each trace cell.
            started = time.monotonic()
            while time.monotonic() - started < 1.5:
                replay()
                v28.sync()
            run_profile(a, fast, k, eager, replay, torch)
        rec["clock"] = p4_readback(clk, json.loads((a.result / "clock.json").read_text()))
    if a.mode == "time":
        # Exclude loader, prepare, capture, numerical checks, JIT and warm-up from P4.
        # Touch all clock domains under sustained representative work beforehand.
        for _ in range(24):
            replay()
        v28.sync()
        rec["live_bytes"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        clk = a.result / f"{a.tag}-{k}.clk.csv"
        with clock_log(clk):
            rec["graph_us"] = [now_us(replay, torch) for _ in range(spec.REPS)]
            rec["eager_us"] = [now_us(eager, torch) for _ in range(spec.EAGER_REPS)]
        rec["replay_peak_delta"] = torch.cuda.max_memory_allocated() - rec["live_bytes"]
        rec["clock"] = p4_readback(clk, json.loads((a.result / "clock.json").read_text()))
    return rec, (profile_pass if a.mode == "profile" else None)


def run_profile(a, fast, key, eager, replay, torch):
    # Start/stop is handled in main; uniquely labeled ranges are isolated by a
    # stream synchronization. The tracer's marker is outside the clean timing.
    for rep in range(spec.PROFILE_REPS):
        for mode, fn in (("eager", eager), ("graph", replay)):
            label = f"BTRACE {a.arm} {key} {mode} {rep}"
            with torch.cuda.nvtx.range(label), observe(fast, torch, True):
                fn()
                v28.sync()


def main():
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("stock", "warm", "time", "profile"))
    p.add_argument("arm", choices=("stock", "A", "C", "B"))
    p.add_argument("tag")
    p.add_argument("--size", type=int, choices=spec.SIZES)
    a = p.parse_args()
    root = Path(os.environ["B_WORK"])
    a.work, a.result = root / "io", Path(os.environ["B_OUT"])
    scratch, layer, norm, row = model(root / "trees" / a.arm, a.arm)
    row.update(mode=a.mode, tag=a.tag)
    if a.mode == "stock":
        make_refs(a, scratch, layer, norm, row)
    else:
        pending = []
        for t in ((a.size,) if a.size else spec.SIZES):
            for rs in spec.SETS:
                value, callback = cell(a, layer, norm, t, rs)
                row["cells"][f"{t}-{rs}"] = value
                if callback is not None:
                    pending.append(callback)
        # All witness readbacks, graph captures, references and numerical
        # checks have finished before the profiler starts.
        if pending:
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for run in pending:
                    run()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
    v28.write_json(a.result / f"{a.tag}.json", row)


if __name__ == "__main__":
    main()

