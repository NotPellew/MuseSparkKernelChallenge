# LOCAL sm_120 COPY of h200/soak2000/soak.py with exactly two edits (sys.path, clone_weights=False). Not the mandatory soak.
#!/usr/bin/env python3
"""Changing-input queued CUDA graph correctness soak. Tooling, never a submission."""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200")  # LOCAL COPY: repo h200 dir
import replica_core as rc


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(t):
    return hashlib.sha256(t.contiguous().view(__import__("torch").uint8).numpy().tobytes()).hexdigest()


def same_structure(a, b):
    """Unlike copy_inplace, reject host fields which a graph cannot update."""
    import torch
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or (a.shape, a.dtype, a.stride()) != (b.shape, b.dtype, b.stride()):
            raise ValueError("input tensor shape/dtype/stride changed between draws")
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise ValueError("input dictionary keys changed")
        for k in a:
            same_structure(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b):
            raise ValueError("input sequence changed")
        for x, y in zip(a, b):
            same_structure(x, y)
    elif a != b:
        raise ValueError(f"capture-time host field changed: {a!r} vs {b!r}")


def async_copy(dst, src):
    """Explicitly asynchronous version of replica_core.copy_inplace, same structure."""
    import torch
    if isinstance(dst, torch.Tensor):
        dst.copy_(src, non_blocking=True)
    elif isinstance(dst, dict):
        for key in dst:
            async_copy(dst[key], src[key])
    elif isinstance(dst, (tuple, list)):
        for d, s in zip(dst, src):
            async_copy(d, s)


def route_stress(prob, data, weights, empty):
    """Legal-shape synthetic stress inputs; no weights or candidate code are changed."""
    import torch
    ref = prob.ref
    if prob.track == "moe":
        cfg = data["config"]
        lo, count = cfg["local_start"], cfg["local_count"]
        if empty:
            available = [e for e in range(cfg["n_experts"]) if not lo <= e < lo + count]
        else:
            available = list(range(lo, lo + count))
        if len(available) < cfg["top_k"]:
            raise ValueError("cannot construct required empty/hot routes for this sharding")
        ids = torch.tensor(available[:cfg["top_k"]], device="cuda", dtype=torch.int32)
        data["topk_ids"].copy_(ids.expand_as(data["topk_ids"]))
        data["topk_weights"].fill_(1.0 / cfg["top_k"])
        return {"local_routes": 0 if empty else data["topk_ids"].numel(),
                "max_expert_tokens": 0 if empty else data["topk_ids"].shape[0]}
    # Decode/prefill choose routes internally. A repeated, large residual stream makes
    # its direction dominate the normalized attention update, concentrating the router.
    # Select a real local_start from its reference routes; never override expert ids.
    original = data["stream"][0].clone()
    for attempt in range(8):
        direction = original.roll(attempt * 997)
        data["stream"].copy_((direction * 16).expand_as(data["stream"]))
        data["attn_input"].copy_(ref._rms(data["stream"]).to(torch.bfloat16))
        front = ref.ref_front(data, weights)
        ids = front["biased"].topk(ref.TOP_K, dim=-1).indices
        loads = torch.bincount((ids // ref.LOCAL_EXPERTS).flatten(), minlength=ref.N_EXPERTS // ref.LOCAL_EXPERTS)
        group = int(loads.argmin() if empty else loads.argmax())
        if not empty or int(loads[group]) == 0:
            data["local_start"].fill_(group * ref.LOCAL_EXPERTS)
            local = ids[(ids - group * ref.LOCAL_EXPERTS) % ref.N_EXPERTS < ref.LOCAL_EXPERTS]
            return {"local_routes": int(local.numel()),
                    "max_expert_tokens": int(torch.bincount(local.flatten(), minlength=ref.N_EXPERTS).max()),
                    "local_start": group * ref.LOCAL_EXPERTS, "attempt": attempt}
    raise RuntimeError("could not construct empty-local routing: no soak PASS is possible")


def make_draws(prob, case, weights, k):
    variants = {"bf16": ["normal", "outliers"], "moe": ["normal", "skewed"],
                "decode": ["soft", "normal", "outliers"],
                "prefill": ["soft", "normal", "outliers"],
                "attention": ["normal", "soft", "coherent", "edges"]}[prob.track]
    routing = prob.track in ("moe", "decode", "prefill")
    required = len(variants) + 2 * routing
    if k < required:
        raise ValueError(f"--inputs must be >= {required} for {prob.track} variant coverage")
    draws, info = [], []
    for j in range(k):
        c = dict(case)
        c["dist"] = variants[j % len(variants)]
        seed = (rc.stable_seed(rc.case_label(case)) + 104729 * (j + 1)) % (2**31 - 1)
        special = routing and j >= k - 2
        # Generate once, calculate each input's judge local_start (without disk caches).
        # Stress routes will set their own local_start below.
        fields = {} if special else prob.input_fields(c, seed, weights)
        data = prob.make_input(c, seed, weights, fields)
        meta = {"input": j, "seed": seed, "dist": c["dist"], "variant": "generated"}
        if special:
            empty = j == k - 2
            meta["variant"] = "empty_local" if empty else "hot_expert"
            meta.update(route_stress(prob, data, weights, empty))
        if draws:
            same_structure(draws[0], data)
        draws.append(data)
        info.append(meta)
    return draws, info


def parts(prob, data, output):
    values = prob.ref.unpack(output, data["config"]) if prob.collect else [output]
    if values is None:
        raise ValueError("malformed collected output")
    return [v.double() for v in values]


def rel_l2(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-12))


def distances(a, b):
    if a is b:
        return [0.0] * len(a)
    return [rel_l2(x, y) for x, y in zip(a, b)]


class Archive:
    """Keep *every* output, losslessly deduplicated, with a replay -> blob index."""
    def __init__(self, path):
        self.path = path
        path.mkdir()
        self.known = set()

    def put(self, output):
        import torch
        key = digest(output)
        if key not in self.known:
            torch.save(output.clone(), self.path / f"{key}.pt")
            self.known.add(key)
        return key

    def get(self, key):
        import torch
        return torch.load(self.path / f"{key}.pt", weights_only=True, map_location="cpu")


def cached_checker(prob):
    """Original checker bytecode with memoized *pure reference* calculations.

    One instance is used for one immutable input/weight set, then discarded. No
    loaded module is patched, no tolerance/routing logic is replaced. Actual ids
    and cache bytes remain cache keys, never inferred from a synced candidate.
    """
    original = prob.ref.check_implementation
    env = dict(original.__globals__)

    def tensor_key(t):
        return digest(t.detach().cpu())

    if prob.track in ("bf16", "moe"):
        fn = env["ref_kernel"]

        @functools.lru_cache(maxsize=1)
        def pure(data_id, weights_id):
            return fn(data, weights)

        data = weights = None

        def kernel(d, w):
            nonlocal data, weights
            data, weights = d, w
            return pure(id(d), id(w))

        env["ref_kernel"] = kernel
    elif prob.track in ("decode", "prefill"):
        front_fn, back_fn = env["ref_front"], env["ref_back"]
        fronts, backs = {}, {}

        def front(d, w, query_dtype=None):
            key = query_dtype
            if key not in fronts:
                fronts[key] = front_fn(d, w) if query_dtype is None else front_fn(d, w, query_dtype)
            return fronts[key]

        def back(f, w, ids):
            key = (id(f), tensor_key(ids))
            if key not in backs:
                # Bound route-dependent cache growth if routes themselves vary.
                if len(backs) >= 16:
                    backs.clear()
                backs[key] = back_fn(f, w, ids)
            return backs[key]

        env.update(ref_front=front, ref_back=back)
    # Attention's checker depends on the candidate's actual new K/V. Leave that
    # reference unmodified; exact whole-output deduplication still applies.
    return types.FunctionType(original.__code__, env, original.__name__, original.__defaults__, original.__closure__)


def reference_check(prob, data, cpu_out, weights, checker):
    import torch
    out = cpu_out.to("cuda")
    args = (data, out) + ((weights,) if prob.check_nargs >= 3 else ())
    # collect() already ran immediately after the replay. Calling Problem.check here
    # would collect the last replay's cache, instead of this output's cache snapshot.
    ok, msg = checker(*args)
    empty_override = False
    if prob.track == "moe" and not ok and "route no token to a local expert" in msg:
        # The official checker refuses this deliberate robustness case. Its defined
        # mathematical output is exactly zero (not merely a relative-L2 tolerance).
        ok = bool(torch.isfinite(out).all() and (out == 0).all())
        msg = "empty-local exact-zero stress check"
        empty_override = True
    return bool(ok), str(msg), empty_override


def run_shape(prob, cand, weights, case, index, args, output_dir, *, draws=None, info=None, copy_fn=None):
    """Shared engine, including the deliberate ordering-bug fixture in selftest.py."""
    import torch
    started = time.monotonic()
    shape_dir = output_dir / f"shape_{index:02d}"
    shape_dir.mkdir()
    archive = Archive(shape_dir / "outputs")
    if draws is None:
        draws, info = make_draws(prob, case, weights, args.inputs)
    k = len(draws)
    static = rc.clone_data(draws[0])
    copy_fn = copy_fn or async_copy
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # replica_core.capture's warmup/synchronization order, but explicitly keep input
    # copies and replays on the very stream used for capture.
    with torch.cuda.stream(stream):
        cand.call(static)
        cand.call(static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        raw_out = cand.call(static)
    # Capture does not execute its nodes. Execute before observing outputs/collect.
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize()
    collector = None
    out = raw_out
    if prob.collect:
        with torch.cuda.stream(stream):
            prob.collect(static, raw_out)
        torch.cuda.synchronize()
        collector = torch.cuda.CUDAGraph()
        with torch.cuda.graph(collector, stream=stream):
            out = prob.collect(static, raw_out)
        with torch.cuda.stream(stream):
            collector.replay()
        torch.cuda.synchronize()
    if not isinstance(out, torch.Tensor):
        raise ValueError("expected tensor output (or a problem collect() adapter)")
    # All allocations, JIT and lazy CUDA initialization precede the queued loop.
    ring = [torch.empty(out.shape, dtype=out.dtype, device="cpu", pin_memory=True) for _ in range(args.ring)]
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=0) if args.flush_mb else None
    if timer and not timer.kern:
        raise RuntimeError("queued allocation-free L2 flush requires the replica's Triton flush kernel")
    records = []
    with (shape_dir / "replays.jsonl").open("x", buffering=1) as record_file:
        def save(phase, replay, j, cpu):
            row = {"phase": phase, "replay": replay, "input": j, "blob": archive.put(cpu)}
            record_file.write(json.dumps(row) + "\n")
            records.append(row)

        for begin in range(0, args.replays, args.ring):
            end = min(begin + args.ring, args.replays)
            with torch.cuda.stream(stream):
                for i in range(begin, end):
                    copy_fn(static, draws[i % k])
                    if timer:
                        timer.flush()  # judge order: fresh input -> cold L2 -> graph
                    graph.replay()
                    if collector:
                        collector.replay()
                    ring[i - begin].copy_(out, non_blocking=True)
            # No tensor reads, allocations, reference checks or host synchronization
            # occur inside the loop above. Slots cannot be reused until this drain.
            torch.cuda.synchronize()
            for i in range(begin, end):
                save("queued", i, i % k, ring[i - begin])
        print(f"QUEUED_COMPLETE shape={index} outputs={args.replays}", flush=True)
        for j, data in enumerate(draws):
            for repeat in range(args.synced_repeats):
                with torch.cuda.stream(stream):
                    copy_fn(static, data)
                    if timer:
                        timer.flush()
                    graph.replay()
                    if collector:
                        collector.replay()
                torch.cuda.synchronize()
                save("synced", repeat, j, out.cpu())
        print(f"SYNCED_COMPLETE shape={index} outputs={k * args.synced_repeats}; checking", flush=True)

    sync_rows = [[r for r in records if r["phase"] == "synced" and r["input"] == j] for j in range(k)]
    result = {"index": index, "case": case, "label": rc.case_label(case), "N": args.replays,
              "K": k, "R": args.ring, "synced_repeats": args.synced_repeats,
              "inputs": info, "synced_spread_rel_l2": [], "mismatches": 0,
              "spread_fail_count": 0, "check_fail_count": 0, "synced_check_fail_count": 0,
              "nonfinite_outputs": 0, "nan_count": 0, "inf_count": 0,
              "max_rel_l2_vs_synced": 0.0, "empty_exact_zero_checks": 0,
              "unique_outputs": len(archive.known), "examples": []}
    result["first_queued_blobs"] = [next(r["blob"] for r in records if r["phase"] == "queued" and r["input"] == j) for j in range(k)]
    memo, active_input, checker = {}, None, None
    for row in sorted(records, key=lambda r: r["input"]):
        j, key = row["input"], row["blob"]
        if j != active_input:
            memo.clear()
            checker = cached_checker(prob)
            active_input = j
            # Keep only one input's numeric controls/reference cache in memory.
            # In prefill, a single collected output can be hundreds of MiB.
            unique_controls = {r["blob"]: None for r in sync_rows[j]}
            for blob in unique_controls:
                unique_controls[blob] = parts(prob, draws[j], archive.get(blob))
            controls = list(unique_controls.values())
            valid_controls = all(bool(torch.isfinite(p).all()) for rep in controls for p in rep)
            pair_distances = [distances(a, b) for a in controls for b in controls] if valid_controls else []
            spreads = [max(d[c] for d in pair_distances) for c in range(len(controls[0]))] if valid_controls else [None] * len(controls[0])
            result["synced_spread_rel_l2"].append(spreads)
        if (j, key) not in memo:
            cpu = archive.get(key)
            got = parts(prob, draws[j], cpu)
            nan = sum(int(torch.isnan(p).sum()) for p in got)
            inf = sum(int(torch.isinf(p).sum()) for p in got)
            finite = not (nan or inf)
            if finite and valid_controls:
                ds = [distances(got, ref) for ref in controls]
                nearest = min(max(d) for d in ds)
                furthest = max(max(d) for d in ds)
                # Each semantic component (hidden, stream, ids, keys, values) must
                # lie within the observed synced diameter of at least one repeat.
                spread_fail = not any(all(d <= s + 1e-12 for d, s in zip(vals, spreads)) for vals in ds)
            else:
                nearest, furthest, spread_fail = None, None, True
            ok, msg, empty_check = reference_check(prob, draws[j], cpu, weights, checker)
            memo[j, key] = (ok, msg, empty_check, spread_fail, nearest, furthest, nan, inf)
        ok, msg, empty_check, spread_fail, nearest, furthest, nan, inf = memo[j, key]
        queued = row["phase"] == "queued"
        if queued:
            mismatch = not ok or spread_fail
            result["mismatches"] += int(mismatch)
            result["spread_fail_count"] += int(spread_fail)
            result["check_fail_count"] += int(not ok)
            if furthest is not None:
                result["max_rel_l2_vs_synced"] = max(result["max_rel_l2_vs_synced"], furthest)
        else:
            mismatch = not ok
            result["synced_check_fail_count"] += int(not ok)
        result["nonfinite_outputs"] += int(bool(nan or inf))
        result["nan_count"] += nan
        result["inf_count"] += inf
        result["empty_exact_zero_checks"] += int(empty_check)
        if mismatch and len(result["examples"]) < 12:
            result["examples"].append({**row, "check_ok": ok, "check_message": msg,
                                       "spread_fail": spread_fail, "nearest_rel_l2": nearest})
    # Assert the candidate itself actually exercised empty/hot routing, not merely
    # that the reference input constructor intended it.
    coverage_ok = True
    if prob.track in ("decode", "prefill"):
        for j, meta in enumerate(info):
            if meta["variant"] in ("empty_local", "hot_expert"):
                local_counts, hot_counts = [], []
                for r in sync_rows[j]:
                    ids = prob.ref.unpack(archive.get(r["blob"]), draws[j]["config"])[2].long()
                    start = int(draws[j]["local_start"])
                    local = ids[(ids - start) % prob.ref.N_EXPERTS < prob.ref.LOCAL_EXPERTS]
                    local_counts.append(local.numel())
                    hot_counts.append(int(torch.bincount(local.flatten(), minlength=prob.ref.N_EXPERTS).max()))
                meta["synced_local_routes"] = local_counts
                meta["synced_max_expert_tokens"] = hot_counts
                coverage_ok &= all(x == 0 for x in local_counts) if meta["variant"] == "empty_local" else all(x >= ids.shape[0] // 2 for x in hot_counts)
    result["routing_coverage_ok"] = bool(coverage_ok)
    result["queued_outputs_checked"] = sum(r["phase"] == "queued" for r in records)
    result["synced_outputs_checked"] = sum(r["phase"] == "synced" for r in records)
    result["wall_s"] = round(time.monotonic() - started, 3)
    result["verdict"] = "PASS" if not (result["mismatches"] or result["synced_check_fail_count"] or result["nonfinite_outputs"] or not coverage_ok) else "FAIL"
    write_json(shape_dir / "summary.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--problem", required=True, choices=list(rc.TRACKS) + list(rc.PROBLEM_TO_TRACK))
    ap.add_argument("--out", required=True, type=Path, help="NEW output directory; never reused")
    ap.add_argument("--shapes", help="comma-separated zero-based scored indices/ranges, e.g. 0,2-5")
    ap.add_argument("--inputs", type=int, default=16)
    ap.add_argument("--replays", type=int, default=2000)
    ap.add_argument("--ring", type=int, default=64)
    ap.add_argument("--synced-repeats", type=int, default=3)
    ap.add_argument("--flush-mb", type=int, default=512, help="judge cold-L2 read; 0 is diagnostic only")
    ap.add_argument("--quick", action="store_true", help="200 replays, never mandatory-soak evidence")
    args = ap.parse_args()
    if args.quick:
        args.replays = 200
    if args.replays < (200 if args.quick else 2000) or args.replays < args.inputs or args.ring < args.inputs or args.synced_repeats < 3 or args.inputs < 2 or args.flush_mb < 0:
        ap.error("require N>=2000 (quick:200), N>=K, R>=K>=2, synced repeats>=3, flush>=0")
    args.candidate = args.candidate.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    subprocess.run(["date", "-u"], check=True)  # establish the clock before writing timestamps
    summary = {"verdict": "CRASH", "started_utc": datetime.now(timezone.utc).isoformat(),
               "candidate": str(args.candidate), "sha256": rc.file_sha256(args.candidate),
               "md5": hashlib.md5(args.candidate.read_bytes()).hexdigest(),
               "soak_sha256": rc.file_sha256(__file__), "replica_core_sha256": rc.file_sha256(rc.__file__),
               "problem": args.problem, "quick": args.quick, "shapes": [],
               "mandatory_soak_complete": False,
               "comparison": "nearest synced component rel-L2 <= max synced pairwise component rel-L2 + 1e-12; AND original problem checker",
               "archive": "lossless SHA256 blobs; every occurrence in shape_*/replays.jsonl; exact duplicate checks memoized"}
    started = time.monotonic()
    write_json(args.out / "summary.json", summary)
    try:
        import torch
        torch.set_num_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        props = torch.cuda.get_device_properties(0)
        summary["gpu"] = {"name": props.name, "capability": list(torch.cuda.get_device_capability()),
                          "torch": torch.__version__, "cuda": torch.version.cuda}
        prob = rc.Problem(args.problem)
        summary["reference_sha256"] = rc.file_sha256(prob.pdir / "reference.py")
        summary["options"] = {k: v for k, v in vars(args).items() if k not in ("out", "candidate")}
        prob.use_fields_cache = False
        all_cases = prob.scored()
        selected = set(range(len(all_cases)))
        if args.shapes is not None:
            selected = set()
            for token in args.shapes.split(","):
                bounds = token.split("-")
                lo, hi = int(bounds[0]), int(bounds[-1])
                if len(bounds) > 2 or not 0 <= lo <= hi < len(all_cases):
                    raise ValueError(f"invalid shape range {token}")
                selected.update(range(lo, hi + 1))
        if not selected:
            raise ValueError("no scored shapes selected")
        summary["selected_indices"] = sorted(selected)
        summary["scored_count"] = len(all_cases)
        # No small-weight shortcut: exact problem weights and prepare once per run.
        weights = prob.make_weights(all_cases)
        cand = rc.Side("soak", args.candidate, "soak_candidate", prob, weights, args.out / "candidate", clone_weights=False)  # LOCAL COPY: 16 GB sm_120 card cannot hold 2 x 7.25 GB of MoE weights
        if rc.file_sha256(args.out / "candidate" / "soak_candidate.py") != summary["sha256"]:
            raise RuntimeError("imported candidate snapshot does not match initial source hash")
        summary.update(import_s=cand.import_s, prepare_s=cand.prepare_s)
        for index in sorted(selected):
            case = all_cases[index]
            print(f"START shape={index} {rc.case_label(case)}", flush=True)
            result = run_shape(prob, cand, weights, case, index, args, args.out)
            summary["shapes"].append(result)
            print(f"{result['verdict']} shape={index} N={result['N']} mismatches={result['mismatches']} "
                  f"spread_fail={result['spread_fail_count']} check_fail={result['check_fail_count']} "
                  f"synced_check_fail={result['synced_check_fail_count']} max_rel_L2={result['max_rel_l2_vs_synced']:.6g} "
                  f"nan={result['nan_count']} inf={result['inf_count']}", flush=True)
            write_json(args.out / "summary.json", summary)
        if rc.file_sha256(args.candidate) != summary["sha256"]:
            raise RuntimeError("candidate source changed during soak")
        passed = all(r["verdict"] == "PASS" for r in summary["shapes"])
        summary["verdict"] = ("SMOKE_PASS" if args.quick else "PASS") if passed else "FAIL"
        summary["mandatory_soak_complete"] = bool(passed and not args.quick and args.flush_mb >= 512
            and selected == set(range(len(all_cases))) and "H200" in props.name and torch.cuda.get_device_capability() == (9, 0))
    except Exception as exc:
        summary["verdict"] = "CRASH"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        print(f"CRASH shape={locals().get('index', 'setup')} {summary['error']}", flush=True)
        traceback.print_exc()
    finally:
        summary["wall_s"] = round(time.monotonic() - started, 3)
        write_json(args.out / "summary.json", summary)
    return 0 if summary["verdict"] in ("PASS", "SMOKE_PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
