import argparse
import importlib.util
import json
import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
sys.path.insert(0, ROOT)
import reference

LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
SCORED = (1, 8, 16, 32, 128, 256)
NEARBY = (2, 3, 7, 9, 15, 17, 31, 33, 47, 48, 64, 65, 96, 112, 127, 129, 192, 240, 255, 257, 300, 512)
MS = SCORED + NEARBY
EXPECTED_OURS = {
    "qkv_gate": ((1, 16),),
    "o": ((1, 32), (48, 64)),
    "pooler": ((1, 64),),
    "unpooler": ((1, 32), (64, 64)),
    "router": ((1, 256),),
}


def sglang_call(layer, x, state, n):
    if layer != "router":
        return F.linear(x, state[layer][:n])
    if x.shape[0] <= 8:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


def route_for(mod, layer, m):
    if layer == "router":
        return "router_old" if m <= 256 else "baseline_router"
    ours = m in SCORED or any(lo <= m <= hi for lo, hi in EXPECTED_OURS[layer])
    return "scored" if m in SCORED else ("ours" if ours else "F.linear")


def storage_bytes(obj, seen_objects=None, seen_storage=None):
    if seen_objects is None:
        seen_objects = set()
    if seen_storage is None:
        seen_storage = set()
    oid = id(obj)
    if oid in seen_objects:
        return 0
    seen_objects.add(oid)
    if isinstance(obj, torch.Tensor):
        key = (obj.untyped_storage().data_ptr(), obj.untyped_storage().nbytes())
        if key in seen_storage:
            return 0
        seen_storage.add(key)
        return obj.untyped_storage().nbytes()
    if isinstance(obj, dict):
        return sum(storage_bytes(k, seen_objects, seen_storage) + storage_bytes(v, seen_objects, seen_storage)
                   for k, v in obj.items())
    if isinstance(obj, (tuple, list, set, frozenset)):
        return sum(storage_bytes(v, seen_objects, seen_storage) for v in obj)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--scored-reps", type=int, default=6)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--force-frozen", action="store_true")
    ap.add_argument("--fail", default="")
    ap.add_argument("--fail-delay", type=float, default=20.0)
    args = ap.parse_args()
    out_json = os.path.join(ROOT, "dev/research/r11a_review_work", args.tag + ".json")
    if args.mock:
        sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
        import mock_libs
        mock_libs.install()
    if args.fail:
        import torch.utils.cpp_extension as cpp_ext
        real_li = cpp_ext.load_inline
        pats = tuple(p for p in args.fail.split(",") if p)

        def failing_load_inline(name, *a, **kw):
            if any(p in name for p in pats):
                print(f"[review] simulated late build failure {name} after {args.fail_delay}s", flush=True)
                time.sleep(args.fail_delay)
                raise RuntimeError(f"simulated late nvcc failure in {name}")
            return real_li(name, *a, **kw)

        cpp_ext.load_inline = failing_load_inline
    spec = importlib.util.spec_from_file_location("r11a_review_" + args.tag, args.candidate)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    weights = reference.generate_weights(1234)
    if args.force_frozen:
        mod._set_smem_caps()
        real_lsk, real_lzk = mod._lsk_build(), mod._lzk_build()
        assert real_lsk is not None and real_lzk is not None

        class OccupancyProxy:
            def __init__(self, real):
                self.real = real

            def __getattr__(self, name):
                f = getattr(self.real, name)
                if name.endswith("_occupancy"):
                    return lambda *a: (10**9 if f(*a) > 0 else f(*a))
                return f

        mod._LSK, mod._LZK = OccupancyProxy(real_lsk), OccupancyProxy(real_lzk)
    torch.cuda.reset_peak_memory_stats()
    tp0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    prepare_s = time.time() - tp0
    peak_allocated = torch.cuda.max_memory_allocated()
    print(f"[review] prepare={prepare_s:.3f}s peak_allocated={peak_allocated / 2**20:.3f}MiB", flush=True)
    plain_weights = {}
    for layer in LAYERS:
        plain_weights[layer] = {
            "resident": layer in state,
            "dtype": str(state[layer].dtype),
            "shape": list(state[layer].shape),
            "contiguous": state[layer].is_contiguous(),
            "bit_identical_to_given": torch.equal(state[layer], weights[layer]),
        }
        assert plain_weights[layer]["resident"]
        assert state[layer].dtype == weights[layer].dtype
        assert plain_weights[layer]["bit_identical_to_given"]
    frozen_adoption = None
    if args.force_frozen:
        want = dict(mod.LSKC_TABLE)
        want.update(mod.LZK_TABLE)
        missing = [list(k) for k, c in want.items() if state["table"].get(k, (None,))[0] != c[0]]
        frozen_adoption = {"expected": len(want), "missing": missing}
        print(f"[review] frozen adoption {len(want) - len(missing)}/{len(want)} missing={missing}", flush=True)
        assert not missing
    summary = {
        "candidate": os.path.abspath(args.candidate),
        "tag": args.tag,
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "prepare_s": prepare_s,
        "prepare_under_300": prepare_s < 300,
        "peak_allocated_mib": peak_allocated / 2**20,
        "final_allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "unique_state_storage_mib": storage_bytes(state) / 2**20,
        "plain_weights": plain_weights,
        "frozen_adoption": frozen_adoption,
        "scored_table": {f"{layer}:{m}": repr(state["table"][(layer, m)]) for layer in LAYERS for m in SCORED},
        "shapes": [],
        "m0": [],
        "bad_replays": 0,
        "routing_mismatches": 0,
        "baseline_bit_mismatches": 0,
        "graph_failures": 0,
        "m0_failures": 0,
        "checks_run": 0,
        "baseline_bit_checks": 0,
    }
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    t0 = time.time()
    for layer in LAYERS:
        for m in MS:
            route = route_for(mod, layer, m)
            data = reference.generate_input(m, layer, seed=5000 + m)
            static = {"x": data["x"].clone(), "config": data["config"]}
            n = data["config"]["n"]
            rec = {"layer": layer, "m": m, "route": route, "replays": 0, "bad": 0,
                   "baseline_bit_checks": 0, "baseline_bit_mismatches": 0, "routing_mismatch": False,
                   "graph_failure": ""}
            try:
                with torch.no_grad():
                    y = mod.kernel_fn(static, state)
                    if route.startswith("baseline") or route == "F.linear":
                        by = sglang_call(layer, static["x"], state, n)
                        summary["baseline_bit_checks"] += 1
                        rec["baseline_bit_checks"] += 1
                        if not torch.equal(y, by):
                            rec["baseline_bit_mismatches"] += 1
                    else:
                        old_y = mod._kernel_fn_r10(static, state)
                        if layer != "router" and not torch.equal(y, old_y):
                            rec["routing_mismatch"] = True
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    mod.kernel_fn(static, state)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gout = mod.kernel_fn(static, state)
                reps = args.scored_reps if m in SCORED else args.reps
                rec["replays"] = reps
                for r in range(reps):
                    fresh = reference.generate_input(m, layer, seed=10000 * m + r,
                                                     dist="outliers" if r % 3 == 2 else "normal")
                    static["x"].copy_(fresh["x"])
                    flush.fill_(float(r))
                    graph.replay()
                    torch.cuda.synchronize()
                    ok, msg = reference.check_implementation({"x": static["x"], "config": data["config"]}, gout, weights)
                    summary["checks_run"] += 1
                    if not ok:
                        rec["bad"] += 1
                        rec.setdefault("messages", []).append(msg[:300])
                    if route.startswith("baseline") or route == "F.linear":
                        with torch.no_grad():
                            by = sglang_call(layer, static["x"], state, n)
                        summary["baseline_bit_checks"] += 1
                        rec["baseline_bit_checks"] += 1
                        if not torch.equal(gout, by):
                            rec["baseline_bit_mismatches"] += 1
                del graph, gout
            except Exception as ex:
                rec["graph_failure"] = f"{type(ex).__name__}: {ex}"[:1000]
                rec["traceback"] = traceback.format_exc()[-3000:]
                torch.cuda.synchronize()
            summary["bad_replays"] += rec["bad"]
            summary["routing_mismatches"] += int(rec["routing_mismatch"])
            summary["baseline_bit_mismatches"] += rec["baseline_bit_mismatches"]
            summary["graph_failures"] += int(bool(rec["graph_failure"]))
            summary["shapes"].append(rec)
            print(f"[review] {layer:9s} m={m:<3d} {route:15s} reps={rec['replays']} bad={rec['bad']} "
                  f"bitbad={rec['baseline_bit_mismatches']} grapherr={rec['graph_failure'][:100]}", flush=True)
            with open(out_json, "w") as f:
                json.dump(summary, f, indent=2, sort_keys=True)
    for layer in LAYERS:
        rec = {"layer": layer, "m": 0, "eager_error": "", "graph_error": "", "bit_identical": False}
        try:
            data = reference.generate_input(0, layer, seed=777)
            static = {"x": data["x"].clone(), "config": data["config"]}
            n = data["config"]["n"]
            with torch.no_grad():
                y = mod.kernel_fn(static, state)
                by = sglang_call(layer, static["x"], state, n)
            rec["bit_identical"] = torch.equal(y, by)
            rec["shape"] = list(y.shape)
            rec["dtype"] = str(y.dtype)
            rec["numel"] = y.numel()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gout = mod.kernel_fn(static, state)
            flush.fill_(0.0)
            graph.replay()
            torch.cuda.synchronize()
            with torch.no_grad():
                by2 = sglang_call(layer, static["x"], state, n)
            rec["graph_bit_identical"] = torch.equal(gout, by2)
            rec["bit_identical"] = rec["bit_identical"] and rec["graph_bit_identical"]
            summary["baseline_bit_checks"] += 2
            del graph, gout
        except Exception as ex:
            rec["graph_error" if "bit_identical" in rec and rec.get("shape") else "eager_error"] = \
                f"{type(ex).__name__}: {ex}"[:1000]
            rec["traceback"] = traceback.format_exc()[-2000:]
            torch.cuda.synchronize()
        if not rec["bit_identical"]:
            summary["m0_failures"] += 1
        summary["m0"].append(rec)
        print(f"[review] m=0 {layer:9s} bit_identical={rec['bit_identical']} "
              f"eager_error={rec['eager_error'][:120]} graph_error={rec['graph_error'][:120]}", flush=True)
    summary["elapsed_replay_s"] = time.time() - t0
    summary["ok"] = not any(summary[k] for k in ("bad_replays", "routing_mismatches", "baseline_bit_mismatches",
                                                   "graph_failures", "m0_failures")) and summary["prepare_under_300"]
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"[review] FINAL ok={summary['ok']} checks={summary['checks_run']} bad={summary['bad_replays']} "
          f"routebad={summary['routing_mismatches']} bitbad={summary['baseline_bit_mismatches']} "
          f"graphbad={summary['graph_failures']} m0bad={summary['m0_failures']} elapsed={summary['elapsed_replay_s']:.1f}s",
          flush=True)
    sys.exit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
