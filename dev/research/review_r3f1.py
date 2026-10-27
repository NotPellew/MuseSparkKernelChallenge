import argparse
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

import torch

ROOT = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge")
CANDIDATE = ROOT / "dev/r5/cand_r3f1_frozen.py"
OUT = ROOT / "dev/research/r3f1_review_artifacts"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

import reference


def load_candidate():
    spec = importlib.util.spec_from_file_location("cand_r3f1_second_opinion", CANDIDATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.FIN_TUNE is False
    assert module.LSK_TUNE is False
    assert module.SK_TUNE is False
    assert module.RK_TUNE is False
    assert module.RK_VARS == {}
    assert all(c[0] == "tmap" for c in module.RK_TABLE.values())
    return module


def error_metrics(msg):
    def match(pattern):
        found = re.search(pattern, msg)
        return float(found.group(1)) if found else None

    return {
        "relative_l2": match(r"relative L2 error ([0-9.eE+-]+)"),
        "worst_row": match(r"worst row ([0-9.eE+-]+)"),
        "probe": match(r"probe rows exact to ([0-9.eE+-]+)"),
    }


def dump_tmap_variants(module, tag):
    records = []
    caches = getattr(module._tmap_kernel, "device_caches", {})
    for device, entry in caches.items():
        cache = entry[0]
        for key, compiled in cache.items():
            index = len(records)
            stem = OUT / f"tmap_{tag}_{index}"
            ptx = compiled.asm["ptx"]
            cubin = compiled.asm["cubin"]
            stem.with_suffix(".ptx").write_text(ptx)
            stem.with_suffix(".cubin").write_bytes(cubin)
            metadata = repr(compiled.metadata)
            stem.with_suffix(".key.txt").write_text(str(key) + "\n" + metadata + "\n")
            records.append({
                "device": str(device),
                "key": str(key),
                "metadata": metadata,
                "ptx": str(stem.with_suffix(".ptx")),
                "cubin": str(stem.with_suffix(".cubin")),
            })
    return records


def run_shape(module, weights, state, m, reps, flush):
    data = reference.generate_input(m, "router", 700000 + m, device="cuda")
    static_x = data["x"].clone()
    static_data = {"x": static_x, "config": dict(data["config"])}
    for _ in range(3):
        module.kernel_fn(static_data, state)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = module.kernel_fn(static_data, state)
    torch.cuda.synchronize()

    result = {
        "m": m,
        "replays": reps,
        "choice": repr(state["table"].get(("router", 32 if m <= 32 else 64 if m <= 64 else 128 if m <= 128 else 256 if m <= 256 else None))),
        "output_shape": list(graph_out.shape),
        "output_dtype": str(graph_out.dtype),
        "max_relative_l2": 0.0,
        "max_worst_row": 0.0,
        "max_probe": 0.0,
        "normal_replays": 0,
        "outlier_replays": 0,
        "failures": [],
    }
    for rep in range(reps):
        dist = "normal" if rep % 2 == 0 else "outliers"
        fresh = reference.generate_input(m, "router", 10000019 + 1009 * m + rep, dist=dist, device="cuda")
        static_x.copy_(fresh["x"])
        flush.sum()
        graph.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(fresh, graph_out, weights)
        metrics = error_metrics(msg)
        for metric, key in (("relative_l2", "max_relative_l2"), ("worst_row", "max_worst_row"), ("probe", "max_probe")):
            value = metrics[metric]
            if value is not None:
                result[key] = max(result[key], value)
        result["normal_replays" if dist == "normal" else "outlier_replays"] += 1
        if not ok and len(result["failures"]) < 20:
            result["failures"].append({"rep": rep, "dist": dist, "msg": msg})
    result["passed"] = not result["failures"]
    print("REPLAY " + json.dumps(result, sort_keys=True), flush=True)
    return result


def prepare_and_replay(reps):
    module = load_candidate()
    torch.manual_seed(1234)
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = module.prepare(weights)
    expected32 = ("tmap", (32, 64, 128, 16, 4, 5, 1, 1))
    expected = {
        64: ("tmap", (64, 64, 64, 33, 4, 4, 0, 1)),
        128: ("tmap", (128, 64, 64, 33, 4, 4, 0, 1)),
        256: ("tmap", (128, 64, 64, 16, 4, 4, 0, 1)),
    }
    for bucket, choice in expected.items():
        assert state["table"][("router", bucket)] == choice, (bucket, state["table"][("router", bucket)])
    exact_choice32 = state["table"][("router", 32)]
    variants = dump_tmap_variants(module, f"{os.getpid()}_initial")
    assert variants, "no compiled tmap variants found"
    flush = torch.empty(32 * 2**20, dtype=torch.float32, device="cuda")
    assert flush.numel() * flush.element_size() > torch.cuda.get_device_properties(0).L2_cache_size
    exact_results = []
    for m in (17, 24, 32, 64, 100, 128, 200, 256, 300):
        result = run_shape(module, weights, state, m, reps, flush)
        result["configuration"] = "exact frozen file and its actual local dispatch"
        exact_results.append(result)

    local_tmap_results = []
    if exact_choice32 != expected32:
        assert torch.cuda.get_device_capability(0) == (12, 0), exact_choice32
        cfg = expected32[1]
        local_cfg = cfg[:5] + (3,) + cfg[6:]
        state["table"][("router", 32)] = ("tmap", local_cfg)
        print(f"LOCAL_TMAP32 exact={exact_choice32!r} sm120_test_only={local_cfg!r}", flush=True)
        for m in (17, 24, 32):
            result = run_shape(module, weights, state, m, reps, flush)
            result["configuration"] = "in-memory num_stages=3 only for sm_120; frozen five-stage file unchanged"
            local_tmap_results.append(result)
        state["table"][("router", 32)] = exact_choice32
        variants += dump_tmap_variants(module, f"{os.getpid()}_with_local_tmap32")

    all_results = exact_results + local_tmap_results
    summary = {
        "candidate": str(CANDIDATE),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "flags": {name: getattr(module, name) for name in ("FIN_TUNE", "LSK_TUNE", "SK_TUNE", "RK_TUNE")},
        "rk_vars": module.RK_VARS,
        "rk_module": module._RK.__file__,
        "exact_choice32": repr(exact_choice32),
        "cold_l2_bytes": flush.numel() * flush.element_size(),
        "variants": variants,
        "exact_results": exact_results,
        "local_tmap32_results": local_tmap_results,
        "all_passed": all(r["passed"] for r in all_results),
    }
    path = OUT / f"replay_summary_{os.getpid()}.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("SUMMARY " + str(path), flush=True)
    if not summary["all_passed"]:
        raise RuntimeError("one or more graph replay checks failed")


def minimal_router_state(module):
    assert module._rk_build() is not None
    gen = torch.Generator(device="cuda").manual_seed(5151)
    router = (torch.randn((256, 8192), generator=gen, device="cuda") / math.sqrt(8192)).float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    return {
        "router": router,
        "router_hi": hi.contiguous(),
        "router_lo": lo.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "table": dict(module.RK_TABLE),
        "prec_alt": {},
        "slots": {},
        "tma_wd": {},
    }


def sanitize(ms):
    module = load_candidate()
    state = minimal_router_state(module)
    if any(m <= 32 for m in ms):
        assert torch.cuda.get_device_capability(0) == (12, 0)
        choice = module.RK_TABLE[("router", 32)]
        cfg = choice[1]
        state["table"][("router", 32)] = ("tmap", cfg[:5] + (3,) + cfg[6:])
        print(f"SANITIZE_LOCAL_TMAP32 num_stages=3 on sm_120; frozen file unchanged; original={choice!r}", flush=True)
    for m in ms:
        data = reference.generate_input(m, "router", 810000 + m, dist="outliers", device="cuda")
        static_x = data["x"].clone()
        static_data = {"x": static_x, "config": dict(data["config"])}
        for _ in range(2):
            out = module.kernel_fn(static_data, state)
            torch.cuda.synchronize()
            assert out.shape == (m, 256) and out.dtype == torch.float32
            assert bool(torch.isfinite(out).all())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = module.kernel_fn(static_data, state)
        torch.cuda.synchronize()
        fresh = reference.generate_input(m, "router", 910000 + m, device="cuda")
        static_x.copy_(fresh["x"])
        graph.replay()
        torch.cuda.synchronize()
        assert graph_out.shape == (m, 256) and graph_out.dtype == torch.float32
        assert bool(torch.isfinite(graph_out).all())
        ok, msg = reference.check_implementation(fresh, graph_out, {
            "router": state["router"],
        })
        assert ok, (m, msg)
        print(f"SANITIZE m={m} eager=2 graph_replay=1 PASS {msg}", flush=True)
        del graph, graph_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("replay", "sanitize"), required=True)
    parser.add_argument("--reps", type=int, default=128)
    parser.add_argument("--ms", default="17,64,128,256")
    args = parser.parse_args()
    if args.mode == "replay":
        assert args.reps >= 100
        prepare_and_replay(args.reps)
    else:
        sanitize([int(m) for m in args.ms.split(",")])


if __name__ == "__main__":
    main()
