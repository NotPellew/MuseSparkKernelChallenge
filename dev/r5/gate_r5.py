"""Local correctness gate for a candidate (sm_120 or H200): the 9 judge tests, nearby shapes for all
layers, CUDA-graph replay == eager. Timings are NOT measured here (local timings don't transfer).

usage: flock /tmp/okc_gpu.lock .venv-judge/bin/python dev/tough/local_gate.py <cand.py> [--tune 0|1]
       [--localize]   rewrite every wstream table entry to a config this GPU can run (smaller ring, no
                      1-CTA/SM padding) so the frozen wstream configs are exercised locally too
"""
import argparse
import importlib.util
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (dev/r2/..)
sys.path.insert(0, ROOT)
import reference  # noqa: E402

TESTS = [(1, "qkv_gate", "normal"), (7, "pooler", "normal"), (33, "o", "normal"), (130, "unpooler", "normal"),
         (5, "unpooler", "normal"), (8, "router", "normal"), (9, "router", "outliers"),
         (512, "qkv_gate", "outliers"), (1000, "unpooler", "outliers")]
NEARBY = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 48, 64, 65, 100, 128, 129, 200, 256, 300]
LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")


def load(path, tune):
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if tune is not None:
        mod.TUNE = bool(tune)
    return mod


weights_k = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}


def localize(mod):
    """Shrink wstream configs in TUNED_WS to fit this GPU (same BN/S/KBS/WK, fewer stages, no padding)."""
    mod._set_smem_caps()
    mod._ws_build()
    new = {}
    for (layer, m), v in mod.TUNED_WS.items():
        out = []
        for c in (v if isinstance(v, list) else [v]):
            if c[0] != "ws":
                out.append(c)
                continue
            mt, bn, s, kbs, nst, wk, ev, mins = c[1]
            hilo = layer == "router"
            k = weights_k[layer]
            cfg = (mt, bn, s, kbs, nst, wk, ev, 0)
            while nst > 1 and mod._ws_smem(cfg, m, k, hilo) > mod.WS_SMEM_MAX:
                nst -= 1
                cfg = (mt, bn, s, kbs, nst, wk, ev, 0)
            out.append(("ws", cfg))
        new[(layer, m)] = out
    mod.TUNED_WS = new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--tune", type=int, default=None)
    ap.add_argument("--localize", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mock", action="store_true", help="install local mocks of flashinfer/sglang/deep_gemm first")
    ap.add_argument("--force-ws", type=int, default=None,
                    help="replace every m<=32 (router: all m<=256) table entry by wstream candidate #i (mod count) that fits")
    ap.add_argument("--force-wg", action="store_true",
                    help="replace every BF16 m128/256 table entry by a wg config that fits this GPU (fewer stages, small S)")
    args = ap.parse_args()
    if args.mock:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import mock_libs
        mock_libs.install()
    mod = load(args.cand, args.tune)
    if hasattr(mod, "WS_ONE_WAVE"):
        mod.WS_ONE_WAVE = False  # local GPU has 70 SMs: run every config (multi-wave) for correctness
    if args.localize:
        localize(mod)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    print(f"[gate] prepare {time.time() - t0:.1f}s")
    if args.force_ws is not None:
        forced = 0
        for (layer, m), c in list(state["table"].items()):
            nfull, k = weights[layer].shape
            n = mod._n_for(layer, m, nfull)
            cands = [cc for cc in mod._ws_cands(layer, m, n, k)
                     if mod._ws_smem(cc[1], m, k, layer == "router") <= mod.WS_SMEM_MAX
                     and mod._ws_fits(cc[1], m, n, k, layer == "router")]
            if not cands:
                continue
            state["table"][(layer, m)] = cands[(args.force_ws * 7919) % len(cands)]
            forced += 1
        print(f"[gate] forced {forced} wstream entries")
    if args.force_wg:
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        smax = torch.cuda.get_device_properties(0).shared_memory_per_block_optin - 2048
        VARS = {128: (0, 1, 3), 256: (2, 4), 32: (11, 12, 17), 16: (13, 14), 8: (15, 16), 1: (15, 16)}
        RVARS = {16: (10,), 32: (5,), 128: (7, 9), 256: (8,)}
        forced = []
        mod._wg_state(state, "cuda")
        for (layer, m), c in list(state["table"].items()):
            vs = (RVARS if layer == "router" else VARS).get(m)
            if not vs:
                continue
            nfull, k = weights[layer].shape
            n = mod._n_for(layer, m, nfull)
            var = vs[len(forced) % len(vs)]
            nt, rw, ncw, hl = mod.WG_VARS[var]
            bm = mod._wg_bm(var)
            tiles = n // bm
            sp = max(1, min(nsm // tiles, k // 64 // 2))
            st = min(12, smax // ((bm * (2 if hl else 1) + nt) * 128))
            cfg = (var, min(sp, 8), st, (132, 0, 135, 4)[len(forced) % 4])
            if cfg[3] & 128 and m * bm * 4 + 1024 > smax:
                cfg = cfg[:3] + (4,)
            if st >= 2 and mod._wg_ok(m, n, k, cfg):
                state["table"][(layer, m)] = ("wg", cfg)
                state["prec_alt"].pop((layer, m), None)
                forced.append(f"{layer[:3]}{m}:{mod._fmt(('wg', cfg))}")
        print(f"[gate] forced wg entries: {' '.join(forced)}")
    ws_rows = sorted(f"{l}/{m}:{mod._fmt(c)}" for (l, m), c in state["table"].items() if c[0] == "ws")
    print(f"[gate] wstream entries in table: {len(ws_rows)}: {' '.join(ws_rows)}")
    nfail = 0
    for i, (m, layer, dist) in enumerate(TESTS):
        data = reference.generate_input(m, layer, seed=100 + i, dist=dist)
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, out, weights)
        nfail += not ok
        print(f"test m={m:<5} {layer:<9} {dist:<8} {'PASS' if ok else 'FAIL'}  {msg}")
    ms = [1, 8, 16, 32, 64, 128, 256] if args.quick else NEARBY
    bad = []
    for m in ms:
        for layer in LAYERS:
            for dist in ("normal", "outliers"):
                data = reference.generate_input(m, layer, seed=7 + m, dist=dist)
                out = mod.kernel_fn(data, state)
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, out, weights)
                if not ok:
                    bad.append(f"{layer} m={m} {dist}: {msg}")
    nfail += len(bad)
    print(f"[gate] nearby: {len(ms) * len(LAYERS) * 2} cases, {len(bad)} failed")
    for b in bad[:20]:
        print("  FAIL", b)
    # graph replay == eager on every scored shape (+ nearby m: precision-guard alternates, split-K slots)
    gbad = []
    for m in (1, 8, 16, 32, 128, 256) + (() if args.quick else (5, 24, 40, 70, 100, 200)):
        for layer in LAYERS:
            data = reference.generate_input(m, layer, seed=3 + m)
            static = {"x": data["x"].clone(), "config": data["config"]}
            eager = mod.kernel_fn(static, state).clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                mod.kernel_fn(static, state)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = mod.kernel_fn(static, state)
            static["x"].copy_(reference.generate_input(m, layer, seed=99 + m)["x"])
            g.replay()
            torch.cuda.synchronize()
            fresh = {"x": static["x"], "config": data["config"]}
            ok, msg = reference.check_implementation(fresh, gout, weights)
            static["x"].copy_(data["x"])
            g.replay()
            torch.cuda.synchronize()
            same = torch.allclose(gout.float(), eager.float(), rtol=1e-5, atol=1e-6)  # router atomics: order-dependent bits
            if not (ok and same):
                gbad.append(f"{layer} m={m} fresh_ok={ok} replay==eager={same}")
    nfail += len(gbad)
    print(f"[gate] graph: {len(gbad)} failed " + " | ".join(gbad[:10]))
    print("[gate] ALL OK" if nfail == 0 else f"[gate] {nfail} FAILED")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
