"""Judge-like replay test (local): prepare once, capture kernel_fn once per shape as a CUDA graph, then N replays each
with fresh inputs copied into the captured buffer, a cold L2 (big buffer write) and reference.check_implementation.

usage: dev/gpurun .venv-judge/bin/python dev/r7/replay_test.py <cand.py> [--reps 100] [--mock] [--force-lzk]
  --force-lzk: replace every BF16 m<=32 table entry by an lzk config that runs on this GPU (exercise lzk everywhere)
"""
import argparse
import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import reference  # noqa: E402  (local test harness only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--force-lzk", action="store_true")
    ap.add_argument("--force-frozen", action="store_true",
                    help="adopt every LZK_TABLE entry even where its clusters do not co-reside on this (70-SM) GPU")
    args = ap.parse_args()
    if args.mock:
        sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
        import mock_libs
        mock_libs.install()
    spec = importlib.util.spec_from_file_location("cand", args.cand)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    weights = reference.generate_weights(1234)  # not the default seed: fresh weights as on the judge
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    if args.force_frozen:
        forced = []
        for key, c in mod.LZK_TABLE.items():
            layer, m = key
            if state["table"].get(key) == c:
                continue
            n = mod._n_for(layer, m, weights[layer].shape[0])
            if layer not in state.get("lz", {}):
                enc, why = mod._lzk_encode(weights[layer])
                assert enc is not None and mod._lzk_verify(weights[layer], enc) is None, why
                b = weights[layer].contiguous().view(torch.int16).to(torch.int32)
                hi7 = (b >> 8) & 0x7F
                ex = ~((hi7[:1024] >= enc["q"]) & (hi7[:1024] < enc["q"] + 8))
                enc["ecols"] = ex.nonzero(as_tuple=True)[1][:64].tolist()
                state.setdefault("lz", {})[layer] = enc
            e = mod._lzk_check(c, layer, m, n, state, weights, torch.Generator(device="cuda").manual_seed(1))
            assert e is None, (key, e)
            state.setdefault("lz_inc", {})[key] = state["table"][key]
            state["table"][key] = c
            state["prec_alt"].pop(key, None)
            forced.append(f"{layer[:3]}{m}:{mod._fmt(c)}")
        print("[replay] forced frozen: " + " ".join(forced), flush=True)
    if args.force_lzk:
        forced = []
        for (layer, m), c in list(state["table"].items()):
            if layer == "router" or m > 32:
                continue
            if "lz" not in state or layer not in state["lz"]:
                enc, why = mod._lzk_encode(weights[layer])
                assert enc is not None and mod._lzk_verify(weights[layer], enc) is None, why
                b = weights[layer].contiguous().view(torch.int16).to(torch.int32)
                hi7 = (b >> 8) & 0x7F
                ex = ~((hi7[:1024] >= enc["q"]) & (hi7[:1024] < enc["q"] + 8))
                enc["ecols"] = ex.nonzero(as_tuple=True)[1][:64].tolist()
                if hasattr(mod, "_lzk_build_events"):
                    mod._lzk_build_events(weights[layer], enc)
                state.setdefault("lz", {})[layer] = enc
            n = mod._n_for(layer, m, weights[layer].shape[0])
            k = weights[layer].shape[1]
            if hasattr(mod, "_lzk_cands"):
                cands = list(mod._lzk_cands(layer, m, n, k))
            else:  # lean frozen file: every variant x S that runs and co-schedules here
                cands = []
                for var, vv in mod.LZK_VARS.items():
                    for s_ in (1, 2, 4):
                        cfg = (var, s_, 1, 0)
                        rows = -(-m // (vv[0] * 8))
                        if not mod._lzk_ok(m, n, k, cfg):
                            continue
                        if s_ > 1 and mod._LZK.lzk_occupancy(var, s_, 0) < rows * n // (vv[1] * 16):
                            continue
                        cands.append(("lzk", cfg))
            ok = None
            for i in range(len(cands)):
                cc = cands[(i * 7 + len(forced)) % len(cands)]
                try:
                    if mod._lzk_check(cc, layer, m, n, state, weights, torch.Generator(device="cuda").manual_seed(1)) is None:
                        ok = cc
                        break
                except RuntimeError:
                    torch.cuda.synchronize()
            if ok is not None:
                state.setdefault("lz_inc", {})[(layer, m)] = c
                state["table"][(layer, m)] = ok
                state["prec_alt"].pop((layer, m), None)
                forced.append(f"{layer[:3]}{m}:{mod._fmt(ok)}")
        print("[replay] forced lzk: " + " ".join(forced), flush=True)
    lz = sorted(f"{l[:3]}{m}:{mod._fmt(c)}" for (l, m), c in state["table"].items() if c[0] == "lzk")
    print(f"[replay] lzk entries: {lz}", flush=True)
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    shapes = [(m, l) for l in ("pooler", "qkv_gate", "unpooler", "o") for m in (1, 8, 16, 32)]
    shapes += [(m, l) for l in ("pooler", "qkv_gate", "unpooler", "o") for m in (2, 4, 12, 24)]
    shapes += [(m, "router") for m in (1, 8, 16)]
    nbad, t0 = 0, time.time()
    for m, layer in shapes:
        data = reference.generate_input(m, layer, seed=5000 + m)
        static = {"x": data["x"].clone(), "config": data["config"]}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = mod.kernel_fn(static, state)
        reps = args.reps if m in (1, 8, 16, 32) else max(10, args.reps // 5)
        bad = 0
        worst = ""
        for r in range(reps):
            fresh = reference.generate_input(m, layer, seed=10000 * m + r, dist="outliers" if r % 3 == 2 else "normal")
            static["x"].copy_(fresh["x"])
            flush.fill_(float(r))  # cold L2
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation({"x": static["x"], "config": data["config"]}, gout, weights)
            if not ok:
                bad += 1
                worst = msg
        nbad += bad
        b = next(bb for bb in mod.M_BUCKETS if m <= bb)
        c = state["table"].get((layer, b))
        print(f"[replay] {layer:9s} m={m:<3d} {mod._fmt(c) if c else '-':24s} {reps} replays, {bad} bad {worst[:120]}",
              flush=True)
        del g
    print(f"[replay] {'ALL OK' if nbad == 0 else f'{nbad} BAD'} ({time.time() - t0:.0f}s)")
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
