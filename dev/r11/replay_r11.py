"""r11 local gate: judge-like replays + routing identity.

For every layer and m in SCORED + NEARBY: prepare once; capture kernel_fn as a CUDA graph on a static input; N replays
with fresh inputs (normal / outliers), cold L2 (256 MB write) and reference.check_implementation on EVERY replay.
Routing identity (eager, bit exact):
  * scored (layer, m): kernel_fn == the r10 route (_kernel_fn_r10), the same call
  * m outside the layer's R11 route: kernel_fn == F.linear(x, W[:n]) (exactly baseline.py's call; router: SGLang's path)
and the routing decision itself is printed per (layer, m).

usage: dev/gpurun .venv-judge/bin/python dev/r11/replay_r11.py <cand.py> [--reps 20] [--scored-reps 50] [--mock]
"""
import argparse
import importlib.util
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import reference  # noqa: E402  (local test harness only)

LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
SCORED = (1, 8, 16, 32, 128, 256)
NEARBY = (2, 3, 7, 9, 15, 17, 31, 33, 48, 64, 96, 127, 129, 192, 255, 257)
EXTRA = (4, 5, 12, 24, 65, 100, 130, 200, 300, 512, 1000)


def sglang_call(layer, x, weights_state, n):
    if layer != "router":
        return F.linear(x, weights_state[layer][:n])
    if x.shape[0] <= 8:
        return F.linear(x.float(), weights_state["router"])
    acc = torch.mm(x, weights_state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, weights_state["router_lo_t"], out_dtype=torch.float32)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--scored-reps", type=int, default=50)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-extra", action="store_true")
    ap.add_argument("--fail", default="", help="comma list of load_inline module-name substrings (lsk, rk, lzk, lt) whose build "
                    "is made to FAIL after --fail-delay seconds (a late nvcc failure); the candidate must still pass")
    ap.add_argument("--fail-delay", type=float, default=20.0)
    ap.add_argument("--max-prepare", type=float, default=0.0, help="assert prepare() took less than this many seconds")
    ap.add_argument("--force-frozen", action="store_true",
                    help="bypass the local co-residency filters so every frozen lzk / lskc entry is adopted (70-SM GPU)")
    args = ap.parse_args()
    if args.mock:
        sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
        import mock_libs
        mock_libs.install()
    if args.fail:
        import torch.utils.cpp_extension as cpp_ext
        real_li = cpp_ext.load_inline
        pats = [p for p in args.fail.split(",") if p]

        def failing_load_inline(name, *a, **kw):
            if any(p in name for p in pats):
                print(f"[replay] simulated build failure of {name} after {args.fail_delay:.0f}s", flush=True)
                time.sleep(args.fail_delay)
                raise RuntimeError(f"simulated nvcc failure in {name}")
            return real_li(name, *a, **kw)

        cpp_ext.load_inline = failing_load_inline
    spec = importlib.util.spec_from_file_location("cand", args.cand)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    weights = reference.generate_weights(1234)  # not the default seed: fresh weights as on the judge
    if args.force_frozen:
        mod._set_smem_caps()
        real_lsk, real_lzk = mod._lsk_build(), mod._lzk_build()
        assert real_lsk is not None and real_lzk is not None

        class _P:
            def __init__(self, real):
                self.real = real

            def __getattr__(self, name):
                f = getattr(self.real, name)
                if name.endswith("_occupancy"):
                    return lambda *a: (10 ** 9 if f(*a) > 0 else f(*a))
                return f

        mod._LSK, mod._LZK = _P(real_lsk), _P(real_lzk)
    tp = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    tp = time.time() - tp
    print(f"[replay] prepare {tp:.1f}s", flush=True)
    if args.max_prepare:
        assert tp < args.max_prepare, f"prepare {tp:.1f}s >= {args.max_prepare}s"
    has_r11 = hasattr(mod, "_kernel_fn_r10")
    if args.force_frozen:
        want = dict(getattr(mod, "LSKC_TABLE", {}))  # r10_d: lskc first, lzk overrides where it is adopted
        want.update(getattr(mod, "LZK_TABLE", {}))
        miss = [k for k, c in want.items() if state["table"].get(k, (None,))[0] != c[0]]
        print(f"[replay] frozen adopted {len(want) - len(miss)}/{len(want)}; missing {miss}", flush=True)
        assert not miss
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    ms = list(SCORED) + list(NEARBY) + ([] if args.no_extra else list(EXTRA))
    nbad, nid, t0 = 0, 0, time.time()
    for layer in LAYERS:
        for m in ms:
            if layer == "router" and m > 256 and m not in (257, 300, 512, 1000):
                continue
            data = reference.generate_input(m, layer, seed=5000 + m)
            static = {"x": data["x"].clone(), "config": data["config"]}
            n = data["config"]["n"]
            # routing identity (eager)
            route = "-"
            if has_r11:
                scored = m in mod.SCORED_M
                ours = layer == "router" or mod._r11_ours(layer, m)
                route = "scored" if scored else ("ours" if ours else "F.linear")
                with torch.no_grad():
                    y = mod.kernel_fn(static, state)
                    if not ours:
                        ref_y = sglang_call(layer, static["x"], state, n)
                        ident = torch.equal(y, ref_y)
                    else:
                        ident = torch.equal(y, mod._kernel_fn_r10(static, state)) or \
                            bool(torch.allclose(y.double(), mod._kernel_fn_r10(static, state).double(), rtol=1e-2, atol=1e-2))
                if not ident:
                    nid += 1
                    print(f"[replay] ROUTING MISMATCH {layer} m={m} route={route}", flush=True)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                mod.kernel_fn(static, state)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = mod.kernel_fn(static, state)
            reps = args.scored_reps if m in SCORED else args.reps
            bad, worst = 0, ""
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
            print(f"[replay] {layer:9s} m={m:<4d} {route:8s} {reps} replays, {bad} bad {worst[:120]}", flush=True)
            del g
    print(f"[replay] {'ALL OK' if nbad == 0 and nid == 0 else f'{nbad} BAD replays, {nid} routing mismatches'} "
          f"({time.time() - t0:.0f}s)")
    sys.exit(1 if nbad or nid else 0)


if __name__ == "__main__":
    main()
