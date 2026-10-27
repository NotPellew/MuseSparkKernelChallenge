"""o11 prepare-budget failure-injection harness (LOCAL ONLY, never part of a submission; the frozen files have no test
hook). = o9/budget_sim_o9j.py + --est (per-build slow-node seconds for the o10 lineage: heavier MS / swv builds)
+ slow_s in SIM_RESULT (the file prints its own "[budget]" decision lines).

Loads a candidate file and, from the outside:
  (a) replaces the candidate module's clock (mod.time) by a virtual clock = real time + simulated extra seconds;
  (b) replaces torch.utils.cpp_extension.load_inline by a wrapper that charges each build its slow-judge-node
      duration (O9-10 / O9-11 / O9-4 logs) x --scale on the virtual clock (minus the real, locally cached, build time)
      and, for the builds named in --fail, raises after charging the FULL duration (a late failure: compile + link
      done, then the failure);
  (c) charges judge-like virtual costs for the judge-only setup (Marlin bank etc., 3.4 s) and for each a9 check
      (0.6 s) / warm-up item (0.35 s, 3 per bucket), on top of their real local time (pessimistic);
  (d) runs _lt_setup with the device capability reported as (9, 0) so that the cuBLASLt admission / build / failure
      paths run locally too (the frozen H200 algorithms are then rejected by cuBLASLt on sm_120 -> cuBLAS stays, as
      in every local run).
Then prepare() runs for real (every route decision, a9 gate and warm-up of the file itself), the simulated prepare
time and the routes are reported, and the layer is checked on --cases with eager + CUDA graph replay on fresh inputs.
usage: dev/gpurun .venv-judge/bin/python o11/budget_sim_o11.py <cand.py> [--scale 1.15] [--fail csl2,swv,wv8,lt,cz]
       [--cases tests,scored|nearby|none] [--dump-plans out.txt] [--tag name] [--cz-nocores]
"""
import argparse
import importlib.util
import json
import os
import sys
import time as _time_mod

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # problems/decode_layer
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.utils.cpp_extension as _cpp  # noqa: E402

import local_check  # noqa: E402  (imports the reference: harness only)
import reference  # noqa: E402

SLOW_S = {"csl2": 45.2, "swv": 39.5, "c1": 41.9, "sl": 37.9, "sl2": 39.1, "wv8": 37.5, "wv9": 37.2, "ms": 49.0,
          "lsk": 21.9, "lt": 13.8, "cz": 21.5}
MISC_S, A9_S, WARM_ITEM_S = 3.4, 0.6, 0.35
PREFIX = (("dl_csl2_", "csl2"), ("dl_swv_", "swv"), ("dl_c1_", "c1"), ("dl_sl2_", "sl2"), ("dl_sl_", "sl"),
          ("dl_wv8_", "wv8"), ("dl_wv9_", "wv9"), ("moe_w4a16_", "ms"), ("okc_dl_lsk", "lsk"), ("dl_lt_", "lt"),
          ("okc_cz_", "cz"))


class VClock:
    def __init__(self):
        self.off = 0.0

    def time(self):
        return _time_mod.time() + self.off

    def __getattr__(self, k):
        return getattr(_time_mod, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--scale", type=float, default=1.0, help="x the slow-node build times; 0 = no simulation")
    ap.add_argument("--fail", default="", help="comma list of builds that fail late")
    ap.add_argument("--cases", default="tests,scored")
    ap.add_argument("--dump-plans", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--est", default="", help="k=v,... overrides of the slow-node build seconds (e.g. ms=53,swv=43)")
    ap.add_argument("--cz-nocores", action="store_true", help="CZ_CORES = False (local plumbing: the H200 single-wave "
                    "cluster filter rejects every cz config on a 70-SM card; as o9/_local_o9i_cz.py)")
    args = ap.parse_args()
    fail = {x for x in args.fail.split(",") if x}
    for kv in (x for x in args.est.split(",") if x):
        k, v = kv.split("=")
        assert k in SLOW_S, k
        SLOW_S[k] = float(v)
    scale = args.scale
    clock = VClock()
    charged = []

    real_li = _cpp.load_inline

    def fake_li(*a, **k):
        name = k.get("name", a[0] if a else "")
        key = next((v for p, v in PREFIX if name.startswith(p)), None)
        assert key is not None, name
        sim = SLOW_S[key] * scale
        if key in fail:
            clock.off += sim
            charged.append((key, round(sim, 1), "FAIL"))
            raise RuntimeError(f"injected late failure of {key} after {sim:.1f}s (simulated)")
        t0 = _time_mod.time()
        out = real_li(*a, **k)
        dt = _time_mod.time() - t0
        clock.off += max(0.0, sim - dt)
        charged.append((key, round(max(sim, dt), 1), "ok"))
        return out

    _cpp.load_inline = fake_li

    spec = importlib.util.spec_from_file_location("cand_sim", args.cand)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.time = clock
    if args.cz_nocores:
        mod.CZ_CORES = False

    if scale > 0:
        rc = mod._residual_coefficients
        state0 = {"n": 0}

        def rc_w(g):  # the first call is at prepare start: judge-only setup (Marlin bank, weight copies)
            if state0["n"] == 0:
                clock.off += MISC_S * scale
            state0["n"] += 1
            return rc(g)

        mod._residual_coefficients = rc_w
        si = mod._synthetic_input

        def si_w(batch, q_len, ctx, layer, dev, seed=0, kv_scale=1.0):
            clock.off += (WARM_ITEM_S if ctx == 600 else A9_S) * scale
            return si(batch, q_len, ctx, layer, dev, seed=seed, kv_scale=kv_scale)

        mod._synthetic_input = si_w

    lt = mod._lt_setup

    def lt_w(state):  # cuBLASLt admission / build / failure paths on a non-Hopper GPU
        real = torch.cuda.get_device_capability
        torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
        try:
            return lt(state)
        finally:
            torch.cuda.get_device_capability = real

    mod._lt_setup = lt_w

    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t_real = _time_mod.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    sim_prep = clock.time() - mod._PREP_T0[0]
    real_prep = _time_mod.time() - t_real

    mods = {k: state.get(k) is not None for k in ("ms", "lsk", "c1", "sl", "sl2", "wv8", "wv9", "lt", "cz")}
    routes = {}
    for b, p in sorted(state["plans"].items()):
        r = [f"{k[-1]}:{p[k][0]}" for k in ("a9_s", "a9_f") if p.get(k)]
        r += [f"{k}:{p[k][0]}" for k in ("qkv", "o", "pooler", "unpooler")
              if isinstance(p.get(k), tuple) and p[k] and p[k][0] in ("lt", "lskc")]
        routes[b] = r
    if args.dump_plans:
        with open(args.dump_plans, "w") as f:
            for b, p in sorted(state["plans"].items()):
                f.write(f"{b}: {mod._fmt_plan(p)}\n{b}: {sorted(p.items(), key=lambda kv: kv[0])!r}\n")

    named = {"tests": local_check.TESTS, "scored": local_check.SCORED, "nearby": local_check.NEARBY}
    texts = [t for c in args.cases.split(",") if c and c != "none" for t in named[c]]
    npass = 0
    for i, text in enumerate(texts):
        case = local_check.parse_case(text, args.seed + i)
        try:
            ok, msg = local_check.check(mod, state, case, weights)
            if ok:
                gok, gmsg, _ = local_check.graph_check(mod, state, case, weights)
                ok = ok and gok
                msg += " | graph " + ("PASS" if gok else "FAIL " + gmsg)
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"ERROR {type(e).__name__}: {str(e)[:300]}"
        npass += ok
        print(f"{'PASS' if ok else 'FAIL'} {text}: {msg[:160]}", flush=True)
        torch.cuda.empty_cache()
    res = dict(tag=args.tag, cand=os.path.basename(args.cand), scale=scale, fail=sorted(fail),
               slow_s=SLOW_S, sim_prepare_s=round(sim_prep, 1), real_prepare_s=round(real_prep, 1), lean=mod._BUDGET["lean"]
               if hasattr(mod, "_BUDGET") else None, modules=mods, routes=routes, charged=charged,
               tests=f"{npass}/{len(texts)}")
    print("SIM_RESULT " + json.dumps(res), flush=True)
    sys.exit(0 if npass == len(texts) else 1)


if __name__ == "__main__":
    main()
