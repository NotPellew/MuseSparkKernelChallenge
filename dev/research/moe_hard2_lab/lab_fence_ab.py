#!/usr/bin/env python3
"""Efficiency-review ablation for problems/moe_w4a16/rebase/cand_vj_hard2.py.

Three questions, one process:
  A = cand_vj_base.py            (no fence, plain launch, aligned WS_JOIN)
  B = cand_vj_hard2.py           (fence + cooperative launch + non-aligned WS_JOIN)
  C = hard2 source, cooperative=0 (fence + plain launch)   [main build only]

  B-A  = everything the hardening added (this is also job 0115's quantity)
  B-C  = cooperative-launch setup cost
  C-A  = fence + WS_JOIN cost

Timing is the judge's: CUDA-graph replay, cold-L2 via a 256 MB read gate,
events around the replay, empty-graph cost subtracted, sides interleaved
ABAB/BABA.  LOCAL GPU IS sm_120 (RTX 5070 Ti), not the judge's sm_90a: read
the deltas as cycles-per-fence and launch-attribute cost, not as judge µs.

usage: lab_fence_ab.py smoke | ab [--reps N] [--shapes 1,8,16,32]
"""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MOE = os.path.join(ROOT, "problems/moe_w4a16")
BASE = os.path.join(MOE, "rebase/cand_vj_base.py")
HARD = os.path.join(MOE, "rebase/cand_vj_hard2.py")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _noop(*a, **k):
    return None


def _weights():
    sys.path.insert(0, MOE)
    import reference
    return reference, reference.generate_weights(reference.WEIGHTS_SEED)


def _prep(mod, weights, tag, skip_guards=True):
    t0 = time.time()
    if skip_guards:
        # The guards are prepare-only; this lab measures the timed path only.
        mod._nearby_guards = _noop
        mod._require_occupancy = _noop
    st = mod.prepare({k: v.clone() for k, v in weights.items()})
    print(f"LAB_PREPARED {tag} {time.time() - t0:.1f}s sfx={st.get('sfx')}", flush=True)
    return st


def _capture(fn):
    import torch
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    torch.cuda.synchronize()
    return g, out


def _timer():
    import torch
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    empty = torch.cuda.CUDAGraph()
    tmp = torch.zeros(1, device="cuda")
    with torch.cuda.graph(empty):
        tmp.add_(1)

    def raw(graph):
        torch.sum(flush, dim=0, out=sink)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        return s, e

    samples = []
    for _ in range(40):
        s, e = raw(empty)
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1e3)
    ov = statistics.median(samples)
    print(f"LAB_OVERHEAD {ov:.2f}us", flush=True)

    def timed(g):
        return raw(g)

    return timed, ov


def smoke():
    """Does this file run at all on sm_120? Builds the tiny + main modules."""
    import torch
    reference, weights = _weights()
    mod = _load(HARD, "lab_hard")
    st = _prep(mod, weights, "hard2")
    for bs in (1, 8, 16, 32):
        try:
            data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal")
            out = mod.kernel_fn(data, st)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            print(f"SMOKE bs{bs} ok={ok} {str(msg).splitlines()[0][:140]}", flush=True)
        except Exception as ex:
            print(f"SMOKE bs{bs} FAILED {type(ex).__name__}: {str(ex)[:200]}", flush=True)


def ab(reps, shapes):
    import torch
    reference, weights = _weights()
    mod_a = _load(BASE, "lab_base")
    mod_b = _load(HARD, "lab_hard")
    # C: hard2 with the cooperative attribute turned off (host-side only, main build).
    n = mod_b.CUDA_SRC.count("val.cooperative = 1")
    if n != 1:
        raise SystemExit(f"coop anchor count {n}")
    mod_b.ALT_SRCS["nocoop"] = mod_b.CUDA_SRC.replace("val.cooperative = 1", "val.cooperative = 0")

    # compile B's four builds and C's main build up front, two at a time
    import concurrent.futures
    jobs = [tuple(mod_b.MAIN_DEFINES), tuple(mod_b.TINY_DEFINES), tuple(mod_b.TINY2_DEFINES), tuple(mod_b.MID_DEFINES)]
    sfx = ()
    st_a = _prep(mod_a, weights, "base")          # uses the cached v216x sm120 build if present
    sfx = tuple(st_a["sfx"])
    jobs = [j + sfx for j in jobs]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(mod_b._ext, jobs))
        list(ex.map(mod_b._ext, [("@nocoop",) + tuple(mod_b._main_defines(sfx)) + sfx]))
    print(f"LAB_BUILT hard2 builds in {time.time() - t0:.0f}s", flush=True)
    st_b = _prep(mod_b, weights, "hard2")

    def ext_for(mod, st, bs):
        if bs <= mod.TINY_MAX_M:
            return mod._ext(tuple(mod.TINY_DEFINES) + tuple(st["sfx"]))
        if bs <= mod.TINY2_MAX_M:
            return mod._ext(tuple(mod.TINY2_DEFINES) + tuple(st["sfx"]))
        if bs <= mod.MID_MAX_M:
            return mod._ext(tuple(mod.MID_DEFINES) + tuple(st["sfx"]))
        return mod._ext(tuple(mod._main_defines(tuple(st["sfx"]))) + tuple(st["sfx"]))

    timed, ov = _timer()
    out_doc = {}
    for bs in shapes:
        data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal")
        sides = {}
        ga, out_a = _capture(lambda: mod_a.kernel_fn(data, st_a))
        ok, msg = reference.check_implementation(data, out_a, weights)
        print(f"LAB_CHECK A bs{bs} ok={ok} {str(msg).splitlines()[0][:120]}", flush=True)
        sides["A"] = (ga, out_a)
        gb, out_b = _capture(lambda: mod_b.kernel_fn(data, st_b))
        ok, msg = reference.check_implementation(data, out_b, weights)
        print(f"LAB_CHECK B bs{bs} ok={ok} {str(msg).splitlines()[0][:120]}", flush=True)
        sides["B"] = (gb, out_b)
        if bs >= 17:  # C is only built for the main defines
            x = data["hidden_states"].contiguous()
            ids = data["topk_ids"].to(torch.int32).contiguous()
            tw = data["topk_weights"].to(torch.float32).contiguous()
            o = torch.empty((bs, 4096), dtype=torch.bfloat16, device=x.device)
            extc = mod_b._ext(("@nocoop",) + tuple(mod_b._main_defines(tuple(st_b["sfx"]))) + tuple(st_b["sfx"]))

            def fnn():
                for m0 in range(0, bs, mod_b.MMAX):
                    m1 = min(bs, m0 + mod_b.MMAX)
                    extc.okc_run(st_b["w"], st_b["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], o[m0:m1],
                                 st_b["lo"], st_b["cnt"], st_b["grid"])
                return o
            gc, out_c = _capture(fnn)
            ok, msg = reference.check_implementation(data, out_c, weights)
            print(f"LAB_CHECK C bs{bs} ok={ok} {str(msg).splitlines()[0][:120]}", flush=True)
            sides["C"] = (gc, out_c)

        names = [k for k in ("A", "B", "C") if k in sides]
        samples = {k: [] for k in names}
        for rep in range(reps):
            order = names if rep % 2 == 0 else list(reversed(names))
            ev = {}
            for k in order:
                ev[k] = timed(sides[k][0])
            torch.cuda.synchronize()
            for k in names:
                samples[k].append(ev[k][0].elapsed_time(ev[k][1]) * 1e3 - ov)
        med = {k: statistics.median(v) for k, v in samples.items()}
        row = {"kernel_us": med, "samples": samples}
        if "B" in med and "A" in med:
            row["B_over_A"] = med["B"] / med["A"]
        if "C" in med and "B" in med:
            row["B_minus_C_us"] = med["B"] - med["C"]
            row["C_minus_A_us"] = med["C"] - med["A"]
        out_doc[f"bs{bs}"] = row
        print(f"LAB_SHAPE bs{bs} " + " ".join(f"{k}={med[k]:.2f}us" for k in names) +
              (f" B/A={row['B_over_A']:.4f}" if "B_over_A" in row else "") +
              (f" coop={row['B_minus_C_us']:+.2f}us fence+K1={row['C_minus_A_us']:+.2f}us"
               if "B_minus_C_us" in row else ""), flush=True)
        del ga, gb, sides
        torch.cuda.empty_cache()
    print("LAB_JSON " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in out_doc.items()}))
    dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fence_ab.json")
    meta = {"device": torch.cuda.get_device_name(0), "cap": tuple(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__, "reps": reps, "overhead_us": ov,
            "base_md5": _md5(BASE), "hard_md5": _md5(HARD)}
    with open(dest, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "shapes": out_doc}, f, indent=1)
    print(f"LAB_WROTE {dest}", flush=True)


def _md5(p):
    import hashlib
    return hashlib.md5(open(p, "rb").read()).hexdigest()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "smoke":
        smoke()
    elif cmd == "ab":
        reps = 30
        shapes = [1, 8, 16, 32]
        for i, a in enumerate(sys.argv[2:]):
            if a == "--reps":
                reps = int(sys.argv[3 + i])
            elif a == "--shapes":
                shapes = [int(x) for x in sys.argv[3 + i].split(",")]
        ab(reps, shapes)
    else:
        raise SystemExit("smoke|ab")
