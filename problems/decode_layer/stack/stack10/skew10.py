#!/usr/bin/env python3
"""stack10 skew stress, correctness part (H200 job; README: SKEW_README.md, pre-registered rules in section "Rules").

  python3 skew10.py [--out DIR] [--cases S8,S9,...] [--sides s10on,...] [--phase run|compare|all] [--selftest]

Cases (skewlib.CASES): every token routes to the same top-8 set (S) or all but a few do (U), produced by the candidate's own
router from identical inputs; T 8 (TINY2 edge), T 9 and T 16 (MID, fat experts), and 15 routes on one local expert.
Sides, one resident at a time (prepare, K eager calls per case, 2 graph replays per case on the stack10 sides):
  s10on / s10off  repro/s10_o1on.py / s10_o1off.py      s10def  stack10/cand_stack10.py (the default file)
  s9on / s9off    repro/s9_o1on.py / s9_o1off.py       (stack10 minus V1z: device code identical)
  s8d / s8doff    cand_stack8d.py / repro/s8d_o1off.py (the base)
Per call it records the output tensors AND the router's own ids and routing-weight bits (the candidates' prepare-time hook
state["np_keep_route"] -> state["np_route_last"], the tensors the router kernel wrote), the path taken (np_last_path, o1_last),
and the problem's own check (prob.check -> reference.check_implementation) on the first eager call and the last graph replay.
A CUDA error (a __trap in a fat unit, an illegal address) is recorded as FAIL TRAP, and the process re-executes itself to carry
on with the remaining (side, case) pairs on a fresh context.
Exit 0 only on "SKEW10 ALL OK".
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "h200"))
sys.path.insert(0, str(HERE))
S = REPO / "problems/decode_layer/stack"

SIDES = {"s10on": S / "repro/s10_o1on.py", "s10off": S / "repro/s10_o1off.py", "s10def": S / "stack10/cand_stack10.py",
         "s9on": S / "repro/s9_o1on.py", "s9off": S / "repro/s9_o1off.py",
         "s8d": S / "cand_stack8d.py", "s8doff": S / "repro/s8d_o1off.py"}
EXPECT_O1 = {"s10on": "on", "s9on": "on", "s10off": "off", "s9off": "off", "s8doff": "off", "s10def": "def", "s8d": "def"}
GRAPH_SIDES = ("s10on", "s10off", "s10def")
CHECK_SIDES = ("s10on", "s10off", "s10def", "s8d", "s8doff")
PAIRS = [  # (B, A, kind, s9 counterpart for the x8d float bound)
    ("s10on", "s9on", "v1z", None), ("s10off", "s9off", "v1z", None), ("s10def", "s9on", "v1z", None),
    ("s10on", "s8d", "x8d", "s9on"), ("s10off", "s8doff", "x8d", "s9off"), ("s10def", "s8d", "x8d", "s9on")]
K = int(os.environ.get("SKEW_K", "5"))
GRAPH_REPS = 2
W_REF_TOL = 2e-3     # the tolerance the candidates' own O1 check uses for routing weights vs the fp64 reference
SET_TOL = 1e-6       # T2: per-expert relative drift of a routing weight that still counts as the same row
CUDA_ERR = ("CUDA error", "illegal", "unspecified launch failure", "device-side assert", "misaligned", "an illegal memory",
            "CUDA out of memory", "launch failed", "cudaError", "trap")


def flat(out):
    import torch
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, dict):
        return [t for v in out.values() for t in flat(v)]
    if isinstance(out, (list, tuple)):
        return [t for v in out for t in flat(v)]
    return []


# ---------------------------------------------------------------------------------------------------------------- run
def snap(side, out, route):
    """One call's record: outputs and the router's own ids / weights, cloned to the CPU right away."""
    import torch
    o = [t.detach().clone().cpu() for t in flat(out)]
    st = side.state
    rec = {"hidden": o[0], "stream": o[1], "ids": o[2],
           "path": str(st.get("np_last_path")), "o1": bool(st.get("o1_last")), "rr": bool(st.get("np_rr_last"))}
    if route is not None:
        rec["rids"], rec["rwts"] = route[0].detach().clone().cpu(), route[1].detach().clone().cpu()
    return rec


def run_one(prob, weights, side, name, data, info):
    """All calls of one (side, case). Returns the result dict (error fields set on a failure)."""
    import torch
    import replica_core as rc
    t0 = time.time()
    res = {"side": name, "case": info["name"], "error": None, "trap": False, "eager": [], "graph": [],
           "eager_check": None, "graph_check": None}
    st = side.state
    try:
        for i in range(K):
            static = rc.clone_data(data)
            st["np_keep_route"] = True
            out = side.call(static)
            torch.cuda.synchronize()
            st["np_keep_route"] = False
            res["eager"].append(snap(side, out, st.pop("np_route_last", None)))
            if i == 0 and name in CHECK_SIDES:
                ok, msg = prob.check(data, out, static, weights)
                res["eager_check"] = (ok, msg[:300])
        if name in GRAPH_SIDES:
            static = rc.clone_data(data)
            st["np_keep_route"] = True
            g, gout = rc.capture(lambda: side.call(static))
            st["np_keep_route"] = False
            route = st.pop("np_route_last", None)
            for j in range(GRAPH_REPS):
                rc.copy_inplace(static, rc.clone_data(data))
                g.replay()
                torch.cuda.synchronize()
                res["graph"].append(snap(side, gout, route))
            ok, msg = prob.check(data, gout, static, weights)
            res["graph_check"] = (ok, msg[:300])
            del g, gout
    except Exception as e:   # noqa: BLE001
        st["np_keep_route"] = False
        text = f"{type(e).__name__}: {str(e)[:400]}"
        res["error"] = text
        res["trap"] = any(m in text for m in CUDA_ERR)
    res["t_s"] = round(time.time() - t0, 1)
    return res


def phase_run(args, out):
    import torch
    import replica_core as rc
    import skewlib
    env = rc.gpu_env()
    print(f"[skew10] gpu {env['gpu']} torch {env['torch']} cuda {env['cuda']}", flush=True)
    prob = rc.Problem("muse_decode_layer", small_weights=env["mem_gb"] < 40)
    t0 = time.time()
    # default router (reference.WEIGHTS_SEED, as san_w4 / local_check); SKEW_JUDGE_ROUTER=1 searches the judge-like router seed
    # of the scored shapes first (weights_fields builds every scored input: slow)
    weights = prob.make_weights(prob.scored() if os.environ.get("SKEW_JUDGE_ROUTER") == "1" else [])
    print(f"[skew10] weights {time.time() - t0:.0f} s (router: {prob.router_key})", flush=True)
    wanted = [c for c in skewlib.CASES if c[0] in args.cases]
    pt = out / "pt"
    pt.mkdir(parents=True, exist_ok=True)
    datas = {}
    for name, T, same, layer in wanted:
        ipath = pt / f"info__{name}.pt"
        data, info = skewlib.build_case(prob.ref, weights, name, T, same, layer)
        torch.save(info, ipath)
        datas[name] = (data, info)
    if os.environ.get("SKEW_MEMO", "1") == "1":
        # the reference front (attention, residual boundary, router scores) is a pure function of the one pristine input: compute it
        # once per (input, query dtype) instead of once per checked call (installed AFTER the cases are built; the memo keeps each
        # input alive so an id is never reused). check_implementation itself is unchanged. SKEW_MEMO=0 turns it off.
        raw, memo = prob.ref.ref_front, {}

        def ref_front(data, weights, query_dtype=torch.bfloat16, _raw=raw, _memo=memo):
            key = (id(data), id(weights), query_dtype)
            if key not in _memo:
                _memo[key] = (data, weights, _raw(data, weights, query_dtype))
            return _memo[key][2]
        prob.ref.ref_front = ref_front
    reexec = int(os.environ.get("SKEW_REEXEC", "0"))
    for sname in args.sides:
        todo = [c for c in wanted if not (pt / f"{sname}__{c[0]}.pt").exists()]
        if not todo:
            continue
        t0 = time.time()
        modname = f"skew10_{sname}"
        try:
            side = rc.Side(modname, SIDES[sname], modname, prob, weights, rc.sandbox_dir("okc_skew10_"), clone_weights=False)
        except Exception as e:   # noqa: BLE001
            text = f"{type(e).__name__}: {str(e)[:400]}"
            print(f"[skew10] {sname}: LOAD/PREPARE FAILED {text}", flush=True)
            for c in todo:
                torch.save({"side": sname, "case": c[0], "error": "prepare: " + text, "trap": any(m in text for m in CUDA_ERR),
                            "eager": [], "graph": [], "eager_check": None, "graph_check": None}, pt / f"{sname}__{c[0]}.pt")
            if any(m in text for m in CUDA_ERR) and reexec < 20:
                os.environ["SKEW_REEXEC"] = str(reexec + 1)
                sys.stdout.flush()
                os.execv(sys.executable, [sys.executable, *sys.argv])
            continue
        print(f"[skew10] {sname}: loaded, prepare {side.prepare_s:.1f} s ({time.time() - t0:.0f} s incl. import); "
              f"{len(todo)} case(s)", flush=True)
        for name, T, same, layer in todo:
            data, info = datas[name]
            res = run_one(prob, weights, side, sname, data, info)
            torch.save(res, pt / f"{sname}__{name}.pt")
            tag = "TRAP" if res["trap"] else ("ERROR" if res["error"] else "ran")
            chk = "/".join("-" if res[k] is None else ("ok" if res[k][0] else "FAIL") for k in ("eager_check", "graph_check"))
            print(f"[skew10] {sname:7s} {name:5s}: {tag} {res['error'] or ''} | checks eager/graph {chk} | {res['t_s']} s", flush=True)
            if res["trap"]:
                print(f"[skew10] CUDA error on {sname} / {name}: FAIL TRAP; context is dead, re-executing for the rest", flush=True)
                if reexec >= 20:
                    print("[skew10] re-exec limit reached", flush=True)
                    return
                os.environ["SKEW_REEXEC"] = str(reexec + 1)
                sys.stdout.flush()
                os.execv(sys.executable, [sys.executable, *sys.argv])
        del side
        gc.collect()
        torch.cuda.empty_cache()


# -------------------------------------------------------------------------------------------------------------- compare
def rows(ids, w):
    import torch
    n, wn = ids.contiguous().view(-1, 8).numpy(), w.contiguous().view(-1).view(torch.int32).view(-1, 8).numpy()
    return [(n[t].tobytes(), wn[t].tobytes()) for t in range(n.shape[0])]


def tiers(a_calls, b_calls):
    """(n_exact, n_drift, n_bad, first bad token) of B's router rows vs A's rows for the same token (A: the eager calls)."""
    import torch
    T = a_calls[0]["rids"].shape[0]
    seen = [set() for _ in range(T)]
    forms = [[] for _ in range(T)]
    for c in a_calls:
        for t, k in enumerate(rows(c["rids"], c["rwts"])):
            seen[t].add(k)
            forms[t].append(dict(zip(c["rids"][t].tolist(), c["rwts"][t].tolist())))
    n1 = n2 = n3 = 0
    first = None
    for c in b_calls:
        for t, k in enumerate(rows(c["rids"], c["rwts"])):
            if k in seen[t]:
                n1 += 1
                continue
            b = dict(zip(c["rids"][t].tolist(), c["rwts"][t].tolist()))
            if any(set(f) == set(b) and all(abs(b[e] - f[e]) <= SET_TOL * max(abs(f[e]), 1e-12) for e in b) for f in forms[t]):
                n2 += 1
            else:
                n3 += 1
                first = first if first is not None else t
    return n1, n2, n3, first


def frel(x, y):
    return max(((x[k].float() - y[k].float()).abs().max() / (y[k].float().abs().max() + 1e-30)).item() for k in ("hidden", "stream"))


def wts_vs_ref(ids, wts, scores):
    picked = scores.gather(1, ids.long())
    wr = picked / (picked.sum(-1, keepdim=True) + 1e-15)    # reference.ref_back: ROUTE_SCALE 1.0, ROUTE_EPS 1e-15
    return ((wts - wr).abs().max(-1).values / wr.abs().max(-1).values).max().item()


class Verdict:
    def __init__(self):
        self.fails, self.warns, self.inconc = [], [], []

    def fail(self, msg):
        self.fails.append(msg)
        print(f"  FAIL  {msg}", flush=True)

    def warn(self, msg):
        self.warns.append(msg)
        print(f"  WARN  {msg}", flush=True)

    def inc(self, msg):
        self.inconc.append(msg)
        print(f"  INCONCLUSIVE  {msg}", flush=True)


def phase_compare(args, out):
    import torch
    import skewlib
    pt = out / "pt"
    V = Verdict()
    cases = [c for c in skewlib.CASES if c[0] in args.cases]
    for name, T, same, layer in cases:
        ipath = pt / f"info__{name}.pt"
        if not ipath.exists():
            V.fail(f"{name}: no case info (the case was not built)")
            continue
        info = torch.load(ipath)
        hist = info["hist"]
        print(f"=== {name}: T {T}, {same} identical, {layer}; seed {info['seed']}, local_start {info['local_start']}; reference: busiest local "
              f"expert {info['target']} routes, per expert {sorted([int(c) for c in hist.tolist() if c], reverse=True)}, MID jobs "
              f"{info['jobs_mid']}, fat experts {info['fat']}, 8th/9th gap {info['margin_min']:.1e}", flush=True)
        R = {s: (torch.load(pt / f"{s}__{name}.pt") if (pt / f"{s}__{name}.pt").exists() else None) for s in args.sides}
        good = {}
        for s, r in R.items():
            tag = f"{s}/{name}"
            if r is None:
                V.fail(f"{tag}: NOT RUN")
                continue
            if r["trap"]:
                V.fail(f"{tag}: TRAP / CUDA error: {r['error']}")
                continue
            if r["error"]:
                V.fail(f"{tag}: error: {r['error']}")
                continue
            calls = r["eager"] + r["graph"]
            good[s] = r
            if any("rids" not in c for c in calls):
                V.fail(f"{tag}: the router's own ids / weights were not captured (np_route_last missing)")
                good.pop(s)
                continue
            # path
            o1_want = {"on": T <= 8, "off": False, "def": T <= 8}[EXPECT_O1[s]]
            bad_path = [c["path"] for c in calls if c["o1"] != o1_want or not c["rr"]]
            if bad_path:
                V.fail(f"{tag}: wrong path (wanted O1 {'on' if o1_want else 'off'}, RR on): {bad_path[0]}")
            # the output ids are the router's ids
            if any(not torch.equal(c["ids"], c["rids"]) for c in calls):
                V.fail(f"{tag}: output topk_ids differ from the router's own ids")
            # routing realised
            peaks = [int(skewlib.local_hist(c["rids"], info["local_start"]).max()) for c in calls]
            if s.startswith("s10") and (min(peaks) != info["target"] or max(peaks) != min(peaks)):
                V.inc(f"{tag}: busiest local expert had {sorted(set(peaks))} routes in the candidate's own routing, wanted {info['target']} "
                      f"(the stress was not fully realised)")
            # reference check
            for k, label in (("eager_check", "eager"), ("graph_check", "graph")):
                if r[k] is not None and not r[k][0]:
                    V.fail(f"{tag}: reference check FAILED ({label}): {r[k][1]}")
            # routing weights vs the reference's weights for the candidate's own ids
            w_err = max(wts_vs_ref(c["rids"], c["rwts"], info["ref_scores"]) for c in calls)
            r["w_err"] = w_err
            print(f"  {s:7s} peak {sorted(set(peaks))} | eager chk {'-' if r['eager_check'] is None else r['eager_check'][0]} graph chk "
                  f"{'-' if r['graph_check'] is None else r['graph_check'][0]} | routing weights vs ref {w_err:.1e} | {r['t_s']} s | {calls[0]['path']}",
                  flush=True)
        for s, r in good.items():   # routing-weight comparator: a FAIL only if the base meets the bound where stack10 does not
            if s.startswith("s10") and r["w_err"] > W_REF_TOL:
                base = good.get("s8doff" if EXPECT_O1[s] == "off" else "s8d")
                if base is not None and base["w_err"] <= W_REF_TOL:
                    V.fail(f"{s}/{name}: routing weights vs the reference {r['w_err']:.1e} > {W_REF_TOL:g} (stack8d: {base['w_err']:.1e})")
                else:
                    V.warn(f"{s}/{name}: routing weights vs the reference {r['w_err']:.1e} > {W_REF_TOL:g}, so does the base: comparator not apples to apples")
        # pairs
        for b, a, kind, c9 in PAIRS:
            if b not in good or a not in good:
                continue
            B, A = good[b], good[a]
            tag = f"{b} vs {a}/{name}"
            if [c["o1"] for c in B["eager"]][:1] != [c["o1"] for c in A["eager"]][:1]:
                V.fail(f"{tag}: the two sides ran different O1 states")
                continue
            n1, n2, n3, first = tiers(A["eager"], B["eager"] + B["graph"])
            line = f"  {tag}: router rows exact {n1}, drift-only {n2}, differing {n3}"
            if n3:
                V.fail(f"{line} (first token {first}): a router row (ids + weight bits) that no call of {a} produced")
            elif n2:
                V.warn(f"{line}")
            else:
                print(line, flush=True)
            a0 = A["eager"][0]
            noise = max([frel(c, a0) for c in A["eager"][1:]] or [0.0])
            worst = max(frel(c, a0) for c in B["eager"] + B["graph"])
            bound = max(10 * noise, 1e-6)
            note = ""
            if kind == "x8d" and c9 in good:
                base = max(frel(c, a0) for c in good[c9]["eager"])
                bound = max(bound, 1.05 * base)
                note = f", stack9 vs {a}: {base:.1e}"
            elif kind == "x8d":
                bound = None
            if bound is None:
                print(f"  {tag}: outputs rel {worst:.1e} (no stack9 side: reference check is the only bound)", flush=True)
            elif worst > bound:
                V.fail(f"{tag}: outputs differ rel {worst:.1e} > bound {bound:.1e} ({a} noise {noise:.1e}{note})")
            else:
                print(f"  {tag}: outputs rel {worst:.1e} <= {bound:.1e} ({a} noise {noise:.1e}{note})", flush=True)
    print(f"SKEW10 SUMMARY: {len(V.fails)} fail, {len(V.inconc)} inconclusive, {len(V.warns)} warn", flush=True)
    if V.fails:
        print("SKEW10 FAILED", flush=True)
    elif V.inconc:
        print("SKEW10 INCONCLUSIVE (stress not fully realised; rerun with another seed base)", flush=True)
    else:
        print("SKEW10 ALL OK", flush=True)
    return 1 if (V.fails or V.inconc) else 0


# --------------------------------------------------------------------------------------------------------------- selftest
def selftest():
    """CPU-only check of the compare logic with fabricated results: a clean set passes; each injected fault is caught."""
    import tempfile
    import torch
    import skewlib
    g = torch.Generator().manual_seed(1)
    T = 9
    base_ids = torch.stack([torch.tensor([3, 40, 77, 100, 129, 150, 201, 250], dtype=torch.int32)] * T)
    scores = torch.rand(T, 256, generator=g) * 0.5 + 0.25
    picked = scores.gather(1, base_ids.long())
    wts = (picked / picked.sum(-1, keepdim=True)).float()
    hid = torch.randn(T, 64, generator=g).to(torch.bfloat16)
    stm = torch.randn(T, 64, generator=g)
    hist = skewlib.local_hist(base_ids, 96)
    info = {"name": "S9", "T": T, "same": T, "layer": "sliding", "seed": 1, "tries": 1, "ctx": 8, "local_start": 96,
            "ref_ids": base_ids, "ref_scores": scores, "hist": hist, "target": int(hist.max()), "margin_min": 0.01,
            "group_set": base_ids[0].tolist(), "jobs_mid": skewlib.jobs_mid(hist), "fat": int((hist > 8).sum())}

    def call(o1):
        return {"hidden": hid.clone(), "stream": stm.clone(), "ids": base_ids.clone(), "rids": base_ids.clone(), "rwts": wts.clone(),
                "path": "T=9 RR, consumer epilogue", "o1": o1, "rr": True}

    def result(s, **kw):
        r = {"side": s, "case": "S9", "error": None, "trap": False, "eager": [call(False) for _ in range(K)],
             "graph": [call(False) for _ in range(2)] if s in GRAPH_SIDES else [],
             "eager_check": (True, "ok") if s in CHECK_SIDES else None,
             "graph_check": (True, "ok") if s in GRAPH_SIDES else None, "t_s": 1.0}
        r.update(kw)
        return r

    def run(mutate=None):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "pt").mkdir()
            torch.save(info, out / "pt/info__S9.pt")
            res = {s: result(s) for s in SIDES}
            if mutate:
                mutate(res)
            for s, r in res.items():
                torch.save(r, out / f"pt/{s}__S9.pt")
            ns = argparse.Namespace(cases=["S9"], sides=list(SIDES))
            import io
            import contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_ = phase_compare(ns, out)
            return rc_, buf.getvalue()

    def flip_row(res):
        res["s10off"]["eager"][2]["rids"][4] = torch.tensor([3, 40, 77, 100, 129, 150, 201, 251], dtype=torch.int32)
        res["s10off"]["eager"][2]["ids"][4] = res["s10off"]["eager"][2]["rids"][4]

    def wbit(res):
        res["s10on"]["graph"][1]["rwts"][2, 3] = res["s10on"]["graph"][1]["rwts"][2, 3] * (1 + 1e-4)

    def trap(res):
        res["s10def"] = result("s10def", error="RuntimeError: CUDA error: an illegal instruction was encountered", trap=True,
                               eager=[], graph=[], eager_check=None, graph_check=None)

    def refbad(res):
        res["s10on"]["graph_check"] = (False, "update relative L2 error 9e-1")

    def floats(res):
        res["s10off"]["eager"][3]["stream"] = stm * 1.001

    def wpath(res):
        for c in res["s10on"]["eager"]:
            c["rr"] = False
            c["path"] = "T=9 no RR"

    def peak(res):
        res["s10on"]["eager"][0]["rids"][0, 0] = 5
        res["s10on"]["eager"][0]["ids"][0, 0] = 5

    ok = True
    rc0, txt = run()
    print("clean:", rc0)
    ok &= rc0 == 0 and "ALL OK" in txt
    if not ok:
        print(txt)
    for nm, fn, want in (("flipped router row", flip_row, "FAILED"), ("weight bit", wbit, "FAILED"), ("trap", trap, "FAILED"),
                         ("reference check", refbad, "FAILED"), ("float drift", floats, "FAILED"), ("wrong path", wpath, "FAILED")):
        rc1, txt = run(fn)
        hit = rc1 == 1 and want in txt
        print(f"inject {nm}: rc {rc1} {'caught' if hit else 'NOT CAUGHT'}")
        ok &= hit
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main():
    import skewlib
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "h200/results/s10_skew/cases"))
    ap.add_argument("--cases", default=",".join(c[0] for c in skewlib.CASES))
    ap.add_argument("--sides", default=os.environ.get("SKEW_SIDES", ",".join(SIDES)))
    ap.add_argument("--phase", default="all", choices=["run", "compare", "all"])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    args.cases, args.sides = args.cases.split(","), args.sides.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.phase in ("run", "all"):
        phase_run(args, out)
    if args.phase in ("compare", "all"):
        sys.exit(phase_compare(args, out))


if __name__ == "__main__":
    main()
