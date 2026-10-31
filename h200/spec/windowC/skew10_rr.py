#!/usr/bin/env python3
"""stack10 skew K=30 RATE TEST driver, INTERLEAVED (window C, optional group wc-s10-skew-k30).

Pre-registration v3: dev/research/skew_ratetest_prereg_2026-10-31_v3.md (KernelLab, md5 449a9ce4; amends v2 5007ab3d / v1 7bb412f6 BEFORE any K=30 data).
Scorer v3: dev/research/kl_skew_ratetest_v3.py (md5 cf72aa22; T2 one-sided NEW > OLD, small-count guard, PASS-AA flag). v2 added the A/A side s9onB (a separately loaded copy of s9on, see SIDE_FILES).
This file is the data-taking part only; it decides nothing. It replaces problems/decode_layer/stack/stack10/skew10.py's run phase for this test and
leaves that file (window B's) untouched: same sides, same cases (skewlib.build_case, same seeds, same default router), same per-call record
(skew10.snap) and the same file layout the scorer reads: <out>/pt/<side>__<case>.pt = {side, case, error, trap, eager[K], graph[], eager_check,
graph_check, t_s}, <out>/pt/info__<case>.pt.

What is different from skew10.py (each one is a pre-registration requirement):
  * K = 30 EAGER calls per side x case (--k, default 30).
  * 8 sides, 48 files: the seven window-B sides plus s9onB (prereg v2 change 1): repro/v_aa_s9on.py = repro/s9_o1on.py with the four extension names
    renamed (aas9onb_, made by repro/make_aa_s9on.py), loaded as its own module under its own name like every other side, interleaved in the
    same shuffled round-robin; the scorer keeps it OUT of OLD (it is the A/A comparator of T2).
  * INTERLEAVED. All 8 sides are loaded and prepared first and stay resident. Per case, K rounds; in every round each side is called once, in an order
    that is shuffled per round (Fisher-Yates from random.Random("<seed>/<case>").random(), --seed is written in the queue line). No side runs as a
    block. The realised schedule is written to <out>/schedule.json, so the order does not depend on a Python version.
  * the harness reference check (prob.check = reference.check_implementation) runs on EVERY eager call of EVERY side (T3 "every call, alternate rows
    included"); skew10.py checked the first call of five sides. Each call record carries chk = (ok, message[:200]).
  * graph replays (2 per case, the three stack10 sides only) run AFTER all eager rounds of all cases, so a graph capture never perturbs the
    interleaved eager data. They are descriptive only (pre-registration: "record, report descriptively only").
Usage (repo root):
  python3 h200/spec/windowC/skew10_rr.py --out DIR --seed 20261031 [--k 30] [--phase run|compare|all] [--ref-info DIR] [--selftest]
Exit: run 0 normally, 3 on a load failure / CUDA error (the whole run is then INVALID per the pre-registration, no salvage);
      compare 0 = valid and T3 ok, 1 = valid but a reference check failed (T3 FAIL), 3 = INVALID (missing file / error / wrong K).
Last compare line: "SKEWRR COMPARE <OK|T3FAIL|INVALID> ...". Written 2026-10-31 by the window-C builder (Sonnet 5.5). NEVER RUN ON A GPU YET;
the CPU selftest (--selftest) runs the interleaving, the file format and the real scorer on fabricated sides.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SK10 = REPO / "problems/decode_layer/stack/stack10"
sys.path.insert(0, str(REPO / "h200"))
sys.path.insert(0, str(SK10))
import skew10 as S  # noqa: E402  (window B's harness: SIDES, snap, CUDA_ERR, EXPECT_O1, GRAPH_SIDES; importing it runs nothing)

AA = "s9onB"                        # prereg v2: A/A side, a renamed-extension copy of s9on (own load); not part of OLD
SIDE_FILES = dict(S.SIDES)          # window B's seven sides (skew10.py itself stays untouched) + the A/A copy
SIDE_FILES[AA] = SK10.parent / "repro/v_aa_s9on.py"
SIDES = list(SIDE_FILES)            # s10on s10off s10def s9on s9off s8d s8doff s9onB (prereg v2: 8 sides)
NEW = ["s10on", "s10off", "s10def"]
OLD = ["s9on", "s9off", "s8d", "s8doff"]
GRAPH_REPS = 2
SCORER = REPO / "dev/research/kl_skew_ratetest_v3.py"
# v2 (prereg v4 validity, 2026-10-31): the path every side must run, as window B's skew10.py:288 checked it. Window C's K=30 run (job 0758) lost
# its s10on side to a cold prepare (moe vs Marlin check 209 s > NP_CHECK_S, RR + O1 checks skipped, `no RR` path on all 180 calls) and this
# file only recorded the path. Now: RR on for every side; O1 on at T <= 8 for the "on" / "def" sides (s9onB copies s9on: "on"), off for "off".
EXPECT_O1 = dict(S.EXPECT_O1)
EXPECT_O1[AA] = "on"
WARM_TIMEOUT_S = 1200               # the warm-up child loads all sides once (window C's cold load of 8 sides took ~6 min)


def expected_o1(side, T):
    """O1 wanted for `side` at T tokens (RR is wanted everywhere)."""
    return {"on": T <= 8, "off": False, "def": T <= 8}[EXPECT_O1[side]]


def load_path_problems(sname, mod, st, Ts):
    """Fail-fast after a side's prepare: the path its state selects at each case T vs the expected one (the same predicate the
    `[path]` line prints: mod._np_o1_static(st, T) and st['np_rr_ok']). Returns a list of problems (empty = as expected)."""
    bad = []
    if not st.get("np_rr_ok"):
        bad.append("RR off (np_rr_ok false: the RR check failed or did not run)")   # no G2 token here: this line goes to the scored run.log
    for T in sorted(set(Ts)):
        got, want = bool(mod._np_o1_static(st, T)), expected_o1(sname, T)
        if got != want:
            bad.append(f"T={T}: O1 {'on' if got else 'off'}, wanted {'on' if want else 'off'}")
    return bad


# ------------------------------------------------------------------------------------------------------------ schedule
def make_schedule(sides, case, k, seed):
    """k rounds; each round is a permutation of `sides` (Fisher-Yates driven by random.Random(f"{seed}/{case}").random())."""
    rng = random.Random(f"{seed}/{case}")   # str seeds are hashed with sha512 (version 2): stable across CPython 3 releases
    rounds = []
    for _ in range(k):
        a = list(sides)
        for i in range(len(a) - 1, 0, -1):
            j = int(rng.random() * (i + 1))
            a[i], a[j] = a[j], a[i]
        rounds.append(a)
    return rounds


# ----------------------------------------------------------------------------------------------------------- one case
def new_result(name, case):
    return {"side": name, "case": case, "error": None, "trap": False, "eager": [], "graph": [], "eager_check": None, "graph_check": None,
            "t_s": 0.0}


def run_case_interleaved(sides, schedule, data, info, check, clone, sync):
    """K rounds over the resident sides. sides: {name: obj with .call(static) and .state}; check(data, out, static) -> (ok, msg).
    Returns ({name: result dict}, dead) with dead = True when a CUDA error killed the context (the caller must stop)."""
    case = info["name"]
    res = {n: new_result(n, case) for n in sides}
    t0 = time.time()
    dead = False
    for rnd, order in enumerate(schedule):
        for n in order:
            r = res[n]
            if r["error"]:
                continue
            side = sides[n]
            st = side.state
            try:
                static = clone(data)
                st["np_keep_route"] = True
                out = side.call(static)
                sync()
                st["np_keep_route"] = False
                rec = S.snap(side, out, st.pop("np_route_last", None))
                ok, msg = check(data, out, static)
                rec["chk"] = (bool(ok), str(msg)[:200])
                rec["round"] = rnd
                r["eager"].append(rec)
            except Exception as e:   # noqa: BLE001
                st["np_keep_route"] = False
                text = f"{type(e).__name__}: {str(e)[:400]}"
                r["error"] = text
                r["trap"] = any(m in text for m in S.CUDA_ERR)
                dead = dead or r["trap"]
        if dead:
            break
    for r in res.values():
        c = r["eager"]
        bad = [x for x in c if not x["chk"][0]]
        r["eager_check"] = (not bad and len(c) > 0, f"{len(c) - len(bad)}/{len(c)} calls ok" + (f"; first bad: {bad[0]['chk'][1]}" if bad else ""))
        r["t_s"] = round(time.time() - t0, 1)
    return res, dead


def run_graphs(sides, datas, check, clone, copy_inplace, capture, sync, results, graph_sides):
    """Descriptive graph replays, after every eager round. results[(side, case)] gets graph / graph_check."""
    import torch
    for n in graph_sides:
        if n not in sides:
            continue
        side = sides[n]
        st = side.state
        for case, (data, info) in datas.items():
            r = results[(n, case)]
            if r["error"]:
                continue
            try:
                static = clone(data)
                st["np_keep_route"] = True
                g, gout = capture(lambda: side.call(static))
                st["np_keep_route"] = False
                route = st.pop("np_route_last", None)
                for _ in range(GRAPH_REPS):
                    copy_inplace(static, clone(data))
                    g.replay()
                    sync()
                    r["graph"].append(S.snap(side, gout, route))
                ok, msg = check(data, gout, static)
                r["graph_check"] = (bool(ok), str(msg)[:300])
                del g, gout
            except Exception as e:   # noqa: BLE001
                st["np_keep_route"] = False
                r["graph_error"] = f"{type(e).__name__}: {str(e)[:400]}"   # descriptive only: never makes the eager data invalid
                if any(m in r["graph_error"] for m in S.CUDA_ERR):
                    return True
            gc.collect()
    return False


# --------------------------------------------------------------------------------------------------------------- warm-up
def warm_up(args, out, runner=None):
    """v2 (prereg v4 G3): ONE throwaway child process loads every side once (prepare only; nothing measured, nothing written to pt/), so the
    measured run's prepares find warm on-disk compile / JIT caches (KB infra 'First job after a VM restart prepares cold'). The child's
    whole output goes to <out>/warmup.log (the scorer's --warmup-log: one '[warmup] OK <side>' line per side; its deadline lines are
    allowed there). NOTHING of it is echoed into the scored run.log (G2 reads that log). A child that crashes or times out makes the run
    INVALID before any data (rc 3). `runner` is a test hook: runner(cmd) -> object with returncode / stdout / stderr."""
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--warm-only", "--sides", ",".join(args.sides), "--cases", ",".join(args.cases)]
    run = runner or (lambda c: subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=WARM_TIMEOUT_S))
    log = Path(out) / "warmup.log"
    t0 = time.time()
    try:
        p = run(cmd)
    except subprocess.TimeoutExpired as e:
        log.write_text(f"{e.stdout or ''}\n[warmup] TIMEOUT after {WARM_TIMEOUT_S} s\n" if isinstance(e.stdout, str) else f"[warmup] TIMEOUT after {WARM_TIMEOUT_S} s\n")
        print(f"[skewrr] WARM-UP TIMEOUT after {WARM_TIMEOUT_S} s: run INVALID, nothing measured ({log})", flush=True)
        return 3
    log.write_text((p.stdout or "") + (p.stderr or ""))
    n_ok = sum(1 for x in (p.stdout or "").splitlines() if x.startswith("[warmup] OK "))
    if p.returncode != 0:
        print(f"[skewrr] WARM-UP FAILED (child rc {p.returncode}, {n_ok}/{len(args.sides)} sides OK): run INVALID, nothing measured ({log})", flush=True)
        return 3
    print(f"[skewrr] warm-up done in {time.time() - t0:.0f} s: {n_ok}/{len(args.sides)} sides OK (child process, nothing measured; {log})", flush=True)
    return 0


def warm_only(args):
    """The warm-up child: load every side once like phase_run does, print its prepare time and path state, exit. 0 = every side loaded
    (whatever its path), 3 = a load failed."""
    import replica_core as rc
    import skewlib
    env = rc.gpu_env()
    prob = rc.Problem("muse_decode_layer", small_weights=env["mem_gb"] < 40)
    weights = prob.make_weights([])
    Ts = [T for name, T, *_ in skewlib.CASES if name in args.cases]
    fails, keep = 0, []
    for sname in args.sides:
        t0 = time.time()
        modname = f"skew10_{sname}"
        try:
            side = rc.Side(modname, SIDE_FILES[sname], modname, prob, weights, rc.sandbox_dir("okc_skew10_"), clone_weights=False)
            keep.append(side)   # resident like the measured run (the child's exit frees everything)
            bad = load_path_problems(sname, side.mod, side.state, Ts)
            print(f"[warmup] OK {sname} prepare {side.prepare_s:.1f} s ({time.time() - t0:.0f} s incl. import); path "
                  f"{'as expected' if not bad else 'NOT as expected (allowed in the warm-up): ' + '; '.join(bad)}", flush=True)
        except Exception as e:   # noqa: BLE001
            fails += 1
            print(f"[warmup] FAILED {sname}: {type(e).__name__}: {str(e)[:300]}", flush=True)
    return 3 if fails else 0


# ------------------------------------------------------------------------------------------------------------------ run
def phase_run(args, out):
    if args.fake_run:   # CPU test of the whole job (S10K30_TEST=1): fabricated sides, same files; "ALT_NEW,ALT_OLD" = alternate-row rates
        an, ao = (float(x) for x in args.fake_run.split(","))
        return fake_run(out, an, ao, args.k, args.seed)
    if os.environ.get("SKEW_JUDGE_ROUTER") == "1":
        print("[skewrr] SKEW_JUDGE_ROUTER=1 would change the inputs vs the 10-30 run: refused", flush=True)
        return 2
    pt = out / "pt"
    if pt.exists() and any(pt.glob("*__*.pt")):
        print(f"[skewrr] {pt} already holds results: a rerun starts from an empty directory (no salvage, no resume)", flush=True)
        return 2
    pt.mkdir(parents=True, exist_ok=True)
    if not args.no_warm and warm_up(args, out):   # v2: before this process touches the GPU (checks above first: no 6-min warm-up for a refused run)
        return 3
    import torch
    import replica_core as rc
    import skewlib
    env = rc.gpu_env()
    print(f"[skewrr] gpu {env['gpu']} torch {env['torch']} cuda {env['cuda']} mem {env['mem_gb']} GiB; K={args.k} seed={args.seed} sides={SIDES}", flush=True)
    prob = rc.Problem("muse_decode_layer", small_weights=env["mem_gb"] < 40)
    weights = prob.make_weights([])
    wanted = [c for c in skewlib.CASES if c[0] in args.cases]
    datas = {}
    for name, T, same, layer in wanted:
        data, info = skewlib.build_case(prob.ref, weights, name, T, same, layer)
        torch.save(info, pt / f"info__{name}.pt")
        datas[name] = (data, info)
    if os.environ.get("SKEW_MEMO", "1") == "1":   # the same memo as skew10.py (installed after the cases are built; check_implementation unchanged)
        raw, memo = prob.ref.ref_front, {}

        def ref_front(data, weights, query_dtype=torch.bfloat16, _raw=raw, _memo=memo):
            key = (id(data), id(weights), query_dtype)
            if key not in _memo:
                _memo[key] = (data, weights, _raw(data, weights, query_dtype))
            return _memo[key][2]
        prob.ref.ref_front = ref_front
    # ALL sides resident (interleaving needs it)
    sides, load_fail = {}, {}
    Ts = [T for _, T, *_ in wanted]
    for sname in args.sides:
        t0 = time.time()
        modname = f"skew10_{sname}"
        try:
            sides[sname] = rc.Side(modname, SIDE_FILES[sname], modname, prob, weights, rc.sandbox_dir("okc_skew10_"), clone_weights=False)
            print(f"[skewrr] {sname}: loaded, prepare {sides[sname].prepare_s:.1f} s ({time.time() - t0:.0f} s incl. import); "
                  f"GPU mem {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB allocated", flush=True)
        except Exception as e:   # noqa: BLE001
            load_fail[sname] = f"prepare: {type(e).__name__}: {str(e)[:400]}"
            print(f"[skewrr] {sname}: LOAD/PREPARE FAILED {load_fail[sname]}", flush=True)
            continue
        bad = load_path_problems(sname, sides[sname].mod, sides[sname].state, Ts)   # v2: fail fast, before any round runs
        if bad:
            load_fail[sname] = "WRONG PATH after prepare: " + "; ".join(bad)
            print(f"[skewrr] {sname}: {load_fail[sname]}", flush=True)
    try:   # KernelLab 31s: free device memory once every side is resident (8 sides at once is untested on the H200)
        fr, tot = torch.cuda.mem_get_info()
        print(f"[skewrr] all sides loaded: GPU free {fr / 2 ** 30:.1f} of {tot / 2 ** 30:.1f} GiB, allocated {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    except Exception as e:   # noqa: BLE001
        print(f"[skewrr] all sides loaded: mem_get_info failed ({type(e).__name__})", flush=True)
    if load_fail:   # INVALID by the pre-registration (all 48 files, no error; v4: every side on its path): write the stubs and stop, no salvage
        for sname, text in load_fail.items():
            for name, *_ in wanted:
                r = new_result(sname, name)
                r["error"] = text
                torch.save(r, pt / f"{sname}__{name}.pt")
        print("[skewrr] RUN INVALID: a side did not load or is not on its expected path", flush=True)
        return 3
    schedules = {name: make_schedule(list(sides), name, args.k, args.seed) for name, *_ in wanted}
    json.dump({"seed": args.seed, "k": args.k, "sides": list(sides), "rounds": schedules}, open(out / "schedule.json", "w"))
    check = lambda data, o, static: prob.check(data, o, static, weights)   # noqa: E731
    results, dead = {}, False
    for name, T, same, layer in wanted:
        data, info = datas[name]
        t0 = time.time()
        res, dead = run_case_interleaved(sides, schedules[name], data, info, check, rc.clone_data, torch.cuda.synchronize)
        for n, r in res.items():
            results[(n, name)] = r
            torch.save(r, pt / f"{n}__{name}.pt")
        bad = {n: r["eager_check"][1] for n, r in res.items() if not r["eager_check"][0]}
        errs = {n: r["error"] for n, r in res.items() if r["error"]}
        print(f"[skewrr] {name:5s}: {args.k} rounds x {len(sides)} sides in {time.time() - t0:.1f} s | errors {errs or 'none'} | "
              f"reference-check failures {bad or 'none'}", flush=True)
        if dead:
            print("[skewrr] CUDA error: context is dead, run INVALID (no re-exec, no salvage)", flush=True)
            return 3
    if not args.no_graph:
        dead = run_graphs(sides, datas, check, rc.clone_data, rc.copy_inplace, rc.capture, torch.cuda.synchronize, results, S.GRAPH_SIDES)
        for (n, name), r in results.items():
            if r["graph"] or r.get("graph_error"):
                torch.save(r, pt / f"{n}__{name}.pt")   # rewrite with the graph records (the eager part is unchanged)
        print(f"[skewrr] graph replays (descriptive): " + ", ".join(
            f"{n}/{c}={'-' if r['graph_check'] is None else ('ok' if r['graph_check'][0] else 'FAIL')}"
            for (n, c), r in sorted(results.items()) if n in S.GRAPH_SIDES), flush=True)
    return 3 if dead else 0


# -------------------------------------------------------------------------------------------------------------- compare
def phase_compare(args, out):
    """CPU only. Validity exactly as pre-registered (all side x case files, no error / trap, exactly K eager calls; v2 / prereg v4: every eager
    call on its side's expected path, EXPECT_O1 + RR on) + T3 (every call's reference check); path-variety / A/A-path / graph / input-identity
    lines are descriptive."""
    import torch
    import skewlib
    pt = out / "pt"
    invalid, t3_bad, notes = [], [], []
    total = 0
    side_paths = {}
    case_T = {c[0]: c[1] for c in skewlib.CASES}
    for name, *_ in [c for c in skewlib.CASES if c[0] in args.cases]:
        for s in args.sides:
            f = pt / f"{s}__{name}.pt"
            if not f.exists():
                invalid.append(f"{s}/{name}: file missing")
                continue
            try:
                d = torch.load(f, map_location="cpu", weights_only=False)
            except Exception as e:   # noqa: BLE001
                invalid.append(f"{s}/{name}: unreadable ({e.__class__.__name__})")
                continue
            if d.get("error") or d.get("trap"):
                invalid.append(f"{s}/{name}: error={d.get('error')} trap={d.get('trap')}")
            if len(d["eager"]) != args.k:
                invalid.append(f"{s}/{name}: {len(d['eager'])} eager calls != K {args.k}")
            for i, c in enumerate(d["eager"]):
                total += 1
                if "chk" not in c:
                    invalid.append(f"{s}/{name}: call {i} has no reference-check record")
                elif not c["chk"][0]:
                    t3_bad.append(f"{s}/{name} call {i} (round {c.get('round')}): {c['chk'][1]}")
            o1_want = expected_o1(s, case_T[name])   # v2 (prereg v4 validity): every eager call on the expected path, else INVALID
            wrong = [c for c in d["eager"] if bool(c.get("o1")) != o1_want or not c.get("rr")]
            if wrong:
                invalid.append(f"{s}/{name}: WRONG PATH on {len(wrong)}/{len(d['eager'])} eager calls (wanted O1 {'on' if o1_want else 'off'}, "
                               f"RR on; first: path={wrong[0].get('path')!r} o1={wrong[0].get('o1')} rr={wrong[0].get('rr')})")
            paths = sorted({(c["path"], c["o1"], c["rr"]) for c in d["eager"]})
            side_paths[(s, name)] = paths
            if len(paths) != 1:
                notes.append(f"{s}/{name}: {len(paths)} different paths over the calls: {paths[:3]}")
            if any(not torch.equal(c["ids"], c["rids"]) for c in d["eager"] if "rids" in c):
                notes.append(f"{s}/{name}: output topk_ids differ from the router's own ids in some call")
            if d.get("graph_check") is not None and not d["graph_check"][0]:
                notes.append(f"{s}/{name}: graph reference check FAILED (descriptive): {d['graph_check'][1]}")
    for (s, name), paths in sorted(side_paths.items()):   # the A/A copy must have taken exactly the path of the side it copies (descriptive)
        if s == AA and (("s9on", name) in side_paths) and paths != side_paths[("s9on", name)]:
            notes.append(f"{AA}/{name}: path {paths[:2]} differs from s9on's {side_paths[('s9on', name)][:2]} (the A/A copy ran another path)")
    if args.ref_info and Path(args.ref_info).is_dir():   # same inputs as window B's cases? (routing level; descriptive)
        for name, *_ in [c for c in skewlib.CASES if c[0] in args.cases]:
            a, b = Path(args.ref_info) / f"info__{name}.pt", pt / f"info__{name}.pt"
            if a.exists() and b.exists():
                ia, ib = torch.load(a, map_location="cpu", weights_only=False), torch.load(b, map_location="cpu", weights_only=False)
                keys = ("seed", "local_start", "target", "hist", "ref_ids")
                if not all(k in ia and k in ib for k in keys):
                    notes.append(f"inputs {name}: not comparable with {a} (a key of {keys} is missing)")
                    continue
                same = all((torch.equal(ia[k], ib[k]) if torch.is_tensor(ia[k]) else ia[k] == ib[k]) for k in keys)
                if same:
                    print(f"  inputs {name}: identical to {a} (seed / local_start / target / hist / ref_ids)")
                else:
                    notes.append(f"inputs {name}: DIFFER from {a} (seed / local_start / target / hist / ref_ids)")
    for m in invalid:
        print("  INVALID", m)
    for m in t3_bad[:20]:
        print("  T3 FAIL", m)
    for m in notes:
        print("  NOTE (descriptive)", m)
    verdict = "INVALID" if invalid else ("T3FAIL" if t3_bad else "OK")
    print(f"SKEWRR COMPARE {verdict} sides={len(args.sides)} cases={len(args.cases)} K={args.k} eager_calls_checked={total} t3_failures={len(t3_bad)} "
          f"invalid={len(invalid)}")
    return {"OK": 0, "T3FAIL": 1, "INVALID": 3}[verdict]


# ---------------------------------------------------------------------------------------------------------- fake sides (CPU)
class Fake:
    """A fabricated side for the CPU selftest / --fake-run: alternate router row at a fixed rate, in the call format skew10.snap reads."""

    def __init__(self, name, alt_rate, seed):
        self.name, self.alt, self.state = name, alt_rate, {}
        self.g = random.Random(seed)

    def call(self, static):
        import torch
        T = static["T"]
        alt = self.g.random() < self.alt
        ids = torch.arange(8, dtype=torch.int32).repeat(T, 1)
        if alt:
            ids[0, 7] = 99
        w = torch.full((T, 8), 0.125, dtype=torch.float32)
        o1 = expected_o1(self.name, T) if self.name in EXPECT_O1 else False   # v2: fabricated sides run their expected path
        self.state["np_last_path"], self.state["o1_last"], self.state["np_rr_last"] = "fake", o1, True
        if self.state.get("np_keep_route"):
            self.state["np_route_last"] = (ids.clone(), w.clone())
        return (torch.ones(T, 16).to(torch.bfloat16), torch.ones(T, 16) * (1.0 + (0.001 if alt else 0.0)), ids)


def fake_run(out, alt_new, alt_old, k, seed, drop=None, bad_check=None, quiet=False):
    """The whole run phase on fabricated sides (no GPU): same schedule, same files, same record format as phase_run."""
    import torch
    import skewlib
    out = Path(out)
    (out / "pt").mkdir(parents=True, exist_ok=True)
    sides = {s: Fake(s, alt_new if s in NEW else alt_old, f"{s}/{seed}") for s in SIDES}
    # v2: the log lines scorer v4 reads (G2 '[skewrr] <side>: loaded' in the run log, G3 '[warmup] OK <side>' in warmup.log), so the whole job
    # chain (job -> driver -> compare -> scorer v4) can be tested on CPU
    (out / "warmup.log").write_text("".join(f"[warmup] OK {s} prepare 0.0 s (FAKE side)\n" for s in sides))
    if not quiet:
        for s in sides:
            print(f"[skewrr] {s}: loaded, prepare 0.0 s (FAKE side)", flush=True)
    scheds = {}
    for name, T, same, layer in skewlib.CASES:
        data, info = {"T": T}, {"name": name, "T": T}
        torch.save(info, out / "pt" / f"info__{name}.pt")
        scheds[name] = make_schedule(list(sides), name, k, seed)
        cnt = {"n": 0}

        def check(d, o, st):
            cnt["n"] += 1
            return (not (bad_check and bad_check == cnt["n"]), "rel L2 0.5 > 0.12" if bad_check == cnt["n"] else "ok")
        res, dead = run_case_interleaved(sides, scheds[name], data, info, check, lambda d: dict(d), lambda: None)
        for n, r in res.items():
            if drop and (n, name) == drop:
                continue
            torch.save(r, out / "pt" / f"{n}__{name}.pt")
        if not quiet:
            print(f"[skewrr] FAKE {name}: {k} rounds x {len(sides)} sides", flush=True)
    json.dump({"seed": seed, "k": k, "sides": list(sides), "rounds": scheds, "fake": True}, open(out / "schedule.json", "w"))
    return 0


# ------------------------------------------------------------------------------------------------------------- selftest
def selftest():
    """CPU-only: the schedule, the interleaving with fabricated sides, the file format (through the REAL scorer), the compare phase."""
    import torch
    import skewlib
    ok = True

    def expect(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'ok  ' if cond else 'FAIL'} {name} {extra}")

    # 1 schedule: deterministic, a permutation per round, case-independent of the case subset, balanced positions, no block
    a1 = make_schedule(SIDES, "S8", 30, 20261031)
    a2 = make_schedule(SIDES, "S8", 30, 20261031)
    b = make_schedule(SIDES, "S9", 30, 20261031)
    c = make_schedule(SIDES, "S8", 30, 7)
    expect("schedule deterministic", a1 == a2)
    expect("schedule differs per case and per seed", a1 != b and a1 != c)
    expect("every round is a permutation of the 8 sides", all(sorted(r) == sorted(SIDES) for r in a1))
    pos = {s: [r.index(s) for r in a1] for s in SIDES}
    firsts = {s: sum(1 for r in a1 if r[0] == s) for s in SIDES}
    expect("8 sides incl. the A/A side s9onB; s9onB is not in NEW or OLD", len(SIDES) == 8 and AA in SIDES and AA not in NEW + OLD and sorted(NEW + OLD + [AA]) == sorted(SIDES))
    expect("A/A copy file exists", SIDE_FILES[AA].exists(), str(SIDE_FILES[AA].relative_to(REPO)))
    expect("positions mixed (every side first at least once, mean position 2.5..4.5 of 0..7)", min(firsts.values()) >= 1 and all(2.5 <= sum(v) / len(v) <= 4.5 for v in pos.values()),
           f"firsts={firsts}")
    # s9onB must not be systematically before / after s9on (the A/A comparison would inherit an order effect): all 6 cases at the real seed
    before = {c: sum(1 for r in make_schedule(SIDES, c, 30, 20261031) if r.index(AA) < r.index("s9on")) for c in ("S8", "S9", "U9", "S16", "U16", "S16F")}
    expect("s9onB before s9on in 7..23 of 30 rounds in each case at the queue-line seed (no order effect)", all(7 <= v <= 23 for v in before.values()), f"{before}")

    def run_fake(tmp, alt_new, alt_old, k=30, drop=None, bad_check=None, seed=20261031):
        fake_run(tmp, alt_new, alt_old, k, seed, drop=drop, bad_check=bad_check, quiet=True)
        return Path(tmp)

    def scorer(out, k=30):
        p = subprocess.run([sys.executable, str(SCORER), str(out / "pt"), "--k", str(k)], capture_output=True, text=True)
        last = [x for x in p.stdout.splitlines() if x.startswith("RATETEST")]
        return p.returncode, (last[-1] if last else p.stdout[-300:] + p.stderr[-300:])

    def compare(out, k=30):
        ns = argparse.Namespace(cases=[c[0] for c in skewlib.CASES], sides=SIDES, k=k, ref_info=None)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_ = phase_compare(ns, out)
        return rc_, buf.getvalue().strip().splitlines()[-1]

    with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2, tempfile.TemporaryDirectory() as t3, \
            tempfile.TemporaryDirectory() as t4, tempfile.TemporaryDirectory() as t5:
        o = run_fake(t1, 0.05, 0.05)
        rcs, line = scorer(o)
        expect("same-rate fake data: real scorer reads the files and returns PASS (exit 0)", rcs == 0 and "PASS" in line, f"[{line}]")
        rcc, line = compare(o)
        expect("compare: valid + T3 ok on the same data", rcc == 0 and "OK" in line, f"[{line}]")
        rr = [x for x in torch.load(o / "pt" / "s10on__S8.pt", weights_only=False)["eager"]]
        expect("30 eager calls, each with rids/rwts/hidden/stream/chk/round", len(rr) == 30 and all({"rids", "rwts", "hidden", "stream", "chk", "round"} <= set(c) for c in rr))
        o = run_fake(t2, 0.6, 0.05)
        rcs, line = scorer(o)
        expect("NEW alt-row rate 60 % vs OLD 5 %: scorer FAIL (exit 1)", rcs == 1 and "FAIL" in line, f"[{line}]")
        o = run_fake(t3, 0.05, 0.05, drop=("s8d", "U9"))
        rcs, line = scorer(o)
        rcc, line2 = compare(o)
        expect("a missing side x case file: scorer INVALID (3) and compare INVALID (3)", rcs == 3 and rcc == 3 and "INVALID" in line2, f"[{line}] [{line2}]")
        o = run_fake(t3, 0.05, 0.05, drop=(AA, "S8"))   # same dir, overwritten: the files exist except s9onB/S8
        (o / "pt" / f"{AA}__S8.pt").unlink(missing_ok=True)
        rcs, line = scorer(o)
        rcc, line2 = compare(o)
        expect("a missing A/A side file (s9onB x S8): scorer INVALID and compare INVALID", rcs == 3 and rcc == 3, f"[{line}] [{line2}]")
        r_aa = torch.load(o / "pt" / f"{AA}__S9.pt", weights_only=False)
        for c in r_aa["eager"]:
            c["path"] = "other-path"
        torch.save(r_aa, o / "pt" / f"{AA}__S9.pt")
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            phase_compare(argparse.Namespace(cases=["S9"], sides=SIDES, k=30, ref_info=None), o)
        expect("compare notes (descriptive) when the A/A copy took another path than s9on", f"{AA}/S9: path" in buf.getvalue(), "")
        o = run_fake(t4, 0.05, 0.05, k=29)
        rcs, line = scorer(o)
        rcc, line2 = compare(o)
        expect("K=29 instead of 30: scorer INVALID and compare INVALID", rcs == 3 and rcc == 3, f"[{line}] [{line2}]")
        o = run_fake(t5, 0.05, 0.05, bad_check=17)
        rcc, line = compare(o)
        expect("one failed reference check on one call: compare T3FAIL (1)", rcc == 1 and "T3FAIL" in line, f"[{line}]")
        # v2 (prereg v4 validity): the path gate. Window C's failure mode first: s10on on the `no RR` path in every case
        o = run_fake(t5, 0.05, 0.05)
        for name, *_ in skewlib.CASES:
            r = torch.load(o / "pt" / f"s10on__{name}.pt", weights_only=False)
            for c in r["eager"]:
                c["path"], c["o1"], c["rr"] = f"T={c['rids'].shape[0]} no RR", False, False
            torch.save(r, o / "pt" / f"s10on__{name}.pt")
        rcs, line = scorer(o)
        rcc, line2 = compare(o)
        expect("window C's case (s10on on the no-RR path, its rows still fabricated-normal): compare INVALID (3) by the path gate",
               rcc == 3 and "INVALID" in line2, f"[{line2}]")
    with tempfile.TemporaryDirectory() as t6:
        o = run_fake(t6, 0.05, 0.05)
        rcc, line = compare(o)
        expect("v2: fabricated sides on their expected paths pass the path gate", rcc == 0 and "OK" in line, f"[{line}]")
        r = torch.load(o / "pt" / "s8d__S8.pt", weights_only=False)
        r["eager"][5]["o1"] = False   # one call of a "def" side at T=8 without O1
        torch.save(r, o / "pt" / "s8d__S8.pt")
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rcc = phase_compare(argparse.Namespace(cases=[c[0] for c in skewlib.CASES], sides=SIDES, k=30, ref_info=None), o)
        expect("v2: ONE call of s8d at S8 with O1 off (wanted on): compare INVALID naming s8d/S8 and 1/30", rcc == 3 and "s8d/S8: WRONG PATH on 1/30" in buf.getvalue(), "")
        r = torch.load(o / "pt" / "s9off__S16.pt", weights_only=False)
        r["eager"][0]["o1"] = True    # an "off" side with O1 on (T=16: nobody wants O1 there)
        torch.save(r, o / "pt" / "s9off__S16.pt")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rcc = phase_compare(argparse.Namespace(cases=["S16"], sides=SIDES, k=30, ref_info=None), o)
        expect("v2: an off side with O1 on at T=16: compare INVALID", rcc == 3 and "s9off/S16: WRONG PATH" in buf.getvalue(), "")
    # v2: the fail-fast check after prepare, on a fabricated module / state (the real predicate is mod._np_o1_static(st, T))
    class FakeMod:
        @staticmethod
        def _np_o1_static(st, T):
            return bool(st.get("o1_ok")) and bool(st.get("np_rr_ok")) and T <= 8
    Ts = [c[1] for c in skewlib.CASES]
    expect("v2 fail-fast: s10def with RR + O1 ok -> no problem", load_path_problems("s10def", FakeMod, {"np_rr_ok": True, "o1_ok": True}, Ts) == [])
    p = load_path_problems("s10on", FakeMod, {"np_rr_ok": False, "o1_ok": False}, Ts)
    expect("v2 fail-fast: window C's s10on state (RR check skipped, O1 off) -> RR off + O1 off at T=8", len(p) == 2 and "RR off" in p[0] and "T=8" in p[1], f"{p}")
    expect("v2 fail-fast: an off side with O1 off -> no problem", load_path_problems("s8doff", FakeMod, {"np_rr_ok": True, "o1_ok": False}, Ts) == [])
    expect("v2 fail-fast: the A/A side s9onB is expected O1 on (copies s9on)", load_path_problems(AA, FakeMod, {"np_rr_ok": True, "o1_ok": False}, Ts) != [])
    # v2: the warm-up child's outcome handling (the child itself needs a GPU; here a stub runner)
    class P:
        def __init__(self, rc, out=""):
            self.returncode, self.stdout, self.stderr = rc, out, ""
    ns = argparse.Namespace(sides=SIDES, cases=[c[0] for c in skewlib.CASES])
    import contextlib
    import io
    import re
    child_ok = "".join(f"[warmup] OK {sd} prepare 1.0 s (1 s incl. import); path as expected\n" for sd in SIDES) + "[np2] v18 skipped at 232s (deadline 150s)\n"
    with tempfile.TemporaryDirectory() as tw:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            a = warm_up(ns, tw, runner=lambda c: P(0, child_ok))
        wl = (Path(tw) / "warmup.log").read_text()
        expect("v2 warm-up: child rc 0 -> 0; warmup.log holds the child's output with 8 '[warmup] OK <side>' lines (the scorer v4 G3 format)",
               a == 0 and len(re.findall(r"^\[warmup\] OK (\S+)", wl, re.M)) == 8, f"{a}")
        expect("v2 warm-up: NOTHING of the child (e.g. its deadline line) is echoed into the scored log", "skipped at" not in buf.getvalue() and "8/8 sides OK" in buf.getvalue(), "")
        with contextlib.redirect_stdout(io.StringIO()):
            b = warm_up(ns, tw, runner=lambda c: P(3, "[warmup] FAILED s9on: RuntimeError: x\n"))

            def to(c):
                raise subprocess.TimeoutExpired(c, WARM_TIMEOUT_S)
            t = warm_up(ns, tw, runner=to)
        cmd = []
        with contextlib.redirect_stdout(io.StringIO()):
            warm_up(ns, tw, runner=lambda c: (cmd.extend(c), P(0))[1])
    expect("v2 warm-up: child rc 3 -> run INVALID (3); child timeout -> 3", (b, t) == (3, 3), f"{(b, t)}")
    expect("v2 warm-up: the child is this file with --warm-only and the same sides / cases", "--warm-only" in cmd and cmd[cmd.index("--sides") + 1] == ",".join(SIDES), "")
    # scorer v4 G2 reads the scored run.log: none of this file's own messages may match its deadline regex (else a false INVALID)
    g2 = re.compile(r"skipped at|prepare deadline|stopped at")
    own = " ".join(load_path_problems("s10on", FakeMod, {"np_rr_ok": False, "o1_ok": False}, Ts))
    src = Path(__file__).read_text()
    prints = [m for m in re.findall(r'print\(f?"(\[skewrr\][^"]*)"', src)]
    expect("v2: no '[skewrr]' message of this file and no fail-fast text matches scorer v4's G2 regex", not g2.search(own) and not any(g2.search(x) for x in prints) and len(prints) > 10,
           f"{len(prints)} print templates")

    # a side that raises: its result carries the error, the others are unaffected, no exception escapes
    class Boom(Fake):
        def call(self, static):
            raise RuntimeError("boom")
    sides = {"a": Fake("a", 0.0, "a"), "b": Boom("b", 0.0, "b")}
    res, dead = run_case_interleaved(sides, make_schedule(["a", "b"], "S8", 5, 1), {"T": 8}, {"name": "S8"}, lambda d, o, s: (True, "ok"), dict, lambda: None)
    expect("an erroring side is recorded, the other side still gets all calls, no CUDA trap", res["b"]["error"] and not res["b"]["trap"] and len(res["a"]["eager"]) == 5 and not dead)
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main():
    import skewlib
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "h200/results/s10_skew_k30"))
    ap.add_argument("--seed", type=int, default=None, help="schedule seed (written in the queue line); required for --phase run/all")
    ap.add_argument("--k", type=int, default=int(os.environ.get("SKEW_K", "30")))
    ap.add_argument("--cases", default=",".join(c[0] for c in skewlib.CASES))
    ap.add_argument("--sides", default=",".join(SIDES))
    ap.add_argument("--phase", default="all", choices=["run", "compare", "all"])
    ap.add_argument("--ref-info", default=None, help="window B's pt dir with info__<case>.pt, to compare the inputs (descriptive)")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--fake-run", default=None, help="TEST ONLY: run on fabricated CPU sides, 'ALT_NEW,ALT_OLD' alternate-row rates, e.g. 0.05,0.05")
    ap.add_argument("--no-warm", action="store_true", help="skip the warm-up child (v2 default: on). Not for a pre-registered run")
    ap.add_argument("--warm-only", action="store_true", help="internal: the warm-up child (loads every side once, measures nothing)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    args.cases, args.sides = args.cases.split(","), args.sides.split(",")
    if args.warm_only:
        sys.exit(warm_only(args))
    if args.phase in ("run", "all") and args.seed is None:
        sys.exit("--seed is required (it is part of the pre-registered job line)")
    out = Path(args.out)
    rc_ = 0
    if args.phase in ("run", "all"):
        rc_ = phase_run(args, out)
        if rc_ == 2:
            sys.exit(2)
    if args.phase in ("compare", "all"):
        sys.exit(phase_compare(args, out) if rc_ == 0 else max(rc_, phase_compare(args, out)))
    sys.exit(rc_)


if __name__ == "__main__":
    main()
