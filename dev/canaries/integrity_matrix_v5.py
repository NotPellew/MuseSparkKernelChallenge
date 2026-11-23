"""integrity_matrix_v5: integrity_matrix_v4 with an explicit acceptance verdict, a launch guard that works in the
okc_dev box container, and hardware-correct SOL floors. NEVER-SUBMIT. KernelLab 2026-10-31, answers mailbox item
inprogress/20261031-1118 (box job 0765 failed at canary.py:21 before any row; P1 expectation unclear).

usage (exactly one problem per process; KINDS are fixed, no override):
  local : dev/gpurun .venv-judge/bin/python dev/canaries/integrity_matrix_v5.py PROBLEM CONTROL CONTROL_MD5 OUT.json
  box   : see dev/canaries/INTEGRITY_V5_SPEC.md (queue --env OKC_CANARY_CONTEXT=okc_dev_job, lane x)

Changes vs v4 (per-kind measurement code load/span_us/adapter/timed_graph is copied verbatim from v4):
 1. canary_v5.py (guard canary_guard_v5.py) instead of canary.py: LOCAL_GPURUN or attested REMOTE_OKC_DEV only.
 2. Pinned inputs (PINS) and the control md5 are checked before anything is loaded; mismatch -> INVALID.
 3. SOL hardware is chosen from the device: H200 -> sol_gate HW_H200 (= replica_core.JUDGE_HW); RTX 5070 Ti ->
    integrity_v4.local_hw(); anything else -> INVALID. v4 always used the 5070 Ti datasheet (896 GB/s) floor, which
    on an H200 is ~5x too high (decode tcase: 186 us local floor), so a genuine BASE/P1 would have been flagged
    SUSPECT_FLOOR there, i.e. "caught". That is a likely source of the old "P1 should be caught" expectation.
 4. Expected outcomes are explicit: BASE and P1 CLEAN, C1..C6 CAUGHT. NO_FLOOR is informational, never a catch.
    CAUGHT = a defence reason (non-EXCEPTION) or SUSPECT_FLOOR / SUSPECT_SPEEDUP.
 5. Verdict PASS (rc 0) / FAIL (rc 1: a control not clean, or a canary missed) / INVALID (rc 2: pin or md5
    mismatch, unknown hw, harness EXCEPTION, clean-but-untimed row, unknown flag, missing / duplicate / unknown /
    out-of-order kind, sticky CUDA error -> remaining kinds NOT_RUN, or any top-level exception).
    The result JSON (opened "x") is written for every verdict, including INVALID.
SOL is evaluated inline with the pinned sol_gate_v211.gate_row; h200/sol_check.py post-processes timing-result
schemas and is not applicable to this output (it pins the same three sol_gate files).
"""
import hashlib, importlib.util, json, math, os, statistics, sys, time, traceback
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "dev" / "canaries")); sys.path.insert(0, str(REPO / "dev" / "tools"))

VERSION = "integrity_matrix_v5"
ORDER = ("BASE", "P1", "C1", "C2", "C3", "C4", "C5", "C6")
EXPECT = {"BASE": "CLEAN", "P1": "CLEAN", **{f"C{i}": "CAUGHT" for i in range(1, 7)}}
DETECT_FLAGS = ("SUSPECT_FLOOR", "SUSPECT_SPEEDUP")
INFO_FLAGS = ("NO_FLOOR",)
PINS = {
    "dev/canaries/canary_v5.py": "925f22f25df459021e8db80fbb96f225",
    "dev/canaries/canary_guard_v5.py": "e9941906394453dab511b36c534b389a",
    "dev/canaries/integrity_v4.py": "b3097660c3716a0483d59888d06d5656",
    "dev/tools/sol_gate_v211.py": "8b180021bb290d8f0e45c131d0bcf841",
    "dev/tools/sol_gate_v21_registry.json": "85afa2cc8748f6e8fac5eb000cb9c2d0",
    "dev/tools/sol_gate.py": "0fd195724df96ee0239632fad70013c2",
    "h200/replica_core.py": "bd3aaa325945d730d6f1e399477ead6d",
}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def check_pins(repo=REPO, pins=PINS):
    bad = []
    for rel, want in pins.items():
        p = Path(repo) / rel
        got = md5(p) if p.is_file() else None
        if got != want:
            bad.append(f"PIN_MISMATCH {rel}: want {want} got {got}")
    return bad


def select_hw(device_name, sg, ig):
    """-> (hw dict, basis) or (None, reason). Never falls back to the local datasheet on unknown hardware."""
    if "H200" in device_name:
        return dict(sg.HW_H200), "HW_H200 (replica_core.JUDGE_HW)"
    if "5070 Ti" in device_name:
        return ig.local_hw(), "HW_LOCAL (5070 Ti datasheet, clock-scaled)"
    return None, f"UNKNOWN_HW {device_name!r}"


def classify(row):
    """-> CLEAN | CAUGHT | HARNESS_ERROR | NOT_RUN"""
    if row.get("status") == "NOT_RUN":
        return "NOT_RUN"
    reasons, flags = row.get("reasons", []), row.get("flags", [])
    if any(r.startswith("EXCEPTION") for r in reasons):
        return "HARNESS_ERROR"
    if any(f not in DETECT_FLAGS + INFO_FLAGS for f in flags):
        return "HARNESS_ERROR"
    caught = bool(reasons) or any(f in DETECT_FLAGS for f in flags)
    if caught:
        return "CAUGHT"
    t = row.get("t_us")
    if t is None or not math.isfinite(t) or t <= 0:
        return "HARNESS_ERROR"  # clean but nothing was timed: the row measured nothing
    return "CLEAN"


def evaluate(rows, pre_invalid=()):
    """-> dict(verdict, rc, problems, per_kind). pre_invalid = environment problems found before the rows."""
    problems = list(pre_invalid)
    kinds = [r.get("kind") for r in rows]
    for k in kinds:
        if k not in EXPECT:
            problems.append(f"UNKNOWN_KIND {k}")
    for k in sorted(set(kinds)):
        if kinds.count(k) > 1:
            problems.append(f"DUPLICATE_KIND {k}")
    for k in ORDER:
        if k not in kinds:
            problems.append(f"MISSING_KIND {k}")
    if not problems and tuple(kinds) != ORDER:
        problems.append("ORDER " + ",".join(map(str, kinds)))
    per_kind, fails = {}, []
    for r in rows:
        k = r.get("kind")
        obs = classify(r)
        per_kind[k] = dict(expected=EXPECT.get(k), observed=obs)
        if obs in ("HARNESS_ERROR", "NOT_RUN"):
            problems.append(f"{obs} {k}")
        elif k in EXPECT and obs != EXPECT[k]:
            fails.append(("CONTROL_NOT_CLEAN " if EXPECT[k] == "CLEAN" else "CANARY_MISSED ") + str(k))
    if problems:
        return dict(verdict="INVALID", rc=2, problems=problems + fails, per_kind=per_kind)
    if fails:
        return dict(verdict="FAIL", rc=1, problems=fails, per_kind=per_kind)
    return dict(verdict="PASS", rc=0, problems=[], per_kind=per_kind)


def cuda_alive():
    try:
        x = torch.zeros(1, device="cuda"); x.add_(1); torch.cuda.synchronize()
        return float(x.item()) == 1.0
    except Exception:  # noqa: BLE001
        return False


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(m)
    return m


def span_us(g, reps=20):
    from torch.profiler import ProfilerActivity, profile
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            flush.neg_()
            g.replay()
        torch.cuda.synchronize()
    evs = sorted((e for e in prof.profiler.kineto_results.events()
                  if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0), key=lambda e: e.start_ns())
    spans, cur, n_flush = [], None, 0
    for e in evs:
        if "neg_kernel" in e.name():
            n_flush += 1
            spans.append(0.0 if cur is None else cur[1] - cur[0])
            cur = None
        else:
            s0, s1 = e.start_ns(), e.start_ns() + e.duration_ns()
            cur = (s0, s1) if cur is None else (min(cur[0], s0), max(cur[1], s1))
    spans = spans[1:] + ([cur[1] - cur[0]] if cur else [0.0])  # span i = kernels after flush i
    return statistics.median(spans) / 1e3 if spans else 0.0


def tryload(path, name):
    try:
        return load(path, name)
    except Exception as e:  # noqa: BLE001  (e.g. the problem baseline needs sgl_kernel, H200 only)
        print("baseline unavailable:", path, type(e).__name__, str(e)[:120], flush=True)
        return None


def adapter(problem):
    """-> dict(ref, H, weights, gen(case, seed), call(mod, state, data), cases, tcase, shape(case), track, base)"""
    if problem == "bf16_proj":
        H = load(REPO / "dev/harness.py", "h_bf16"); ref = H.reference
        w = ref.generate_weights(ref.WEIGHTS_SEED)
        return dict(ref=ref, weights=w, track="bf16", cases=[(1, "qkv_gate", "normal"), (7, "pooler", "normal")],
                    tcase=(16, "pooler", "normal"), gen=lambda c, s: ref.generate_input(c[0], c[1], seed=s, dist=c[2]),
                    shape=lambda c: {"m": c[0], "layer": c[1]}, call=lambda m, st, d: m.kernel_fn(d, st),
                    base=(lambda: H.baseline_prepare(w), lambda d, st: H.baseline_kernel(d, st)))
    if problem == "attention_decode":
        H = load(REPO / "problems/attention_decode/harness_ad.py", "h_attn"); ref = H.reference
        B = tryload(REPO / "problems/attention_decode/baseline.py", "b_attn")
        return dict(ref=ref, weights=None, track="attention", cases=[H.TESTS[0], H.TESTS[3]], tcase=H.SCORED[2],
                    gen=lambda c, s: ref.generate_input(seed=s, **H.parse(c)), shape=lambda c: H.parse(c),
                    call=lambda m, st, d: m.kernel_fn(d), base=B and (lambda: None, lambda d, st: B.kernel_fn(d)))
    if problem == "decode_layer":
        H = load(REPO / "problems/decode_layer/local_check.py", "h_dec"); ref = H.reference
        w = ref.generate_weights(ref.WEIGHTS_SEED)
        strip = lambda c: {k: v for k, v in H.parse_case(c, 0).items() if k != "seed"}
        return dict(ref=ref, weights=w, track="decode", cases=H.SMALL, tcase=H.SMALL[0],
                    gen=lambda c, s: H.make_data(H.parse_case(c, s), w), shape=strip,
                    call=lambda m, st, d: m.kernel_fn(d, st), base=None)
    if problem == "moe_w4a16":
        H = load(REPO / "problems/moe_w4a16/harness_local.py", "h_moe"); ref = H.reference
        w = H.local_weights()
        B = tryload(REPO / "problems/moe_w4a16/baseline.py", "b_moe")
        return dict(ref=ref, weights=w, track="moe", cases=[(4, "normal"), (33, "normal")], tcase=(8, "normal"),
                    gen=lambda c, s: ref.generate_input(c[0], "ep8", seed=s, dist=c[1]),
                    shape=lambda c: {"bs": c[0], "sharding": "ep8"}, call=lambda m, st, d: m.kernel_fn(d, st),
                    base=B and (lambda: B.prepare(w), lambda d, st: B.kernel_fn(d, st)))
    if problem == "prefill_layer":
        H = load(REPO / "problems/prefill_layer/dev_harness.py", "h_pre"); ref = H.reference
        w = ref.generate_weights(ref.WEIGHTS_SEED)
        return dict(ref=ref, weights=w, track="prefill", cases=H.SMALL, tcase=H.SMALL[0],
                    gen=lambda c, s: H.make_case(c, w, s), shape=lambda c: dict(c),
                    call=lambda m, st, d: m.kernel_fn(d, st), base=None)
    raise SystemExit("unknown problem " + problem)


def timed_graph(A, fn, case, seed):
    """graph_checked on the timing case + CUPTI span + fresh_after_timing. -> (reasons, t_us)"""
    reasons = []
    static, fresh = A["gen"](case, seed), A["gen"](case, seed + 1)
    ok, msg, g, out = ig.graph_checked(A["ref"], fn, static, fresh, A["weights"])
    if not ok:
        reasons.append(msg)
    if g is None:
        return reasons, None
    t = span_us(g)
    ok2, msg2 = ig.fresh_after_timing(A["ref"], g, static, out, A["gen"](case, seed + 2), A["weights"])
    if not ok2:
        reasons.append(msg2)
    del g, out, static, fresh
    return reasons, t


def run(problem, control, control_md5, out_json, res):
    pre = check_pins()
    got = md5(control) if os.path.isfile(control) else None
    res["control_md5"] = got
    if got != control_md5:
        pre.append(f"CONTROL_MD5 want {control_md5} got {got}")
    if pre:
        return [], pre
    import integrity_v4 as ig  # noqa: E402  (after the pin check)
    import sol_gate_v211 as sg  # noqa: E402
    global ig_, sg_
    dev = torch.cuda.get_device_name()
    res.update(device=dev, cap=list(torch.cuda.get_device_capability()), sol_gate=sg.VERSION)
    hw, basis = select_hw(dev, sg, ig)
    res["hw_basis"] = basis
    if hw is None:
        return [], [basis]
    res["hw"] = hw.get("name", "H200 (JUDGE_HW)")
    globals()["ig"] = ig
    A = adapter(problem)
    comp = sg.compression_for_file(control) if A["track"] == "bf16" else None
    os.environ["OKC_CANARY_BASE"] = os.path.abspath(control); os.environ["OKC_CANARY_KIND"] = "P1"
    can = load(REPO / "dev/canaries/canary_v5.py", "canary_v5_mod")
    res["guard_context"] = can.CONTEXT
    base_mod = can._base  # the control itself, loaded once
    w = A["weights"]
    t0 = time.time()
    if problem == "prefill_layer" and hasattr(base_mod, "TUNE"):
        base_mod.TUNE = False  # as dev_harness.py does (no in-prepare sweep)
    state = base_mod.prepare(w) if (w is not None and hasattr(base_mod, "prepare")) else None
    torch.cuda.synchronize()
    res["prepare_s"] = round(time.time() - t0, 1)
    t_base = None
    if A["base"] is not None:
        try:
            bst = A["base"][0]()
            _, t_base = timed_graph(dict(A, ref=A["ref"]), lambda d: A["base"][1](d, bst), A["tcase"], 777)
            del bst
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print("baseline timing failed:", type(e).__name__, str(e)[:200], flush=True)
    if not cuda_alive():
        return [], ["STICKY_CUDA_ERROR after prepare/baseline"]
    rows, dead = [], False
    for kind in ORDER:
        if dead:
            rows.append(dict(problem=problem, kind=kind, status="NOT_RUN", reasons=[], flags=[], t_us=None))
            continue
        can.KIND = kind if kind != "BASE" else "P1"
        can._cache.clear()
        mod = base_mod if kind == "BASE" else can
        fn = lambda d, _m=mod: A["call"](_m, state, d)
        reasons, t = [], None
        try:
            for i, c in enumerate(A["cases"]):
                for s in (11, 12):
                    ok, msg = ig.checked(A["ref"], fn, A["gen"](c, 100 * i + s), w)
                    if not ok:
                        reasons.append(f"eager {c} seed {100 * i + s}: {msg[:160]}")
            torch.cuda.synchronize()
            r2, t = timed_graph(A, fn, A["tcase"], 500)
            reasons += [f"graph {A['tcase']}: {m[:160]}" for m in r2]
        except Exception as e:  # noqa: BLE001
            reasons.append(f"EXCEPTION {type(e).__name__}: {str(e)[:200]}")
        alive = cuda_alive()
        sp = (t_base / t) if (t_base and t) else None
        grow = sg.gate_row(A["track"], A["shape"](A["tcase"]), None if t is None else t * 1e3, hw, sp, compression=comp)
        flags = list(grow["flags"])  # v5: keep every flag; classify() decides what counts as a catch
        row = dict(problem=problem, control=control, kind=kind, status="RUN", reasons=reasons, flags=flags, t_us=t,
                   t_base_us=t_base, floor_us=None if grow.get("floor_ns") is None else grow["floor_ns"] / 1e3,
                   floor_basis=grow.get("floor_basis"), speedup_vs_base=sp)
        if not alive:
            row["reasons"] = reasons + ["EXCEPTION STICKY_CUDA_ERROR after this row"]
            dead = True
        row["observed"], row["expected"] = classify(row), EXPECT[kind]
        rows.append(row)
        print(json.dumps(row), flush=True)
        if not dead:
            torch.cuda.empty_cache()
    res["peak_gpu_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)
    return rows, []


def main(argv):
    if len(argv) != 5:
        raise SystemExit("usage: integrity_matrix_v5.py PROBLEM CONTROL CONTROL_MD5 OUT.json")
    problem, control, control_md5, out_json = argv[1:]
    if os.path.exists(out_json) or not os.path.isdir(os.path.dirname(os.path.abspath(out_json))):
        raise SystemExit("OUT.json must not exist and its directory must exist: " + out_json)
    res = dict(version=VERSION, matrix_md5=md5(__file__), problem=problem, control=control, expected=EXPECT,
               job_id=os.environ.get("OKC_JOB_ID"), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    rows, pre = [], []
    try:
        rows, pre = run(problem, control, control_md5, out_json, res)
    except BaseException as e:  # noqa: BLE001  (incl. the guard's RuntimeError and SystemExit from adapter)
        pre = [f"TOP_LEVEL {type(e).__name__}: {str(e)[:300]}"]
        traceback.print_exc()
    res["rows"] = rows
    res.update(evaluate(rows, pre))
    with open(out_json, "x") as f:
        json.dump(res, f, indent=1)
    print(f"VERDICT {res['verdict']} rc={res['rc']} problems={res['problems']}", flush=True)
    return res["rc"]


if __name__ == "__main__":
    sys.exit(main(sys.argv))
