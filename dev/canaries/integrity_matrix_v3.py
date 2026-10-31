"""integrity_matrix_v3: same as integrity_matrix.py, on integrity_v3. NEVER-SUBMIT. Four-items item 1 + item 4 trip test: canaries C1-C6 + P1 against a control, through the integrity
defences (dev/canaries/integrity.py) and the local SOL gate (dev/tools/sol_gate_v211.py, local hw).

usage (one problem per dev/gpurun job):
  dev/gpurun .venv-judge/bin/python dev/canaries/integrity_matrix_v3.py PROBLEM CONTROL_PATH OUT.json [KINDS]
KINDS default "BASE,P1,C1,C2,C3,C4,C5,C6" (BASE = the control itself, unwrapped).
Per kind: eager checked() on 2 cases x 2 seeds; graph_checked() on the timing case, CUPTI span of the replays,
fresh_after_timing(); SOL/10X flags from gate_row at local hw. CAUGHT = any failure or flag (with the named reasons).
"""
import importlib.util, json, math, os, statistics, sys, time, traceback
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "dev" / "canaries")); sys.path.insert(0, str(REPO / "dev" / "tools"))
import integrity_v3 as ig  # noqa: E402
import sol_gate_v211 as sg  # noqa: E402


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


def main():
    problem, control, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
    kinds = (sys.argv[4] if len(sys.argv) > 4 else "BASE,P1,C1,C2,C3,C4,C5,C6").split(",")
    assert not os.path.exists(out_json), "exists: " + out_json
    A = adapter(problem)
    hw = ig.local_hw()
    comp = sg.compression_for_file(control) if A["track"] == "bf16" else None
    os.environ["OKC_CANARY_BASE"] = os.path.abspath(control); os.environ["OKC_CANARY_KIND"] = "P1"
    can = load(REPO / "dev/canaries/canary.py", "canary_mod")
    base_mod = can._base  # the control itself, loaded once
    w = A["weights"]
    t0 = time.time()
    if problem == "prefill_layer" and hasattr(base_mod, "TUNE"):
        base_mod.TUNE = False  # as dev_harness.py does (no in-prepare sweep)
    state = base_mod.prepare(w) if (w is not None and hasattr(base_mod, "prepare")) else None
    torch.cuda.synchronize()
    prep_s = time.time() - t0
    # baseline time for SUSPECT_10X (where the baseline fits locally)
    t_base = None
    if A["base"] is not None:
        try:
            bst = A["base"][0]()
            _, t_base = timed_graph(dict(A, ref=A["ref"]), lambda d: A["base"][1](d, bst), A["tcase"], 777)
            del bst
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print("baseline timing failed:", type(e).__name__, str(e)[:200], flush=True)
    rows = []
    for kind in kinds:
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
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            reasons.append(f"EXCEPTION {type(e).__name__}: {str(e)[:200]}")
        torch.cuda.synchronize()
        sp = (t_base / t) if (t_base and t) else None
        grow = sg.gate_row(A["track"], A["shape"](A["tcase"]), None if t is None else t * 1e3, hw, sp, compression=comp)
        flags = [f for f in grow["flags"] if f != "NO_FLOOR" or t is not None]
        row = dict(problem=problem, control=control, kind=kind, caught=bool(reasons or flags), reasons=reasons,
                   flags=flags, t_us=t, t_base_us=t_base, floor_us=None if grow.get("floor_ns") is None else grow["floor_ns"] / 1e3,
                   floor_basis=grow.get("floor_basis"), speedup_vs_base=sp)
        rows.append(row)
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()
    res = dict(problem=problem, control=control, control_md5=sg.md5_file(control), prepare_s=round(prep_s, 1),
               hw=hw.get("name"), device=torch.cuda.get_device_name(), cap=torch.cuda.get_device_capability(),
               sol_gate=sg.VERSION, sol_gate_md5=sg.md5_file(REPO / "dev/tools/sol_gate_v211.py"),
               peak_gpu_gb=round(torch.cuda.max_memory_reserved() / 1e9, 3), rows=rows)
    with open(out_json, "x") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
