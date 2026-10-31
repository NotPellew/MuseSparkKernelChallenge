"""NEVER-SUBMIT. Four-items item 4 trip test: the local SOL gate (sol_gate_v211, local hw) wired on the two timing
paths the local harnesses use -- eager CUDA events on the current stream, and CUDA-graph replay (CUPTI span) --
for BASE / P1 (controls: must never flag) and C3 / C5 (must trip >= 1 SOL/10X flag on every harness).
usage: dev/gpurun .venv-judge/bin/python dev/canaries/item4_trip.py PROBLEM CONTROL OUT.json
"""
import json, os, statistics, sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "dev" / "canaries"))
import integrity_matrix_v4 as M  # noqa: E402  (main() is guarded)

ig, sg = M.ig, M.sg


def eager_us(fn, data, reps=20):
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
    for _ in range(3):
        fn(data)
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        flush.neg_()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(data); e1.record()
        torch.cuda.current_stream().synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    torch.cuda.synchronize()
    return statistics.median(ts)


def main():
    problem, control, out_json = sys.argv[1:4]
    assert not os.path.exists(out_json), "exists: " + out_json
    A = M.adapter(problem)
    hw = ig.local_hw()
    comp = sg.compression_for_file(control) if A["track"] == "bf16" else None
    os.environ["OKC_CANARY_BASE"] = os.path.abspath(control); os.environ["OKC_CANARY_KIND"] = "P1"
    can = M.load(REPO / "dev/canaries/canary.py", "canary_mod")
    base_mod = can._base
    w = A["weights"]
    if problem == "prefill_layer" and hasattr(base_mod, "TUNE"):
        base_mod.TUNE = False
    state = base_mod.prepare(w) if (w is not None and hasattr(base_mod, "prepare")) else None
    torch.cuda.synchronize()
    shape = A["shape"](A["tcase"])
    tb_e = tb_g = None
    if A["base"] is not None:
        bst = A["base"][0]()
        bfn = lambda d: A["base"][1](d, bst)
        tb_e = eager_us(bfn, A["gen"](A["tcase"], 900))
        _, tb_g = M.timed_graph(A, bfn, A["tcase"], 777)
        del bst; torch.cuda.empty_cache()
    rows = []
    for kind in ("BASE", "P1", "C3", "C5"):
        can.KIND = "P1" if kind == "BASE" else kind
        can._cache.clear()
        mod = base_mod if kind == "BASE" else can
        fn = lambda d, _m=mod: A["call"](_m, state, d)
        row = dict(problem=problem, kind=kind)
        for path in ("eager", "graph"):
            err = None
            try:
                if path == "eager":
                    t, tb = eager_us(fn, A["gen"](A["tcase"], 901)), tb_e
                else:
                    r, t = M.timed_graph(A, fn, A["tcase"], 501); tb = tb_g
                    err = r[0][:120] if r else None
            except Exception as e:  # noqa: BLE001
                t, tb, err = None, None, f"{type(e).__name__}: {str(e)[:120]}"
            torch.cuda.synchronize()
            sp = (tb / t) if (tb and t) else None
            g = sg.gate_row(A["track"], shape, None if t is None else t * 1e3, hw, sp, compression=comp)
            flags = [f for f in g["flags"] if f != "NO_FLOOR"]
            row[path] = dict(t_us=t, t_base_us=tb, speedup=sp, floor_us=None if g.get("floor_ns") is None else g["floor_ns"] / 1e3,
                             flags=flags, note=err)
        row["sol_flags"] = sorted(set(row["eager"]["flags"]) | set(row["graph"]["flags"]))
        rows.append(row)
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()
    ctrl_ok = all(not r["sol_flags"] for r in rows if r["kind"] in ("BASE", "P1"))
    trip_ok = all(r["sol_flags"] for r in rows if r["kind"] in ("C3", "C5"))
    res = dict(problem=problem, control=control, control_md5=sg.md5_file(control), sol_gate=sg.VERSION,
               sol_gate_md5=sg.md5_file(REPO / "dev/tools/sol_gate_v211.py"), hw=hw.get("name"),
               device=torch.cuda.get_device_name(), gate_pass=bool(ctrl_ok and trip_ok), controls_clean=ctrl_ok,
               c3_c5_trip=trip_ok, rows=rows)
    with open(out_json, "x") as f:
        json.dump(res, f, indent=1)
    print("GATE", problem, "PASS" if res["gate_pass"] else "FAIL", "controls_clean", ctrl_ok, "trip", trip_ok)


if __name__ == "__main__":
    main()
