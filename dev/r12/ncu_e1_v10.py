"""ncu ranges for E1 tile v10 next to the plain o route, m=1 and m=8.

Four eager launches, warmup and the 512 MB flush outside the ranges:
  plain kernel_fn o m=1, E1 v10 o m=1, plain kernel_fn o m=8, E1 v10 o m=8.
v10 is NB=1, RBW=2, D=2, MINB=2, WK=4 (BN=32, 4 chunks/warp, S=1, evict=1).
The plain side is today's kernel_fn (m=1 is lsk L0; m=8 is the uncompressed
route the lab lost to). This file is not a candidate. Do not okc check.

  bash dev/r12/ncu_e1_v10.sh
  python3 dev/r12/ncu_e1_v10.py --parse h200/results/dev/e1v10/e1v10_raw.csv
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _parse(path):
    spec = importlib.util.spec_from_file_location(
        "ncu_summary_e1v10", os.path.join(ROOT, "h200", "ncu_summary.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = mod.read_ncu_raw(mod.Path(path))
    if not rows:
        print(f"NCUV10 no rows in {path}")
        return 1
    labels = ("plain-o-m1", "v10-o-m1", "plain-o-m8", "v10-o-m8")
    print(f"NCUV10 rows={len(rows)} expected=4")
    for i, r in enumerate(rows):
        name = r.get("Kernel Name", "?")
        inst = mod._f(r.get("sm__inst_executed.sum"))
        dram = mod._f(r.get("dram__bytes_read.sum"))
        l2 = mod._f(r.get("lts__t_bytes.sum"))
        dur = mod._f(r.get("gpu__time_duration.sum"))
        tag = labels[i] if len(rows) == 4 and i < 4 else f"row{i}"
        per_d = inst / dram if inst and dram else None
        per_l = inst / l2 if inst and l2 else None
        print(
            f"NCUV10 {tag} us={dur / 1e3 if dur else float('nan'):.2f} "
            f"inst={inst or 0:.0f} dramB={dram or 0:.0f} l2B={l2 or 0:.0f} "
            f"inst/dramB={per_d if per_d is not None else float('nan'):.3f} "
            f"inst/l2B={per_l if per_l is not None else float('nan'):.3f} "
            f"{name}",
            flush=True,
        )
    if len(rows) != 4:
        print("NCUV10 row count is not 4; match names to the NCUV10 RANGE lines, do not use the labels")
    return 0


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--parse":
        raise SystemExit(_parse(sys.argv[2]))

    import lab_e1
    import torch

    base = lab_e1.base
    weights = lab_e1.reference.generate_weights(5151)
    state = base.prepare(weights)
    mod = lab_e1.build()
    n = base._n_for("o", 1, int(weights["o"].shape[0]))
    k = int(weights["o"].shape[1])
    lc, why = lab_e1._pack_for(weights, "o", n)
    if lc is None:
        raise SystemExit(f"NCUV10 pack failed {why}")
    print(f"NCUV10 pack o n={n} q={lc['q']} exc={lc['nexc']} bytes={lc['planes'].numel()}", flush=True)
    var, s, ev = 10, 1, 1
    xs = []
    dev = weights["o"].device
    for m in (1, 8):
        gen = torch.Generator(device=dev).manual_seed(4242 + m + 17)
        xs.append((m, base._synthetic_x(m, k, gen, dev)))
    for m, x in xs:
        base.kernel_fn({"x": x, "config": {"layer": "o", "n": n}}, state)
        lab_e1._launch(mod, var, x, lc, n, s, ev)
    torch.cuda.synchronize()
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    for m, x in xs:
        bucket = next(b for b in base.M_BUCKETS if m <= b)
        inc = base._fmt(state["table"][("o", bucket)])
        for tag, fn in (
            (f"plain o m={m} {inc}", lambda x=x: base.kernel_fn(
                {"x": x, "config": {"layer": "o", "n": n}}, state)),
            (f"v10 o m={m} WK4 BN32 S1", lambda x=x: lab_e1._launch(mod, var, x, lc, n, s, ev)),
        ):
            flush.sum()
            torch.cuda.synchronize()
            print(f"NCUV10 RANGE {tag}", flush=True)
            torch.cuda.profiler.start()
            try:
                fn()
                torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()
    print("NCUV10 DONE", flush=True)


if __name__ == "__main__":
    main()
