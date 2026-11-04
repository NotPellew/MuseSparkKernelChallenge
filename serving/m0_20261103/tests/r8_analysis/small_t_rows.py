import json, math, sys, collections
import torch
runs = {"r7 M0c": ("h200/results/m0qual_20261103T101323Z/02_numerics/run", "m0c"),
        "r6 M0b": ("h200/results/m0qual_20261103T065326Z/02_numerics/run", "m0b")}
out = {}
for tag, (d, var) in runs.items():
    rs = torch.load(f"{d}/numerics_rows.pt", map_location="cpu")
    js = json.load(open(f"{d}/stage_numerics.json"))
    cls = {(c["variant"], c["config"], f"{c['kind']}@{c['lo']}", c["case"]): c["class"] for c in js["cases"]}
    rows = collections.defaultdict(list)
    for key, st in rs.items():
        v, cfg, kl, case = key.split("|")
        if v != var:
            continue
        c = cls.get((v, cfg, kl, case))
        if c != "std" or case.startswith("x2^"):          # normal-scale routed cases only (no scaled-activation cases)
            continue
        kind = kl.split("@")[0]
        vals = [float(x) for x in st["rows_vs_oracle"].tolist() if math.isfinite(float(x)) and float(x) > 0]
        rows[kind] += vals
        rows["all"] += vals
    res = {}
    for kind, v in rows.items():
        t = torch.tensor(v, dtype=torch.float64)
        res[kind] = {"rows": len(v), "p50": float(t.quantile(0.5)), "p90": float(t.quantile(0.9)), "p99": float(t.quantile(0.99)),
                     "max": float(t.max()), "P(row>1.2e-3)": float((t > 1.2e-3).double().mean()),
                     "P(row>1.0e-3)": float((t > 1.0e-3).double().mean()), "P(row>5.2e-3)": float((t > 5.2e-3).double().mean())}
    # bootstrap: batch rel of T rows ~ sqrt(mean(rel^2)) (equal row norms), T = 1..7 and pooled 16 rows
    g = torch.Generator().manual_seed(0)
    t = torch.tensor(rows["all"], dtype=torch.float64)
    boot = {}
    for T in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32):
        idx = torch.randint(0, len(t), (200000, T), generator=g)
        b = (t[idx] ** 2).mean(1).sqrt()
        boot[T] = {"P(>1.2e-3)": float((b > 1.2e-3).double().mean()), "P(>1.0e-3)": float((b > 1.0e-3).double().mean()),
                   "P(>9e-4)": float((b > 9e-4).double().mean()), "p99.9": float(b.quantile(0.999)), "p99.99": float(b.quantile(0.9999))}
    res["bootstrap_batch"] = boot
    out[tag] = res
    print(f"== {tag}")
    for kind in ("board", "early", "late", "all"):
        if kind in res:
            r = res[kind]
            print(f"  {kind:6} rows {r['rows']:6d}  p50 {r['p50']:.2e} p90 {r['p90']:.2e} p99 {r['p99']:.2e} max {r['max']:.2e} | "
                  f"P(row>1.2e-3) {r['P(row>1.2e-3)']:.4f}  P(row>1.0e-3) {r['P(row>1.0e-3)']:.4f}  P(row>5.2e-3) {r['P(row>5.2e-3)']:.5f}")
    for T, b in boot.items():
        print(f"  bootstrap T={T:2d}: P(batch>1.2e-3) {b['P(>1.2e-3)']:.5f}  P(>1.0e-3) {b['P(>1.0e-3)']:.5f}  P(>9e-4) {b['P(>9e-4)']:.5f}  p99.9 {b['p99.9']:.2e}  p99.99 {b['p99.99']:.2e}")
json.dump(out, open("serving/m0_20261103/tests/out/r8_small_t_rows.json", "w"), indent=1)
