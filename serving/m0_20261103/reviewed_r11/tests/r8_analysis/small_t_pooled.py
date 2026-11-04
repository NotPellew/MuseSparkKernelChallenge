import json, math, torch
d = "h200/results/m0qual_20261103T101323Z/02_numerics/run"
rs = torch.load(f"{d}/numerics_rows.pt", map_location="cpu")
js = json.load(open(f"{d}/stage_numerics.json"))
cls = {(c["variant"], c["config"], f"{c['kind']}@{c['lo']}", c["case"]): c["class"] for c in js["cases"]}
v = []
for key, st in rs.items():
    var, cfg, kl, case = key.split("|")
    if var == "m0c" and cls.get((var, cfg, kl, case)) == "std" and not case.startswith("x2^"):
        v += [float(x) for x in st["rows_vs_oracle"].tolist() if math.isfinite(float(x)) and float(x) > 0]
t = torch.tensor(v, dtype=torch.float64)
g = torch.Generator().manual_seed(1)
for n in (16, 28):
    b = (t[torch.randint(0, len(t), (1000000, n), generator=g)] ** 2).mean(1).sqrt()
    print(f"pooled {n} rows: p50 {float(b.quantile(0.5)):.2e} p99.99 {float(b.quantile(0.9999)):.2e} max {float(b.max()):.2e} | "
          f"P(>1.0e-3) {float((b > 1.0e-3).double().mean()):.6f}  P(>1.2e-3) {float((b > 1.2e-3).double().mean()):.6f}  P(>9e-4) {float((b > 9e-4).double().mean()):.6f}")
# the box's own small-T candidate cases (T1, T4) pooled per run block and over the whole stage
tot_d = tot_n = 0.0
for key, st in rs.items():
    var, cfg, kl, case = key.split("|")
    if var == "m0c" and case in ("T1", "T4"):
        r = st["rows_vs_oracle"].double()
        tot_d += float((r ** 2).sum()); tot_n += r.numel()
print(f"box numerics M0c T1 + T4 rows pooled (equal-norm approx.): {tot_n:.0f} rows, rel {math.sqrt(tot_d / tot_n):.2e}")
