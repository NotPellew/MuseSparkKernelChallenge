import math
names = ["bs1", "bs16", "bs32", "bs8", "bs128", "bs256"]
S = [77.74, 188.64, 197.38, 141.44, 459.42, 623.90]      # SGLang, board run 4faa57f1
T = [34.32, 114.28, 142.37, 82.28, 257.42, 356.05]       # ours, board run 4faa57f1
sol = [11.42, 52.52, 70.76, 37.32, 101.34, 108.94]
bs = [1, 16, 32, 8, 128, 256]
B = [(4.8 * f - b * 4096 * 4 / 1e6) * 4 / 3 for f, b in zip(sol, bs)]   # MB of touched weights (judge mean)
geo = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
print("score now", geo([s / t for s, t in zip(S, T)]), "SGL geo", geo(S), "our geo", geo(T))
f37 = [b / 3.7 for b in B]; f43 = [b / 4.3 for b in B]
lg = [math.log(t / f) for t, f in zip(T, f37)]
print("B MB", [round(b, 1) for b in B])
for i, n in enumerate(names):
    print(f"{n}: S {S[i]:.1f} T {T[i]:.2f} x{S[i]/T[i]:.3f} | floor3.7 {f37[i]:.1f} floor4.3 {f43[i]:.1f} sol {sol[i]} | T/f37 {T[i]/f37[i]:.2f} | share {lg[i]/sum(lg)*100:.1f}% | alone-at-floor score {geo([s/t for s,t in zip(S,T)])*math.exp(lg[i]/6):.3f}")
print("all at floor3.7 score", geo([s / f for s, f in zip(S, f37)]), "floor4.3 score", geo([s / f for s, f in zip(S, f43)]),
      "floor4.3+3us", geo([s / (f + 3) for s, f in zip(S, f43)]))
for tgt in (2.048, 2.3, 2.523):
    print(f"target {tgt}: geo time {geo(S)/tgt:.1f} us, uniform per-shape", [round(t * geo([s/t for s,t in zip(S,T)]) / tgt, 1) for t in T])
# in-prepare decomposition (R1 table, net of 4.9 us graph fixed), synthetic routing of the in-prepare seeds
#            Bk1  Bk2  K1full K2full FULL   K1won  K2won  K1comp K2comp
D = {
 "bs1":   (44,  22,  18.75, 12.55, 31.6, 44/3.55, 22/3.3, 44*0.282, 22*0.3127),
 "bs16":  (220, 110, 69.7,  38.1, 106.5, 61.0, 33.7, 62.1, 34.4),
 "bs32":  (283, 142, 96.7,  51.3, 146.2, 79.1, 43.0, 84.5, 46.4),
 "bs8":   (157, 79,  50.4,  31.1, 80.8, 157/3.55, 79/3.3, 157*0.282, 79*0.3127),
 "bs128": (496, 248, 173.1, 96.7, 263.6, 496/3.56, 248/3.3, None, None),
 "bs256": (478, 239, 218.7, 116.2, 329.8, 134.4, 72.0, 201.5, 106.1),
}
print()
tot = {"floor": 0, "stream": 0, "compute": 0, "trans": 0}
for i, n in enumerate(names):
    bk1, bk2, k1, k2, full, w1, w2, c1, c2 = D[n]
    sc = T[i] / full
    fl = (bk1 + bk2) / 4.3
    stream = (w1 - bk1 / 4.3) + (w2 - bk2 / 4.3)
    comp = (k1 - w1) + (k2 - w2)
    trans = full - k1 - k2
    parts = dict(floor=fl * sc, stream=stream * sc, compute=comp * sc, trans=trans * sc)
    L = math.log(T[i] / (fl * sc))
    gap = T[i] - fl * sc
    w = {k: L * parts[k] / gap for k in ("stream", "compute", "trans")}
    for k in w: tot[k] += w[k]
    print(f"{n}: scale {sc:.3f} | floor4.3 {parts['floor']:.1f} | stream deficit {parts['stream']:.1f} | compute/overlap {parts['compute']:.1f} | K3+transition {parts['trans']:.1f} | sum {sum(parts.values()):.1f} | lngap {L:.3f} -> " + " ".join(f"{k} {v:.3f}" for k, v in w.items()))
s = sum(tot[k] for k in ("stream", "compute", "trans"))
print("log-gap shares:", {k: f"{tot[k]/s*100:.1f}%" for k in ("stream", "compute", "trans")}, "sum", round(s, 3))
print()
tot = {"stream": 0, "fixed": 0, "comp": 0, "trans": 0}
for i, n in enumerate(names):
    bk1, bk2, k1, k2, full, w1, w2, c1, c2 = D[n]
    sc_ = T[i] / full
    fl = (bk1 + bk2) / 4.3 * sc_
    stream = ((w1 - bk1 / 4.3) + (w2 - bk2 / 4.3)) * sc_
    fixed = 12.0 * sc_
    comp = ((k1 - w1) + (k2 - w2)) * sc_ - fixed
    trans = (full - k1 - k2) * sc_
    L = math.log(T[i] / fl); gap = T[i] - fl
    parts = dict(stream=stream, fixed=fixed, comp=comp, trans=trans)
    for k in parts: tot[k] += L * parts[k] / gap
    print(f"{n}: floor4.3(sc) {fl:.1f} stream {stream:.1f} fixed {fixed:.1f} compute-excess {comp:.1f} trans {trans:.1f} | lngap {L:.3f} | " + " ".join(f"{k} {L*v/gap:.3f}" for k, v in parts.items()))
s = sum(tot.values())
print("shares", {k: f"{v/s*100:.1f}%" for k, v in tot.items()}, "score if each removed:", {k: round(1.7412 * math.exp(v / 6), 3) for k, v in tot.items()})
# regression of K-alone full and weights-only
for lab, pts in (("K1 full", [(44, 18.75), (157, 50.4), (220, 69.7)]), ("K2 full", [(22, 12.55), (79, 31.1), (110, 38.1)]),
                 ("K1 wonly", [(220, 61.0), (283, 79.1), (478, 134.4)]), ("K2 wonly", [(110, 33.7), (142, 43.0)])):
    n_ = len(pts); mx = sum(p[0] for p in pts) / n_; my = sum(p[1] for p in pts) / n_
    sl = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)
    print(f"{lab}: t = {my - sl * mx:.2f} us + B / {1 / sl:.2f} TB/s")
