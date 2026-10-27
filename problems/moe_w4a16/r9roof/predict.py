import math
names = ["bs1", "bs16", "bs32", "bs8", "bs128", "bs256"]
S = [77.74, 188.64, 197.38, 141.44, 459.42, 623.90]
T0 = [34.32, 114.28, 142.37, 82.28, 257.42, 356.05]
geo = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
sc = lambda T: geo([s / t for s, t in zip(S, T)])
# in-prepare R1 numbers (net) and judge scale factors
sc_bs = {"bs128": 0.977, "bs256": 1.080}
def verify_s1(r):
    # instructions per weight tile: bs256 40.5 -> 28.2 (-30%), bs128 32.1 -> 26.1 (-19%); realization r; floors = 1.08 x weights-only
    out = {}
    for n, cut, k1, k2, w1, w2, tr in (("bs128", 0.19, 173.1, 96.7, 496/3.56, 248/3.3, -6.2), ("bs256", 0.30, 218.7, 116.2, 134.4, 72.0, -5.1)):
        f = 1 - cut * r
        out[n] = (max(k1 * f, 1.05 * w1 + 6) + max(k2 * f, 1.05 * w2 + 6) + tr) * sc_bs[n]
    return out
def verify_wg(ovl):
    out = {}
    for n, w1, w2, tr in (("bs128", 496/3.56, 248/3.3, -6.2), ("bs256", 134.4, 72.0, -5.1)):
        out[n] = (ovl * w1 + 6 + ovl * w2 + 6 + tr) * sc_bs[n]
    return out
rows = []
for label, r, d_dec, d_bs1, d_ver, wg, diet in (
        ("central", 0.65, 4.0, 5.0, 3.0, 1.05, 0.03),
        ("low", 0.40, 2.0, 3.0, 1.0, 1.10, 0.0),
        ("high", 0.90, 5.0, 7.0, 5.0, 1.02, 0.05)):
    T = list(T0); out = [("board", sc(T), list(T))]
    v = verify_s1(r); T[4], T[5] = v["bs128"], v["bs256"]; out.append(("S1 verify W<=8 mma.sync", sc(T), list(T)))
    T[0] -= d_bs1; T[1] -= d_dec; T[2] -= d_dec; T[3] -= d_dec; out.append(("S2 PX fused decode", sc(T), list(T)))
    T[4] -= d_ver; T[5] -= d_ver; out.append(("S3 PX at verify", sc(T), list(T)))
    w = verify_wg(wg); T[4] = min(T[4], w["bs128"] - d_ver); T[5] = min(T[5], w["bs256"] - d_ver); out.append(("S4 RS-wgmma verify", sc(T), list(T)))
    for i in range(4): T[i] *= (1 - diet)
    out.append(("S5 decode diet", sc(T), list(T)))
    print("==", label)
    for name, s, t in out:
        print(f"  {name:28s} {s:.3f}  " + " ".join(f"{n} {x:.1f}" for n, x in zip(names, t)))
