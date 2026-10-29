#!/usr/bin/env python3
"""Aggregations on top of idle_budget.py: tier ladder, per-boundary-type prices, partitions, score mapping, np2b sanity check.
python3 -I agg.py  -> prints the numbers used in idle_budget_sonnet.md"""
import json, os, sys, statistics
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import idle_budget as ib

TAG = "stack8b"
D = json.load(open(os.path.join(HERE, "idle_budget_data.json")))
SH = D[TAG]["shapes"]; BR = D[TAG]["boundaries"]
SHAPES = ib.SHAPES; W = ib.W; TS = ib.T_SYNC
BASE = ib.JY            # judge 'yours' (mean of the two board-file runs), us


def vec(f):
    return [f(i) for i in range(12)]


def sum_edges(i, pred=lambda b: True, key="V"):
    return sum(b[key] for b in BR[i] if pred(b))


def gain(save):
    return 100 * ib.score_gain(save, BASE)


# ---- tier ladder per shape
def ladder(i):
    sr, br = SH[i], BR[i]
    ks = sr["kernels"]
    fc = sum(k["floor_c"] for k in ks)
    glue_floor = sum(k["floor_c"] for k in ks if k["role"] in ("b1", "route", "b2"))
    V = sum(b["V"] for b in br)
    t2 = sum(b["rest"] for b in br if b["cls"] in ("attn", "moe"))
    t3 = sum(b["rest"] for b in br if b["cls"] == "gemm")
    resid = sum(b["rest"] for b in br if b["cls"] == "glue")
    xq = ks[0]["X"]
    return dict(span=sr["span"], floor_c=fc, floor_a=sum(k["floor_a"] for k in ks), glue_floor=glue_floor, V=V, t2=t2, t3=t3, resid=resid, xq=xq)


def edge_key(b):
    return (b["prod"], b["cons"])


GLUE = ("b1", "route", "b2")


def price_partition(i, fused, tsync=0.0, glue_mode='node'):
    """tier-1 price of a partition (set of fused (prod,cons) edges) for shape i; glue nodes: both edges fused -> node removal V (zero-cost chain),
    one edge fused -> Pl (launch part only, chain stays), none -> 0.  Minus tsync per fused edge."""
    br = BR[i]
    tot = 0.0
    nf = 0
    by_cons = {b["cons"]: b for b in br}
    by_prod = {b["prod"]: b for b in br}
    for b in br:
        e = (b["prod"], b["cons"])
        if e in fused:
            nf += 1
        if b["cls"] == "glue":
            fin = e in fused
            nxt = by_prod.get(b["cons"])
            fout = nxt is not None and (nxt["prod"], nxt["cons"]) in fused
            if fin and (fout or nxt is None) and glue_mode == 'node':
                tot += b["V"]
            elif fin or fout:
                tot += b["Pl"]
        else:
            if e in fused:
                tot += b["V"]
    return tot - tsync * nf, nf


def partitions(i):
    """fused-edge sets for the three example partitions"""
    br = BR[i]
    roles = [SH[i]["kernels"][j]["role"] for j in range(len(SH[i]["kernels"]))]
    pos = {r: j for j, r in enumerate(roles)}
    def group_fused(groups):
        s = set()
        for g in groups:
            for a, b in zip(g, g[1:]):
                s.add((a, b))
        return s
    allr = roles
    out = {}
    first = [r for r in allr if r in ("qkv", "attn")]
    rest = [r for r in allr if r not in ("qkv", "attn")]
    out["P1 [qkv,attn]|[o..b2]"] = group_fused([first, rest])
    pre = [r for r in allr if pos[r] < pos["moe"]]
    post = [r for r in allr if pos[r] > pos["moe"]]
    out["P2 [qkv..route]|[moe]|[un,b2]"] = group_fused([pre, post])
    out["P3 one kernel"] = group_fused([allr])
    return out


if __name__ == "__main__":
    print("--- ladder (stack8b) us")
    for i in range(12):
        L = ladder(i)
        print(f"{SHAPES[i]:5s} span {L['span']:7.2f} floorC {L['floor_c']:7.2f} qkvX {L['xq']:5.2f} V {L['V']:5.2f} t2 {L['t2']:6.2f} t3 {L['t3']:5.2f} resid {L['resid']:4.2f} "
              f"| V% {100*L['V']/L['span']:4.1f} t2% {100*L['t2']/L['span']:4.1f}")
    V = vec(lambda i: ladder(i)["V"]); t2 = vec(lambda i: ladder(i)["t2"]); t3 = vec(lambda i: ladder(i)["t3"])
    print("score T1", gain(V), "half", gain([v / 2 for v in V]))
    print("score T1+T2", gain([a + b for a, b in zip(V, t2)]), "half", gain([(a + b) / 2 for a, b in zip(V, t2)]))
    print("score T1+T2+T3", gain([a + b + c for a, b, c in zip(V, t2, t3)]))
    # asym lost
    La = vec(lambda i: SH[i]["span"] - ladder(i)["floor_a"]); print("score all above asym floors", gain(La))
    # net of syncs, all edges (one kernel)
    net_all = vec(lambda i: sum(b["V"] - TS for b in BR[i])); print("net all edges", [round(x, 1) for x in net_all], gain(net_all))
    net_sel = vec(lambda i: sum(max(0, b["V"] - TS) for b in BR[i])); print("net selective", [round(x, 1) for x in net_sel], gain(net_sel))
    for name in partitions(0):
        g = vec(lambda i: price_partition(i, partitions(i)[name])[0])
        n = vec(lambda i: price_partition(i, partitions(i)[name], TS)[0])
        n2 = vec(lambda i: price_partition(i, partitions(i)[name], 2.0)[0])
        n6 = vec(lambda i: price_partition(i, partitions(i)[name], 6.0)[0])
        print(name, "gross", round(gain(g), 2), "net0.9", round(gain(n), 2), "net2", round(gain(n2), 2), "net6", round(gain(n6), 2), [round(x, 1) for x in g])
    # per boundary type
    keys = {}
    for i in range(12):
        for b in BR[i]:
            keys.setdefault(edge_key(b), [None] * 12)[i] = b["V"]
    for k, v in keys.items():
        s = [x or 0 for x in v]
        print(k, [None if x is None else round(x, 1) for x in v], "score %.2f" % gain(s))
    # np2b sanity: all three glue removed on np2b spans
    np_spans = [83.3, 89.0, 138.8, 230.1, 176.9, 319.8, 104.7, 105.3, 252.1, 337.6, 322.6, 487.1]
    rem = {"b1": ((2.85, 9.4)), "route": ((3.95, 6.2)), "b2": ((4.4, 7.15))}
    for role, (a, b) in rem.items():
        sv = [a if ib.TENSOR_TFLOPS and i < 8 else b for i in range(12)]
        print("np2b-model", role, "exact", round(100 * ib.score_gain(sv, np_spans), 2), "np2b approx",
              round(100 * sum(W[i] / 372 * __import__("math").log(np_spans[i] / (np_spans[i] - sv[i])) for i in range(12)), 2))
    sv = [11.2 if i < 8 else 22.75 for i in range(12)]
    print("np2b-model all three exact", round(100 * ib.score_gain(sv, np_spans), 2), "(np2b measured +9.42)")
