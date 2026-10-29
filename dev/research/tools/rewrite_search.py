#!/usr/bin/env python3
"""rewrite_search.py: mechanical search for exact "move a scalar" rewrites in each problem's reference graph. CPU only.

What it does (and nothing more):
  1. Each problem's reference forward pass is written below as a small graph (mm, rms, silu, softmax, add, gather,
     pair-sum, ...), at reduced widths by default (--full for real widths, needs ~7 GB RAM, ~20 s).
  2. Every per-row or constant SCALAR multiply in the graph is a candidate: the 1/rho inside each RMSNorm, the 1/l
     inside each softmax, NVFP4 global scales, k/v scales, top-k weights, top-k renormalisation, constant factors.
  3. For each candidate it removes the multiply and walks forward with four rules:
       pass     the scalar commutes with mm, per-column scales, constant scales, elementwise products, rope, gather,
                and with a pair-sum if it is the same for all pairs of a token;
       absorb   an RMSNorm eats it: rms(c*x, eps) = rms(x, eps/c^2)  (the multiply disappears, eps becomes per-row);
       block    softmax / silu / sigmoid / a residual add / an output need it applied first (it is re-applied there);
       distribute  a per-pair scalar hits a pair-sum: sum_e c_e*(y_e @ W) = (sum_e c_e*y_e) @ W, so it can still
                move past the row-wise linear ops after the sum if those ops run on pair rows instead of token rows.
  4. It then EXECUTES the rewritten graph: fp64 (must equal the reference to ~1e-12) and a kernel-like simulation
     (fp32 math, bf16 / fp8 rounding where the kernels store), and compares rel L2 / worst-row error with the
     unmodified graph under the same simulation, against the judge's tolerance for that output.
  5. Ranks the candidates that pass: "unblocks a GEMM" (a data-dependent row reduction no longer has to finish
     before a GEMM starts) > "deletes a pass" > "saves multiplies".

It does not know cost models, register pressure, or whether a kernel already does it beyond the hand-written `known`
notes (grep of the current candidates on 2026-10-29). It does not invent new op types; it only moves scalars.

  .venv/bin/python dev/research/tools/rewrite_search.py                    # all problems, reduced widths
  .venv/bin/python dev/research/tools/rewrite_search.py decode --full      # one problem, real widths
"""
import argparse, math, sys
import numpy as np

PASS_OPS = {"mm", "emm", "colscale", "smul", "rope", "gather", "mul", "rowscale"}
ROWLIN = {"mm", "colscale", "smul"}           # row-wise linear ops that can run on pair rows (distribution)
BLOCK_OPS = {"softmax", "silu", "sigmoid", "add", "addvec", "out", "pickval", "invsum"}


def bf16(a):
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    r = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16) & 0xFFFFFFFF
    return r.astype(np.uint32).view(np.float32)


def fp8(a):
    import torch
    return torch.from_numpy(np.asarray(a, dtype=np.float32)).to(torch.float8_e4m3fn).float().numpy()


class N:
    def __init__(self, name, op, ins=(), **kw):
        self.name, self.op, self.ins, self.kw = name, op, list(ins), kw


class Graph:
    def __init__(self, name, tols):
        self.name, self.nodes, self.tols = name, [], tols
    def add(self, *a, **kw):
        n = N(*a, **kw); self.nodes.append(n); return n.name
    def node(self, name):
        return next(n for n in self.nodes if n.name == name)
    def consumers(self, name):
        return [(n, i) for n in self.nodes for i, s in enumerate(n.ins) if s == name]
    def dom(self, name):            # 'tok' or 'pair' rows
        n = self.node(name)
        if n.op == "gather": return "pair"
        if n.op in ("pairsum", "invsum"): return "tok"
        if n.op == "pickval": return "pair"
        if n.op in ("input", "weight"): return n.kw.get("dom", "tok")
        return self.dom(n.ins[0])


# ------------------------------------------------------------------ evaluation
def evaluate(g, data, sim, mod=None):
    """sim=False: fp64 exact math. sim=True: fp32 math, rounding at `store` points. mod: a rewrite (see apply)."""
    mod = mod or {}
    dt = np.float32 if sim else np.float64
    V = {}
    def rnd(n, x):
        st = n.kw.get("store")
        if sim and st == "bf16": return bf16(x)
        if sim and st == "fp8": return fp8(x)
        return x
    for n in g.nodes:
        ins = [V[s] for s in n.ins]
        for (slot, cmap, ps) in mod.get("pre", {}).get(n.name, []):
            x = ins[slot] * np.asarray(cmap(V["__c__"]), dtype=dt)
            if ps is not None:              # distribution: sum the pair rows into token rows here
                idx, nt = ps; y = np.zeros((nt,) + x.shape[1:], dt); np.add.at(y, idx, x); x = y
            ins[slot] = x
        o, k = n.op, n.kw
        drop = mod.get("drop") == n.name
        if o in ("input", "weight"):
            x = data[n.name].astype(dt)
            if sim and k.get("store") == "bf16": x = bf16(x)
            V[n.name] = x; continue
        if o == "mm": y = ins[0] @ ins[1]
        elif o == "emm":
            W, e = ins[1], data[k["eidx"]]
            y = np.stack([ins[0][r] @ W[e[r]] for r in range(len(e))]).astype(dt)
        elif o == "colscale": y = ins[0] * ins[1]
        elif o == "addvec": y = ins[0] + ins[1]
        elif o == "smul":
            y = ins[0] if drop else ins[0] * dt(k["k"])
            if drop: V["__c__"] = np.asarray(k["k"], dt)
        elif o == "rowscale":
            c = ins[1] if "cidx" not in k else ins[1][data[k["cidx"]]]
            y = ins[0] if drop else ins[0] * c
            if drop: V["__c__"] = ins[1]
        elif o == "rms":
            eps = k["eps"] * np.ones((ins[0].shape[0], 1), dt)
            if n.name in mod.get("eps_div", {}): eps = eps / np.asarray(mod["eps_div"][n.name](V["__c__"]), dtype=dt) ** 2
            c = 1.0 / np.sqrt(np.mean(ins[0] * ins[0], axis=-1, keepdims=True, dtype=dt) + eps)
            y = ins[0] if drop else ins[0] * c
            if drop: V["__c__"] = c
        elif o == "softmax":
            e = np.exp(ins[0] - ins[0].max(-1, keepdims=True))
            y = e if drop else e / e.sum(-1, keepdims=True)
            if drop: V["__c__"] = 1 / e.sum(-1, keepdims=True)
        elif o == "silu": y = ins[0] / (1 + np.exp(-ins[0]))
        elif o == "sigmoid": y = 1 / (1 + np.exp(-ins[0]))
        elif o == "mul": y = ins[0] * ins[1]
        elif o == "add": y = ins[0] + ins[1]
        elif o == "gather": y = ins[0][data[k["idx"]]]
        elif o == "pairsum":
            if mod.get("skip_sum") == n.name: y = ins[0]
            else:
                y = np.zeros((k["ntok"],) + ins[0].shape[1:], dt); np.add.at(y, data[k["idx"]], ins[0])
        elif o == "pickval": y = ins[0][data[k["tok"]], data[k["exp"]]][:, None]
        elif o == "invsum": y = 1.0 / (ins[0][np.arange(ins[0].shape[0])[:, None], data[k["picks"]]].sum(-1, keepdims=True) + k["eps"])
        elif o == "out": y = ins[0]
        else: raise ValueError(o)
        V[n.name] = rnd(n, y.astype(dt))
    return V


# ------------------------------------------------------------------ the walk
def walk(g, src):
    """Outcomes: (kind, node, slot, path, chain). kind in absorb / block / distribute."""
    n0 = g.node(src)
    origin = "const" if n0.op == "smul" else ("tok" if (n0.op == "rowscale" and "cidx" in n0.kw) else g.dom(src))
    out = []
    def go(name, path, chain, dist):
        for (c, slot) in g.consumers(name):
            if c.op == "rowscale" and slot == 1:
                continue
            p = path + [c.name]
            if dist is not None:                      # inside a distribution after a pair-sum
                if c.op in ROWLIN and slot == 0: go(c.name, p, chain + [c.name], dist)
                else: out.append(("distribute", c.name, slot, p, (dist, chain)))
                continue
            if c.op == "pairsum":
                if origin == "pair": go(c.name, p, [], c.name)
                else: go(c.name, p, chain, None)
            elif c.op == "rms" and slot == 0: out.append(("absorb", c.name, slot, p, None))
            elif c.op in PASS_OPS: go(c.name, p, chain, None)
            else: out.append(("block", c.name, slot, p, None))
    go(src, [src], [], None)
    return origin, out


def build_mod(g, src, outcomes, data):
    """The scalar is recomputed inside each run (V["__c__"], set when the dropped node runs): a mapper per use site."""
    n0 = g.node(src)
    dom = "const" if n0.op == "smul" else ("tok" if (n0.op == "rowscale" and "cidx" in n0.kw) else g.dom(src))
    def cfor(d):
        if dom == "const" or d == dom: return lambda c: c
        if dom == "tok" and d == "pair":
            idx = data[next(n.kw["idx"] for n in g.nodes if n.op == "gather")]
            return lambda c: c[idx]
        raise ValueError(f"scalar of {src} from {dom} rows needed on {d} rows")
    mod = {"drop": src, "pre": {}, "eps_div": {}}
    for kind, node, slot, path, extra in outcomes:
        if kind == "absorb":
            mod["eps_div"][node] = cfor(g.dom(g.node(node).ins[0]))
        elif kind == "block":
            mod["pre"].setdefault(node, []).append((slot, cfor(g.dom(g.node(node).ins[slot])), None))
        else:
            psum, chain = extra
            pn = g.node(psum)
            mod["skip_sum"] = psum
            mod["pre"].setdefault(node, []).append((slot, cfor("pair"), (data[pn.kw["idx"]], pn.kw["ntok"])))
    return mod


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    tot = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)
    rn = np.linalg.norm(b.reshape(-1, b.shape[-1]), axis=-1); rd = np.linalg.norm((a - b).reshape(-1, b.shape[-1]), axis=-1)
    return tot, float(np.max(rd / np.maximum(rn, 0.1 * rn.mean())))


def classify(g, src, outcomes):
    n0 = g.node(src)
    data_dep = n0.op in ("rms", "softmax")
    gemms = sorted({p for _, _, _, path, _ in outcomes for p in path[1:] if g.node(p).op in ("mm", "emm")})
    kinds = {k for k, *_ in outcomes}
    trivial = all((k == "block" and len(p) == 2) or (k == "distribute" and not ex[1]) for k, _, _, p, ex in outcomes)
    if kinds == {"absorb"}: verdict = "DROP"
    elif trivial: verdict = "STAYS"
    else: verdict = "DEFER"
    if verdict == "STAYS": value = 0
    elif data_dep and gemms: value = 3
    elif "distribute" in kinds and any(ex[1] for k, _, _, _, ex in outcomes if k == "distribute"): value = 2
    elif verdict == "DROP": value = 1
    else: value = 0
    return verdict, gemms, value


VALUE = {0: "nothing to gain (moves a multiply past elementwise ops only)", 1: "saves multiplies only", 2: "deletes a pass (distribution)",
         3: "unblocks GEMM(s): the row reduction no longer gates them"}


def run(g, data, out=print):
    out(f"\n=== {g.name} ===")
    ref64 = evaluate(g, data, False)
    base = evaluate(g, data, True)
    outs = [n.name for n in g.nodes if n.op == "out"]
    srcs = [n.name for n in g.nodes if n.op in ("rms", "softmax") or (n.op == "rowscale") or (n.op == "smul" and n.kw.get("src"))]
    rows = []
    for s in srcs:
        origin, oc = walk(g, s)
        verdict, gemms, value = classify(g, s, oc)
        if verdict == "STAYS":
            rows.append((s, verdict, "", value, None, None, g.node(s).kw.get("known", ""))); continue
        mod = build_mod(g, s, oc, data)
        r64 = evaluate(g, data, False, mod)
        exact = max(rel(r64[o], ref64[o])[0] for o in outs)
        rs = evaluate(g, data, True, mod)
        checks = []
        ok = exact < 1e-9
        for o in outs:
            tb, wb = rel(base[o], ref64[o]); tr, wr = rel(rs[o], ref64[o])
            tol = g.tols[o](tb) if callable(g.tols[o]) else g.tols[o]
            okk = tr <= tol and wr <= 5 * tol
            ok &= okk
            checks.append(f"{o}: base {tb:.2e}/{wb:.2e} -> new {tr:.2e}/{wr:.2e} (tol {tol:g}) {'ok' if okk else 'OVER'}")
        where = "; ".join(f"{k} at {nd}" + (f" (after {'+'.join(ex[1]) or 'nothing'}, pair rows)" if k == "distribute" else "")
                          for k, nd, _, _, ex in oc)
        rows.append((s, verdict, where, value if ok else -1, exact, checks, g.node(s).kw.get("known", "")))
    rows.sort(key=lambda r: -r[3])
    for s, verdict, where, value, exact, checks, known in rows:
        tag = "FAILS NUMERICS" if value == -1 else VALUE[value]
        out(f"- [{verdict}] scalar of `{s}` ({g.node(s).op}) -> {where or 'must apply where it is'}")
        if exact is not None:
            out(f"    fp64 vs reference: {exact:.1e} | value: {tag}")
            for c in checks: out(f"    {c}")
        if known: out(f"    known: {known}")
    return rows


# ------------------------------------------------------------------ problem graphs
def rnd_bf(rng, shape, std):
    return bf16(rng.normal(0, std, shape)).astype(np.float64)


def decode_graph(full, seed=0, T=8):
    rng = np.random.default_rng(seed)
    H, D, E, LOC, K = (8192, 4096, 256, 2, 8) if full else (2048, 1024, 32, 4, 8)
    if full: T = 4
    g = Graph("decode_layer / prefill_layer (attention output -> next layer input)",
              {"scores": 1e-3, "s2": 0.03, "hidden": 0.03})
    d = {}
    def W(name, shape, std, dom="tok", store="bf16"):
        d[name] = rnd_bf(rng, shape, std); g.add(name, "weight", dom=dom, store=store)
    def gate(w):
        w = w / 0.3; b = 1 / (1 + np.exp(-w)); a = np.sqrt(np.maximum((1 / (1 + np.exp(w))) * (1 + b), 1e-3)); return a, b
    d["s"] = rng.normal(0, 20, (T, H)); g.add("s", "input", store=None)
    d["a"] = rnd_bf(rng, (T, H), 1.0); g.add("a", "input", store="bf16")
    a1, b1 = gate(rnd_bf(rng, (H,), 0.3)); a2, b2 = gate(rnd_bf(rng, (H,), 0.3))
    for k_, v in (("al1", a1), ("be1", b1), ("al2", a2), ("be2", b2)):
        d[k_] = v; g.add(k_, "weight", store=None)
    for k_, n_ in (("w_ffn", H), ("w_pe", D), ("w_post", D), ("w_pf", H), ("w_next", H)):
        d[k_] = 1 + rnd_bf(rng, (n_,), 0.1); g.add(k_, "weight", store=None)
    W("P", (H, D), 1 / math.sqrt(H)); W("U", (D, H), 1 / math.sqrt(D))
    d["R"] = rng.normal(0, 0.03, (H, E)); g.add("R", "weight", store=None)
    d["bias"] = rng.normal(0, 0.01, (E,)); g.add("bias", "weight", store=None)
    gs13 = 3e-5 * np.exp(rng.normal(size=LOC)); gs2 = 3e-5 * np.exp(rng.normal(size=LOC))
    d["Wg"] = np.stack([rnd_bf(rng, (D, D), 1 / math.sqrt(D) / gs13[e]) for e in range(LOC)]); g.add("Wg", "weight", store=None)
    d["Wu"] = np.stack([rnd_bf(rng, (D, D), 1 / math.sqrt(D) / gs13[e]) for e in range(LOC)]); g.add("Wu", "weight", store=None)
    d["W2"] = np.stack([rnd_bf(rng, (D, D), 1 / math.sqrt(D) / gs2[e]) for e in range(LOC)]); g.add("W2", "weight", store=None)
    # residual 1 and the FFN input
    g.add("a_n", "rms", ["a"], eps=1e-8, known="blocked by the residual add; the O1 three-sum trick (E19) handles it: o1b/o1c")
    g.add("a_s", "colscale", ["a_n", "be1"]); g.add("s_s", "colscale", ["s", "al1"])
    g.add("s1", "add", ["s_s", "a_s"])
    g.add("h0", "rms", ["s1"], eps=1e-5, known="A1/R1b/O1 (29p): implemented in o1_nobarrier/cand_o1b|c (k1 = 1/rho(s1) in the pooler/router epilogue); GPU verdict pending per stack/HANDOFF.md")
    g.add("h", "colscale", ["h0", "w_ffn"], store="bf16")
    g.add("z", "mm", ["h", "R"]); g.add("zs", "smul", ["z"], k=0.17678, src=True, known="constant; folding it into the fp32 router weights is lossy (not a power of 2)")
    g.add("sc", "sigmoid", ["zs"]); g.add("scb", "addvec", ["sc", "bias"]); g.add("scores", "out", ["scb"])
    # routing: picks fixed from the fp64 reference (the graph is static); local experts 0..LOC-1
    g.add("p", "mm", ["h", "P"], store="bf16")
    g.add("x0", "rms", ["p"], eps=1e-5, known="A2: shipped in v2bw4 (frs[] per-token rstd applied in the W13 epilogue)")
    g.add("x", "colscale", ["x0", "w_pe"], store="bf16")
    g.add("xg", "gather", ["x"], idx="ptok")
    g.add("g0", "emm", ["xg", "Wg"], eidx="pexp"); g.add("u0", "emm", ["xg", "Wu"], eidx="pexp")
    g.add("g1", "rowscale", ["g0", "gs13p"], known="gsA applied in the W13 epilogue; gate half cannot move (silu), up half could be dropped (no gain: same multiply)")
    g.add("u1", "rowscale", ["u0", "gs13p"], known="same multiply as the gate half")
    g.add("gsil", "silu", ["g1"]); g.add("inter", "mul", ["gsil", "u1"], store="bf16")
    g.add("y0", "emm", ["inter", "W2"], eidx="pexp")
    g.add("y1", "rowscale", ["y0", "gs2p"], known="gsB*TWO62 applied per accumulator in the W2 epilogue; dropping it is new (E7) but saves one FMUL per element")
    g.add("yw", "colscale", ["y1", "w_post"])
    g.add("yn", "rms", ["yw"], eps=1e-8, known="deferred post-norm (ybuf + ss, final combine pass after the MoE grid barrier); moving it past the unpooler is new (E9)")
    g.add("yt", "rowscale", ["yn", "pw"], known="top-k weight; folded into the combine today")
    g.add("yt2", "rowscale", ["yt", "pinv"], cidx="ptok", known="top-k renorm wts = sc/(sum+1e-15) computed per token (cand_v2bw4 l.10359); dropping it is new (E8), saves one divide per pair")
    g.add("m", "pairsum", ["yt2"], idx="ptok", ntok=T, store="bf16")
    g.add("f", "mm", ["m", "U"]); g.add("fw", "colscale", ["f", "w_pf"])
    g.add("fn", "rms", ["fw"], eps=1e-8, known="blocked by the residual add (same as rho(a))")
    g.add("f_s", "colscale", ["fn", "be2"]); g.add("s1_s", "colscale", ["s1", "al2"])
    g.add("s2v", "add", ["s1_s", "f_s"]); g.add("s2", "out", ["s2v"])
    g.add("hn", "rms", ["s2v"], eps=1e-5, known="the layer output itself")
    g.add("hid", "colscale", ["hn", "w_next"], store="bf16"); g.add("hidden", "out", ["hid"])
    # routing data from an fp64 pre-run of the router part
    hh = d["s1"] = None
    s1 = a1 * d["s"] + b1 * d["a"] / np.sqrt(np.mean(d["a"] ** 2, -1, keepdims=True) + 1e-8)
    h = s1 / np.sqrt(np.mean(s1 ** 2, -1, keepdims=True) + 1e-5) * d["w_ffn"]
    sc = 1 / (1 + np.exp(-0.17678 * (h @ d["R"]))); picks = np.argsort(-(sc + d["bias"]), -1)[:, :K]
    # make LOC of the experts "local": ensure every token has at least one local pair, like EP=8 at real sizes
    loc = list(range(LOC))
    for t in range(T):
        if not np.isin(picks[t], loc).any(): picks[t, -1] = loc[t % LOC]
    pt, pe = np.nonzero(np.isin(picks, loc))
    d["ptok"], d["pexp"] = pt, picks[pt, pe]
    d["picks"] = picks
    g.nodes.insert([n.name for n in g.nodes].index("p"), N("pinv", "invsum", ["sc"], picks="picks", eps=1e-15))
    g.nodes.insert([n.name for n in g.nodes].index("p"), N("pw", "pickval", ["sc"], tok="ptok", exp="pexp"))
    d["gs13p"], d["gs2p"] = gs13[d["pexp"]][:, None], gs2[d["pexp"]][:, None]
    g.nodes.insert(0, N("gs13p", "weight", dom="pair", store=None)); g.nodes.insert(0, N("gs2p", "weight", dom="pair", store=None))
    del d["s1"]
    return g, d


def moe_graph(full, seed=1, T=8):
    rng = np.random.default_rng(seed)
    D, LOC, K = (4096, 2, 8) if full else (1024, 4, 8)
    g = Graph("moe_w4a16 (standalone, top-k ids and weights are inputs)", {"out": 0.015})
    d = {}
    d["x"] = rnd_bf(rng, (T, D), 1.0); g.add("x", "input", store="bf16")
    gs13 = 3e-5 * np.exp(rng.normal(size=LOC)); gs2 = 3e-5 * np.exp(rng.normal(size=LOC))
    for nm, gs in (("Wg", gs13), ("Wu", gs13), ("W2", gs2)):
        d[nm] = np.stack([rnd_bf(rng, (D, D), 1 / math.sqrt(D) / gs[e]) for e in range(LOC)]); g.add(nm, "weight", store=None)
    d["w_post"] = 1 + rnd_bf(rng, (D,), 0.1); g.add("w_post", "weight", store=None)
    pt = np.repeat(np.arange(T), 2); pe = rng.integers(0, LOC, len(pt))
    d["ptok"], d["pexp"] = pt, pe
    d["gs13p"], d["gs2p"] = gs13[pe][:, None], gs2[pe][:, None]
    d["tw"] = rng.uniform(0.02, 0.3, (len(pt), 1))
    for nm in ("gs13p", "gs2p", "tw"): g.add(nm, "weight", dom="pair", store=None)
    g.add("xg", "gather", ["x"], idx="ptok")
    g.add("g0", "emm", ["xg", "Wg"], eidx="pexp"); g.add("u0", "emm", ["xg", "Wu"], eidx="pexp")
    g.add("g1", "rowscale", ["g0", "gs13p"], known="gsA in the W13 epilogue (cand_push_c1b)")
    g.add("u1", "rowscale", ["u0", "gs13p"], known="same multiply as the gate half")
    g.add("gsil", "silu", ["g1"]); g.add("inter", "mul", ["gsil", "u1"], store="bf16")
    g.add("y0", "emm", ["inter", "W2"], eidx="pexp")
    g.add("y1", "rowscale", ["y0", "gs2p"], known="gsB*TWO62 in the W2 epilogue (cand_push_c1b l.1341ff); dropping it is new (E7)")
    g.add("yw", "colscale", ["y1", "w_post"])
    g.add("yn", "rms", ["yw"], eps=1e-8, known="deferred post-norm: ybuf + ss, final combine pass (cand_push_c1b l.3748-3867)")
    g.add("yt", "rowscale", ["yn", "tw"], known="applied in the combine pass")
    g.add("m", "pairsum", ["yt"], idx="ptok", ntok=T, store="bf16"); g.add("out", "out", ["m"])
    return g, d


def attention_graph(full, seed=2, S=4096):
    rng = np.random.default_rng(seed)
    if full: S = 32768
    g = Graph("attention_decode (one token, one KV head group of 8 query heads)", {"out": lambda e8: min(0.15, max(0.03, 2.5 * e8 + 0.015))})   # judge: 2.5x the FP8-Q reference error + 1.5%
    d = {}
    d["q"] = rnd_bf(rng, (8, 64), 1.0); g.add("q", "input", store="bf16")
    base = rng.normal(size=64)
    k = 0.7 * base + rng.normal(size=(S, 64)); d["Kt"] = fp8(k).astype(np.float64).T; g.add("Kt", "weight", store=None)
    d["V"] = fp8(rng.normal(size=(S, 64))).astype(np.float64); g.add("V", "weight", store=None)
    d["gate"] = rnd_bf(rng, (8, 64), 1.0); g.add("gate", "input", store="bf16")
    g.add("qn", "rms", ["q"], eps=1e-5, store="fp8", known="reference rounds rms(q) to FP8 before x5.473; deferring the 1/rho past the FP8 rounding changes what is rounded (range!)")
    g.add("qs", "smul", ["qn"], k=5.473, src=True, known="folded into scale_log2 (v2bw4 l.865)")
    g.add("lg", "mm", ["qs", "Kt"])
    g.add("lk", "smul", ["lg"], k=0.37, src=True, known="k_scale folded into the score scale (sm_scale*256*KS*log2e, l.13218)")
    g.add("ls", "smul", ["lk"], k=0.125, src=True, known="sm_scale, folded with log2e into one exp2 scale")
    g.add("P", "softmax", ["ls"], known="kernel: inv = v_scale/l, one multiply per output (yield128_lab l.1719)")
    g.add("o", "mm", ["P", "V"])
    g.add("ov", "smul", ["o"], k=0.8, src=True, known="already merged with 1/l into one multiply (inv = vscale/lsum)")
    g.add("on", "rms", ["ov"], eps=1e-5, known="output norm")
    g.add("gs", "sigmoid", ["gate"]); g.add("og", "mul", ["on", "gs"], store="bf16"); g.add("out", "out", ["og"])
    return g, d


def bf16proj_graph(full, seed=3):
    rng = np.random.default_rng(seed)
    g = Graph("bf16_proj (out = x @ W^T)", {"out": 0.01}); d = {}
    d["x"] = rnd_bf(rng, (8, 1024), 1.0); g.add("x", "input", store="bf16")
    d["W"] = rnd_bf(rng, (1024, 512), 1 / 32); g.add("W", "weight", store="bf16")
    g.add("y", "mm", ["x", "W"], store="bf16"); g.add("out", "out", ["y"])
    return g, d


PROBLEMS = {"bf16_proj": bf16proj_graph, "attention": attention_graph, "moe": moe_graph, "decode": decode_graph}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problems", nargs="*", default=list(PROBLEMS))
    ap.add_argument("--full", action="store_true", help="real widths (slow, ~7 GB RAM, ~20 s)")
    a = ap.parse_args()
    allrows = []
    for p in a.problems:
        g, d = PROBLEMS[p](a.full)
        rows = run(g, d)
        if not rows: print("  no scalar multiplies in this graph: nothing to move (a plain GEMM).")
        allrows += [(p,) + r for r in rows]
    print("\n(attention tol = the judge's bound: 2.5 x the FP8-Q reference error (= base) + 1.5%, in [3%, 15%])")
    print("\n=== ranking (passing candidates that move something) ===")
    for p, s, verdict, where, value, exact, checks, known in sorted(allrows, key=lambda r: -r[4]):
        if value > 0:
            print(f"  {VALUE[value]:<58} {p:<10} {s:<6} [{verdict}] -> {where}")
    bad = [(p, s) for p, s, _, _, v, *_ in allrows if v == -1]
    print("  failing numerics:", bad if bad else "none")


if __name__ == "__main__":
    main()
