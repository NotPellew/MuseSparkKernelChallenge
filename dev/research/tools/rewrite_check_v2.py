#!/usr/bin/env python3
"""rewrite_check_v2.py: is `lhs` == `rhs`? Checked three ways, CPU only. (v2 of rewrite_check.py, 2026-10-29w)

v2 adds: softmax(x), lse(x) (logsumexp), rowmax(x) (last axis, keepdims), log, rope(x, pos) (interleaved GPT-J
pairs, theta 500000, rotary over the whole last axis), bf(x) (explicit round to bf16), fp8(x) (round to E4M3),
tensor dist "e2m1" (random NVFP4 codes), --sim fp32 (inputs bf16, ops fp32, only bf()/fp8()/st() round) and --json.
st(x) is a storage point: identity in fp64 (b), round to bf16 in (c); bf(x) rounds in both (use it for lossy steps).
--bf16-inputs rounds tensor inputs to bf16 before both (b) and (c) (the problems hand you bf16); tensors named
f32_* stay fp32 everywhere (e.g. the router weights).

  (a) exact:   sympy simplify(lhs - rhs) == 0 (also lhs/rhs == 1). Vectors are symbols; mean/sum/mm pull scalar
               factors out, so scaling identities can be proved. "not proved" means inconclusive, not false.
  (b) float64: random inputs, max normwise relative error |lhs - rhs|_inf / |lhs|_inf over --trials draws.
  (c) bf16:    every input and every op result rounded to bf16 (round-to-nearest-even), reductions and matmul
               accumulate in fp32, like a kernel. Reports rel L2 of each side vs the fp64 truth and vs --tol
               (default 0.03), plus the floor = rel L2 of just rounding the fp64 truth to bf16 once.
               Backend: torch (if importable) else numpy RNE bit-truncation (--backend numpy forces it).

Variables: --var NAME=SPEC, repeatable.
  x=8x4096              random tensor, normal(0, 1)          x=8x4096:normal:0:3  normal(mean 0, std 3)
  w=4096:uniform:0.5:2  random tensor, uniform(lo, hi)        alpha=scalar:0.25:4  random positive scalar in [lo, hi]
  eps=const:1e-6        fixed number (a positive symbol for sympy)
Functions: mean(x), sum(x) (last axis, keepdims), mm(a, b) (matmul), sqrt, rsqrt, exp, tanh, sigmoid, silu,
  rmsnorm(x, eps) = x * rsqrt(mean(x**2) + eps). Use ** for powers.

Example 1: RMSNorm eps/alpha^4 identity (scale x by alpha^2, divide eps by alpha^4):
  .venv/bin/python dev/research/tools/rewrite_check.py \
    --lhs "rmsnorm(alpha**2 * x, eps) * w" --rhs "rmsnorm(x, eps / alpha**4) * w" \
    --var x=8x4096 --var w=4096 --var alpha=scalar:0.25:4 --var eps=const:1e-6
Example 2: SwiGLU alpha factoring (fold alpha out of the up projection into the output):
  .venv/bin/python dev/research/tools/rewrite_check.py \
    --lhs "mm(silu(mm(x, Wg)) * mm(x, alpha * Wu), W2)" --rhs "alpha * mm(silu(mm(x, Wg)) * mm(x, Wu), W2)" \
    --var x=8x512 --var Wg=512x1024:normal:0:0.05 --var Wu=512x1024:normal:0:0.05 --var W2=1024x512:normal:0:0.05 \
    --var alpha=scalar:0.25:4
Exit code 0 if (a) proves it or (b) < 1e-9, and both sides pass (c); else 1.
"""
import argparse, math, sys

FN_NAMES = ("mean", "sum", "mm", "sqrt", "rsqrt", "exp", "tanh", "sigmoid", "silu", "rmsnorm",
            "softmax", "lse", "rowmax", "log", "rope", "bf", "fp8", "st")
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
THETA = 500000.0


def parse_var(s):
    name, spec = s.split("=", 1)
    p = spec.split(":")
    if p[0] == "const":
        return name, dict(kind="const", value=float(p[1]))
    if p[0] == "scalar":
        lo, hi = (float(p[1]), float(p[2])) if len(p) >= 3 else (0.5, 2.0)
        return name, dict(kind="scalar", lo=lo, hi=hi)
    shape = tuple(int(v) for v in p[0].split("x"))
    dist = p[1] if len(p) > 1 else "normal"
    a, b = (float(p[2]), float(p[3])) if len(p) >= 4 else ((0.0, 1.0) if dist == "normal" else (-1.0, 1.0))
    return name, dict(kind="tensor", shape=shape, dist=dist, a=a, b=b)


# ---------------------------------------------------------------- (a) sympy
def check_sympy(lhs, rhs, vars_):
    try:
        import sympy as sp
    except ImportError:
        return "skipped (sympy not installed)"
    syms, vecs = {}, set()
    for n, v in vars_.items():
        if v["kind"] == "tensor":
            syms[n] = sp.Symbol(n, real=True); vecs.add(syms[n])
        else:
            syms[n] = sp.Symbol(n, positive=True)
    VM, VS, MM = sp.Function("MEAN"), sp.Function("SUM"), sp.Function("MATMUL")

    def split(e):
        e = sp.expand_power_base(sp.powsimp(sp.sympify(e), force=True), force=True)
        c, d = e.as_independent(*vecs, as_Add=False)
        return c, d
    ns = dict(syms)
    ns["mean"] = lambda e: (lambda c, d: c * VM(d))(*split(e))
    ns["sum"] = lambda e: (lambda c, d: c * VS(d))(*split(e))
    ns["mm"] = lambda a, b: (lambda ca, da, cb, db: ca * cb * MM(da, db))(*split(a), *split(b))
    ns["sqrt"] = sp.sqrt; ns["rsqrt"] = lambda e: 1 / sp.sqrt(e); ns["exp"] = sp.exp; ns["tanh"] = sp.tanh
    ns["sigmoid"] = lambda e: 1 / (1 + sp.exp(-e)); ns["silu"] = lambda e: e / (1 + sp.exp(-e))
    ns["rmsnorm"] = lambda x, eps: x / sp.sqrt(ns["mean"](x ** 2) + eps)
    ns["log"] = sp.log
    ns["softmax"] = lambda e: sp.Function("SOFTMAX")(e)
    ns["lse"] = lambda e: sp.Function("LSE")(e)
    ns["rowmax"] = lambda e: (lambda c, d: c * sp.Function("ROWMAX")(d))(*split(e))
    ns["rope"] = lambda e, p: (lambda c, d: c * sp.Function("ROPE")(d, p))(*split(e))
    ns["bf"] = lambda e: sp.Function("BF")(e)
    ns["st"] = lambda e: e
    ns["fp8"] = lambda e: sp.Function("FP8")(e)
    try:
        L, R = eval(lhs, {"__builtins__": {}}, ns), eval(rhs, {"__builtins__": {}}, ns)
        # MEAN(x**2) etc. are opaque but positive-ish; give them positive dummies so sqrt can combine
        rep = {f: sp.Symbol(f"_m{i}", positive=True) for i, f in enumerate((L - R).atoms(VM, VS))}
        Ls, Rs = L.xreplace(rep), R.xreplace(rep)
        if sp.simplify(Ls - Rs) == 0 or sp.simplify(sp.powsimp(sp.expand_power_base(Ls / Rs, force=True), force=True)) == 1:
            return "PROVED (simplify(lhs - rhs) == 0, scalars assumed > 0, mean/sum/mm opaque)"
        return "not proved (inconclusive; check the numbers below)"
    except Exception as ex:  # noqa: BLE001
        return f"skipped (sympy could not parse: {ex.__class__.__name__}: {ex})"


# ---------------------------------------------------------------- numeric namespaces
def draw(vars_, rng):
    import numpy as np
    out = {}
    for n, v in vars_.items():
        if v["kind"] == "const":
            out[n] = v["value"]
        elif v["kind"] == "scalar":
            out[n] = float(rng.uniform(v["lo"], v["hi"]))
        elif v["dist"] == "normal":
            out[n] = rng.normal(v["a"], v["b"], v["shape"])
        elif v["dist"] == "e2m1":
            out[n] = rng.choice(np.array(E2M1), v["shape"]) * rng.choice((-1.0, 1.0), v["shape"])
        else:
            out[n] = rng.uniform(v["a"], v["b"], v["shape"])
    return out


def np_ns(np):
    ns = dict(mean=lambda x: np.mean(x, axis=-1, keepdims=True), sum=lambda x: np.sum(x, axis=-1, keepdims=True),
              mm=np.matmul, sqrt=np.sqrt, rsqrt=lambda x: 1 / np.sqrt(x), exp=np.exp, tanh=np.tanh,
              sigmoid=lambda x: 1 / (1 + np.exp(-x)))
    ns["silu"] = lambda x: x * ns["sigmoid"](x)
    ns["rmsnorm"] = lambda x, eps: x * ns["rsqrt"](ns["mean"](x * x) + eps)
    add_common_np(np, ns, np.float64)
    ns["bf"] = lambda x: np.asarray(bf16_round_np(np, x), dtype=np.float64)
    ns["fp8"] = lambda x: fp8_round(np, x)
    ns["st"] = lambda x: x
    return ns


def rope_np(np, x, p):
    x = np.asarray(x, dtype=np.float64); d = x.shape[-1]
    inv = THETA ** (-np.arange(0, d, 2) / d); ang = p * inv
    c, s = np.cos(ang), np.sin(ang); a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x); out[..., 0::2] = a * c - b * s; out[..., 1::2] = a * s + b * c
    return out


def add_common_np(np, ns, dt):
    ns["log"] = np.log
    ns["rowmax"] = lambda x: np.max(x, axis=-1, keepdims=True)
    ns["softmax"] = lambda x: (lambda e: e / np.sum(e, axis=-1, keepdims=True))(np.exp(x - np.max(x, axis=-1, keepdims=True)))
    ns["lse"] = lambda x: (lambda m: m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True)))(np.max(x, axis=-1, keepdims=True))
    ns["rope"] = lambda x, p: rope_np(np, x, p).astype(dt)


def fp8_round(np, x):
    import torch
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(torch.float8_e4m3fn).float().numpy().astype(np.float64)


def bf16_round_np(np, a):
    """fp32 -> bf16 -> fp32, round to nearest even, by bit truncation of the low 16 bits."""
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    out = (r & 0xFFFFFFFF).astype(np.uint32).view(np.float32)
    return np.where(np.isnan(a), a, out)


def make_bf_np(np):
    class BF(np.ndarray):
        def __array_ufunc__(self, ufunc, method, *inputs, **kw):
            args = [np.asarray(i, dtype=np.float32) if isinstance(i, (np.ndarray, float, int)) else i for i in inputs]
            res = getattr(ufunc, method)(*args, **kw)
            return wrap(bf16_round_np(np, res)) if isinstance(res, np.ndarray) or np.isscalar(res) else res

    def wrap(a):
        return np.asarray(a, dtype=np.float32).view(BF)
    f32 = lambda x: np.asarray(x, dtype=np.float32)
    ns = dict(mean=lambda x: wrap(bf16_round_np(np, np.mean(f32(x), axis=-1, keepdims=True, dtype=np.float32))),
              sum=lambda x: wrap(bf16_round_np(np, np.sum(f32(x), axis=-1, keepdims=True, dtype=np.float32))),
              mm=lambda a, b: wrap(bf16_round_np(np, np.matmul(f32(a), f32(b)))),
              sqrt=np.sqrt, rsqrt=lambda x: 1 / np.sqrt(x), exp=np.exp, tanh=np.tanh)
    ns["sigmoid"] = lambda x: 1 / (1 + np.exp(-x))
    ns["silu"] = lambda x: x * ns["sigmoid"](x)
    ns["rmsnorm"] = lambda x, eps: x * ns["rsqrt"](ns["mean"](x * x) + eps)
    conv = lambda v: wrap(bf16_round_np(np, v)) if isinstance(v, np.ndarray) else float(bf16_round_np(np, np.float32(v)))
    return ns, conv


def make_bf_torch(torch, np, sim="bf16"):
    bf = torch.bfloat16 if sim == "bf16" else torch.float32
    ns = dict(mean=lambda x: x.float().mean(-1, keepdim=True).to(bf), sum=lambda x: x.float().sum(-1, keepdim=True).to(bf),
              mm=lambda a, b: torch.matmul(a.float(), b.float()).to(bf),
              sqrt=torch.sqrt, rsqrt=torch.rsqrt, exp=torch.exp, tanh=torch.tanh, sigmoid=torch.sigmoid,
              silu=torch.nn.functional.silu)
    ns["rmsnorm"] = lambda x, eps: x * torch.rsqrt(ns["mean"](x * x) + eps)
    ns["log"] = torch.log
    ns["rowmax"] = lambda x: x.amax(-1, keepdim=True)
    ns["softmax"] = lambda x: x.float().softmax(-1).to(bf)
    ns["lse"] = lambda x: torch.logsumexp(x.float(), -1, keepdim=True).to(bf)
    ns["rope"] = lambda x, p: torch.from_numpy(rope_np(np, x.float().numpy(), p).astype(np.float32)).to(bf)
    ns["bf"] = lambda x: x.to(torch.bfloat16).to(bf)
    ns["st"] = ns["bf"]
    ns["fp8"] = lambda x: x.float().to(torch.float8_e4m3fn).float().to(bf)
    def conv(v, name=""):
        if isinstance(v, np.ndarray):
            t = torch.from_numpy(np.asarray(v, dtype=np.float32))
            return t if (sim == "fp32" and name.startswith("f32_")) else t.to(torch.bfloat16).to(bf)
        return float(torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).float()) if sim == "bf16" else float(v)
    back = lambda t: t.float().numpy().astype(np.float64) if hasattr(t, "float") else np.float64(t)
    return ns, conv, back


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lhs", required=True); ap.add_argument("--rhs", required=True)
    ap.add_argument("--var", action="append", default=[], help="NAME=SPEC, see above")
    ap.add_argument("--trials", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.03, help="bf16 rel-L2 tolerance vs fp64 (default 0.03)")
    ap.add_argument("--backend", choices=("auto", "torch", "numpy"), default="auto")
    ap.add_argument("--sim", choices=("bf16", "fp32"), default="bf16", help="bf16: every op rounds to bf16 (pessimistic);"
                    " fp32: inputs bf16, ops fp32, only bf()/fp8() round (torch backend)")
    ap.add_argument("--json", action="store_true", help="also print one JSON line with the numbers")
    ap.add_argument("--bf16-inputs", action="store_true", help="round tensor inputs (except f32_*) to bf16 for the fp64 truth too")
    a = ap.parse_args()
    try:
        import numpy as np
    except ImportError:
        sys.exit("needs numpy (use the repo venv: .venv/bin/python dev/research/tools/rewrite_check.py ...)")
    vars_ = dict(parse_var(v) for v in a.var)
    print(f"lhs: {a.lhs}\nrhs: {a.rhs}\nvars: " + ", ".join(f"{k}={v}" for k, v in vars_.items()))
    sym = check_sympy(a.lhs, a.rhs, vars_)
    print(f"(a) sympy:   {sym}")

    rng = np.random.default_rng(a.seed)
    G = {"__builtins__": {}}
    ns64 = np_ns(np)
    torch = None
    if a.backend in ("auto", "torch"):
        try:
            import torch  # noqa: F811
        except ImportError:
            if a.backend == "torch":
                sys.exit("torch not importable")
    if torch is not None:
        nsb, conv, back = make_bf_torch(torch, np, a.sim); bname = f"torch {torch.__version__} sim={a.sim}"
    else:
        nsb, conv = make_bf_np(np); back = lambda t: np.asarray(t, dtype=np.float64); bname = "numpy RNE bit-truncation"
    rel = lambda e, t: float(np.linalg.norm((e - t).ravel()) / max(np.linalg.norm(np.asarray(t).ravel()), 1e-300))
    worst64, wl, wr, wlr, floor = 0.0, 0.0, 0.0, 0.0, 0.0
    for _ in range(a.trials):
        v = draw(vars_, rng)
        if a.bf16_inputs:
            v = {k: (np.asarray(bf16_round_np(np, x), dtype=np.float64) if isinstance(x, np.ndarray) and not k.startswith("f32_") else x)
                 for k, x in v.items()}
        L = np.asarray(eval(a.lhs, G, {**ns64, **v}), dtype=np.float64)
        R = np.asarray(eval(a.rhs, G, {**ns64, **v}), dtype=np.float64)
        worst64 = max(worst64, float(np.max(np.abs(L - R)) / max(np.max(np.abs(L)), 1e-300)))
        vb = {k: (conv(x, k) if torch is not None else conv(x)) for k, x in v.items()}
        Lb = back(eval(a.lhs, G, {**nsb, **vb})); Rb = back(eval(a.rhs, G, {**nsb, **vb}))
        wl, wr, wlr = max(wl, rel(Lb, L)), max(wr, rel(Rb, L)), max(wlr, rel(Rb, Lb))
        floor = max(floor, rel(np.asarray(bf16_round_np(np, L), dtype=np.float64), L))
    print(f"(b) float64: max rel err {worst64:.3e} over {a.trials} draws -> {'EQUAL' if worst64 < 1e-9 else 'DIFFERENT'}")
    ok_l, ok_r = wl <= a.tol, wr <= a.tol
    print(f"(c) bf16 ({bname}), worst of {a.trials} draws, rel L2 vs fp64 truth (= lhs in fp64):")
    print(f"      lhs {wl:.3e} {'PASS' if ok_l else 'FAIL'} | rhs {wr:.3e} {'PASS' if ok_r else 'FAIL'} | lhs vs rhs {wlr:.3e} | tol {a.tol}")
    print(f"      floor: rounding the exact answer to bf16 once gives {floor:.3e} (unit roundoff 2^-9 = {2**-9:.2e});"
          f" nothing in bf16 can beat it. rhs/lhs = {wr / max(wl, 1e-300):.2f}x the lhs error.")
    ok = (sym.startswith("PROVED") or worst64 < 1e-9) and ok_l and ok_r
    print("VERDICT:", "OK, exact rewrite and bf16-safe" if ok else "NOT OK, see above")
    if a.json:
        import json
        print("JSON " + json.dumps(dict(sympy=sym, fp64=worst64, lhs=wl, rhs=wr, lhs_vs_rhs=wlr, floor=floor, tol=a.tol, sim=a.sim, ok=bool(ok))))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
