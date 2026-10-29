# Puzzle 8 empirical check: kappa and actual fp32 error of S_ss+2S_sn+S_nn vs fp64. CPU only.
import numpy as np
rng = np.random.default_rng(0)
D = 8192
def coeffs(w):
    b = 1/(1+np.exp(-w)); a = np.sqrt(np.maximum((1/(1+np.exp(w)))*(1+b), 1e-3)); return a, b
def stream(outliers):
    mean_dir = rng.standard_normal(D); mean_dir /= np.sqrt((mean_dir**2).mean())
    basis = rng.standard_normal((4, D))
    s = 0.7*mean_dir + 0.3*(rng.standard_normal(4) @ basis)/2 + 0.5*rng.standard_normal(D)
    s /= np.sqrt((s**2).mean())
    if outliers: idx = rng.choice(D, D//100, replace=False); s[idx] *= 10
    return s
def errs(a, b, s, n):
    t = [(a*a*s*s), (a*b*s*n), (b*b*n*n)]
    exact = sum(x.sum() for x in [t[0], 2*t[1], t[2]])  # fp64
    t32 = [x.astype(np.float32) for x in t]
    seq = [np.add.accumulate(x, dtype=np.float32)[-1] for x in t32]
    tree = [np.sum(x, dtype=np.float32) for x in t32]  # numpy pairwise
    def comb(v): return np.float32(v[0]) + np.float32(2)*np.float32(v[1]) + np.float32(v[2])
    A, B, C = t[0].sum(), t[1].sum(), t[2].sum()
    kappa = (A + 2*abs(B) + C)/exact
    kabs = (A + 2*np.abs(t[1]).sum() + C)/exact
    rel = lambda v: abs(float(comb(v)) - exact)/exact
    rho = lambda v: abs(np.sqrt(float(comb(v))/D + 1e-5)/np.sqrt(exact/D + 1e-5) - 1)
    return kappa, kabs, rel(seq), rel(tree), rho(seq), rho(tree)
w = rng.standard_normal(D); a, b = coeffs(w)
print("E[beta^2] MC (1e7 draws):", np.mean((1/(1+np.exp(-rng.standard_normal(10_000_000))))**2))
print("case | kappa | kappa_abs | rel err seq | rel err tree | rho err seq | rho err tree")
for name, outl in [("typical", False), ("outliers", True)]:
    for trial in range(3):
        s = stream(outl); n = rng.standard_normal(D); n /= np.sqrt((n**2).mean())
        print(name, trial, *["%.3g" % x for x in errs(a, b, s, n)])
# aligned/anti-aligned n (n inherits +/- s direction)
for sign in (+1, -1):
    s = stream(False); n = sign*s + 0.3*rng.standard_normal(D); n /= np.sqrt((n**2).mean())
    print("n=%+d*s+noise" % sign, *["%.3g" % x for x in errs(a, b, s, n)])
# adversarial cancellation: n chosen so s1 = a*s + b*n shrinks to frac of its parts
for frac in (1e-1, 1e-2, 1e-3, 1e-4):
    s = stream(False); r = rng.standard_normal(D)
    n = (-a*s + frac*r)/b; n /= np.sqrt((n**2).mean())
    print("cancel %.0e" % frac, *["%.3g" % x for x in errs(a, b, s, n)])
print("# fixed adversarial cancellation: n unit RMS, s = (-b*n + frac*r)/a so s1 = frac*r exactly")
for frac in (1e-1, 1e-2, 1e-3, 3e-4, 1e-4):
    for trial in range(2):
        n = rng.standard_normal(D); n /= np.sqrt((n**2).mean()); r = rng.standard_normal(D)
        s = (-b*n + frac*r)/a
        print("cancel2 %.0e" % frac, trial, *["%.3g" % x for x in errs(a, b, s, n)])
