# Grok C48: with s fixed (reference-like) and n free on the unit-RMS sphere, how large can kappa get?
# Minimize ||a s + b n||^2 s.t. sum n^2 = D. KKT: n_c = -a_c b_c s_c/(b_c^2+lam), lam > -min b^2.
import numpy as np
rng = np.random.default_rng(2); D = 8192
def coeffs(w):
    b = 1/(1+np.exp(-w)); a = np.sqrt(np.maximum((1/(1+np.exp(w)))*(1+b), 1e-3)); return a, b
def stream(outl):
    m = rng.standard_normal(D); m /= np.sqrt((m**2).mean()); B = rng.standard_normal((4, D))
    s = 0.7*m + 0.3*(rng.standard_normal(4) @ B)/2 + 0.5*rng.standard_normal(D); s /= np.sqrt((s**2).mean())
    if outl: i = rng.choice(D, D//100, replace=False); s[i] *= 10
    return s
def worst(s, a, b):
    f = lambda lam: (((a*b*s)/(b*b+lam))**2).sum() - D
    lo = -(b*b).min() + 1e-12; hi = 1e3
    for _ in range(200):
        mid = (lo+hi)/2
        if f(mid) > 0: lo = mid
        else: hi = mid
    lam = (lo+hi)/2; n = -(a*b*s)/(b*b+lam)
    p, q = a*s, b*n; N = ((p+q)**2).sum()
    kabs = (p*p + 2*np.abs(p*q) + q*q).sum()/N
    return lam, kabs, N/D
print("case | lambda | kappa_abs=kappa (worst n) | ||s1||^2/D")
for outl in (False, True):
    for tr in range(3):
        w = rng.standard_normal(D); a, b = coeffs(w); s = stream(outl)
        lam, k, m = worst(s, a, b); print("outliers" if outl else "typical", tr, "| %.3f | %.1f | %.3g" % (lam, k, m))
# Grok's toy: s_c^2 = 1
w = rng.standard_normal(D); a, b = coeffs(w); s = np.sign(rng.standard_normal(D))
lam, k, m = worst(s, a, b); print("s_c^2=1 toy | %.3f | %.1f | %.3g" % (lam, k, m))
