# Round-2 Puzzle 8 checks (CPU only). Reuses round-1 o1_kappa.py data model.
import numpy as np
rng = np.random.default_rng(1)
D = 8192
def coeffs(w):
    b = 1/(1+np.exp(-w)); a = np.sqrt(np.maximum((1/(1+np.exp(w)))*(1+b), 1e-3)); return a, b
def stream(outliers):
    m = rng.standard_normal(D); m /= np.sqrt((m**2).mean()); B = rng.standard_normal((4, D))
    s = 0.7*m + 0.3*(rng.standard_normal(4) @ B)/2 + 0.5*rng.standard_normal(D); s /= np.sqrt((s**2).mean())
    if outliers: i = rng.choice(D, D//100, replace=False); s[i] *= 10
    return s
w = rng.standard_normal(D); a, b = coeffs(w)
print("## R5 DeepSeek kappa=(1+t)/(1-t), t=2|Ssn|/(Sss+Snn) when Ssn<0; Sonnet bound kappa_abs<=((A+B)/(A-B))^2")
print("case | Sss | Snn | Ssn | kappa | (1+t)/(1-t) | kappa_abs | A/B | Sonnet bound")
def row(name, s, n):
    p, q = a*s, b*n; Sss, Snn, Ssn = (p*p).sum(), (q*q).sum(), (p*q).sum(); Q = Sss+2*Ssn+Snn
    k = (Sss+2*abs(Ssn)+Snn)/Q; t = 2*abs(Ssn)/(Sss+Snn) if Ssn < 0 else 0.0
    kabs = (Sss+2*np.abs(p*q).sum()+Snn)/Q; A, B = np.sqrt(Sss), np.sqrt(Snn)
    print(name, "| %.0f | %.0f | %.1f | %.4f | %.4f | %.3f | %.2f | %.1f" % (Sss, Snn, Ssn, k, (1+t)/(1-t), kabs, A/B, ((A+B)/(A-B))**2))
for tr in range(3):
    s = stream(False); n = rng.standard_normal(D); n /= np.sqrt((n**2).mean()); row("typical%d" % tr, s, n)
for tr in range(2):
    s = stream(True); n = rng.standard_normal(D); n /= np.sqrt((n**2).mean()); row("outliers%d" % tr, s, n)
s = stream(False); n = -s + 0.3*rng.standard_normal(D); n /= np.sqrt((n**2).mean()); row("anti(n=-s+noise)", s, n)
# worst anti-alignment allowed with these norms: n proportional to -(a/b) s direction but unit RMS
s = stream(False); n = -(a*s)/b; n /= np.sqrt((n**2).mean()); row("anti-max(n=-a s/b, unit RMS)", s, n)
print("## R6 '1% cancellation' interpretations: eta=||s1||/sqrt(Sss+Snn)")
for eta in (0.1, 0.01):
    print("eta=%g: kappa=(2-eta^2)/eta^2=%.4g ; if instead ||s1||^2=eta*(Sss+Snn): kappa=%.4g" % (eta, (2-eta**2)/eta**2, (2-eta)/eta))
print("## R7 DeepSeek: fp64 for the final 3-term combine; fp32 sums (sequential) with fp32 vs fp64 combine")
for frac in (1e-2, 1e-3):
    for tr in range(2):
        n = rng.standard_normal(D); n /= np.sqrt((n**2).mean()); r = rng.standard_normal(D); s = (-b*n + frac*r)/a
        t = [(a*s)**2, (a*s)*(b*n), (b*n)**2]; exact = t[0].sum()+2*t[1].sum()+t[2].sum()
        seq = [np.add.accumulate(x.astype(np.float32), dtype=np.float32)[-1] for x in t]
        c32 = float(np.float32(seq[0]) + np.float32(2)*seq[1] + seq[2]); c64 = float(seq[0]) + 2*float(seq[1]) + float(seq[2])
        print("cancel %.0e tr%d: rel err fp32 combine %.3g | fp64 combine %.3g" % (frac, tr, abs(c32-exact)/exact, abs(c64-exact)/exact))
print("## R8 DeepSeek: std of Ssn over random n (claim ~37)")
s = stream(False); v = [((a*s)*(b*(lambda n: n/np.sqrt((n**2).mean()))(rng.standard_normal(D)))).sum() for _ in range(2000)]
print("std Ssn = %.1f, mean %.2f" % (np.std(v), np.mean(v)))
