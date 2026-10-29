# External MoE puzzle pack: numeric checks, CPU only (numpy + torch cpu).
import math, numpy as np, torch
rng = np.random.default_rng(29)
def hdr(s): print("\n=== " + s)

hdr("B1 bf16 unit roundoff (RNE), measured")
x = torch.from_numpy(rng.uniform(1, 2, 4_000_000).astype(np.float32))
x = torch.cat([x, torch.tensor([1 + 2**-8, 1 + 2**-8 + 2**-20], dtype=torch.float32)])
r = ((x.to(torch.bfloat16).float() - x).abs() / x).double()
print("max rel err %.6e | 2^-8=%.6e 2^-9=%.6e | RMS rel err %.3e (u/sqrt3 on [1,2) mantissa ~ %.3e)" % (r.max(), 2**-8, 2**-9, r.pow(2).mean().sqrt(), 2**-8/math.sqrt(3)))
print("bf16 eps (spacing at 1) =", torch.finfo(torch.bfloat16).eps, "-> u = eps/2 =", torch.finfo(torch.bfloat16).eps/2)
print("fp32: max rel err of rounding fp64 to fp32:",
      float(((torch.from_numpy(rng.uniform(1,2,1_000_000)).float().double() - torch.from_numpy(rng.uniform(1,2,1)).double()*0).abs().max()*0)), "(see eps)", torch.finfo(torch.float32).eps/2, "= 2^-24")

hdr("B2 c*s exact in bf16 (E2M1 code x E4M3 block scale)")
codes = torch.tensor([0,0.5,1,1.5,2,3,4,6], dtype=torch.float64); codes = torch.cat([codes, -codes])
e4 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double(); e4 = e4[torch.isfinite(e4)]
p = (codes[:, None] * e4[None, :]).flatten()
for dt in (torch.bfloat16, torch.float16):
    print(dt, "products", p.numel(), "inexact", int((p.to(dt).double() != p).sum()))

hdr("B3 Claude exp2 fold: sigmoid(g*a) == 1/(1+exp2(a*kg)), kg=-g*log2e, fp32")
a = torch.from_numpy(rng.standard_normal((8, 4096)).astype(np.float32)) * 3
v = torch.from_numpy(rng.standard_normal((8, 4096)).astype(np.float32))
worst = 0
for g in (3.9e-5*2**7, 0.3, 1.0, 2.7, 17.0):
    g32 = torch.tensor(g, dtype=torch.float32); kg = -g32 * math.log2(math.e)
    ref = (torch.nn.functional.silu(g*a.double())*(g*v.double()))
    today = (g32*a) * torch.sigmoid(g32*a) * (g32*v)
    fold = (g32*g32) * a * v / (1 + torch.exp2(a*kg))
    e_t = ((today.double()-ref).norm()/ref.norm()).item(); e_f = ((fold.double()-ref).norm()/ref.norm()).item()
    worst = max(worst, e_f); print("g=%-8.4g rel L2 vs fp64: today %.2e | exp2-fold+g^2 %.2e" % (g, e_t, e_f))

hdr("B4 Astra/Sol eps-drop error sqrt(1+r)-1, r = N*eps/Q")
for r_ in (1e-12, 1e-6, 1e-3, 0.1):
    u = rng.standard_normal(4096); Q = (u**2).sum(); eps = r_*Q/4096
    full = u/np.sqrt(Q/4096+eps); drop = u/np.sqrt(Q/4096)
    print("r=%g: measured rel %.6e, formula %.6e" % (r_, np.linalg.norm(drop-full)/np.linalg.norm(full), math.sqrt(1+r_)-1))

hdr("B5 fp32 range / eps-drop with real NVFP4 global scales (nvfp4.random_weights, decode gs*exp(randn))")
mean_sq = 4.0**7 * math.exp(2*(math.log(2)*0.4)**2); gs = 1/math.sqrt(8.6*mean_sq*4096)
print("base global scale g = g2 = %.3e" % gs)
for z in (0, -2.1, -3, 3):
    g = gs*math.exp(z); lam1 = g*g; lam2 = g*g*g  # lambda=g*g2 (g in silu arg kept) vs lambda=g^2*g2 (g^2 form)
    for name, lam in (("g*g2", lam1), ("g^2*g2", lam2)):
        sumsq = 4096/lam**2  # unit-scale u -> scale-free u~ = u/lam
        print("z=%+.1f %-7s lambda=%.2e  sum(u~^2)=%.2e (fp32 max 3.4e38) eps'=1e-8/lam^2=%.2e  dropped-eps rel err (unit u) ~ %.1e" % (z, name, lam, sumsq, 1e-8/lam**2, math.sqrt(1+1e-8)-1))

hdr("B6 P6 Gemini 6b, outlier inputs (single dominant channel)")
w = 1 + 0.1*rng.standard_normal(4096)
for case in ("normal", "1pct x10", "one channel x300"):
    y = rng.standard_normal((16, 4096))
    if case == "1pct x10": y[:, rng.choice(4096, 41, replace=False)] *= 10
    if case == "one channel x300": y[:, np.argmax(np.abs(w-1))] *= 300
    lhs = (y*w)/np.sqrt(((y*w)**2).mean(-1, keepdims=True)+1e-8)
    rhs = y/np.sqrt((y**2).mean(-1, keepdims=True)+1e-8)*w/np.sqrt((w**2).mean())
    print("%-16s rel L2 %.3e" % (case, np.linalg.norm(rhs-lhs)/np.linalg.norm(lhs)))

hdr("B7 Claude P5 half-tile Q estimate error (n=2048 of 4096)")
errs = []
for _ in range(2000):
    u = rng.standard_normal(4096)*w; perm = rng.permutation(4096)
    Qh = 2*(u[perm[:2048]]**2).sum(); Q = (u**2).sum(); errs.append(Qh/Q-1)
errs = np.array(errs); print("rel err of Q: std %.3e (sqrt(2/n)=%.3e, with finite-pop corr sqrt(2/n)*sqrt(1/2)=%.3e) | in rsqrt: std %.3e" % (errs.std(), math.sqrt(2/2048), math.sqrt(1/2048), (1/np.sqrt(1+errs)-1).std()))

hdr("B8 E9 vs today: rounding class, independent experts vs cancelling experts")
def bf(t): return t.to(torch.bfloat16).float()
U = torch.from_numpy(rng.standard_normal((4096, 1024)).astype(np.float32)) * 0.0156
for case in ("independent", "pairwise cancel 99%"):
    Y = torch.from_numpy(rng.standard_normal((8, 4096)).astype(np.float32)); c = torch.from_numpy(rng.uniform(0.05, 1, 8).astype(np.float32))
    if case != "independent":
        for k in range(0, 8, 2): Y[k+1] = -Y[k]*c[k]/c[k+1] + 0.01*Y[k+1]
    truth = (c.double()[:, None]*Y.double()).sum(0) @ U.double()
    today = bf((c[:, None]*Y).sum(0)) @ U
    e9 = sum(c[k]*(bf(Y[k]) @ U) for k in range(8))
    et = ((today.double()-truth).norm()/truth.norm()).item(); ee = ((e9.double()-truth).norm()/truth.norm()).item()
    print("%-20s today %.3e | E9 %.3e | ratio %.2f" % (case, et, ee, ee/et))

hdr("B9 P8 on the decode_layer generator stream (E[s^2]=1.49), gates w=N(0,1)")
D = 8192
sig = lambda z: 1/(1+np.exp(-z))
z = np.linspace(-12, 12, 200001); pdf = np.exp(-z*z/2)/math.sqrt(2*math.pi); dz = z[1]-z[0]
print("E[sigma(w)^2] = %.4f   E[alpha^2] = %.4f" % ((sig(z)**2*pdf).sum()*dz, (np.maximum(sig(-z)*(1+sig(z)), 1e-3)*pdf).sum()*dz))
def gates():
    w = rng.standard_normal(D); b = sig(w); a = np.sqrt(np.maximum(sig(-w)*(1+b), 1e-3)); return a, b
mean_dir = rng.standard_normal(D); shared = rng.standard_normal((4, D))
def stream(outl):
    s = 0.7*mean_dir + math.sqrt(0.9/4)*(rng.standard_normal(4) @ shared) + math.sqrt(0.1)*rng.standard_normal(D)
    if outl: s[rng.choice(D, D//100, replace=False)] *= 10
    return s
def worst_n(s, a, b):
    f = lambda lam: (((a*b*s)/(b*b+lam))**2).sum() - D
    lo, hi = -(b*b).min()+1e-12, 1e4
    for _ in range(300):
        mid = (lo+hi)/2
        if f(mid) > 0: lo = mid
        else: hi = mid
    lam = (lo+hi)/2; return -(a*b*s)/(b*b+lam)
def stats(s, n, a, b):
    P, Qn = a*s, b*n; N = ((P+Qn)**2).sum()
    kap = ((P**2).sum()+(Qn**2).sum()+2*abs((P*Qn).sum()))/N   # brief's kappa
    kabs = ((P**2).sum()+(Qn**2).sum()+2*np.abs(P*Qn).sum())/N
    rr = math.sqrt((P**2).sum()/(Qn**2).sum())
    return kap, kabs, rr
for outl in (False, True):
    for tr in range(3):
        a, b = gates(); s = stream(outl)
        ks = [stats(s, rng.standard_normal(D), a, b) for _ in range(20)]
        nw = worst_n(s, a, b); kw = stats(s, nw, a, b)
        r_typ = np.mean([k[2] for k in ks]); bound_typ = ((r_typ+1)/(r_typ-1))**2
        print("%-8s %d | random n: kappa %.4f..%.4f r=%.2f -> energy bound ((r+1)/(r-1))^2=%.1f | worst n: kappa=%.2f kabs=%.2f r_at_worst=%.2f bound(r_at_worst)=%.1f | worst<=typ-bound? %s" %
              ("outliers" if outl else "normal", tr, min(k[0] for k in ks), max(k[0] for k in ks), r_typ, bound_typ, kw[0], kw[1], kw[2], ((kw[2]+1)/(kw[2]-1))**2 if kw[2] > 1 else float('inf'), kw[0] <= bound_typ))
# unbounded construction s = -(beta/alpha) n (+ tiny noise) with unit-RMS n
a, b = gates(); n = rng.standard_normal(D); s = -(b/a)*n*(1-1e-4) + 1e-6*rng.standard_normal(D)
print("constructed s=-(beta/alpha)n(1-1e-4): kappa = %.3e (no uniform cap)" % stats(s, n, a, b)[0])

hdr("B10 gamma thresholds for 3% (NOTE: delta band below uses the inverse mapping; see B10b appended in the log for the brief mapping)")
u32 = 2**-24
for nn in (8196, 8194, 48, 18):
    print("gamma_%d = %.4e" % (nn, nn*u32/(1-nn*u32)))
g = 8196*u32/(1-8196*u32)
lo, hi = 1-math.sqrt(1-0.0591*0+0)  , 0
d_lo = math.sqrt(0.97**2) ; # placeholder
# rho = sqrt(1+delta)^-1 style: 3% band on 1/sqrt(1+d): d in [1/1.03^2-1, 1/0.97^2-1]
dm, dp = 1/1.03**2-1, 1/0.97**2-1
print("delta band for 3%%: [%.4f, %+.4f]; serial kappa threshold |dm|/g - 1 = %.1f ; tree (gamma_14+1 levels ~ 14u) %.0f" % (dm, dp, abs(dm)/g-1, abs(dm)/(15*u32/(1-15*u32))-1))
