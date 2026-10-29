"""KernelLab (Grok Bot) 2026-10-29: numeric check of the four algebraic rewrites proposed by an UNVERIFIED
third-party LLM/forum answer ("equality saturation + branch-and-bound optimizer", pasted by Yannic [pt109u]).
The answer's own script (optimize_muse.py) is NOT reproduced here; this is an independent sim written from
problems/decode_layer/reference.py (ref_front / ref_back / post_expert_norm), CPU numpy only, real widths:
s1 [T, 8192] -> h -> pooler [4096 x 8192] -> pre-expert RMS -> W13 [8192 x 4096] -> SwiGLU -> W2 [4096 x 4096]
-> (1+w) -> RMS eps 1e-8. Router [256 x 8192] on h. Weights: randn/sqrt(k) rounded to bf16 (NVFP4 structure
of W13/W2 does not matter for linearity), norm vectors std 0.1 (reference.py _vec).

Paths (all against an fp64 reference):
  cur   : our path today (v2bw4): h, p, x~ = bf16(p*(1+w_pe)) stored, rstd of p applied in the W13 epilogue
          (gate and up both scaled before SiLU), inter bf16, y fp32 accum.
  R1    : rewrite 1, defer 1/rho(s1): pooler/router read bf16(s1*(1+w_pre)), scale 1/rho(s1) in the epilogue.
  R1b   : R1 but drop the 1/rho(s1) scale for the pooler path, eps of the pre-expert RMS -> eps*rho(s1)^2.
  R3    : rewrite 3 on top of cur: inter' = g~*sigmoid(a g~)*u~ (no a^2), final RMS eps 1e-8/a^4.
  R4    : rewrite 4, (1+w_pre) folded into W_pool and re-rounded to bf16 (lossy: counts changed weights).
Metric: per-token relative L2 of the expert output vs fp64 (judge floor 0.03; per-row limit 5x tol), and
the router's biased-score top-8 set vs fp64.
Run: .venv/bin/python dev/research/tools/forum_rewrites_sim.py [T] [scale ...]
"""
import sys
import numpy as np

H, P, DE, NE = 8192, 4096, 4096, 256
RMS_EPS, POST_EPS, RMULT = 1e-5, 1e-8, 0.1767766952966369


def bf16(x):
    a = np.ascontiguousarray(x, dtype=np.float32)
    b = a.view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32)


def rms64(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def rstd32(x, eps):
    x = x.astype(np.float32)
    return (1.0 / np.sqrt((x * x).mean(-1, keepdims=True, dtype=np.float32) + np.float32(eps))).astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigm(x):
    return 1.0 / (1.0 + np.exp(-x))


def rel(a, ref):
    return np.linalg.norm(a - ref, axis=-1) / np.linalg.norm(ref, axis=-1)


def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    scales = [float(s) for s in sys.argv[2:]] or [1.0, 1e-3, 30.0]
    rng = np.random.default_rng(5353)
    dense = lambda n, k: bf16(rng.standard_normal((n, k), dtype=np.float32) / np.sqrt(k))
    Wp, W13, W2 = dense(P, H), dense(2 * DE, P), dense(P, DE)
    Wr = (rng.standard_normal((NE, H)) / np.sqrt(H)).astype(np.float32)   # router stays fp32
    bias = (rng.standard_normal(NE) * 0.01).astype(np.float32)
    w_pre, w_pe, w_post = [bf16(rng.standard_normal(n).astype(np.float32) * 0.1) for n in (H, P, P)]
    f64 = lambda a: a.astype(np.float64)

    # R4 lossiness: (1+w_pre) folded into the pooler's columns, re-rounded to bf16
    Wp_fold = bf16(Wp * (1.0 + w_pre)[None, :])
    exact = Wp.astype(np.float64) * (1.0 + w_pre.astype(np.float64))[None, :]
    changed = float(np.mean(Wp_fold != exact.astype(np.float32)))
    print(f"R4: bf16(W_pool*diag(1+w)) differs from the exact product in {100*changed:.1f}% of weights "
          f"(rel L2 {np.linalg.norm(Wp_fold-exact)/np.linalg.norm(exact):.2e}); TASK.md:102 requires lossless")

    for sc in scales:
        s1 = (rng.standard_normal((T, H)) * sc + 0.7 * sc).astype(np.float32)   # fp32 stream1 (reference keeps fp32)
        # ---------------- fp64 reference ----------------
        h = rms64(f64(s1), RMS_EPS) * (1 + f64(w_pre))
        lg = (h @ f64(Wr).T) * RMULT
        sc_ref = sigm(lg) + f64(bias)
        p = h @ f64(Wp).T
        x = rms64(p, RMS_EPS) * (1 + f64(w_pe))
        gu = x @ f64(W13).T
        y = (silu(gu[:, :DE]) * gu[:, DE:]) @ f64(W2).T
        yref = rms64(y * (1 + f64(w_post)), POST_EPS)
        top_ref = np.sort(np.argsort(-sc_ref, axis=1)[:, :8], axis=1)

        def back(pb):   # our MoE path from bf16 pooled p: x~ stored bf16, rstd applied in the epilogue
            a = rstd32(pb, RMS_EPS)
            xt = bf16(pb * (1 + w_pe))
            g = (xt @ W13.T).astype(np.float32) * a
            inter = bf16(silu(g[:, :DE]) * g[:, DE:])
            yy = (inter @ W2.T).astype(np.float32) * (1 + w_post)
            return yy * rstd32(yy, POST_EPS), a, xt

        def route(hh, s=1.0):
            sc_ = sigm((hh @ Wr.T).astype(np.float32) * s * RMULT) + bias
            return np.sort(np.argsort(-sc_, axis=1)[:, :8], axis=1), sc_

        res = {}
        # cur: _boundary1 writes bf16 h
        hb = bf16(s1 * rstd32(s1, RMS_EPS) * (1 + w_pre))
        pb = bf16(hb @ Wp.T)
        res["cur"] = (back(pb)[0], *route(hb))
        # R1: pooler/router read bf16(s1*(1+w)); 1/rho(s1) in the epilogue
        hu = bf16(s1 * (1 + w_pre))
        r1 = rstd32(s1, RMS_EPS)
        pb1 = bf16((hu @ Wp.T).astype(np.float32) * r1)
        t1, s1sc = route(hu, r1)
        res["R1"] = (back(pb1)[0], t1, s1sc)
        # R1b: pooler path without the scale, pre-expert eps -> eps*rho(s1)^2 (scale invariance of RMS)
        pu = bf16(hu @ Wp.T)
        a_b = 1.0 / np.sqrt((pu * pu).mean(-1, keepdims=True, dtype=np.float32) + RMS_EPS / r1 ** 2)
        xt = bf16(pu * (1 + w_pe))
        g = (xt @ W13.T).astype(np.float32) * a_b
        inter = bf16(silu(g[:, :DE]) * g[:, DE:])
        yy = (inter @ W2.T).astype(np.float32) * (1 + w_post)
        res["R1b"] = (yy * rstd32(yy, POST_EPS), t1, s1sc)
        # R3: no a^2 on inter, eps 1e-8/a^4 in the final RMS
        _, a, xt = back(pb)
        gt = (xt @ W13.T).astype(np.float32)
        inter3 = bf16(gt[:, :DE] * sigm(a * gt[:, :DE]) * gt[:, DE:])
        y3 = (inter3 @ W2.T).astype(np.float32) * (1 + w_post)
        res["R3"] = (y3 / np.sqrt((y3 * y3).mean(-1, keepdims=True) + POST_EPS / a ** 4), *route(hb))
        # R4: fold (1+w_pre) into the pooler weights (rounded) -- illegal, shown for size of the loss
        pb4 = bf16((bf16(s1 * rstd32(s1, RMS_EPS)) @ Wp_fold.T))
        res["R4"] = (back(pb4)[0], *route(hb))

        print(f"\nstream scale {sc:g}: rho(s1) ~ {float(np.sqrt((f64(s1)**2).mean())):.3g}, "
              f"pre-expert a ~ {float(np.mean(res['cur'][0] is not None and rstd32(pb, RMS_EPS))):.3g}")
        for k, (yo, tk, scv) in res.items():
            e = rel(yo.astype(np.float64), yref)
            same = np.mean([len(set(tk[i]) & set(top_ref[i])) / 8 for i in range(T)])
            se = float(np.max(np.abs(scv - sc_ref) / np.abs(sc_ref)))
            print(f"  {k:4s} expert-out relL2 max {e.max():.2e} mean {e.mean():.2e}   top8 overlap {same:.3f}   "
                  f"router score max rel {se:.1e}")


if __name__ == "__main__":
    main()
