"""attention_decode: how close does the candidate come to ITS check? Per seed: the route, the bound tol =
clamp(2.5 x e4m3 + 0.015, 0.03, 0.15) (e4m3 = the reference's own error with E4M3 queries, same new kv), the
candidate's whole-output rel L2 err and worst row err (vs 5 x tol). Margins m = err / tol, mrow = row / (5 tol); the
check fails iff m > 1 or mrow > 1. Also the E4M3 reference's own row margin (what an exact E4M3-query kernel gets).
usage: python attn_margin.py <cand.py> "<shape>" <nseeds> <seed0>"""
import importlib.util
import os
import sys
import time

import numpy as np
import torch

AD = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode"
sys.path.insert(0, AD)
import harness_ad as H  # noqa: E402
import reference as R  # noqa: E402
from checks import query_precision_bound, relative_l2  # noqa: E402

cand, shape, n, seed0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
spec = importlib.util.spec_from_file_location(os.path.basename(cand)[:-3], cand)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
kw = H.parse(shape)


def rowerr(out, ref):
    d = (out.float() - ref.float()).reshape(-1, ref.shape[-1]).norm(dim=-1)
    r = ref.float().reshape(-1, ref.shape[-1]).norm(dim=-1)
    return float((d / torch.maximum(r, 0.1 * r.mean())).max())


M, MR, ME, MRE, ERR, E4 = [], [], [], [], [], []
routes = set()
t0 = time.time()
for i in range(n):
    data = R.generate_input(seed=seed0 + i, **kw)
    routes.add(mod._choice(data["config"], data["page_table"].shape)[0])
    out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    o, k, v = R.unpack(R.collect(data, out), data["config"])
    ref = R.ref_kernel(data, new_kv=(k, v))[0].to(torch.bfloat16)
    e4o = R.ref_kernel(data, torch.float8_e4m3fn, new_kv=(k, v))[0].to(torch.bfloat16)
    e4 = relative_l2(e4o, ref)
    tol = query_precision_bound(e4, R.FP8_QUERY_FACTOR, R.FP8_QUERY_FLOOR, R.REL_L2_TOL, R.FP8_QUERY_SLACK)
    err = relative_l2(o, ref)
    M.append(err / tol)
    MR.append(rowerr(o, ref) / (5 * tol))
    ME.append(e4 / tol)
    MRE.append(rowerr(e4o, ref) / (5 * tol))
    ERR.append(err)
    E4.append(e4)
    if M[-1] > 0.6 or MR[-1] > 0.6 or i % 100 == 0:
        print(f"seed {seed0 + i}: err {err:.4f} e4m3 {e4:.4f} tol {tol:.3f} m {M[-1]:.3f} mrow {MR[-1]:.3f} | e4m3-ref m "
              f"{ME[-1]:.3f} mrow {MRE[-1]:.3f} [{time.time() - t0:.0f}s]", flush=True)
    del data
M, MR, ME, MRE, ERR, E4 = map(np.array, (M, MR, ME, MRE, ERR, E4))
print(f"[margin] {os.path.basename(cand)} {shape} seeds {seed0}..{seed0 + n - 1} routes {sorted(routes)}: "
      f"err mean {ERR.mean():.4f} (e4m3 ref {E4.mean():.4f}, ratio p50 {np.median(ERR / E4):.2f} max {(ERR / E4).max():.2f}); "
      f"m max {M.max():.3f} p99 {np.percentile(M, 99):.3f}; mrow max {MR.max():.3f} p99 {np.percentile(MR, 99):.3f}; "
      f"fails {int(((M > 1) | (MR > 1)).sum())}/{n} | E4M3 ref: m max {ME.max():.3f}, mrow max {MRE.max():.3f} "
      f"p99 {np.percentile(MRE, 99):.3f}, would fail {int(((ME > 1) | (MRE > 1)).sum())}/{n} [{time.time() - t0:.0f}s]")
