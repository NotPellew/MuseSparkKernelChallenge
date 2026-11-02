#!/usr/bin/env python3
"""Local sm_120 correctness checks for cand_hard2b_c.py (and the hard2b board file for comparison).

The CUDA TU is built as compute_89 code for sm_120 (__CUDA_ARCH__ = 890; the qk_prep e4m3 cvt needs sm_89), so the files' own sm_80 emulation paths run:
attention with emulated FP8 MMAs (same softmax / denominator / epilogue code as on sm_90), cp.async producers, the
boundary and qk_prep kernels unchanged. ATTN_ASTAGES = 3 so the attention smem fits sm_120's 99 KB. The MoE kernels
cannot run here (their sm_80 path needs 163 KB smem).

    OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 dev/gpurun .venv-judge/bin/python -I \
        problems/prefill_layer/finalpush_20261102/local_test_c.py [--base]
"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
CAND = os.path.join(HERE, next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--cand=")), "cand_hard2b_c.py"))
BASE = os.path.join(ROOT, "h200/candidates/prefill_layer/board1030_hard2b/cand_vj_hard2b.py")
FUNCS = ["qk_prep", "moe_route", "moe_plan", "moe_gather", "moe_gather_plan", "moe_combine", "moe_gemm", "moe_init",
         "moe_gemm_p", "moe_fused", "boundary", "boundary_rc", "kv_gather", "attn_prep", "attn_fwd", "attn_init",
         "attn_set_prof"]
STAGES = 3


def load(path, tag):
    spec = importlib.util.spec_from_file_location(f"cand_{tag}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from torch.utils.cpp_extension import load_inline
    src = f"#define ATTN_ASTAGES {STAGES}\n" + m._CUDA_SRC + m.GLUE
    name = f"okc_local_{tag}_" + hashlib.sha1((src + m.CPP).encode()).hexdigest()[:12]
    t0 = time.time()
    mod = load_inline(name, cpp_sources=m.CPP, cuda_sources=src, functions=FUNCS,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_89,code=sm_120", "-std=c++20", "--use_fast_math"],
                      verbose=False)
    print(f"[{tag}] built {name} in {time.time() - t0:.0f}s", flush=True)
    smem = 1024 + 1024 + 4096 * 3 + STAGES * (8192 + 72 * 128) + 3 * 64 * 128
    mod.attn_init(smem)
    st = {"mod": mod, "attn_smem": smem, "o": torch.empty(0, dtype=torch.bfloat16, device="cuda"),
          "no_pf": torch.empty((0,), dtype=torch.uint8, device="cuda")}
    m._NSM[0] = torch.cuda.get_device_properties(0).multi_processor_count
    return m, st


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def attn_cases():
    # (B, L, ctx, window, page): the module's validation cases plus test-like ones (window 2048, page 64, odd L)
    return [(2, 300, 1000, 0, 1), (1, 400, 3000, 256, 1), (2, 100, 200, 0, 64), (1, 300, 0, 2048, 1),
            (1, 753, 3000, 0, 1), (2, 753, 2500, 2048, 1), (3, 200, 5000, 0, 64), (1, 1999, 5000, 2048, 64),
            (1, 4096, 4096, 2048, 1)]


def test_attention(m, st, tag, res):
    worst = {}
    for i, (B, L, ctx, window, page) in enumerate(attn_cases()):
        data, cfg, q8, qkv = m._synthetic_attn_case(B, L, ctx, window, page, 101 + i)
        ref = m._attn_ref(data, cfg, q8, qkv).float()  # FP32 torch attention (FA3 absent) + Triton norm/gate
        for v in (8, 43):
            for ns in (1, 2, 3):
                o = m._attn_custom(st, data, q8, qkv, cfg, nsplit=ns, variant=v).float()
                torch.cuda.synchronize()
                e = rel(o, ref)
                rows = ((o - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)).max().item()
                bad = bool(torch.isnan(o).any() or torch.isinf(o).any())
                key = f"B{B} L{L} ctx{ctx} w{window} p{page} v{v} ns{ns}"
                res.setdefault(key, {})[tag] = dict(rel=round(e, 5), worst_row=round(rows, 4), nonfinite=bad)
                worst[v] = max(worst.get(v, 0.0), e if not bad else 1e9)
        del data, q8, qkv, ref
    print(f"[{tag}] attention worst rel err per variant: { {k: round(v, 5) for k, v in worst.items()} }", flush=True)
    return worst


def bf(x):
    return x.to(torch.bfloat16).float()


def test_boundary(m, st, res, T=257, seed=5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    H = 8192
    dev = "cuda"
    a = (torch.randn((T, H), generator=g, device=dev) * 3).to(torch.bfloat16)
    f = (torch.randn((T, H), generator=g, device=dev) * 0.7).to(torch.bfloat16)
    s = torch.randn((T, H), generator=g, device=dev) * 5
    gpre, gpost, gnext = [(torch.randn((H,), generator=g, device=dev) * 0.1).to(torch.bfloat16) for _ in range(3)]
    a1, b1, a2, b2 = [torch.rand((H,), generator=g, device=dev) + 0.5 for _ in range(4)]
    mod = st["mod"]
    # reference with the NP-C4 / NP-C7 roundings (the keell pf NP-PORT-2/3 contract)
    def ref(branch, stream, gp, al, be, gn):
        b = branch.float()
        if gp is not None:
            b = bf(b * bf(1.0 + gp.float()))
        r1 = torch.rsqrt(b.pow(2).mean(-1, keepdim=True) + 1e-8)
        sn = al * stream + be * bf(b * r1)
        r2 = torch.rsqrt(sn.pow(2).mean(-1, keepdim=True) + 1e-5)
        return sn, (sn * r2 * bf(1.0 + gn.float())).to(torch.bfloat16)
    s1r, h1r = ref(a, s, None, a1, b1, gpre)
    s2r, h2r = ref(f, s1r, gpost, a2, b2, gnext)
    # MODE 0 pair (the T < 8192 path of kernel_fn)
    zb = torch.zeros((64,), dtype=torch.int32, device=dev)
    s1 = torch.empty_like(s); h1 = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    mod.boundary(a, s, a1, a1, b1, gpre, s1, h1, False, zb)
    s2 = torch.empty_like(s); h2 = torch.empty_like(h1)
    nz = torch.empty((0,), dtype=torch.int32, device=dev)
    mod.boundary(f, s1, gpost, a2, b2, gnext, s2, h2, True, nz)
    # MODE 1 / 2 pair (the recompute path from T >= 8192)
    r1 = torch.empty((T,), dtype=torch.float32, device=dev)
    h1c = torch.empty_like(h1)
    mod.boundary_rc(a, s, a1, a1, b1, gpre, s, h1c, 1, zb, a, r1, a1, b1)
    s2c = torch.empty_like(s); h2c = torch.empty_like(h1)
    mod.boundary_rc(f, s, gpost, a2, b2, gnext, s2c, h2c, 2, nz, a, r1, a1, b1)
    torch.cuda.synchronize()
    out = dict(
        s1_rel=rel(s1, s1r), h1_rel=rel(h1, h1r), s2_rel=rel(s2, s2r), h2_rel=rel(h2, h2r),
        h1_bf16_mismatch=int((h1.view(torch.int16) != h1r.view(torch.int16)).sum()),
        h2_bf16_mismatch=int((h2.view(torch.int16) != h2r.view(torch.int16)).sum()),
        rc_h1_eq_mode0=bool(torch.equal(h1c, h1)), rc_s2_rel_vs_mode0=rel(s2c, s2), rc_h2_rel_vs_mode0=rel(h2c, h2),
        rc_s2_rel_vs_ref=rel(s2c, s2r))
    res["boundary"] = out
    print("[cand] boundary:", json.dumps(out), flush=True)


def test_qk_prep(m, st, res, T=300, seed=9):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    out = {}
    for rope in (True, False):
        for scaled in (False, True):
            qkv = (torch.randn((T, 2304), generator=g, device=dev) * 2).to(torch.bfloat16)
            pos = torch.randint(0, 80000, (T,), generator=g, device=dev, dtype=torch.int64)
            loc = torch.randperm(T + 50, generator=g, device=dev)[:T].to(torch.int64)
            ks = torch.tensor(1.0 / 64 if scaled else 1.0, device=dev)
            vs = torch.tensor(1.0 / 32 if scaled else 1.0, device=dev)
            invf = (1.0 / (m.ROPE_THETA ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
            res_cuda, res_tri = [], []
            for impl in ("cuda", "triton"):
                q8 = torch.empty((T, 1024), dtype=torch.uint8, device=dev)
                kc = torch.zeros((T + 50, 128), dtype=torch.uint8, device=dev)
                vc = torch.zeros((T + 50, 128), dtype=torch.uint8, device=dev)
                if impl == "cuda":
                    st["mod"].qk_prep(qkv, pos, loc, invf, q8, kc, vc, ks, vs, rope, scaled)
                else:
                    m._qk_prep_kernel[(T,)](qkv, pos, loc, invf, q8, kc, vc, ks, vs, ROPE=rope, SCALED=scaled, num_warps=4)
                torch.cuda.synchronize()
                (res_cuda if impl == "cuda" else res_tri).extend([q8, kc[loc], vc[loc]])
            # torch reference with the NP-C6 roundings
            x = qkv.float()
            q = x[:, :1024].view(T, 16, 64); k = x[:, 1024:1152].view(T, 2, 64); v = x[:, 1152:1280].view(T, 2, 64)
            q = bf(q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-5))
            k = bf(k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-5))
            if rope:
                ang = (pos.float()[:, None] * invf[None, :])  # fp32 angle, as the kernels
                c, sn = torch.cos(ang.double()).float()[:, None, :], torch.sin(ang.double()).float()[:, None, :]
                def rot(t):
                    e, o = t[..., 0::2], t[..., 1::2]
                    r = torch.empty_like(t); r[..., 0::2] = e * c - o * sn; r[..., 1::2] = e * sn + o * c
                    return bf(r)
                q, k = rot(q), rot(k)
            if scaled:
                k = bf(k / ks); v = bf(v / vs)
            refs = [q.reshape(T, 1024).to(torch.float8_e4m3fn).view(torch.uint8),
                    k.reshape(T, 128).to(torch.float8_e4m3fn).view(torch.uint8),
                    v.reshape(T, 128).to(torch.float8_e4m3fn).view(torch.uint8)]
            key = f"rope{int(rope)} scaled{int(scaled)}"
            out[key] = {n: dict(cuda_vs_ref=int((a != r).sum()), triton_vs_ref=int((b != r).sum()),
                                cuda_vs_triton=int((a != b).sum()), n=r.numel())
                        for n, a, b, r in zip(("q8", "k", "v"), res_cuda, res_tri, refs)}
    res["qk_prep"] = out
    print("[cand] qk_prep byte mismatches:", json.dumps(out), flush=True)


def main():
    torch.manual_seed(0)
    res = {"device": torch.cuda.get_device_name(0), "cand_md5": hashlib.md5(open(CAND, "rb").read()).hexdigest()}
    m, st = load(CAND, "cand")
    res["attn_validate_cand"] = m._validate_attn(st, [8, 43])  # the file's own prepare-time check, FP32 reference
    attn = {}
    test_attention(m, st, "cand", attn)
    if "--base" in sys.argv:
        mb, stb = load(BASE, "base")
        test_attention(mb, stb, "base", attn)
    res["attention"] = attn
    test_boundary(m, st, res)
    test_qk_prep(m, st, res)
    path = os.path.join(HERE, "local_test_" + os.path.basename(CAND)[len("cand_hard2b_"):-3] + ".json")
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
