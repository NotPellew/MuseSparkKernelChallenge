"""Design probe (NOT patch source): does Triton 3.8.0 compile the GEMM of DECISION_fable.md 3.5, with its epilogue,
for sm_90a? CPU only: triton.compile with a GPUTarget, then ptxas -v. Reports wgmma use, registers, spills and shared
memory, and what the grid rounding and the exponential became in PTX. It says nothing about speed or numerics.

Usage (pinned, from another directory):
  taskset -c 6,7,14,15 nice -n 19 ionice -c 3 .venv-judge/bin/python -I \
      serving/m0e_v2f_20261115/evidence/xc_probe_gemm.py problems/prefill_layer/tests <empty output dir>
"""
import os
import re
import sys

sys.path.insert(0, sys.argv[1])  # problems/prefill_layer/tests (the repo's xcompile helper)
import triton
import triton.language as tl
from xcompile import xcompile

OUT = sys.argv[2]


@triton.jit
def _sfr(v, RINT_ASM: tl.constexpr):
    """Stock's first rounding in true units: BF16, or the 2^-14 grid below 2^-7 (round half to even)."""
    big = v.to(tl.bfloat16).to(tl.float32)
    s = v * 16384.0
    if RINT_ASM:
        r = tl.inline_asm_elementwise("cvt.rni.f32.f32 $0, $1;", "=f,f", [s], dtype=tl.float32, is_pure=True, pack=1)
    else:
        r = (s + 12582912.0) - 12582912.0
    return tl.where(tl.abs(v) < 0.0078125, r * 0.00006103515625, big)


@triton.jit
def _expert_gemm_probe(a_ptr, tok_ptr, w_ptr, te_ptr, gs_ptr, nw_ptr, out_ptr, num_m, K, up_off, n_out, stride_we,
                       GATED: tl.constexpr, RINT_ASM: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr, GM: tl.constexpr, NT: tl.constexpr):
    tile = tl.program_id(0)
    width = GM * NT
    first_m = (tile // width) * GM
    gsz = tl.minimum(num_m - first_m, GM)
    r_ = tile % width
    pid_m = first_m + r_ % gsz
    pid_n = r_ // gsz
    e = tl.load(te_ptr + pid_m).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    rows = pid_n * BN + tl.arange(0, BN)
    w_base = w_ptr + e * stride_we
    if GATED:
        arow = tl.load(tok_ptr + offs_m)
    else:
        arow = offs_m.to(tl.int64)
    a_rows = a_ptr + arow[:, None] * K
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(a_rows + (k0 + kk)[None, :])
        w = tl.load(w_base + rows[:, None].to(tl.int64) * K + (k0 + kk)[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
        if GATED:
            w2 = tl.load(w_base + (up_off + rows)[:, None].to(tl.int64) * K + (k0 + kk)[None, :])
            acc2 = tl.dot(a, tl.trans(w2), acc2)
    gs = tl.load(gs_ptr + e)
    orow = out_ptr + offs_m.to(tl.int64)[:, None] * n_out + rows[None, :]
    if GATED:
        g = (_sfr(acc, RINT_ASM) * gs).to(tl.bfloat16).to(tl.float32)
        u = (_sfr(acc2, RINT_ASM) * gs).to(tl.bfloat16).to(tl.float32)
        tl.store(orow, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16))
    else:
        y = (_sfr(acc, RINT_ASM) * gs).to(tl.bfloat16).to(tl.float32)
        wn = (1.0 + tl.load(nw_ptr + rows).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(orow, y * wn[None, :])


print("triton", triton.__version__)
cfgs = [
    # name, gated, rint asm, BM, BN, BK, warps, stages, GM, N
    ("gate_up 128x128x64 w8 s4", True, True, 128, 128, 64, 8, 4, 8, 4096),
    ("gate_up 128x128x64 w8 s4 (add-sub rint)", True, False, 128, 128, 64, 8, 4, 8, 4096),
    ("down    128x256x64 w8 s3", False, True, 128, 256, 64, 8, 3, 8, 4096),
    ("down    128x128x64 w8 s3", False, True, 128, 128, 64, 8, 3, 8, 4096),
    ("gate_up 64x128x64 w4 s4", True, True, 64, 128, 64, 4, 4, 8, 4096),
]
for name, gated, rasm, bm, bn, bk, nw, ns, gm, n in cfgs:
    sig = dict(a_ptr="*bf16", tok_ptr="*i64", w_ptr="*bf16", te_ptr="*i32", gs_ptr="*fp32", nw_ptr="*bf16",
               out_ptr="*bf16" if gated else "*fp32", num_m="i32", K="i32", up_off="i32", n_out="i32",
               stride_we="i64")
    ce = dict(GATED=gated, RINT_ASM=rasm, BM=bm, BN=bn, BK=bk, GM=gm, NT=n // bn)
    tag = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    try:
        info, k = xcompile(_expert_gemm_probe, sig, ce, num_warps=nw, num_stages=ns, dump=os.path.join(OUT, tag),
                           nodiv=("num_m",))
        ptx = k.asm["ptx"]
        info["cvt_rni"] = len(re.findall(r"cvt\.rni\.f32\.f32", ptx))
        info["cvt_bf16"] = len(re.findall(r"cvt\.rn\.bf16\.f32|cvt\.rn\.bf16x2\.f32", ptx))
        info["add_sub_rint"] = (len(re.findall(r"0f4B400000", ptx)), len(re.findall(r"0fCB400000", ptx)))
        info["ex2_approx"] = len(re.findall(r"ex2\.approx\.f32", ptx))
        info["wgmma_form"] = sorted(set(re.findall(r"wgmma\.mma_async\.sync\.aligned\.(\S+)", ptx)))
        print(name, info)
    except Exception as exc:  # noqa: BLE001 - a probe: report and go on
        print(name, "ERR", type(exc).__name__, str(exc)[:400])
