"""Stock-LIKE MoE reference that runs on sm_120 (b_work measurement only, never a candidate).

Why not stock itself: SGLang's NVFP4 Marlin MoE (moe_wna16_marlin_gemm) is a JIT kernel behind tvm-ffi / sgl_kernel, which are
not installed in .venv-judge. This mirrors stock's STRUCTURE with SGLang's own generic Triton MoE GEMM instead:
  moe_align (capture-safe torch ops; stock: one CUDA kernel) -> GEMM1 (w13) -> silu_and_mul on local routes -> GEMM2 (w2)
  -> post-expert-norm weighted sum (SGLang's Triton kernel, copied verbatim; torch path below 32 tokens, as stock).
Same bytes per call: the NVFP4 code nibbles are used as int4 codes ([E, N, K/2] uint8, the layout the gptq_awq kernel reads)
and the scales are bf16 per 32 (2 B / 32 = 1 B / 16 = NVFP4's fp8 per 16). Same FLOPs, same routing, BLOCK_SIZE_M rule of
baseline.py (min 16: tl.dot). Numerics are int4 (not E2M1), so outputs are NOT comparable to the reference; only energy /
time are. Non-persistent grids, no spin waits (Marlin's split-K lock spin is NOT modelled).

Copied code (Apache License 2.0, https://github.com/sgl-project/sglang, this repo's serving/sglang tree):
  fused_moe_kernel_gptq_awq  <- python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py:92-321
  _post_expert_norm_weighted_sum_kernel / fused_post_expert_norm_weighted_sum
                             <- python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py
"""
from typing import Optional

import torch
import triton
import triton.language as tl

N_LOCAL, TOPK, H, I = 32, 8, 4096, 4096
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)


# ---------------------------------------------------------------- SGLang fused_moe_kernel_gptq_awq (copied, Apache-2.0)
@triton.jit
def fused_moe_kernel_gptq_awq(
    a_ptr, b_ptr, c_ptr, b_scale_ptr, b_zp_ptr, topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr,
    num_tokens_post_padded_ptr, N: tl.constexpr, K: tl.constexpr, EM, num_valid_tokens,
    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn, stride_bse, stride_bsk, stride_bsn,
    stride_bze, stride_bzk, stride_bzn, group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr, top_k: tl.constexpr, compute_type: tl.constexpr, has_zp: tl.constexpr,
    use_int4_w4a16: tl.constexpr, use_int8_w8a16: tl.constexpr, even_Ks: tl.constexpr, filter_expert: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if filter_expert and off_experts == -1:
        return  # (stock writes zeros here; this reference never reads those rows)
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] // 2) * stride_bk + offs_bn[None, :] * stride_bn
    b_shifter = (offs_k[:, None] % 2) * 4
    b_zp_num = 8
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if not even_Ks:
            k_mask = offs_k[:, None] < K - k * BLOCK_SIZE_K
            k_other = 0.0
        else:
            k_mask = None
            k_other = None
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0)
        b = tl.load(b_ptrs)
        b = (b >> b_shifter) & 0xF
        b_scale_ptrs = (b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
                        + ((offs_k[:, None] + BLOCK_SIZE_K * k) // group_size) * stride_bsk)
        b_scale = tl.load(b_scale_ptrs, mask=k_mask, other=k_other)
        b_scale = b_scale.to(tl.float32)
        b = ((b.to(tl.float32) - b_zp_num) * b_scale).to(compute_type)
        accumulator = tl.dot(a, b, acc=accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += (BLOCK_SIZE_K // 2) * stride_bk
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]
    accumulator = accumulator.to(compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


# ---------------------------------------------------------------- SGLang post-expert-norm weighted sum (copied, Apache-2.0)
_MIN_TOKENS_FOR_FUSED = 32


@triton.jit
def _post_expert_norm_weighted_sum_kernel(x_ptr, w_ptr, s_ptr, out_ptr, ids_ptr, TOPK: tl.constexpr, H: tl.constexpr, eps,
                                          APPLY_NORM: tl.constexpr, HAS_WEIGHT: tl.constexpr, WEIGHT_FIRST: tl.constexpr,
                                          HAS_IDS: tl.constexpr, BLOCK_H: tl.constexpr):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x
            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * s
    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def fused_post_expert_norm_weighted_sum(expert_output, topk_scores, norm_weight=None, eps=1e-8, weight_first=True,
                                        apply_norm=True, slot_expert_ids: Optional[torch.Tensor] = None):
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens < _MIN_TOKENS_FOR_FUSED:
        y = x
        if slot_expert_ids is not None:
            y = torch.where((slot_expert_ids.reshape(tokens, topk) >= 0).unsqueeze(-1), y,
                            torch.zeros((), dtype=y.dtype, device=y.device))
        f = y.float()
        f = f * norm_weight.float()
        f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
        y = f * topk_scores.float().unsqueeze(-1)
        return y.sum(dim=1).to(x.dtype)
    block_h = triton.next_power_of_2(hidden)
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x, norm_weight, topk_scores.contiguous(), out, slot_expert_ids, TOPK=topk, H=hidden, eps=eps, APPLY_NORM=True,
        HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True, BLOCK_H=block_h, num_warps=8 if block_h >= 4096 else 4, num_stages=2)
    return out


# ---------------------------------------------------------------- silu_and_mul over local routes only (stock: expert_ids)
@triton.jit
def _silu_mul_kernel(c1_ptr, out_ptr, ids_ptr, I_: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    cb = tl.program_id(1)
    if tl.load(ids_ptr + r) < 0:
        return
    offs = cb * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(c1_ptr + r * (2 * I_) + offs).to(tl.float32)
    u = tl.load(c1_ptr + r * (2 * I_) + I_ + offs).to(tl.float32)
    tl.store(out_ptr + r * I_ + offs, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16))


# ---------------------------------------------------------------- capture-safe moe_align (torch ops, no host sync)
def moe_align(local_ids, bm):
    """local_ids [M, 8] int32 (-1 = not local) -> sorted_token_ids [EMAX] (pad = M*8), expert_ids [EMAX / bm] (-1 = none),
    num_tokens_post_padded [1]; local experts' segments padded to bm, in expert order (as moe_align_block_size)."""
    dev = local_ids.device
    E = local_ids.numel()
    flat = local_ids.view(-1).long()
    b = torch.where(flat >= 0, flat, torch.full_like(flat, N_LOCAL))           # bucket 32 = not local
    cnt = torch.zeros(N_LOCAL + 1, dtype=torch.long, device=dev).scatter_add_(0, b, torch.ones_like(b))
    pc = (cnt[:N_LOCAL] + bm - 1) // bm * bm                                       # padded counts, local only
    pstart = torch.cumsum(pc, 0) - pc
    npad = pc.sum().view(1)
    order = torch.argsort(b, stable=True)
    bs_ = b[order]
    start = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(E, device=dev) - start[bs_]
    emax = (E + N_LOCAL * (bm - 1) + bm - 1) // bm * bm
    sorted_ids = torch.full((emax,), E, dtype=torch.int32, device=dev)
    pos = torch.where(bs_ < N_LOCAL, pstart[bs_.clamp(max=N_LOCAL - 1)] + rank, torch.full_like(rank, emax))
    sorted_ids.scatter_(0, pos.clamp(max=emax - 1), torch.where(pos < emax, order, torch.full_like(order, E)).to(torch.int32))
    # (a non-local entry writes the pad value E into slot emax-1, which is a pad slot or beyond npad: harmless)
    blk = torch.arange(emax // bm, device=dev) * bm
    pend = torch.cumsum(pc, 0)
    eid = torch.searchsorted(pend, blk, right=True)
    expert_ids = torch.where((blk < npad) & (eid < N_LOCAL), eid, torch.full_like(eid, -1)).to(torch.int32)
    return sorted_ids, expert_ids, npad.to(torch.int32)


class StockLike:
    def __init__(self, weights32, cfgs=None):
        """weights32: the reference's tensors cut to the 32 local experts (w13 [32, 2I, H/2] u8, w13_sf [32, 2I, H/16] fp8 ...)."""
        self.w13 = weights32["w13"].contiguous()                                  # [E, N=2I, K/2]
        self.w2 = weights32["w2"].contiguous()                                    # [E, N=H, K/2]
        # bf16 scale per 32 (same bytes as fp8 per 16); values only need to be finite
        self.s13 = weights32["w13_sf"][..., ::2].float().to(torch.bfloat16).contiguous()   # [E, N, K/32]
        self.s2 = weights32["w2_sf"][..., ::2].float().to(torch.bfloat16).contiguous()
        self.norm_w = (weights32["post_norm_w"].float() + 1.0).to(torch.bfloat16)
        self.cfgs = cfgs or {}

    @staticmethod
    def block_m(M):
        bsm = BLOCK_SIZE_M_CANDIDATES[-1]
        for c in BLOCK_SIZE_M_CANDIDATES:
            if M * TOPK / N_LOCAL / c < 0.9:
                bsm = c
                break
        return max(16, bsm)

    def gemm(self, A, B, S, C, sorted_ids, expert_ids, npad, top_k, N, K, cfg):
        bm = cfg["BLOCK_SIZE_M"]
        grid = (triton.cdiv(sorted_ids.shape[0], bm) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),)
        fused_moe_kernel_gptq_awq[grid](
            A, B, C, S, S, S, sorted_ids, expert_ids, npad, N, K, sorted_ids.shape[0], A.shape[0] * top_k,
            A.stride(0), A.stride(1), B.stride(0), B.stride(2), B.stride(1), C.stride(-2), C.stride(-1),
            S.stride(0), S.stride(2), S.stride(1), 0, 0, 0, group_size=32,
            BLOCK_SIZE_M=bm, BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"], BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"], GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
            MUL_ROUTED_WEIGHT=False, top_k=top_k, compute_type=tl.bfloat16, has_zp=False, use_int4_w4a16=True,
            use_int8_w8a16=False, even_Ks=K % cfg["BLOCK_SIZE_K"] == 0, filter_expert=True,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])

    def run(self, x, topk_ids, topk_w, lo):
        M = x.shape[0]
        lid = topk_ids.to(torch.int32) - lo
        lid = torch.where((lid >= 0) & (lid < N_LOCAL), lid, torch.full_like(lid, -1)).contiguous()
        bm = self.block_m(M)
        c1cfg = dict(self.cfgs.get(("g1", M), DEFAULT_CFG), BLOCK_SIZE_M=bm)
        c2cfg = dict(self.cfgs.get(("g2", M), DEFAULT_CFG), BLOCK_SIZE_M=bm)
        sorted_ids, expert_ids, npad = moe_align(lid, bm)
        cache1 = torch.empty((M * TOPK, 2 * I), dtype=torch.bfloat16, device=x.device)
        cache2 = torch.empty((M * TOPK, I), dtype=torch.bfloat16, device=x.device)
        cache3 = torch.empty((M * TOPK, H), dtype=torch.bfloat16, device=x.device)
        self.gemm(x, self.w13, self.s13, cache1, sorted_ids, expert_ids, npad, TOPK, 2 * I, H, c1cfg)
        _silu_mul_kernel[(M * TOPK, I // 1024)](cache1, cache2, lid.view(-1), I_=I, BLOCK=1024, num_warps=4)
        self.gemm(cache2, self.w2, self.s2, cache3, sorted_ids, expert_ids, npad, 1, H, I, c2cfg)
        return fused_post_expert_norm_weighted_sum(cache3.view(M, TOPK, H), topk_w.float().contiguous(), norm_weight=self.norm_w,
                                                   eps=1e-8, weight_first=True, slot_expert_ids=lid.view(-1))


DEFAULT_CFG = {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
TUNE_CFGS = [dict(BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, GROUP_SIZE_M=1, num_warps=4, num_stages=s)
             for n in (32, 64, 128) for k in (64, 128) for s in (3, 4)]


def tune(sl, x, topk_ids, topk_w, lo, flush=None, reps=5):
    """per GEMM, the fastest config at this M (CUDA events, L2 flushed before each timing): a fair stand-in, not a weak one"""
    import statistics
    M = x.shape[0]
    best = {}
    for which in ("g1", "g2"):
        res = []
        for cfg in TUNE_CFGS:
            trial = dict(sl.cfgs)
            trial[(which, M)] = cfg
            sl2 = StockLike.__new__(StockLike)
            sl2.__dict__.update(sl.__dict__)
            sl2.cfgs = trial
            try:
                sl2.run(x, topk_ids, topk_w, lo)
                torch.cuda.synchronize()
                ts = []
                for _ in range(reps):
                    if flush is not None:
                        flush.add_(1)
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    sl2.run(x, topk_ids, topk_w, lo)
                    e1.record()
                    torch.cuda.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1000)
                res.append((statistics.median(ts), cfg))
            except Exception as ex:  # noqa: BLE001  (a config that does not fit smem on sm_120)
                res.append((float("inf"), cfg))
        res.sort(key=lambda t: t[0])
        best[(which, M)] = res[0][1]
        sl.cfgs[(which, M)] = res[0][1]
    return best
