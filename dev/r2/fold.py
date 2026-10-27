# ================================================================ r2 fold: per-shape library winners
# From the in-prepare battery of check ca88fb481a864e6f (same-run graph replay, cold L2, us incl. empty graph):
#   unpooler-1024 m1/m8: flashinfer tinygemm_bf16 (TRT-LLM tinygemm2: 64 CTAs x 16 rows, 16-stage TMA ring, no
#   split-K) 9.28 vs Triton split-K 10.53 / 10.37; unpooler m16/m32: cuBLAS on W^T 21.63 / 21.82 vs 22.72 / 22.43;
#   pooler m32: addmm (zero bias, cuBLASLt epilogue path) 23.58 vs 24.19. Same BF16 math with FP32 accumulation; every
#   m of each bucket is checked against F.linear in prepare (PREC_GUARD) and falls back where it is less precise.
_TG = None


def _tg_fn():
    global _TG
    if _TG is None:
        try:
            from flashinfer.gemm import tinygemm_bf16 as f

            _TG = f
        except Exception as e:  # noqa: BLE001
            _TG = False
            print(f"[tg] unavailable: {type(e).__name__}: {str(e)[:120]}", flush=True)
    return _TG or None


_run_fold_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "tg":
        f = _tg_fn()
        if f is None or layer == "router":
            raise RuntimeError("tinygemm_bf16 unavailable")
        m, k = x.shape
        if not (x.is_contiguous() and k % 64 == 0 and n % 16 == 0 and m <= 8):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_fold_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        try:
            f(x, state[layer][:n], out)
        except Exception as e:  # noqa: BLE001  (prepare's _try_choice then keeps the next choice)
            raise RuntimeError(f"tinygemm_bf16: {type(e).__name__}: {str(e)[:120]}") from e
        return out
    return _run_fold_base(choice, layer, x, n, state, slot)


PREC_GUARD = PREC_GUARD + ("tg",)
TUNED_WS.update({
    ('unpooler', 1): [('tg',)],
    ('unpooler', 8): [('tg',)],
    ('unpooler', 16): [('cublas_t',)],
    ('unpooler', 32): [('cublas_t',)],
    ('pooler', 32): [('addmm',)],
})
