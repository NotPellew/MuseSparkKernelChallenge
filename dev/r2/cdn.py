# ================================================================ r2: flashinfer mm_bf16 (cuDNN backend) as a per-shape choice
# ca88fb481a864e6f battery: pooler m256 cuDNN 32.00 vs cuBLAS(W^T) 32.83 us ev. Same BF16 inputs, FP32 accumulation; every m of the
# bucket is checked against F.linear in prepare (PREC_GUARD) and falls back where it is less precise.
_FMM = None


def _fmm_fn():
    global _FMM
    if _FMM is None:
        try:
            from flashinfer import mm_bf16 as f

            _FMM = f
        except Exception as e:  # noqa: BLE001
            _FMM = False
            print(f"[cdn] unavailable: {type(e).__name__}: {str(e)[:120]}", flush=True)
    return _FMM or None


_run_cdn_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "cdn":
        f = _fmm_fn()
        if f is None or layer == "router":
            raise RuntimeError("flashinfer mm_bf16 unavailable")
        out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        try:
            f(x, state[layer][:n].T, out=out, backend="cudnn")
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"mm_bf16 cudnn: {type(e).__name__}: {str(e)[:120]}") from e
        return out
    return _run_cdn_base(choice, layer, x, n, state, slot)


PREC_GUARD = PREC_GUARD + ("cdn",)
