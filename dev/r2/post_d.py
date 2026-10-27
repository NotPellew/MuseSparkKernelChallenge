# ================================================================ frozen post-prepare: lsk / sk / tma tables over the Triton/cuBLAS table
def _post_prepare(state, weights, t_start):
    try:
        _lsk_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001  (keeps the Triton/cuBLAS entries)
        print(f"[lsk] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
    _sk_post(state, weights, t_start)
    if "_tma_post" in globals():
        _tma_post(state, weights, t_start)
    state["slots"] = _split_slots(state)
    torch.cuda.synchronize()
    print("[table+] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)
