# ================================================================ check-B post-prepare hook: Triton TMA sweep for m >= 64


def _post_prepare(state, weights, t_start):
    if TMA_TUNE:
        try:
            _tma_sweep(state, weights, t_start)
        except Exception as e:  # noqa: BLE001
            print(f"[tma] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
    state["slots"] = _split_slots(state)
    torch.cuda.synchronize()
    print("[table+] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())
                                   if m >= 64 or c[0] == "tma"), flush=True)
