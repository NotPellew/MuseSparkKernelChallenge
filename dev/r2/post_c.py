# ================================================================ check-C post-prepare: frozen lsk table + lsk m16/32 sweep, then sk sweep
def _post_prepare(state, weights, t_start):
    try:
        _lsk_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lsk] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
    _sk_post(state, weights, t_start)
    state["slots"] = _split_slots(state)
    torch.cuda.synchronize()
    print("[table+] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())
                                   if c[0] in ("lsk", "sk") or l == "router"), flush=True)
    if "_lab_c" in globals():
        try:
            _lab_c(state, weights, t_start)
        except Exception as e:  # noqa: BLE001
            print(f"LAB FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
