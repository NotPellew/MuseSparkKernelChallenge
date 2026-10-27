# ================================================================ tma frozen table (winners of check 6139a01c36284bd0's in-run sweep)
TMA_TUNE = False
TMA_TABLE: dict = {}


def _tma_post(state, weights, t_start):
    dev = weights["router"].device
    for key, c in TMA_TABLE.items():
        layer, m = key
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        cc = _try_choice(c, layer, torch.zeros((m, k), device=dev, dtype=torch.bfloat16), n, state)
        if cc is None:
            continue
        i = M_BUCKETS.index(m)
        lo = M_BUCKETS[i - 1] + 1 if i else 1
        if _try_choice(cc, layer, torch.zeros((lo, k), device=dev, dtype=torch.bfloat16), _n_for(layer, lo, n_full),
                       state) != cc:
            continue
        state["table"][key] = cc
        state["prec_alt"].pop(key, None)  # tma reduces in FP32
    torch.cuda.synchronize()
