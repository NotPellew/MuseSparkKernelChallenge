# ================================================================ check-C lab (H200 timings only; nothing here feeds the table)
def _lab_c(state, weights, t_start):
    """LAB lskrows: lsk with 2..8 CTA rows (W re-read from L2 per row) at m 64..256 vs the table entry, ev us."""
    if _LSK is None or "lp" not in state or time.time() - t_start > 255:
        return
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(4321)
    lp = dict(state["lp"])
    for l in ("router", "qkv_gate", "pooler"):
        if l not in lp:
            lp[l] = _lsk_pack_hilo(state["router_hi"], state["router_lo"]) if l == "router" else _lsk_pack(weights[l])
    lines = []
    for layer, m, vars_ in (("router", 64, (13, 11)), ("router", 128, (13, 11)), ("router", 256, (13, 11)),
                            ("qkv_gate", 64, (8, 15)), ("qkv_gate", 128, (8, 15)), ("pooler", 128, (8, 15))):
        if time.time() - t_start > 270:
            lines.append("BUDGET")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, dev)
        ref = x.double() @ weights[layer][:n].double().T
        inc = state["table"][(layer, m)]
        parts = [f"inc {_graph_time(lambda: _run(inc, layer, x, n, state), flush, 15):.2f}:{_fmt(inc)}"]
        for var in vars_:
            for s in (2, 4, 8):
                cfg = (var, s, 1, 0)
                try:
                    o = _lsk_run(cfg, x, lp[layer], n, layer == "router")
                    torch.cuda.synchronize()
                    e = float((o.double() - ref).norm() / ref.norm())
                    t = _graph_time(lambda: _lsk_run(cfg, x, lp[layer], n, layer == "router"), flush, 15)
                    parts.append(f"L{var}s{s} {t:.2f}{'' if e < (2e-5 if layer == 'router' else 5e-3) else ' BAD'}")
                except Exception as ex:  # noqa: BLE001
                    parts.append(f"L{var}s{s} ERR {type(ex).__name__}")
                    torch.cuda.synchronize()
        lines.append(f"LAB lskrows {layer[:3]}{m} " + " ".join(parts))
    del flush, lp
    torch.cuda.empty_cache()
    print("\n".join(lines), flush=True)
