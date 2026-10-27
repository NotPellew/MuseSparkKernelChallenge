
# ---- r15 lab stream (MOE_LAB): contiguous streaming read of the exact active experts' packed codes = reference DRAM
# rate for the bytes K1 / K2 read; printed per bucket next to the kernels' probes
FEATURES = dict(FEATURES)
FEATURES["LAB"] = 1


def _lab_stream_lines(state, bs, datas, flush, lines):
    if not hasattr(_EXT, "lab_stream"):
        lines.append("[lab] no lab_stream")
        return
    dev = flush.device
    out = torch.zeros(4, dtype=torch.int32, device=dev)
    tiny = torch.zeros(1, device=dev)
    emp = _graph_time(lambda: tiny.add_(1), flush, reps=9)
    for name in ("w13", "w2"):
        q = state[name + "_q"]
        ev = q[0].numel() // 4   # uint4 per expert (codes only)
        res = {}
        for d in datas:
            ids = d["topk_ids"]
            el = torch.unique(ids[(ids >= 0) & (ids < 32)]).to(torch.int32).contiguous()
            ne = int(el.numel())
            mb = ne * ev * 16 / 1e6
            for tag, C, u in (("g264u8", max(1, round(264 / ne)), 8), ("g528u8", max(1, round(528 / ne)), 8),
                              ("g264u16", max(1, round(264 / ne)), 16), ("g1056u4", max(1, round(1056 / ne)), 4)):
                t = _graph_time(lambda: _EXT.lab_stream(q, el, ev, C, u, out), flush, reps=9)
                res.setdefault(tag, []).append((t, mb, ne))
        lines.append(f"bs{bs} LABSTREAM {name} codes empty={emp:.2f} " + " | ".join(
            f"{tag}: " + ",".join(f"{mb:.0f}MB/{ne}e {t:.2f}us {mb / max(t - emp, 1e-3) / 1e3:.2f}TB/s" for t, mb, ne in v)
            for tag, v in res.items()))
