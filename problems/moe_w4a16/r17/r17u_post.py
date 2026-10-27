
# ---- r17 U rider: block-ordered stream (lab_stream2) vs r15 lab_stream on the touched experts' w13 codes, and the same
# block-ordered read of a fresh contiguous buffer of equal size (scattered-expert vs contiguous placement)
def _lab_stream2_lines(state, bs, datas, flush, lines):
    if not hasattr(_EXT, "lab_stream2"):
        lines.append("[lab] no lab_stream2")
        return
    dev = flush.device
    out = torch.zeros(4, dtype=torch.int32, device=dev)
    tiny = torch.zeros(1, device=dev)
    emp = _graph_time(lambda: tiny.add_(1), flush, reps=9)
    q = state["w13_q"]
    ev = q[0].numel() // 4
    for d in datas[:2]:
        ids = d["topk_ids"]
        el = torch.unique(ids[(ids >= 0) & (ids < 32)]).to(torch.int32).contiguous()
        ne = int(el.numel())
        mb = ne * ev * 16 / 1e6
        fresh = torch.empty((ne * ev * 4,), dtype=torch.int32, device=dev)
        fresh.random_()
        elf = torch.arange(ne, dtype=torch.int32, device=dev)
        res = []
        for tag, fn in (("slab264u8", lambda: _EXT.lab_stream(q, el, ev, max(1, round(264 / ne)), 8, out)),
                        ("blk264u16", lambda: _EXT.lab_stream2(q, el, ev, 264, 16, 1, out)),
                        ("blk528u8", lambda: _EXT.lab_stream2(q, el, ev, 528, 8, 1, out)),
                        ("blk1056u4", lambda: _EXT.lab_stream2(q, el, ev, 1056, 4, 1, out)),
                        ("blk528u16", lambda: _EXT.lab_stream2(q, el, ev, 528, 16, 1, out)),
                        ("blk528u8v", lambda: _EXT.lab_stream2(q, el, ev, 528, 8, 0, out)),
                        ("fresh528u8", lambda: _EXT.lab_stream2(fresh, elf, ev, 528, 8, 1, out)),
                        ("fresh264u16", lambda: _EXT.lab_stream2(fresh, elf, ev, 264, 16, 1, out))):
            t = statistics.median(_graph_time(fn, flush, reps=9) for _ in range(3))
            res.append(f"{tag} {t:.1f}us {mb / max(t - emp, 1e-3) / 1e3:.2f}TB/s")
        lines.append(f"bs{bs} U2 {mb:.0f}MB/{ne}e empty={emp:.2f} " + " | ".join(res))
        del fresh
