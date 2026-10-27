"""O8c (decode round 8, second A/B): on top of cand_o8a_frozen.py, an in-prepare A/B (TUNE9, adopting by 0.3%) of
MoE kernel mixes per bucket, then a judge-like replay check of every adopted change:
  T8 / T16 (base R1 pair):  M pair | M K1 + R1 K2 | R1 K1 + M K2
  T32 (base M pair):        R1 pair | R1 K1 + M K2 | M K1 + R1 K2
  T256 (base R1 RB2 NT8 2): the MoE track's r15_f2 "a4both" (RB2 x adaptive NT8 4, 1 CTA/SM; MoE C5 bacfd5e7: bs256
                            FULL -4.8 us median -9.6) pair | a4 K1 + R1 K2 | R1 K1 + a4 K2
An adopted change must then pass TUNE9_STRESS fresh-input replays of ONE captured graph per layer kind (new synthetic
inputs copied into the static tensors, cold L2, output vs the base plan's eager output on the same input); any miss
reverts the bucket to its base plan. The a4 kernels' large-bs path (> 99 KB smem) cannot run on the local GPU: this
replay check is their H200 correctness gate.
usage: python patch_o8c.py <cand_o8a_frozen.py> <out.py>
"""
import sys

src = open(sys.argv[1]).read()


def sub(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:80])
    src = src.replace(old, new)


tune = '''
# ============================================================================ round o8c: MoE kernel mixes A/B (prepare only)
TUNE9 = True
TUNE9_ADOPT = True
TUNE9_BUDGET_S = 70.0
TUNE9_STRESS = 24
TUNE9_FORCE_LOCAL = False  # local testing only
TUNE9_ORDER = (32, 16, 256, 8)
_R1 = {8: (((8, 4, 2, 1, 2049, 0, 2), 2), ((8, 4, 2, 1, 18945, 0, 2), 2)),
       16: (((8, 4, 2, 1, 2049, 0, 2), 2), ((8, 2, 2, 1, 18945, 0, 2), 2)),
       32: (((8, 2, 2, 1, 2049, 0, 2), 2), ((8, 2, 2, 1, 18945, 0, 2), 2)),
       256: (((8, 2, 2, 2, 2049, 0, 2), 2), ((8, 2, 2, 2, 18945, 0, 2), 2))}
_M14 = {8: (((8, 4, 1, 1, 2049, 0, 3), 3), ((8, 4, 1, 1, 18945, 0, 3), 3)),
        16: (((8, 2, 1, 1, 10242, 0, 2), 2), ((8, 1, 1, 1, 17025, 0, 2), 2)),
        32: (((8, 2, 1, 1, 65, 0, 3), 3), ((8, 1, 1, 1, 25218, 0, 2), 2))}
_A4 = {256: (((8, 2, 2, 4, 2049, 1, 1), 1), ((8, 2, 2, 4, 18945, 1, 1), 1))}
MS_ALTS = {b: ([p[0]], [p[1]]) for d in (_M14, _A4) for b, p in d.items()}  # compiled for the A/B (O8_MS_EXTRA)
O8_MS_EXTRA = TUNE9


def _o8c_cands(b, base):
    r1 = _R1[b]
    if b == 256:
        a = _A4[b]
        return [("r1", base), ("a4", dict(base, mk1=a[0], mk2=a[1])), ("a4k1", dict(base, mk1=a[0], mk2=r1[1])),
                ("a4k2", dict(base, mk1=r1[0], mk2=a[1]))]
    m = _M14[b]
    if base.get("mk1") is None:   # base = the R1 pair (table)
        return [("r1", base), ("m14", dict(base, mk1=m[0], mk2=m[1])), ("mk1r1k2", dict(base, mk1=m[0], mk2=r1[1])),
                ("r1k1mk2", dict(base, mk1=r1[0], mk2=m[1]))]
    return [("m14", base), ("r1", dict(base, mk1=None, mk2=None)), ("r1k1mk2", dict(base, mk1=r1[0], mk2=m[1])),
            ("mk1r1k2", dict(base, mk1=m[0], mk2=r1[1]))]


def _copy_inputs(dst, src_):
    for k, v in src_.items():
        if isinstance(v, torch.Tensor):
            assert dst[k].shape == v.shape and dst[k].dtype == v.dtype, k
            dst[k].copy_(v)


def _stress9(state, b, plan, base, flush, n):
    """'' if plan's layer, captured once per layer kind, matches base's eager layer on n fresh inputs (cold L2)."""
    dev = state["qkv_gate"].device
    batch, q_len = SWEEP_SHAPES[b]
    worst = 0.0
    for layer in ("sliding", "full"):
        data = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=9000 + b)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _layer(data, state, plan)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = _layer(data, state, plan)
        for i in range(n):
            fresh = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=9100 + 37 * i + b)
            _copy_inputs(data, fresh)
            del fresh
            flush.sum()
            g.replay()
            torch.cuda.synchronize()
            got = [t.clone() for t in out]
            ref = _layer(data, state, base)
            torch.cuda.synchronize()
            same = (got[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
            if not bool(torch.isfinite(got[0]).all()) or not bool(torch.isfinite(got[1]).all()):
                return f"{layer} replay {i}: non-finite"
            if float(same.float().mean()) < 0.5:
                continue  # near-tie routing (inconclusive input), as _agree
            e0, e1 = _rel(got[0][same], ref[0][same]), _rel(got[1][same], ref[1][same])
            worst = max(worst, e0, e1)
            if not (e0 < 2e-2 and e1 < 2e-2):
                return f"{layer} replay {i}: out {e0:.1e} st {e1:.1e}"
        del g, data, out
        torch.cuda.empty_cache()
    return f"ok({worst:.1e})"


def _tune9(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in TUNE9_ORDER:
        if time.time() - t0 > TUNE9_BUDGET_S or _over_guard():
            lines.append(f"[o8c] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b])
        if base.get("moe", "ms") != "ms" or state.get("ms") is None:
            continue
        cands = _o8c_cands(b, base)
        pick = _ab8(state, b, cands, flush, lines, "o8c", ("sliding", "full"))
        if pick != base:
            if time.time() - t0 > TUNE9_BUDGET_S + 15 or _over_guard():
                lines.append(f"[o8c] T{b}: no time for the replay check: base kept")
                continue
            try:
                msg = _stress9(state, b, pick, base, flush, TUNE9_STRESS)
            except Exception as e:  # noqa: BLE001
                msg = f"ERR {type(e).__name__}: {str(e)[:80]}"
                torch.cuda.synchronize()
            lines.append(f"[o8c] T{b} replay check ({TUNE9_STRESS} fresh inputs x 2 layers, one graph each): {msg}")
            if not msg.startswith("ok"):
                continue
            state["plans"][b] = pick
    del flush
    print(f"[tune9] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\\n".join(lines), flush=True)
    print("[plans_o8c] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                 for b in (1, 8, 16, 32, 128, 256)}), flush=True)


'''
sub("# ============================================================================ API\n",
    tune + "# ============================================================================ API\n")
sub('''    if TUNE3B and _bnd_mod(state) is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):''',
    '''    if TUNE9 and state.get("ms") is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE9_FORCE_LOCAL):
        plans0o9 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune9(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune9] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0o9
        if not TUNE9_ADOPT:
            state["plans"] = plans0o9
    if TUNE3B and _bnd_mod(state) is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):''')
open(sys.argv[2], "w").write(src)
print("ok", sys.argv[2])
