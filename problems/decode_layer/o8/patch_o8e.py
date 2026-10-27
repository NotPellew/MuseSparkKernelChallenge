"""O8e (decode round 8, chain-tax follow-up): in-layer A/B (TUNE10, adopting by 0.3%) of lsk PDL modes for the two
largest weight streams after a boundary kernel, at T 1/8/16/32 (sliding + full, graph replay, cold L2):
  base  | pool1: pooler lsk PDL mode 1 (its first D weight chunks per warp, 16-64 KB per CTA, issued into registers
  BEFORE griddepcontrol.wait, i.e. while the attention boundary still runs: the boundary cluster kernel triggers its
  dependents right after its own wait) | pool2: pooler mode 2 (wait first, PDL hides only the launch) |
  unp1: unpooler mode 1 (after the MoE combine) | pu1: both mode 1.
The chain-tax lab (78cb3f9e43a043e7) measured PDL + 32 KB pre-stage per CTA at -7.3 us over 7 stages vs PDL alone;
lsk mode 1 lost 2-7 us per layer in R3-1 (before the cluster boundaries, whose early trigger lets the pooler's CTAs
start during the boundary). This decides whether weight pre-issue before the wait pays in-layer now.
usage: python patch_o8e.py <cand_o8a_frozen.py> <out.py>"""
import sys

src = open(sys.argv[1]).read()


def sub(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:80])
    src = src.replace(old, new)


tune = '''
# ============================================================================ round o8e: lsk PDL pre-issue A/B (prepare only)
TUNE10 = True
TUNE10_ADOPT = True
TUNE10_BUDGET_S = 70.0
TUNE10_FORCE_LOCAL = False  # local testing only
TUNE10_ORDER = (1, 16, 8, 32)


def _lsk_mode(c, upd):
    return (c[0], tuple(c[1][:4]) + (upd,), c[2]) if c[0] == "lsk" else None


def _tune10(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in TUNE10_ORDER:
        if time.time() - t0 > TUNE10_BUDGET_S or _over_guard():
            lines.append(f"[o8e] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b])
        if not base.get("pdl"):
            continue
        cands = [("base", base)]
        p1, p2 = _lsk_mode(base["pooler"], 1), _lsk_mode(base["pooler"], 2)
        u1 = _lsk_mode(base["unpooler"], 1)
        if p1 is not None and base["pooler"][1][4] != 1:
            cands.append(("pool1", dict(base, pooler=p1)))
        if p2 is not None and base["pooler"][1][4] != 2:
            cands.append(("pool2", dict(base, pooler=p2)))
        if u1 is not None and base["unpooler"][1][4] != 1:
            cands.append(("unp1", dict(base, unpooler=u1)))
            if p1 is not None and base["pooler"][1][4] != 1:
                cands.append(("pu1", dict(base, pooler=p1, unpooler=u1)))
        if len(cands) == 1:
            continue
        state["plans"][b] = _ab8(state, b, cands, flush, lines, "o8e", ("sliding", "full"))
    # stage attribution of the adopted plans on the FULL layer (prefix graphs; the sliding ones are in O8-1's log)
    for b in (1, 16, 32, 8):
        if time.time() - t0 > TUNE10_BUDGET_S + 20 or _over_guard():
            break
        try:
            data, nloc = _o8_data(state, b, "full", state["plans"][b])
            plan, cum, prev, parts = state["plans"][b], [], 0.0, []
            for k in range(1, len(STAGES) + 1):
                pk = dict(plan, _stop=k if k < len(STAGES) else 99)
                cum.append(_graph_time(lambda: _layer(data, state, pk), flush, reps=11))
            for nm, c in zip(STAGES, cum):
                parts.append(f"{nm}{c - prev:.1f}")
                prev = c
            lines.append(f"[o8e] STG T{b}f: " + " ".join(parts) + f" ={cum[-1]:.1f}")
            del data
        except Exception as e:  # noqa: BLE001
            lines.append(f"[o8e] STG T{b}f: ERR {type(e).__name__}: {str(e)[:60]}")
    del flush
    print(f"[tune10] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\\n".join(lines), flush=True)
    print("[plans_o8e] " + repr({b: {k: state["plans"][b][k] for k in ("pooler", "unpooler")}
                                 for b in (1, 8, 16, 32)}), flush=True)


'''
sub("# ============================================================================ API\n",
    tune + "# ============================================================================ API\n")
sub('''    if TUNE3B and _bnd_mod(state) is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):''',
    '''    if TUNE10 and state.get("lsk") is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE10_FORCE_LOCAL):
        plans0o10 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune10(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune10] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0o10
        if not TUNE10_ADOPT:
            state["plans"] = plans0o10
    if TUNE3B and _bnd_mod(state) is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):''')
open(sys.argv[2], "w").write(src)
print("ok", sys.argv[2])
