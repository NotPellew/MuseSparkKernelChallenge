"""Orchestrator round 8 (decode_layer): plans + in-prepare A/B for the r15 MoE kernels in-layer.

On top of make_r15.py's output:
  * O8_PLANS: K1 not PDL-launched at T128/256 (R7-LAB2 5a3a6944b3724547: r14 K1 with PDL gave back most of its gain
    there, T128 -1.4 vs -12.4 us, T256 -0.7 vs -8.0); T <= 64 keep k1pdl=1;
  * TUNE8 (prepare only, adopting by TUNE3_MARGIN): per bucket, sliding + full layer, graph replay, cold L2:
      T 1/8/16/32: r15 R1 table (base) vs the r14 "M" table (mk1/mk2 = MS_ALTS);
      T 128/256:   K1 without PDL (base) vs with PDL;
    the T<=8 inputs are the seed (of 6) whose routing hits the most local experts; then stage attribution.
usage: python patch_o8.py <in.py> <out.py> [tune|frozen]
"""
import sys

src = open(sys.argv[1]).read()
mode = sys.argv[3] if len(sys.argv) > 3 else "tune"


def sub(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:80])
    src = src.replace(old, new)


plans = '''
# Orchestrator round 8: r15 MoE kernels (o8/make_r15.py); K1 not PDL-launched at T128/256 (R7-LAB2 5a3a6944b3724547).
O8_PLANS = {128: dict(k1pdl=0), 256: dict(k1pdl=0)}
for _b, _u in O8_PLANS.items():
    DEFAULT_PLANS[_b].update(_u)
'''
anchor = "SL_TABLE.update({(1, 8, 1): (16, 0, 16), (16, 1, 1): (8, 0), (16, 8, 1): (4, 0, 16)})"
i = src.index(anchor)
j = src.index("\n", i) + 1
src = src[:j] + plans + src[j:]

tune = '''
# ============================================================================ round o8: r15 MoE A/B (prepare only)
TUNE8 = %s
TUNE8_ADOPT = True
TUNE8_BUDGET_S = 80.0
TUNE8_FORCE_LOCAL = False  # local testing only
TUNE8_ORDER = (16, 32, 8, 128, 256, 1)
O8_MS_EXTRA = TUNE8  # compile the r14 M variants (MS_ALTS) for the A/B


def _o8_data(state, b, layer, plan):
    """Synthetic input of bucket b; for T <= 8 the seed (of 6) whose routing hits the most local experts."""
    dev = state["qkv_gate"].device
    batch, q_len = SWEEP_SHAPES[b]
    base_seed = 800 + 10 * b + (layer == "full")
    if batch * q_len > 8:
        return _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=base_seed), -1
    best, best_n = None, -1
    for s in range(6):
        data = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=base_seed + 1000 * s)
        ids = _layer(data, state, plan)[2]
        n = int(((ids >= 0) & (ids < LOCAL_EXPERTS)).sum())
        if n > best_n:
            best, best_n = data, n
        else:
            del data
    torch.cuda.synchronize()
    return best, best_n


def _ab8(state, b, cands, flush, lines, tag, layers, adopt=True):
    """_ab4 with _o8_data inputs (local-expert-hitting seeds at T <= 8)."""
    base_name = cands[0][0]
    score = {n: 0.0 for n, _ in cands}
    bad = set()
    for layer in layers:
        data, nloc = _o8_data(state, b, layer, cands[0][1])
        ref = _snapshot(data, state, cands[0][1])
        graphs, ts = {}, {}
        for ci, (name, plan) in enumerate(cands):
            if name in bad:
                continue
            ran, ok, msg = _run_checked(data, state, plan, None if ci == 0 else ref)
            if not ok:
                bad.add(name)
                lines.append(f"[{tag}] T{b}{layer[0]} {name}: BAD {msg}")
                continue
            if ran is not plan:
                plan = ran
                cands[ci] = (name, ran)
            try:
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    _layer(data, state, plan)
                torch.cuda.current_stream().wait_stream(st)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _layer(data, state, plan)
                graphs[name] = g
                ts[name] = []
            except Exception as e:  # noqa: BLE001
                bad.add(name)
                lines.append(f"[{tag}] T{b}{layer[0]} {name}: GRAPH ERR {type(e).__name__}: {str(e)[:80]}")
        if base_name not in graphs:
            lines.append(f"[{tag}] T{b}{layer[0]}: no baseline graph, bucket skipped")
            return cands[0][1]
        for _ in range(TUNE3_ROUNDS):
            for name, g in graphs.items():
                ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(TUNE_REPS)]
                for e0, e1 in ev:
                    flush.sum()
                    e0.record()
                    g.replay()
                    e1.record()
                torch.cuda.synchronize()
                v = sorted(e0.elapsed_time(e1) * 1e3 for e0, e1 in ev)
                ts[name].append(v[len(v) // 2])
        med = {n: statistics.median(v) for n, v in ts.items()}
        for n in score:
            if n in med:
                score[n] += med[n] / med[base_name]
            else:
                bad.add(n)
        lines.append(f"[{tag}] T{b}{layer[0]}" + (f" (loc {nloc})" if nloc >= 0 else "") + " " + " ".join(
            f"{n}={med[n]:.1f}({min(ts[n]):.1f}-{max(ts[n]):.1f})" for n in med))
        del graphs, data, ref
        torch.cuda.empty_cache()
    ok = {n: v for n, v in score.items() if n not in bad}
    pick = min(ok, key=ok.get) if ok else base_name
    if pick != base_name and ok[pick] > ok.get(base_name, float(len(layers))) - TUNE3_MARGIN * len(layers):
        pick = base_name
    if not adopt:
        lines.append(f"[{tag}] T{b} LAB score " + " ".join(f"{n}={v:.4f}" for n, v in ok.items()) + f" (best {pick})")
        return dict(cands[0][1])
    lines.append(f"[{tag}] T{b} score " + " ".join(f"{n}={v:.4f}" for n, v in ok.items()) + f" -> {pick}")
    return dict(cands[[n for n, _ in cands].index(pick)][1])


def _tune8(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in TUNE8_ORDER:
        if time.time() - t0 > TUNE8_BUDGET_S or _over_guard():
            lines.append(f"[o8] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b])
        if base.get("moe", "ms") != "ms" or state.get("ms") is None:
            continue
        cands = [("r15" if b in MS_ALTS else "np" if not base.get("k1pdl") else "p", base)]
        if b in MS_ALTS:
            a1, a2 = MS_ALTS[b]
            cands.append(("m14", dict(base, mk1=a1[0], mk2=a2[0])))
        elif b >= 128:
            cands.append(("p" if not base.get("k1pdl") else "np", dict(base, k1pdl=0 if base.get("k1pdl") else 1)))
        state["plans"][b] = _ab8(state, b, cands, flush, lines, "o8", ("sliding", "full"))
    # stage attribution of the adopted plans (prefix graphs, sliding layer)
    for b in (1, 16, 32, 128, 8, 256):
        if time.time() - t0 > TUNE8_BUDGET_S + 20 or _over_guard():
            break
        try:
            batch, q_len = SWEEP_SHAPES[b]
            data, nloc = _o8_data(state, b, "sliding", state["plans"][b])
            plan, cum, prev, parts = state["plans"][b], [], 0.0, []
            for k in range(1, len(STAGES) + 1):
                pk = dict(plan, _stop=k if k < len(STAGES) else 99)
                cum.append(_graph_time(lambda: _layer(data, state, pk), flush, reps=11))
            for nm, c in zip(STAGES, cum):
                parts.append(f"{nm}{c - prev:.1f}")
                prev = c
            lines.append(f"[o8] STG T{b}s: " + " ".join(parts) + f" ={cum[-1]:.1f}")
            del data
        except Exception as e:  # noqa: BLE001
            lines.append(f"[o8] STG T{b}s: ERR {type(e).__name__}: {str(e)[:60]}")
    del flush
    print(f"[tune8] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\\n".join(lines), flush=True)
    print("[plans_o8] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                for b in (1, 8, 16, 32, 128, 256)}), flush=True)


''' % ("True" if mode == "tune" else "False")
sub("# ============================================================================ API\n",
    tune + "# ============================================================================ API\n")

sub('''    if TUNE3B and _bnd_mod(state) is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):''',
    '''    if TUNE8 and state.get("ms") is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE8_FORCE_LOCAL):
        plans0o8 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune8(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune8] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0o8
        if not TUNE8_ADOPT:
            state["plans"] = plans0o8
    if TUNE3B and _bnd_mod(state) is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):''')
# MS_ALTS / O8_MS_EXTRA live in the MS block (defined before the plans); TUNE8 is defined later: the MS block reads
# O8_MS_EXTRA at _ms_setup time (prepare), so set it from TUNE8 here.
sub("O8_MS_EXTRA = False  # compile MS_ALTS too (the o8 A/B check only)\n",
    "O8_MS_EXTRA = False  # compile MS_ALTS too (the o8 A/B check only; set from TUNE8 below)\n")
open(sys.argv[2], "w").write(src)
print("ok", sys.argv[2], mode)
