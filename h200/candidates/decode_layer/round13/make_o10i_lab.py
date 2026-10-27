"""LAB14 (CHECK ONLY, never submit): cand_o10i_frozen.py (kernel_fn = o10i's plans: the MoE track's r18_fb table, so the
check's score is one judge sample of o10i plain) + an in-prepare paired A/B of the MoE kernel TABLE ENTRIES per T bucket,
r18_fb's entry vs r17_fe's entry, both on the L13 code layout (the layout is global: one repack per build, lossless and
bit-identical, so it is not A/B'd; r17's entries run L13 dequant here = a slightly faster r17 than the board's).
A/B = whole-layer CUDA-graph replays of the file's own plan with only the MoE table choice (plan keys mk1 / mk2 / mdf)
changed, cold L2 (512 MB flush before every replay), LAB14_ROUNDS order-alternated rounds of TUNE_REPS replays, medians
and per-round paired ratios; every candidate is checked against the base on the same input first (same experts,
h / cache rows within 6e-2 as _agree, outputs within 1e-2 of the base on tokens with the same experts).
Inputs: _synthetic_input (page 1, agentic) with the stream re-drawn from LAB14_NSEED seeds, keeping the one whose busiest
32-expert range (local_start set to it, as the judge does) is closest to the judge-mean routing of the MoE track's
generator (pairs / distinct experts / busiest expert's tokens; o13/route_targets.log), so the hot-expert sizes the
adaptive 16-token tiles act on are the judge's; each part prints its stats.
Parts (verify/decode shapes of the 12 loads; sliding and full, 1-2 inputs each; ctx 80000, B x L):
  T8   (1x8):   r18 (K1 with 2 k-slices) vs r17 (K1 KS4)
  T16  (16x1):  r18 (DF off, bucket 16 = r17's entry + L13) vs DF on (pdl field 163; the round-10 LAB13 decision re-run)
  T32  (32x1):  r18 (a2 K1 + a2 K2) vs r17 (K1 / K2 8-token tiles) vs a2k1 (a2 K1 + r17 K2) vs a2k2
  T128 (16x8):  r18 (a2 K1 + a2 K2, FL 3) vs r17
  T256 (32x8):  r18 (a4 K1 + K2) vs a4a2k2 (a2 K2 behind the dequant-once K1; the MoE track measured -0.64 us, refuted)
  nearby T48 (48x1) s/f and T64 (64x1) s: r18 vs r17
The r17 T128 K1 (8, 2, 2, 2, 67110913, 0, 2) is the one variant r18's table no longer instantiates; the lab compiles it
in the same MS build (15 variants instead of 14).
usage: python o13/make_o10i_lab.py cand_o10i_frozen.py o13/cand_o10i_lab.py"""
import hashlib
import sys

base_path, out_path = sys.argv[1:3]
s = open(base_path).read()


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


assert "(r18 FB)" in s and "def _ms_df_check(st):" in s and "cz block" not in s[:200]

# the r17 T128 K1 joins the one MS build
s = rep(s, '''    if O8_MS_EXTRA:
        for a1, a2 in MS_ALTS.values():''', '''    if LAB14:  # lab only: r17_fe's bucket-128 K1 (8-token tiles), the one variant r18's table dropped
        out.add((8, 2, 2, 2, 67110913, 1, 2, 0, 0))
    if O8_MS_EXTRA:
        for a1, a2 in MS_ALTS.values():''')

# plan key "mdf": the MS choice's pdl field (1 = DF off, same DFL kernels)
s = rep(s, '''        if plan.get("mkn") is not None:
            mch = tuple(mch[:5]) + tuple(plan["mkn"])
        mo = _ms_moe(''', '''        if plan.get("mkn") is not None:
            mch = tuple(mch[:5]) + tuple(plan["mkn"])
        if plan.get("mdf") is not None:  # LAB14 only: DF on / off A/B
            mch = tuple(mch[:4]) + (plan["mdf"],) + tuple(mch[5:])
        mo = _ms_moe(''')

s = rep(s, '''    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:
        print("[plans] "''', '''    _warm_plans(state)
    torch.cuda.synchronize()
    if LAB14 and (torch.cuda.get_device_capability(dev)[0] == 9 or LAB14_FORCE_LOCAL):
        plans14 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _lab14(state)
        except Exception as e:  # noqa: BLE001
            print(f"[lab14] failed: {type(e).__name__}: {e}", flush=True)
        finally:
            state["plans"] = plans14
            torch.cuda.synchronize()
    if not TUNE:
        print("[plans] "''')

lab = r'''


# ============================================================================ LAB14 (CHECK ONLY; o13/make_o10i_lab.py)
LAB14 = True
LAB14_FORCE_LOCAL = False  # local testing only
LAB14_ROUNDS = 8
LAB14_NSEED = 6
LAB14_END_S = 268.0  # start no part past this prepare time (the judge kills prepare at 300 s)
# judge-mean routing of the MoE track's generator on the busiest 32-expert range (o13/route_targets.log, 120 seeds):
# T -> (local pairs, distinct local experts, tokens of the busiest expert)
LAB14_TARGET = {8: (13.8, 8.22, 4.15), 16: (25.6, 11.48, 7.58), 32: (50.3, 15.69, 14.66),
                128: (190.8, 23.28, 53.48), 256: (395.2, 24.01, 130.75)}
_LAB14_SUMMARY: dict = {}
_LAB14_SEEN: set = set()

# r17_fe's table entries (K1, K2 variant keys (nw, ks, rb, nt8, dss, adapt, minb), CTAs/SM) per bucket
_L14_R17 = {
    8: {"mk1": ((8, 4, 2, 1, 67110913, 0, 2), 2)},
    32: {"mk1": ((8, 2, 2, 1, 67110913, 0, 2), 2), "mk2": ((8, 2, 2, 1, 67127809, 0, 2), 2)},
    128: {"mk1": ((8, 2, 2, 2, 67110913, 0, 2), 2), "mk2": ((8, 2, 2, 2, 67127809, 0, 2), 2)},
}
_L14_A2K2 = ((8, 2, 2, 2, 67127809, 1, 2), 2)


def _lab14_stats(ids):
    """(busiest 32-expert range, local pairs, distinct local experts, tokens of the busiest local expert)."""
    ids = ids.long()
    pairs = torch.bincount((ids // LOCAL_EXPERTS).flatten(), minlength=N_EXPERTS // LOCAL_EXPERTS)
    w = int(pairs.argmax())
    loc = ids[(ids >= LOCAL_EXPERTS * w) & (ids < LOCAL_EXPERTS * (w + 1))] - LOCAL_EXPERTS * w
    cnt = torch.bincount(loc, minlength=LOCAL_EXPERTS)
    nz = cnt[cnt > 0]
    return w, int(nz.sum()), int(nz.numel()), int(nz.max()) if nz.numel() else 0


def _lab14_data(state, batch, q_len, ctx, layer, dev, seed, plan):
    """_synthetic_input whose stream is the best of LAB14_NSEED draws by closeness of its busiest range's routing to the
    judge mean (when a target exists); local_start = that range (as the judge's case_fields)."""
    data = _synthetic_input(batch, q_len, ctx, layer, dev, seed=seed)
    T = batch * q_len
    tgt = LAB14_TARGET.get(T)
    best = None
    for k in range(LAB14_NSEED if tgt else 1):
        if k:
            gen = torch.Generator(device=dev).manual_seed(seed * 131 + k)
            stream = torch.randn((T, HIDDEN), generator=gen, device=dev)
            stream = stream + 0.7 * torch.randn((1, HIDDEN), generator=gen, device=dev)
            data["stream"].copy_(stream)
            data["attn_input"].copy_((stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.bfloat16))
        snap = _snapshot(data, state, plan)
        w, p, e, m = _lab14_stats(snap[2])
        j = 1e9 if not tgt else abs(p / tgt[0] - 1) + abs(e / tgt[1] - 1) + 0.5 * abs(m / tgt[2] - 1)
        if best is None or j < best[0]:
            best = (j, k, w, p, e, m, data["stream"].clone(), data["attn_input"].clone())
    j, k, w, p, e, m, stream, ai = best
    data["stream"].copy_(stream)
    data["attn_input"].copy_(ai)
    data["local_start"].fill_(LOCAL_EXPERTS * w)
    return data, f"draw {k} range {w} pairs {p} experts {e} max {m}" + (f" (target {tgt[0]:.0f}/{tgt[1]:.1f}/{tgt[2]:.1f})" if tgt else "")


def _lab14_choice(state, T, plan):
    mch = _ms_pick(state["ms"], T)
    if plan.get("mk1") is not None:
        k, cps = plan["mk1"]
        mch = (_ms_vid(*k[:5], 1, 0, *k[5:]), cps) + tuple(mch[2:])
    if plan.get("mk2") is not None:
        k, cps = plan["mk2"]
        mch = tuple(mch[:2]) + (_ms_vid(*k[:5], 0, 0, *k[5:]), cps) + tuple(mch[4:])
    if plan.get("mdf") is not None:
        mch = tuple(mch[:4]) + (plan["mdf"],) + tuple(mch[5:])
    return f"K1 {_ms_VARIANTS[mch[0]][:5]}+{_ms_VARIANTS[mch[0]][8]}@{mch[1]} K2 {_ms_VARIANTS[mch[2]][:5]}+{_ms_VARIANTS[mch[2]][8]}@{mch[3]} pdl {mch[4]}"


def _lab14_pair(state, data, cands, flush, tag, group):
    T = data["config"]["tokens"]
    ref = _snapshot(data, state, cands[0][1])
    graphs, ts = {}, {}
    for ci, (name, plan) in enumerate(cands):
        if ci:
            try:
                snap = _snapshot(data, state, plan)
            except Exception as e:  # noqa: BLE001
                print(f"[lab14] {tag} {name}: ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
                torch.cuda.synchronize()
                continue
            ok, conclusive, msg = _agree(snap, ref)
            same = (snap[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
            e_o = _rel(snap[0][same], ref[0][same]) if bool(same.any()) else 0.0
            e_s = _rel(snap[1][same], ref[1][same]) if bool(same.any()) else 0.0
            ok = ok and e_o < 1e-2 and e_s < 1e-2
            msg = f"vs base ids {float(same.float().mean()):.2f} out {e_o:.1e} st {e_s:.1e}"
            if not ok:
                print(f"[lab14] {tag} {name}: BAD {msg}", flush=True)
                continue
        else:
            msg = "base"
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
            if (group, name) not in _LAB14_SEEN:   # the variants once per group, the checks every time (compact)
                _LAB14_SEEN.add((group, name))
                print(f"[lab14] {tag} {name}: {_lab14_choice(state, T, plan)} | {msg}", flush=True)
            else:
                print(f"[lab14] {tag} {name}: {msg}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[lab14] {tag} {name}: GRAPH ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
            torch.cuda.synchronize()
    names = list(graphs)
    if not names or names[0] != cands[0][0]:
        print(f"[lab14] {tag}: no base graph", flush=True)
        return
    for r in range(LAB14_ROUNDS):
        for name in (names if r % 2 == 0 else names[::-1]):
            g = graphs[name]
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(TUNE_REPS)]
            for a, e in ev:
                flush.sum()
                a.record()
                g.replay()
                e.record()
            torch.cuda.synchronize()
            v = sorted(a.elapsed_time(e) * 1e3 for a, e in ev)
            ts[name].append(v[len(v) // 2])
    med = {n: statistics.median(v) for n, v in ts.items()}
    b0 = names[0]
    parts = []
    for n in names:
        pr = statistics.median([b / c for b, c in zip(ts[b0], ts[n])])
        parts.append(f"{n}={med[n]:.1f} ({min(ts[n]):.1f}-{max(ts[n]):.1f}) x{pr:.4f}")
        if n != b0:
            _LAB14_SUMMARY.setdefault((group, n), []).append(pr)
    print(f"[lab14] {tag} " + " | ".join(parts), flush=True)
    del graphs
    torch.cuda.synchronize()


def _lab14(state):
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    t0 = time.time()
    P = state["plans"]
    print(f"[lab14] MS table: " + "; ".join(f"{b}: {_lab14_choice(state, b, {})}" for b in (1, 4, 8, 16, 32, 128, 256)),
          flush=True)
    parts = []   # (tag, group, batch, q_len, layer, seed, plan bucket (None = plan_for), candidates)

    def add(tag, group, batch, q_len, layer, seed, pb, cands):
        parts.append((tag, group, batch, q_len, layer, seed, pb, cands))

    for layer in ("sliding", "full"):
        add(f"T8{layer[0]}", "T8", 1, 8, layer, 1401, 8, [("r18", {}), ("r17", dict(_L14_R17[8]))])
    for layer in ("sliding", "full"):
        add(f"T16{layer[0]}", "T16", 16, 1, layer, 1402, 16, [("r18", {}), ("dfon", {"mdf": 163})])
    for i, seed in enumerate((1403, 1413)):
        for layer in ("sliding", "full"):
            add(f"T32{layer[0]}#{i + 1}", "T32", 32, 1, layer, seed, 32,
                [("r18", {}), ("r17", dict(_L14_R17[32])), ("a2k1", {"mk2": _L14_R17[32]["mk2"]}),
                 ("a2k2", {"mk1": _L14_R17[32]["mk1"]})])
    for i, seed in enumerate((1404, 1414)):
        for layer in ("sliding", "full"):
            add(f"T128{layer[0]}#{i + 1}", "T128", 16, 8, layer, seed, 128, [("r18", {}), ("r17", dict(_L14_R17[128]))])
    for layer in ("sliding", "full"):
        add(f"T256{layer[0]}", "T256", 32, 8, layer, 1405, 256, [("r18", {}), ("a4a2k2", {"mk2": _L14_A2K2})])
    for layer in ("sliding", "full"):
        add(f"n48{layer[0]}", "n48", 48, 1, layer, 1406, None, [("r18", {}), ("r17", dict(_L14_R17[32]))])
    add("n64s", "n64", 64, 1, "sliding", 1407, None, [("r18", {}), ("r17", dict(_L14_R17[32]))])
    for tag, group, batch, q_len, layer, seed, pb, cands in parts:
        if time.time() - _PREP_T0[0] > LAB14_END_S:
            print(f"[lab14] {tag}: skipped (prepare at {time.time() - _PREP_T0[0]:.0f}s)", flush=True)
            continue
        T = batch * q_len
        base_plan = P[pb] if pb is not None else _plan_for(state, T)
        try:
            data, info = _lab14_data(state, batch, q_len, 80000, layer, dev, seed, base_plan)
            print(f"[lab14] {tag}: B{batch} L{q_len} ctx80000 {layer} {info}", flush=True)
            _lab14_pair(state, data, [(n, dict(base_plan, **u)) for n, u in cands], flush, tag, group)
        except Exception as e:  # noqa: BLE001
            print(f"[lab14] {tag}: ERR {type(e).__name__}: {str(e)[:160]}", flush=True)
            torch.cuda.synchronize()
        data = None
        torch.cuda.empty_cache()
    for (group, name), v in sorted(_LAB14_SUMMARY.items()):
        gm = math.exp(sum(math.log(x) for x in v) / len(v))
        print(f"[lab14] SUMMARY {group} {name} vs r18: geo x{gm:.4f} over {len(v)}: " + " ".join(f"{x:.4f}" for x in v),
              flush=True)
    print(f"[lab14] done in {time.time() - t0:.1f}s (prepare at {time.time() - _PREP_T0[0]:.0f}s)", flush=True)
'''
s = s.rstrip("\n") + "\n" + lab
s = s.replace('# okc: problem=muse_decode_layer\n"""', '# okc: problem=muse_decode_layer\n"""LAB14 CHECK FILE (o13/make_o10i_lab.py) - NOT A SUBMIT CANDIDATE.\n', 1)
open(out_path, "w").write(s)
print("wrote", out_path, hashlib.md5(s.encode()).hexdigest())
