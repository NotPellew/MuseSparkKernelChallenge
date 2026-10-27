"""o10 LAB13 (CHECK ONLY, never submit): cand_o10b_frozen.py + an in-prepare paired A/B lab (results printed only;
kernel_fn keeps o10b's frozen plans, so the check's score is one more judge sample of o10b's code).

A/Bs (whole-layer CUDA-graph replays, cold L2 (512 MB flush per replay), order-alternated interleaved rounds, every
candidate reference-checked against the file's own plan on the same input before timing):
  (A, the MoE FA bs1 K2 A/B, removed 05:05 UTC: the MoE track refuted FA on the judge, +2.4 us twice)
  B  T128 full  (v16f):  "mt" (wv9 s8 BN128 SYNC + merge_t) vs "wm" (+ wv_merge = o9i)
     T128 sliding (v16s): board sl2(6,0,16) vs "wvs8" / "wvs4" (wv9 BN64 OVL s8 / s4 + merge_t, non-FUSE after the
     layer's _qkv_post_kernel; attention R10-2 H5: tie at B16)
  C  T256 full  (v32f):  "mt" (s4 + merge_t) vs "wm"
     T256 sliding (v32s): board sl2(7,0) vs "wvs4" / "wvs2" (BN64 OVL + merge_t) / "wvs4b" (BN128 SYNC s4 + merge_t)
     (attention R10-2 H5: WV9 BN64 OVL s4 + merge_t 24.6 vs SL n7 30.0 us at B32 sliding verify)
  E  (o10e base) MoE r17 DFL on vs off in-layer at T128 / T256 / T16 / T8, sliding + full (runs first); T32:
     the plan's r14 M kernels (TUNE8 winner over r15 R1 by ~3.8 us) vs the table's DFL entry
  D  robustness (attention R10-2 H2: WV9 static split loses to FA3 h128 at MIXED spread): full verify B16 / B32,
     reference-like "mixed" lengths (log-normal around ctx 20K, up to 4x; page table 4 x ctx wide -> the a9 span guard
     takes the wv9 route), the file's route (wv9 + merge_t) vs the board route (a9_f off -> FA3 h128).
Sliding wv9 candidates need _wv9_usable to accept windows; the lab sets _LAB13_SLD[0] only while it runs.
usage: python make_o10lab.py <cand_o10b_frozen.py> <out.py>"""
import sys

base_path, out_path = sys.argv[1:3]
s = open(base_path).read()


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


TU_BASE = "(132, (128, 4, 2, 1, 32), 't')" in s  # o10d base: TU routes at T128f / T256f, sliding WV9 at T256s
# sliding wv9 only while the lab runs (o10c/o10d bases accept sliding "t" routes already)
if "sld_ok = (" not in s:
    s = rep(s, '''    return (state.get("wv9") is not None and cfg["window"] == 0 and 1 <= cfg["q_len"] <= 8 and 1 <= ns <= 192''',
            '''    return (state.get("wv9") is not None and (cfg["window"] == 0 or (_LAB13_SLD[0] and cfg["window"] <= 4096))
            and 1 <= cfg["q_len"] <= 8 and 1 <= ns <= 192''')
s = rep(s, "def _wv9_usable(state, cfg, wc):\n", "_LAB13_SLD = [False]\n\n\ndef _wv9_usable(state, cfg, wc):\n")

DF_BASE = "def _ms_df_check(st):" in s  # o10e base: MoE r17 DFL in the MS table
if DF_BASE:  # LAB13 E: plan key "mdf" overrides the MS choice's pdl field (1 = DF off, same kernels)
    s = rep(s, '''        if plan.get("mkn") is not None:
            mch = tuple(mch[:5]) + tuple(plan["mkn"])
        mo = _ms_moe(''', '''        if plan.get("mkn") is not None:
            mch = tuple(mch[:5]) + tuple(plan["mkn"])
        if plan.get("mdf") is not None:  # LAB13 only: DF on/off A/B
            mch = tuple(mch[:4]) + (plan["mdf"],) + tuple(mch[5:])
        mo = _ms_moe(''')

# hook after the warm-up (plans final); measurement only
s = rep(s, '''    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:
        print("[plans] "''', '''    _warm_plans(state)
    torch.cuda.synchronize()
    if LAB13 and (torch.cuda.get_device_capability(dev)[0] == 9 or LAB13_FORCE_LOCAL):
        plans13 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _lab13(state)
        except Exception as e:  # noqa: BLE001
            print(f"[lab13] failed: {type(e).__name__}: {e}", flush=True)
        finally:
            _LAB13_SLD[0] = False
            state["plans"] = plans13
            torch.cuda.synchronize()
    if not TUNE:
        print("[plans] "''')

lab = r'''


# ============================================================================ LAB13 (CHECK ONLY; o10/make_o10lab.py)
LAB13 = True
LAB13_FORCE_LOCAL = False  # local testing only
LAB13_ROUNDS = 8
LAB13_TU_BASE = __TU_BASE__
LAB13_DF_BASE = __DF_BASE__
LAB13_END_S = 268.0  # stop starting new parts past this prepare time (the judge's limit is 300 s)


def _lab13_input(batch, q_len, ctx, layer, dev, seed, spread):
    """_synthetic_input with the reference's spreads: "agentic" (ctx +- 7.5%), "mixed" (ctx * exp(z - 0.5),
    clamped to [16, 4 ctx]: many short requests, a long tail; page table 4 ctx + q_len wide)."""
    if spread == "agentic":
        return _synthetic_input(batch, q_len, ctx, layer, dev, seed=seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    T = batch * q_len
    z = torch.randn((batch,), generator=gen, device=dev)
    seq = (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long()
    max_pages = 4 * ctx + q_len
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    page_table = perm.view(batch, max_pages).clone()
    page_table[torch.arange(max_pages, device=dev)[None, :] >= (seq + q_len)[:, None]] = -1
    positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
    cache_loc = torch.gather(page_table.long(), 1, positions.view(batch, q_len)).reshape(-1)
    base = torch.randn((1 << 16, HKV * HD), generator=gen, device=dev).to(FP8)
    reps = -(-total // base.shape[0])
    k_cache = base.repeat(reps, 1)[:total].view(total, 1, HKV, HD).contiguous()
    v_cache = k_cache.flip(0).contiguous()
    stream = torch.randn((T, HIDDEN), generator=gen, device=dev)
    stream = stream + 0.7 * torch.randn((1, HIDDEN), generator=gen, device=dev)
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.bfloat16)
    one = torch.tensor(1.0, dtype=torch.float32, device=dev)
    sliding = layer == "sliding"
    return {
        "stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": (seq + q_len).to(torch.int32),
        "cu_seqlens_q": torch.arange(0, T + 1, q_len, dtype=torch.int32, device=dev), "scheduler_metadata": None,
        "k_cache": k_cache, "v_cache": v_cache, "k_scale": one, "v_scale": one.clone(),
        "page_table": page_table, "seq_lens": seq.to(torch.int32),
        "local_start": torch.zeros((1,), dtype=torch.int32, device=dev),
        "config": {"batch": batch, "q_len": q_len, "tokens": T, "hidden": HIDDEN, "num_q_heads": HQ,
                   "num_kv_heads": HKV, "head_dim": HD, "page_size": 1, "window": 2048 if sliding else 0,
                   "rope_theta": ROPE_THETA if sliding else 0.0, "qk_scale_factor": 5.4730064863875,
                   "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": N_EXPERTS, "top_k": TOP_K,
                   "local_experts": LOCAL_EXPERTS},
    }


def _lab13_pair(state, data, cands, flush, tag):
    """Check every candidate against the first on `data` (and print which attention route each takes), capture
    each as a graph, then LAB13_ROUNDS order-alternated rounds of TUNE_REPS cold-L2 replays; prints medians and
    the paired ratio base / candidate (> 1 = candidate faster)."""
    ref = _snapshot(data, state, cands[0][1])
    graphs, ts = {}, {}
    for ci, (name, plan) in enumerate(cands):
        route = _attn_choice(state, data["config"], data["page_table"].shape, plan)
        rname = route[0] + (str(route[1]) if len(route) > 1 else "")
        if ci:
            ran, ok, msg = _run_checked(data, state, plan, ref)
            if not ok:
                print(f"[lab13] {tag} {name} [{rname}]: BAD {msg}", flush=True)
                continue
            plan = ran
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
            print(f"[lab13] {tag} {name} [{rname}]: {msg}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[lab13] {tag} {name} [{rname}]: GRAPH ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
            torch.cuda.synchronize()
    names = list(graphs)
    if not names or names[0] != cands[0][0]:
        print(f"[lab13] {tag}: no base graph", flush=True)
        return
    for r in range(LAB13_ROUNDS):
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
    print(f"[lab13] {tag} " + " | ".join(
        f"{n}={med[n]:.1f} ({min(ts[n]):.1f}-{max(ts[n]):.1f}) x{med[b0] / med[n]:.4f}" for n in names), flush=True)
    del graphs
    torch.cuda.synchronize()


def _lab13(state):
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    t0 = time.time()
    _LAB13_SLD[0] = True
    P = state["plans"]
    W9F, W9S = (128, 4, 2, 0, 0), (64, 6, 2, 1, 0)

    def a9(plan, key, val):
        return dict(plan, **{key: val})

    parts = []
    TUC = (128, 4, 2, 1, 32)
    if LAB13_DF_BASE:  # E: MoE r17 DFL on vs off (same DFL kernels, pdl field 1) in-layer, each DF bucket's scored shapes
        for b, (batch, q_len) in ((128, (16, 8)), (256, (32, 8)), (16, (16, 1)), (8, (1, 8))):
            for layer in ("sliding", "full"):
                parts.append((f"E T{b}{layer[0]} DF", batch, q_len, 80000, layer, "agentic",
                              [("dfl", P[b]), ("dfoff", dict(P[b], mdf=1))]))
        for layer in ("sliding", "full"):  # T32: the plan's r14 "M" kernels (non-DF) vs the table's DFL entry
            parts.append((f"E T32{layer[0]} M vs DFL", 32, 1, 80000, layer, "agentic",
                          [("m", P[32]), ("dfl", dict(P[32], mk1=None, mk2=None))]))
    if LAB13_TU_BASE:  # o10d: the file's routes are TU (full) / WV9 (T256s)
        p = P[128]
        parts.append(("B T128f", 16, 8, 80000, "full", "agentic",
                      [("tu", p), ("mt", a9(p, "a9_f", ("wv9", (8, W9F, "t"), 0))),
                       ("wm", a9(p, "a9_f", ("wv9", (8, W9F), 0)))]))
        parts.append(("B T128s", 16, 8, 80000, "sliding", "agentic",
                      [("sl2", p), ("wvs8", a9(p, "a9_s", ("wv9", (8, W9S, "t"), 0))),
                       ("wvs4", a9(p, "a9_s", ("wv9", (4, W9S, "t"), 0)))]))
        p = P[256]
        parts.append(("C T256f", 32, 8, 80000, "full", "agentic",
                      [("tu", p), ("mt", a9(p, "a9_f", ("wv9", (4, W9F, "t"), 0))),
                       ("wm", a9(p, "a9_f", ("wv9", (4, W9F), 0)))]))
        parts.append(("C T256s", 32, 8, 80000, "sliding", "agentic",
                      [("wvs4", p), ("sl2", a9(p, "a9_s", ("sl2", (7, 0), 1))),
                       ("wvs2", a9(p, "a9_s", ("wv9", (2, W9S, "t"), 0))),
                       ("wvs4b", a9(p, "a9_s", ("wv9", (4, W9F, "t"), 0)))]))
        for b, bk in ((16, 128), (32, 256)):
            p = P[bk]
            parts.append((f"D B{b}f mixed c20K", b, 8, 20000, "full", "mixed",
                          [("tu", p), ("mt", a9(p, "a9_f", ("wv9", (128 // b, W9F, "t"), 0))), ("h128", a9(p, "a9_f", 0))]))
    else:  # o10b base
        p = P[128]
        parts.append(("B T128f", 16, 8, 80000, "full", "agentic",
                      [("mt", p), ("wm", a9(p, "a9_f", ("wv9", (8, W9F), 0)))]))
        parts.append(("B T128s", 16, 8, 80000, "sliding", "agentic",
                      [("sl2", p), ("wvs8", a9(p, "a9_s", ("wv9", (8, W9S, "t"), 0))),
                       ("wvs4", a9(p, "a9_s", ("wv9", (4, W9S, "t"), 0)))]))
        p = P[256]
        parts.append(("C T256f", 32, 8, 80000, "full", "agentic",
                      [("mt", p), ("wm", a9(p, "a9_f", ("wv9", (4, W9F), 0)))]))
        parts.append(("C T256s", 32, 8, 80000, "sliding", "agentic",
                      [("sl2", p), ("wvs4", a9(p, "a9_s", ("wv9", (4, W9S, "t"), 0))),
                       ("wvs2", a9(p, "a9_s", ("wv9", (2, W9S, "t"), 0))),
                       ("wvs4b", a9(p, "a9_s", ("wv9", (4, W9F, "t"), 0)))]))
        for b, bk in ((16, 128), (32, 256)):
            p = P[bk]
            parts.append((f"D B{b}f mixed c20K", b, 8, 20000, "full", "mixed", [("mt", p), ("h128", a9(p, "a9_f", 0))]))
    for i, (tag, batch, q_len, ctx, layer, spread, cands) in enumerate(parts):
        if time.time() - _PREP_T0[0] > LAB13_END_S:
            print(f"[lab13] {tag}: skipped (prepare at {time.time() - _PREP_T0[0]:.0f}s)", flush=True)
            continue
        data = _lab13_input(batch, q_len, ctx, layer, dev, 1300 + i, spread)
        sl = data["seq_lens"]
        print(f"[lab13] {tag}: B{batch} L{q_len} ctx{ctx} {spread} seq {int(sl.min())}-{int(sl.max())}", flush=True)
        try:
            _lab13_pair(state, data, cands, flush, tag)
        except Exception as e:  # noqa: BLE001
            print(f"[lab13] {tag}: ERR {type(e).__name__}: {str(e)[:120]}", flush=True)
            torch.cuda.synchronize()
        del data
        torch.cuda.empty_cache()
    print(f"[lab13] done in {time.time() - t0:.1f}s (prepare at {time.time() - _PREP_T0[0]:.0f}s)", flush=True)
'''
s = s.rstrip("\n") + "\n" + lab.replace("__TU_BASE__", str(TU_BASE)).replace("__DF_BASE__", str(DF_BASE))
s = s.replace('# okc: problem=muse_decode_layer\n"""', '# okc: problem=muse_decode_layer\n"""LAB13 CHECK FILE (o10/make_o10lab.py) - NOT A SUBMIT CANDIDATE.\n', 1)
open(out_path, "w").write(s)
print("wrote", out_path)
