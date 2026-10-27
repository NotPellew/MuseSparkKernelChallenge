"""LABG (CHECK ONLY, never submit): cand_o10g_frozen.py (kernel_fn = o10g: C1 with hi/lo E4M3 decode queries, so the
check's score is one judge sample of o10g plain) + an in-prepare paired A/B of the fixed C1 ("new") vs o10f's C1
("old", the board source verbatim, built as a second load_inline module with the active C1 module's arch flags).
A/B = whole-layer CUDA-graph replays (the file's own plan; only state["c1"] differs at capture), cold L2 (512 MB
flush before every replay), LABG_ROUNDS order-alternated rounds of TUNE_REPS replays, medians; plus kernel-only
replays of _run_c1 on the layer's qkv. Every "old" run is checked against "new" on the same input (_agree: h, cache
rows, outputs within 6e-2 = the two query roundings' legitimate difference).
Parts: the scored C1 shapes d16f / d32f (B16 / B32, ctx 80K full, agentic) and the C1 tests / nearby shapes
(B33 ctx 20K mixed, B16 ctx 20K mixed, B1 ctx 3K, B32 ctx 2K).
Admission: the old-C1 build + parts start only if prepare is predicted to end by LABG_END_S (the judge kills at 300).
usage: python o12/make_o10g_lab.py cand_o10g_frozen.py cand_o10f_frozen.py o12/cand_o10g_lab.py"""
import hashlib
import sys

g_path, f_path, out_path = sys.argv[1:4]
assert hashlib.md5(open(f_path, "rb").read()).hexdigest() == "ef09f70835b34d425ddeaa28e623c36e"
s = open(g_path).read()
f = open(f_path).read()
assert "C1_QSPLIT = True" in s


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


head = "_C1_CU = r'''"
i = f.index(head) + len(head)
old_cu = f[i:f.index("'''", i)]
assert "q rounded to E4M3 as FA3 does), K fragments" in old_cu and "'''" not in old_cu

s = rep(s, '''    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:
        print("[plans] "''', '''    _warm_plans(state)
    torch.cuda.synchronize()
    if LABG and (torch.cuda.get_device_capability(dev)[0] == 9 or LABG_FORCE_LOCAL):
        c1_keep = state.get("c1")
        try:
            _labg(state)
        except Exception as e:  # noqa: BLE001
            print(f"[labg] failed: {type(e).__name__}: {e}", flush=True)
        finally:
            state["c1"] = c1_keep
            torch.cuda.synchronize()
    if not TUNE:
        print("[plans] "''')

lab = r"""


# ============================================================================ LABG (CHECK ONLY; o12/make_o10g_lab.py)
LABG = True
LABG_FORCE_LOCAL = False  # local testing only
LABG_ROUNDS = 12
LABG_END_S = 270.0  # start no part past this prepare time (the judge kills prepare at 300 s)
LABG_BUILD_EST_S = 45.0  # C1 alone on the slow node class (o11 sim estimate 41.9 s); G-1 was skipped at 188 s by
# a 1.35 x safety factor on it: the admission is now el + build + 20 s of parts <= 272 s (parts ~1.5 s each)
_C1OLD_CU = r'''__OLD_CU__'''


def _labg_old_module():
    from torch.utils.cpp_extension import load_inline

    major, minor = _a9_arch()
    arch = f"{major}{minor}" + ("a" if major == 9 and _CSL2.get("mod") is not None else "")
    tag = _ms_hashlib.sha1((_C1OLD_CU + arch).encode()).hexdigest()[:12]
    t0 = time.time()
    m = load_inline(name=f"dl_c1old_{tag}", cpp_sources=_C1_DECL, cuda_sources=_C1OLD_CU, functions=["c1_launch"],
                    extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    print(f"[labg] old C1 built in {time.time() - t0:.1f}s (sm_{arch})", flush=True)
    return m


def _labg_input(batch, ctx, layer, dev, seed, spread):
    if spread == "agentic":
        return _synthetic_input(batch, 1, ctx, layer, dev, seed=seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    T = batch
    if spread == "mixed":
        z = torch.randn((batch,), generator=gen, device=dev)
        seq = (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long()
        max_pages = 4 * ctx + 1
    else:
        seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        max_pages = ctx + 1
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    page_table = perm.view(batch, max_pages).clone()
    page_table[torch.arange(max_pages, device=dev)[None, :] >= (seq + 1)[:, None]] = -1
    positions = seq.clone()
    cache_loc = torch.gather(page_table.long(), 1, positions.view(batch, 1)).reshape(-1)
    base = torch.randn((1 << 16, HKV * HD), generator=gen, device=dev).to(FP8)
    reps = -(-total // base.shape[0])
    k_cache = base.repeat(reps, 1)[:total].view(total, 1, HKV, HD).contiguous()
    v_cache = k_cache.flip(0).contiguous()
    stream = torch.randn((T, HIDDEN), generator=gen, device=dev)
    stream = stream + 0.7 * torch.randn((1, HIDDEN), generator=gen, device=dev)
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.bfloat16)
    one = torch.tensor(1.0, dtype=torch.float32, device=dev)
    return {
        "stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": (seq + 1).to(torch.int32),
        "cu_seqlens_q": torch.arange(0, T + 1, 1, dtype=torch.int32, device=dev), "scheduler_metadata": None,
        "k_cache": k_cache, "v_cache": v_cache, "k_scale": one, "v_scale": one.clone(),
        "page_table": page_table, "seq_lens": seq.to(torch.int32),
        "local_start": torch.zeros((1,), dtype=torch.int32, device=dev),
        "config": {"batch": batch, "q_len": 1, "tokens": T, "hidden": HIDDEN, "num_q_heads": HQ,
                   "num_kv_heads": HKV, "head_dim": HD, "page_size": 1, "window": 2048 if layer == "sliding" else 0,
                   "rope_theta": ROPE_THETA if layer == "sliding" else 0.0, "qk_scale_factor": 5.4730064863875,
                   "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": N_EXPERTS, "top_k": TOP_K,
                   "local_experts": LOCAL_EXPERTS},
    }


def _labg_capture(fn):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _labg_rounds(graphs, flush):
    ts = {n: [] for n in graphs}
    names = list(graphs)
    for r in range(LABG_ROUNDS):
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
    return ts


def _labg_part(state, mods, data, tag, flush, kernel=True):
    cfg = data["config"]
    T = cfg["tokens"]
    plan = _plan_for(state, T)
    route = _attn_choice(state, cfg, data["page_table"].shape, plan)
    if route[0] != "c1":
        print(f"[labg] {tag}: route {route[0]} (not C1), skipped", flush=True)
        return
    state["c1"] = mods["new"]
    ref = _snapshot(data, state, plan)
    state["c1"] = mods["old"]
    snap = _snapshot(data, state, plan)
    ok, conclusive, msg = _agree(snap, ref)
    print(f"[labg] {tag}: C1 {route[1]} old vs new: {'ok' if ok else 'MISMATCH'} {msg}", flush=True)
    graphs, kgraphs = {}, {}
    qkv = _gemm(data["attn_input"], state["qkv_gate"], plan["qkv"], state, False)
    qkv3 = qkv.view(cfg["batch"], 1, QKV_N)
    for name in ("new", "old"):
        state["c1"] = mods[name]
        graphs[name] = _labg_capture(lambda: _layer(data, state, plan))
        if kernel:
            kgraphs[name] = _labg_capture(lambda: _run_c1(data, qkv3, route[1], state))
    state["c1"] = mods["new"]
    for kind, gs in (("layer", graphs), ("c1 only", kgraphs)):
        if not gs:
            continue
        ts = _labg_rounds(gs, flush)
        med = {n: statistics.median(v) for n, v in ts.items()}
        pr = statistics.median([o / n for o, n in zip(ts["old"], ts["new"])])
        print(f"[labg] {tag} {kind}: new={med['new']:.2f} ({min(ts['new']):.2f}-{max(ts['new']):.2f}) "
              f"old={med['old']:.2f} ({min(ts['old']):.2f}-{max(ts['old']):.2f}) us; old/new paired x{pr:.4f}",
              flush=True)
    del graphs, kgraphs
    torch.cuda.synchronize()


def _labg(state):
    if state.get("c1") is None:
        print("[labg] no C1 module, skipped", flush=True)
        return
    el = time.time() - _PREP_T0[0]
    if el + LABG_BUILD_EST_S + 20.0 > LABG_END_S + 2.0:
        print(f"[labg] skipped (prepare at {el:.0f}s)", flush=True)
        return
    dev = state["qkv_gate"].device
    mods = {"new": state["c1"], "old": _labg_old_module()}
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    t0 = time.time()
    # (tag, batch, ctx, layer, spread, seed, kernel-only too); the scored shapes' layer A/B on 3 inputs (the two
    # query roundings route some tokens differently, which moves the MoE time per input)
    parts = [("d16f B16 c80K full agentic", 16, 80000, "full", "agentic", 2100, True),
             ("d32f B32 c80K full agentic", 32, 80000, "full", "agentic", 2101, True),
             ("t33 B33 c20K full mixed", 33, 20000, "full", "mixed", 2102, True),
             ("t16 B16 c20K full mixed", 16, 20000, "full", "mixed", 2103, True),
             ("t1 B1 c3K full", 1, 3000, "full", "fixed", 2104, True),
             ("n32 B32 c2K full", 32, 2000, "full", "fixed", 2105, True),
             ("d16f#2", 16, 80000, "full", "agentic", 2200, False),
             ("d32f#2", 32, 80000, "full", "agentic", 2201, False),
             ("d16f#3", 16, 80000, "full", "agentic", 2300, False),
             ("d32f#3", 32, 80000, "full", "agentic", 2301, False)]
    for tag, batch, ctx, layer, spread, seed, kernel in parts:
        if time.time() - _PREP_T0[0] > LABG_END_S:
            print(f"[labg] {tag}: skipped (prepare at {time.time() - _PREP_T0[0]:.0f}s)", flush=True)
            continue
        data = _labg_input(batch, ctx, layer, dev, seed, spread)
        try:
            _labg_part(state, mods, data, tag, flush, kernel)
        except Exception as e:  # noqa: BLE001
            print(f"[labg] {tag}: ERR {type(e).__name__}: {str(e)[:160]}", flush=True)
            torch.cuda.synchronize()
        del data
        torch.cuda.empty_cache()
    state["c1"] = mods["new"]
    print(f"[labg] done in {time.time() - t0:.1f}s (prepare at {time.time() - _PREP_T0[0]:.0f}s)", flush=True)
"""
s = s.rstrip("\n") + "\n" + lab.replace("__OLD_CU__", old_cu)
s = s.replace('# okc: problem=muse_decode_layer\n"""', '# okc: problem=muse_decode_layer\n"""LABG CHECK FILE (o12/make_o10g_lab.py) - NOT A SUBMIT CANDIDATE.\n', 1)
open(out_path, "w").write(s)
print("wrote", out_path, hashlib.md5(s.encode()).hexdigest())
