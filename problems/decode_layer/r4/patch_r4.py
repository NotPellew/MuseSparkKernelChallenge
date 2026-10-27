"""Round 4: the attention track's SL kernel (sliding-window decode/verify, one launch, cluster/DSMEM merge, with the
__syncthreads between cp.async.wait_group and the new-token smem store) as a layer attention choice, plus the
TUNE4 in-prepare A/B (SL on/off and SL cluster configs per sliding bucket, adopting; MoE r8 cp.async ring vs the
r2-era variants at T128/256 printed as LAB only).

usage: python patch_r4.py <in.py (make_r8 + patch_r3c output)> <attention SL source file> <out.py>
plan key sl: 0 off; 1 = SL via SL_TABLE (span-guarded) / _heuristic_sl; a tuple (ns, pad[, nw]) = that SL config for
the bucket's sweep shape (tuning only; freeze_r4.py turns adopted tuples into SL_TABLE entries).
Not a submission."""
import hashlib
import re
import sys

inp, att, outp = sys.argv[1:4]
s = open(inp).read()
a = open(att).read()


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:120])
    s = s.replace(old, new)


cu = re.search(r'^_SL_CU = r"""(.*?)"""', a, re.S | re.M).group(1)
decl = re.search(r"^(_SL_DECL = \(.*?\))\n", a, re.S | re.M).group(1)
assert "__syncthreads();\n  if (nown) *reinterpret_cast<uint2*>(sm + nk * 8192" in cu, "SL source without the sync fix"
assert "griddepcontrol" not in cu  # SL is launched without PDL (plain stream order after the qkv GEMM)
sha = hashlib.sha256(a.encode()).hexdigest()[:16]

sl_block = '''# ============================================================================ SL attention (round 4)
# Pinned snapshot of the attention track's SL kernel (problems/attention_decode/cand_r3_frozen_sync.py, sha256 %s...;
# judge check 2e0dda1dd5fd4c01 1.718x for the TUNE twin, frozen file check 50efcfa6798c4e3a): sliding-window gated
# attention for decode (L=1) and verify (L<=8) in ONE launch: grid (NS, B) with a thread-block cluster of NS CTAs per
# request; every K/V tile of the CTA is issued at once (cp.async, 128-byte rows); the owning CTA norms / ropes /
# quantizes the new tokens, stores them at cache_loc and puts the same FP8 bytes into its smem tile (after a
# __syncthreads that follows cp.async.wait_group: the wait is per thread); QK and PV are f16 mma.sync (q in f16,
# finer than E4M3; K/V e4m3 -> f16 exact); split merge over DSMEM; RMSNorm(o) x sigmoid(gate) -> bf16. Same
# input / output contract as C1 here (raw qkv [B, L, 2304] -> [B, L, 1024]). Launched without PDL.
_SL_CU = r"""%s"""
%s
_SL = {"mod": None, "err": None}
SL_ENABLE = True


def _sl_module():
    if _SL["mod"] is None and _SL["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            if _ms_os.environ.get("MOE_ARCH"):  # compile-only checks
                major, minor = (int(c) for c in _ms_os.environ["MOE_ARCH"].split("."))
            else:
                major, minor = torch.cuda.get_device_capability()
            if major < 9:
                raise RuntimeError("SL needs thread-block clusters (sm_90+)")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            tag = _ms_hashlib.sha1((_SL_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _SL["mod"] = load_inline(
                name=f"dl_sl_{tag}", cpp_sources=_SL_DECL, cuda_sources=_SL_CU, functions=["sl_launch", "sl_clusters"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
            print(f"[sl] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _SL["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[sl] build failed: {_SL['err']}", flush=True)
    return _SL["mod"]


def _sl_ok(cfg):
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 1 <= cfg["q_len"] <= 8 and 0 < cfg["window"] <= 4096 and bool(cfg["rope_theta"])
            and cfg["page_size"] >= 1 and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0)


_SL_GEOM: dict = {}
# shapes outside SL_TABLE use SL up to these batch sizes (decode, verify), as the attention track's frozen file
_SL_MAXB = {False: 1 << 30, True: 16}
# (batch, q_len, page) -> (cluster size, smem pad[, warps]): the attention track's frozen r3 table (check 2e0dda1d's
# in-sweep winners) for the scored sliding shapes; (32, 8) is the attention track's untested 16-warp verify candidate,
# used only if this layer's sweep adopts SL at T256. Valid near the tuned span (the window).
SL_TABLE = {(1, 1, 1): (16, 0), (1, 8, 1): (16, 0), (16, 1, 1): (4, 0), (16, 8, 1): (4, 0), (32, 1, 1): (8, 0),
            (32, 8, 1): (4, 0, 16)}
_SL_TUNED_SPAN = 2048


def _sl_geom(state, length, window, max_tok, ns, pad, nw=8):
    """(cluster size, dynamic smem, q offset, warps) for the requested cluster size, else the nearest larger one,
    else the nearest smaller one, whose tiles fit in smem and whose cluster can be scheduled; None if nothing fits.
    Shape-derived only (host occupancy queries, cached)."""
    nw = 16 if (nw == 16 and length > 1) else 8
    key = (length, window, max_tok, ns, pad, nw)
    if key in _SL_GEOM:
        return _SL_GEOM[key]
    mod = state.get("sl")
    gm = None
    if mod is not None:
        ver = length > 1
        r = 128 if ver else 16
        ntile = -(-(min(window - 1, max_tok) + length) // 32)
        optin = state["smem_optin"]
        part = r * 68 * 4 + r * 4 + (max(8 * 36 * 32 * 4, r * 65 * 4) if nw == 16 else
                                     (0 if ver else 8 * 8 * 66 * 4) + r * 65 * 4)
        order = [n for n in (1, 2, 4, 8, 16) if n >= ns] + [n for n in (8, 4, 2, 1) if n < ns]
        for n in order:
            if ver and n < 4:
                continue
            maxt = -(-ntile // n)
            qs_off = -(-max(maxt * 8192, part) // 1024) * 1024
            smem = max(qs_off + r * 128, pad)
            if smem <= optin and mod.sl_clusters(length, n, smem, nw) > 0:
                gm = (n, smem, qs_off, nw)
                break
    _SL_GEOM[key] = gm
    return gm


def _heuristic_sl(cfg, pt_shape):
    """SL cluster size for sliding shapes outside the table (the attention track's frozen heuristic)."""
    batch, length = cfg["batch"], cfg["q_len"]
    if batch <= 2:
        return (16, 0)
    if length == 1:
        return (8, 0)
    return (16, 0) if batch <= 4 else ((8, 0) if batch <= 8 else (4, 0))


def _sl_choice(state, cfg, pt_shape, plan):
    """SL config for this shape (sliding layers, plan key sl), or None."""
    sl = plan.get("sl", 0)
    if not sl or state.get("sl") is None or not cfg["window"] or not _sl_ok(cfg):
        return None
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    max_tok = pt_shape[1] * page
    span = min(max_tok, cfg["window"])
    tuned = 0.8 <= span / _SL_TUNED_SPAN <= 1.25
    sc = None
    if isinstance(sl, tuple):  # tuning only: a forced config for the bucket's sweep shape
        if tuned and (batch, length) == SWEEP_SHAPES.get(_bucket(batch * length)):
            sc = sl
    elif tuned:
        sc = SL_TABLE.get((batch, length, page))
    if sc is None:
        if batch > _SL_MAXB[length > 1]:
            return None
        sc = _heuristic_sl(cfg, pt_shape)
    if _sl_geom(state, length, cfg["window"], max_tok, sc[0], sc[1], sc[2] if len(sc) > 2 else 8) is None:
        return None
    return sc


def _run_sl(data, qkv3, sc, state):
    cfg = data["config"]
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    pt = data["page_table"]
    ns, smem, qs_off, nw = _sl_geom(state, length, window, pt.shape[1] * page, sc[0], sc[1],
                                    sc[2] if len(sc) > 2 else 8)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=qkv3.device)
    state["sl"].sl_launch(qkv3, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                          data["k_scale"], data["v_scale"], state["inv_freq"], out, batch, length, qkv3.stride(1),
                          pt.stride(0), page, window, ns, smem, qs_off,
                          cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw)
    return out


''' % (sha, cu, decl)

rep("def _attention(data, q8, state):\n", sl_block + "def _attention(data, q8, state):\n")

# attention choice: SL first on sliding layers when the plan asks for it
rep('''    mode = plan["attn_sliding"] if cfg["window"] else plan["attn_full"]
    if mode == "fa3":
        return ("fa3",)
''', '''    mode = plan["attn_sliding"] if cfg["window"] else plan["attn_full"]
    if mode == "fa3":
        return ("fa3",)
    if cfg["window"] and plan.get("sl", 0) and mode != "k1":
        sc = _sl_choice(state, cfg, pt_shape, plan)
        if sc is not None:
            return ("sl", sc)
''')

# layer: SL takes the plain-qkv -> fused attention -> plain-o route of k1/c1
rep('''    if attn_c[0] in ("k1", "c1"):''', '''    if attn_c[0] in ("k1", "c1", "sl"):''')
rep('''        if attn_c[0] == "c1":
            attn = _run_c1(data, qkv3, attn_c[1], state).view(T, Q_SIZE)''',
    '''        if attn_c[0] == "sl":
            attn = _run_sl(data, qkv3, attn_c[1], state).view(T, Q_SIZE)
        elif attn_c[0] == "c1":
            attn = _run_c1(data, qkv3, attn_c[1], state).view(T, Q_SIZE)''')

# fallback chain: drop SL with the other attention specials
rep('''    a = dict(plan, align="sglang", moe="marlin", c1_s=False, c1_f=False,''',
    '''    a = dict(plan, sl=0, align="sglang", moe="marlin", c1_s=False, c1_f=False,''')

# plan print
rep('''cb={''.join(str(int(v)) for v in (p.get('cbnd') or (0, 0, 0)))}")''',
    '''cb={''.join(str(int(v)) for v in (p.get('cbnd') or (0, 0, 0)))} sl={p.get('sl', 0)}")''')

# prepare: build SL
rep('''    state["c1"] = _c1_module() if C1_ENABLE and torch.cuda.get_device_capability(dev) >= (8, 9) else None
''', '''    state["c1"] = _c1_module() if C1_ENABLE and torch.cuda.get_device_capability(dev) >= (8, 9) else None
    state["sl"] = _sl_module() if SL_ENABLE and torch.cuda.get_device_capability(dev) >= (9, 0) else None
''')

tune4 = '''# ============================================================================ round 4: SL + MoE r8 A/B (prepare only)
TUNE4 = True
TUNE4_ADOPT = True
TUNE4_BUDGET_S = 100.0
TUNE4_FORCE_LOCAL = False  # local testing only
R4_MS_EXTRA = TUNE4  # compile the r2-era MoE variants (MS_ALTS) for the LAB rows
# SL configs A/B'd per bucket (sliding layer only; adopted by TUNE3_MARGIN): the table entry first, then alternatives
SL_ALTS = {1: [(8, 0)], 8: [(16, 0, 16), (8, 0)], 16: [(8, 0)], 32: [(4, 0), (16, 0)], 128: [(8, 0), (4, 0, 16)],
           256: [(4, 0), (8, 0)]}


def _ab4(state, b, cands, flush, lines, tag, layers, adopt=True):
    """_ab_bucket over the given layer kinds; adopt=False: LAB (time and print, keep the first plan)."""
    dev = state["qkv_gate"].device
    batch, q_len = SWEEP_SHAPES[b]
    base_name = cands[0][0]
    score = {n: 0.0 for n, _ in cands}
    bad = set()
    for layer in layers:
        data = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=b + (layer == "full"))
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
        lines.append(f"[{tag}] T{b}{layer[0]} " + " ".join(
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


def _tune4(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in (1, 8, 16, 32, 128, 256):
        if time.time() - t0 > TUNE4_BUDGET_S or _over_guard():
            lines.append(f"[r4] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b], sl=0)
        if state.get("sl") is not None:
            batch, q_len = SWEEP_SHAPES[b]
            tab = SL_TABLE.get((batch, q_len, 1))
            cands = [("base", base)]
            if tab is not None:
                cands.append(("sl", dict(base, sl=1)))
            for alt in SL_ALTS.get(b, []):
                if alt != tab:
                    cands.append((f"sl{alt[0]}{'w' + str(alt[2]) if len(alt) > 2 else ''}", dict(base, sl=alt)))
            base = _ab4(state, b, cands, flush, lines, "r4", ("sliding",))
        if b in MS_ALTS and state.get("ms") is not None and time.time() - t0 <= TUNE4_BUDGET_S and not _over_guard():
            a1, a2 = MS_ALTS[b]
            cands = [("ms_r8", base), ("ms_old", dict(base, mk1=a1[0], mk2=a2[0])),
                     ("ms_oldk1", dict(base, mk1=a1[0])), ("ms_oldk2", dict(base, mk2=a2[0]))]
            _ab4(state, b, cands, flush, lines, "r4m", ("sliding", "full"), adopt=False)
        state["plans"][b] = base
    # stage attribution of the adopted plans (prefix graphs, sliding layer)
    for b in (1, 8, 16, 32, 128, 256):
        if time.time() - t0 > TUNE4_BUDGET_S + 25 or _over_guard():
            break
        try:
            batch, q_len = SWEEP_SHAPES[b]
            data = _synthetic_input(batch, q_len, TUNE3_CTX, "sliding", dev, seed=b)
            plan, cum, prev, parts = state["plans"][b], [], 0.0, []
            for k in range(1, len(STAGES) + 1):
                pk = dict(plan, _stop=k if k < len(STAGES) else 99)
                cum.append(_graph_time(lambda: _layer(data, state, pk), flush, reps=11))
            for nm, c in zip(STAGES, cum):
                parts.append(f"{nm}{c - prev:.1f}")
                prev = c
            lines.append(f"[r4] STG T{b}s: " + " ".join(parts) + f" ={cum[-1]:.1f}")
            del data
        except Exception as e:  # noqa: BLE001
            lines.append(f"[r4] STG T{b}s: ERR {type(e).__name__}: {str(e)[:60]}")
    del flush
    print(f"[tune4] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\\n".join(lines), flush=True)
    print("[plans_r4] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                for b in (1, 8, 16, 32, 128, 256)}), flush=True)


'''
rep("# ============================================================================ API\n",
    tune4 + "# ============================================================================ API\n")
rep('''    if TUNE3B and _bnd_mod(state) is not None''', '''    if TUNE4 and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE4_FORCE_LOCAL):
        plans0r4 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune4(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune4] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0r4
        if not TUNE4_ADOPT:
            state["plans"] = plans0r4
    if TUNE3B and _bnd_mod(state) is not None''')

# prepare-time guard (the judge allows 300 s): every sweep stops adding buckets past PREP_GUARD_S since prepare began
rep("""def prepare(weights):
    dev = weights["qkv_gate"].device
""", """_PREP_T0 = [0.0]
PREP_GUARD_S = 235.0


def _over_guard():
    return time.time() - _PREP_T0[0] > PREP_GUARD_S


def prepare(weights):
    _PREP_T0[0] = time.time()
    dev = weights["qkv_gate"].device
""")
rep("""        if time.time() - t0 > TUNE3_BUDGET_S:
            lines.append(f"[r3c] budget hit before T{b}: plan kept")""", """        if time.time() - t0 > TUNE3_BUDGET_S or _over_guard():
            lines.append(f"[r3c] budget hit before T{b}: plan kept")""")
rep("""    for b in (128, 256):
        if time.time() - t0 > TUNE3_BUDGET_S:
            break""", """    for b in (128, 256):
        if time.time() - t0 > TUNE3_BUDGET_S or _over_guard():
            break""")
open(outp, "w").write(s)
print("ok", outp)
