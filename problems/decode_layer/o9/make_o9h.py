"""Round o9 stage 2 (2026-10-25 night): the attention track's r9 WV9 kernel in the layer ("wv9" a9 route).

Source (pinned by md5): h200/candidates/attention_decode/round9/41_r9_frozen_b.py = problems/attention_decode/
cand_r9_frozen_b.py (check c94d30f8ae544244 1.9850x, 16/16, hash MATCH): WV9 = warp-specialized FP8 wgmma verify
kernel (384 threads, 1 CTA/SM, 2 loader warps + 2 V transposer warps + 2 consumer WGs), compiled for exactly the two
checked configs (64,6,2,1,0) [full v1, s132] and (128,4,2,0,0) [full v16 s8 / full v32 s4]; attention judge us:
full v16 133.6 / v32 249.7 / v1 18.1 vs FA3 h128 160.9 / 296.4 and wv8 21.0.
In the layer: plain qkv GEMM -> the layer's _qkv_post_kernel (q8 E4M3 [T][16][64] + new cache rows, = the attention
board's pre-kernel layout, exactly as WV8 25089 here) -> wv9_kernel (stream-ordered, never PDL-launched) -> wv_merge
(PDL, = wv8's merge; its gate-row loads before griddepcontrol.wait are safe because wv9_kernel itself starts only
after _qkv_post_kernel, i.e. after the qkv GEMM, completed) -> plain o GEMM. Source verbatim (no edits).
Routes (full layers only, the bucket's scored shape, page 1, 0.8-1.25x of the tuned span, as every a9 route):
T8f wv9 s132/(64,6,2,1,0) (fallback key a9_f_fb = the o9 wv8 s132/25089 route), T128f wv9 s8/(128,4,2,0,0),
T256f wv9 s4/(128,4,2,0,0). Build failure / gate failure -> the fallback route, else the o9g board route.
usage: python make_o9h.py <cand_o9g_frozen.py> <out.py>
"""
import hashlib
import sys

ATT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/candidates/attention_decode/round9/41_r9_frozen_b.py"
ATT_MD5 = "4a8212c5d073138cba5fb2c85060dde5"
BASE_MD5 = "546c9de17b657437797f9f39da4ed00e"  # cand_o9g_frozen.py (O9-8 2b12eb58eb4d4f6b 1.693x)

base_path, out_path = sys.argv[1:3]
att = open(ATT).read()
assert hashlib.md5(att.encode()).hexdigest() == ATT_MD5, "attention source changed"
src = open(base_path).read()
assert hashlib.md5(src.encode()).hexdigest() == BASE_MD5, "base changed"


def blk(s, name):
    i = s.index(name + " = r")
    q = s[i + len(name) + 4:i + len(name) + 7]
    j = s.index(q, i + len(name) + 7)
    return s[i + len(name) + 7:j]


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


wv9_cu = blk(att, "_WV9_CU")
assert "X(64, 6, 2, 1, 0)" in wv9_cu and "X(128, 4, 2, 0, 0)" in wv9_cu and "'''" not in wv9_cu
i = att.index("_WV9_DECL = (")
j = att.index('std::vector<int64_t> wv9_cfgs();")', i) + len('std::vector<int64_t> wv9_cfgs();")')
wv9_decl = att[i:j]

block = '''# ============================================================================ round o9h: WV9 (attention track r9)
# WV9 = problems/attention_decode/cand_r9_frozen_b.py's warp-specialized FP8 wgmma verify kernel (attention check
# c94d30f8ae544244 1.9850x; source verbatim, the same two compiled configs). In the layer: plain qkv GEMM ->
# _qkv_post_kernel (q8 E4M3 [T][16][64] + new cache rows, the attention board's pre-kernel layout, as WV8 25089) ->
# wv9_kernel (stream-ordered, never PDL-launched) -> wv_merge (PDL; reads the gate rows of the qkv GEMM output, which
# completed before wv9_kernel started) -> plain o GEMM. Full layers only (a9_f), the bucket's scored shape only.
_WV9_CU = r\'\'\'''' + wv9_cu + """\'\'\'
""" + wv9_decl + '''
_WV9 = {"mod": None, "err": None}


def _wv9_module():
    if _WV9["mod"] is None and _WV9["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            if (major, minor) < (8, 9):
                raise RuntimeError("WV9 needs sm_89+")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU"])
            tag = _ms_hashlib.sha1((_WV9_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV9["mod"] = load_inline(name=f"dl_wv9_{tag}", cpp_sources=_WV9_DECL, cuda_sources=_WV9_CU,
                                      functions=["wv9_launch", "wv9_cfgs"], extra_cuda_cflags=flags, verbose=False)
            _WV9["cfgs"] = set(int(x) for x in _WV9["mod"].wv9_cfgs())
            print(f"[wv9] built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV9["mod"] = None
            _WV9["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[wv9] build failed: {_WV9['err']}", flush=True)
    return _WV9["mod"]


def _cid9(c):
    bn, st, nld, mode, var = c
    if torch.cuda.get_device_capability()[0] != 9:
        # local testing (emulation build, 99 KB smem): BN128 SYNC -> 1 stage, BN128 OVL -> BN64 x 3 stages
        if bn == 128:
            bn, st, mode = (128, 1, 0) if mode == 0 else (64, 3, mode)
        else:
            st = min(st, 3)
    return bn | (st << 8) | (nld << 12) | (mode << 16) | (var << 20)


def _wv9_usable(state, cfg, wc):
    """WV9 bounds as the attention track's _wv9_ok (+ full layers only, no FUSE/TU variants in the layer)."""
    ns, c = wc
    page = cfg["page_size"]
    return (state.get("wv9") is not None and cfg["window"] == 0 and 1 <= cfg["q_len"] <= 8 and 1 <= ns <= 192
            and page >= 1 and (page & (page - 1)) == 0 and not (c[4] & (16 | 32))
            and _cid9(c) in _WV9.get("cfgs", ()))


def _run_wv9(data, qkv, wc, state, pdl):
    """WV9 on the plain qkv GEMM output [T, 2304]; the layer's _qkv_post_kernel writes q8 and the new cache rows."""
    ns, c = wc
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    T = batch * length
    dev = qkv.device
    q8 = torch.empty((T, HQ, HD), dtype=FP8, device=dev)
    bm = 16 if T <= 16 else 32
    _qkv_post_kernel[(HQ + 2 * HKV, triton.cdiv(T, bm))](
        qkv, qkv.stride(0), q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
        state["inv_freq"], data["k_scale"], data["v_scale"], T, RMS_EPS, BLOCK_M=bm,
        ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, USE_PDL=pdl, Q128=False,
        num_warps=4, launch_pdl=pdl)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((batch * ns * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * ns * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    invf = state["inv_freq"] if cfg["rope_theta"] else state["zero_freq"]
    state["wv9"].wv9_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                            data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                            qkv.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                            cfg["window"], invf, int(bool(cfg["rope_theta"])), ws, 0)
    return out


'''

anchor = "# ============================================================================ round o9d: cuBLASLt with an explicit algorithm"
src = rep(src, anchor, block + anchor)

# ---- _a9_choice: wv9 kind (+ the a9_*_fb fallback route when WV9 is unusable)
src = rep(src, '''    """("sl2" | "wv8", config, pdl) for the bucket's scored shape when the plan sets a9_s / a9_f, else None."""
    a9 = plan.get("a9_s" if cfg["window"] else "a9_f", 0)
    if not a9:
        return None
''', '''    """("sl2" | "wv8" | "wv9", config, pdl) for the bucket's scored shape when the plan sets a9_s / a9_f, else None.
    An unusable wv9 route (build failed, bounds) falls back to the plan's a9_s_fb / a9_f_fb route (o9h)."""
    key = "a9_s" if cfg["window"] else "a9_f"
    a9 = plan.get(key, 0)
    if a9 and a9[0] == "wv9" and not _wv9_usable(state, cfg, a9[1]):
        a9 = plan.get(key + "_fb", 0)
    if not a9:
        return None
''')
src = rep(src, '''        if bool(c[1] & 2) != bool(window) and window:  # sliding: fused prologue (RoPE in-kernel)
            return None
        return a9
    return None
''', '''        if bool(c[1] & 2) != bool(window) and window:  # sliding: fused prologue (RoPE in-kernel)
            return None
        return a9
    if kind == "wv9":
        return a9 if _wv9_usable(state, cfg, c) else None
    return None
''')

# ---- _layer: the wv9 route takes the plain-qkv branch
src = rep(src, '''    if attn_c[0] in ("k1", "c1", "sl", "sl2", "wv8"):''', '''    if attn_c[0] in ("k1", "c1", "sl", "sl2", "wv8", "wv9"):''')
src = rep(src, '''        elif attn_c[0] == "wv8":
            attn = _run_wv8(data, qkv, attn_c[1], state, pdl).view(T, Q_SIZE)
''', '''        elif attn_c[0] == "wv8":
            attn = _run_wv8(data, qkv, attn_c[1], state, pdl).view(T, Q_SIZE)
        elif attn_c[0] == "wv9":
            attn = _run_wv9(data, qkv, attn_c[1], state, pdl).view(T, Q_SIZE)
''')

# ---- _a9_gate: wv9 counts as an a9 route; a failed route is replaced by its fallback (a9_*_fb) and gated again
old_gate = src[src.index("def _a9_gate(state):"):src.index("# ============================================================================ round o9h")]
assert old_gate.count('not in ("sl2", "wv8")') == 1
new_gate = '''def _a9_gate(state):
    """Self-check of every adopted a9 route on its scored shape (synthetic, judge-shaped, tuned span): the layer with
    the route must agree with the same plan without it (h, cache rows, outputs on same-expert tokens); else the route
    is dropped for that bucket (o9h: replaced by its a9_*_fb fallback route, which is gated the same way). A wv9
    route that is unusable on this device (build failed) is replaced by its fallback before the check.
    Shape-derived only; nothing is kept but the plans."""
    dev = state["qkv_gate"].device
    lines = []
    for b, plan in state["plans"].items():
        for key, layer in (("a9_s", "sliding"), ("a9_f", "full")):
            while plan.get(key):
                if _over_guard():
                    plan[key] = 0
                    lines.append(f"[a9] T{b}{layer[0]}: guard hit, route dropped")
                    break
                batch, q_len = SWEEP_SHAPES[b]
                ok, msg = False, "no run"
                try:
                    data = _synthetic_input(batch, q_len, 80000 if layer == "full" else 4096, layer, dev,
                                            seed=9100 + b + (layer == "full"))
                    taken = _attn_choice(state, data["config"], data["page_table"].shape, plan)
                    if taken[0] not in ("sl2", "wv8", "wv9"):
                        raise RuntimeError("route not taken on the scored shape")
                    if taken != plan[key]:  # wv9 unusable here: the fallback route is what runs
                        lines.append(f"[a9] T{b}{layer[0]} {plan[key][0]}{plan[key][1]}: unusable -> {taken[0]}{taken[1]}")
                        plan[key] = taken
                        plan[key + "_fb"] = 0
                    ref = _snapshot(data, state, dict(plan, **{key: 0}))
                    _, ok, msg = _run_checked(data, state, plan, ref)
                    del data, ref
                except Exception as e:  # noqa: BLE001
                    ok, msg = False, f"ERR {type(e).__name__}: {str(e)[:80]}"
                lines.append(f"[a9] T{b}{layer[0]} {plan[key][0]}{plan[key][1]}: {'ok' if ok else 'DROPPED'} {msg}")
                if ok:
                    break
                plan[key] = plan.get(key + "_fb", 0)
                plan[key + "_fb"] = 0
    torch.cuda.empty_cache()
    if lines:
        print("\\n".join(lines), flush=True)




'''
src = src.replace(old_gate, new_gate)

# ---- prepare: build WV9 when a plan routes to it; fallback kinds count for the wv8 build
src = rep(src, '''    _a9_kinds = {p.get(k)[0] for p in DEFAULT_PLANS.values() for k in ("a9_s", "a9_f") if p.get(k)}
''', '''    _a9_kinds = {p.get(k)[0] for p in DEFAULT_PLANS.values() for k in ("a9_s", "a9_f", "a9_s_fb", "a9_f_fb")
                 if p.get(k)}
''')
src = rep(src, '''    state["ad_cnt"] = torch.zeros(AD_COUNTERS, dtype=torch.int32, device=dev)
''', '''    state["wv9"] = (_wv9_module() if _a9_any and "wv9" in _a9_kinds
                    and torch.cuda.get_device_capability(dev) >= (8, 9) else None)
    state["ad_cnt"] = torch.zeros(AD_COUNTERS, dtype=torch.int32, device=dev)
''')

# ---- frozen routes
O9H_PLANS = {8: {"a9_f": ("wv9", (132, (64, 6, 2, 1, 0)), 0), "a9_f_fb": ("wv8", (132, 25089), 0)},
             128: {"a9_f": ("wv9", (8, (128, 4, 2, 0, 0)), 0)},
             256: {"a9_f": ("wv9", (4, (128, 4, 2, 0, 0)), 0)}}
anchor2 = '''for _b, _u in O9_PLANS.items():
    DEFAULT_PLANS[_b].update(_u)
'''
src = rep(src, anchor2, anchor2 + '''# Round o9h FROZEN: the attention track's r9 WV9 on full verify (T8f s132 BN64 OVL, T128f s8 / T256f s4 BN128 SYNC;
# attention check c94d30f8ae544244: -14..-17% vs wv8 / FA3 h128). T8f falls back to the o9 wv8 route (a9_f_fb).
O9H_PLANS = ''' + repr(O9H_PLANS) + '''
for _b, _u in O9H_PLANS.items():
    DEFAULT_PLANS[_b].update(_u)
''')

# ---- header note
first = src.index("\n") + 1
open(out_path, "w").write(src)
print(out_path, hashlib.md5(src.encode()).hexdigest())
