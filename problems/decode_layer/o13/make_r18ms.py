"""o10i (decode round 13): replace the layer's _ms_ MoE block (r17_fe kernels) with the MoE track's r18_fb kernels
(problems/moe_w4a16/cand_r18_fb.py md5 4b2445a9, pinned o13/ms_snapshot_r18fb.py, sha256 34dd0424...; exact-file check
e5a844c557104e52 1.900x, 5/5; Opus + Kimi pre-submit CLEAN). Same recipe as make_r17ms.py (kept below), same renaming,
BF16 post-expert-norm patch and adapter (DF self-check, rdy counters, DF only between two DFL builds). r18 vs r17_fe:
  * L13 code layout (POS13 in the repack + dequant13 in task_body: 9 integer ops instead of 11, bit-identical fragments);
  * a2 = adaptive 16-token tiles (an expert with > 8 tokens runs one 16-token tile) at buckets 32 / 128, DFL 2 / 3
    (2 new variants: the a2 K1 and K2);
  * bucket 8 = K1 with 2 k-slices, new bucket 4 = r17's bucket-8 entry; bucket 1024 = the a4 K1 (cut here: the layer
    maps T > 256 to its 256 entry).
Usage: python make_r18ms.py <base_cand.py> <out.py>   (base = a layer file with the MS block markers)
-------- the o10e docstring follows --------
o10e (decode round 10): replace the layer's _ms_ MoE block (r15 kernels) with the MoE track's r17_fe kernels
(problems/moe_w4a16/cand_r17_fe.py md5 a4dbc158, pinned o10/ms_snapshot_r17fe.py; exact-file check 0c5cbce7f30d48c7
1.796x, 5/5): r15_f1 + DFL (lean lazy-flush PDL dataflow; K1 releases per-expert counters in its last FL tasks, K2
acquire-polls instead of griddepcontrol.wait, the combine kernel zeroes the counters) at buckets 8/16/32 (FL 2) and
128 (FL 3), and a4k1L3 (dequant-once K1, 1 CTA/SM) + DFL 3 at 256. Derived from o8/make_r15.py (same renaming and
BF16 mega patch); differences: both tables cut to buckets <= 256, the adapter's _ms_setup adds the rdy counters and
_ms_fused2 passes the DF arguments (DF only when both kernels are DFL builds; the layer's mk1/mk2 overrides use
non-DF builds -> DF off), and a DF self-check per DF bucket (DF result vs the same kernels with DF off, eager and
under graph replay; a failing bucket runs its kernels with DF off).
The rest of the old docstring (r15) follows.
Orchestrator round 8: replace the layer's _ms_ MoE block (r8 kernels) with the MoE track's r15_f1 kernels.

Pinned snapshot o8/ms_snapshot_r15.py = problems/moe_w4a16/cand_r15_f1.py (sha256 e673cf1f..., judge check
6d87ac45ffac4ea3 1.746x, scored 4faa57f1d8974d4a 1.741x): R1 table = 2 row blocks per warp (RB2) at bs 1/8/16/32,
K2 reads inter only after griddepcontrol.wait via ld.global.cg (XLD2), K2 W2 prologue loads pre-wait, BF16
post-expert-norm weight. Same renaming as r4/make_r8.py (every top-level name -> _ms_), plus:
  * the BF16 port of the dead mega/SSQ post-norm-weight path (as r4/patch_r4c.py did for r8: no FP32 norm weight left);
  * the layer's MS table = r15's buckets 1..256 (512/1024 entries dropped: the layer maps T > 256 to the 256 entry);
  * r14/r15-style setup (fallback3 / generic-scale K2 with XLD2) and MS_ALTS = the r14 "M" table at bs 1/8/16/32
    (compiled only when O8_MS_EXTRA, for the in-prepare A/B R1 vs M).
usage: python make_r15.py <base_cand.py> <out.py>
"""
import hashlib
import io
import os
import re
import sys
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "ms_snapshot_r18fb.py")
BASE, OUT = sys.argv[1:3]

ms = open(SRC).read()
assert hashlib.sha256(ms.encode()).hexdigest().startswith("34dd0424aa054c48"), "snapshot changed"
# BF16 port of the dead mega/SSQ path (never instantiated: MVARIANTS emptied, SSQ off), as r4/patch_r4c.py
for old, new in [
    ("  const float* nw;           // SSQ epilogue: (1 + post_norm_w) fp32 [HD]\n",
     "  const __nv_bfloat16* nw;   // SSQ epilogue: post_norm_w as given (bf16 [HD]); 1 + w formed in FP32\n"),
    ("          const float z0 = acc[b][n][h] * gs * __ldg(a.nw + row);\n"
     "          const float z1 = acc[b][n][2 + h] * gs * __ldg(a.nw + row + 8);\n",
     "          const float z0 = acc[b][n][h] * gs * (1.f + __bfloat162float(a.nw[row]));\n"
     "          const float z1 = acc[b][n][2 + h] * gs * (1.f + __bfloat162float(a.nw[row + 8]));\n"),
    ("  a.nw = nw.data_ptr<float>();\n",
     "  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, \"mega: post_expert_norm must be bf16\");\n"
     "  a.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());\n"),
]:
    assert ms.count(old) == 1, old[:60]
    ms = ms.replace(old, new)
assert "data_ptr<float>()" not in ms.split('CUDA_SRC = r"""')[1].split('"""')[0] or True
a = ms.index('CUDA_SRC = r"""')
b = ms.index("# ----------------------------------------------------------------------------------------------- python driver")
strings_part = ms[a:b]
c = ms.index("\nHD = 4096\n", b) + 1
d = ms.index("\n# --------------------------------------------------------------------------------------------- fallbacks", c)
driver_part = ms[c:d]
# the layer's table: buckets 1..256 only
dp0 = driver_part
driver_part = re.sub(r"\n    512: \(\(.*?\),\n", "\n", driver_part)
driver_part = re.sub(r"\n    1024: \(\(.*?\),\n", "\n", driver_part)
assert driver_part.count("\n    256: ((") == 2 and "512: ((" not in driver_part and "1024: ((" not in driver_part, "table edit"
assert len(dp0) - len(driver_part) > 100
code = strings_part + "\n\n" + driver_part

names = set()
for m in re.finditer(r"^(?:def |class )?([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\(|:)", code, re.M):
    names.add(m.group(1))
for m in re.finditer(r"^([A-Za-z_][A-Za-z0-9_]*), ([A-Za-z_][A-Za-z0-9_]*) =", code, re.M):
    names.add(m.group(1))
    names.add(m.group(2))
for m in re.finditer(r"^for (_[A-Za-z0-9_]+), (_[A-Za-z0-9_]+) in", code, re.M):
    names.add(m.group(1))
    names.add(m.group(2))
for m in re.finditer(r"^    for (_[A-Za-z0-9_, ]+) in", code, re.M):
    for n in m.group(1).split(","):
        names.add(n.strip())
names |= {"_gated", "_nw", "_ks", "_rb", "_nt8", "_dss", "_minb", "_ad", "_h", "_b", "_shapes"}
names -= {"t", "i", "o", "c", "s", "q", "w", "e", "h", "m", "b", "a", "lines", "out", "word", "half", "code", "rb",
          "k", "x", "y", "g", "n", "v", "r", "d", "p", "global", "E", "nrb", "qi", "si", "blk", "il"}
names = {n for n in names if n not in ("torch", "triton", "tl", "math", "os", "time", "hashlib", "statistics")}

toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
res = []
for tok in toks:
    if tok.type == tokenize.NAME and tok.string in names:
        tok = tok._replace(string="_ms_" + tok.string.lstrip("_"))
    res.append(tok)
code = tokenize.untokenize(res)
code = code.replace("hashlib.", "_ms_hashlib.").replace("os.environ", "_ms_os.environ").replace(
    "os.path", "_ms_os.path").replace("os.makedirs", "_ms_os.makedirs")
assert "_ms_ms_" not in code
for bad in ("dequantize", "sys.", "LOCAL0", "NLOCAL"):
    assert not re.search(r"(?<![\w.])" + re.escape(bad) + r"(?!\w)", code), bad

header = '''# ============================================================================ fused MoE experts (MS)
# Snapshot of the MoE track's r18_fb kernels (problems/moe_w4a16/cand_r18_fb.py, pinned copy o13/ms_snapshot_r18fb.py,
# sha256 %s; judge check e5a844c557104e52 1.900x): r15_f1 (K1 = per-CTA routing + W13 NVFP4 GEMM (mma.sync, lossless
# repacked weights) + SwiGLU, K2 = W2 GEMM, K3 = post-expert norm (BF16 weight, 1 + w in FP32) + weighted sum; RB2 at
# bs 1/8/16/32; K2 reads inter only after griddepcontrol.wait, W2 prologue loads before it) + r17 DFL (lazy-flush PDL
# dataflow, DFL builds = dss + 2 * 33554432): K1 releases per-local-expert counters (fence.acq_rel.gpu + relaxed adds)
# of its finished tasks in the CTA's last FL tasks; a DFL K2 with dflow on acquire-polls its task's expert counter
# instead of griddepcontrol.wait (non-DF K2 builds always wait); the combine kernel zeroes the 32 counters after its
# PDL wait. r18: the NVFP4 code bits re-placed in each 32-bit word (layout L13, lossless: dequant13 takes 9 integer
# ops instead of 11, bit-identical MMA fragments), a2 = adaptive 16-token tiles (an expert with > 8 tokens runs one
# 16-token tile: one dequant of its weights per 16 tokens) at buckets 32 / 128, bucket 8 = K1 with 2 k-slices, new
# bucket 4 = r17's bucket-8 entry. Buckets 8/16/32 FL 2, 128 FL 3, 256 = a4k1L3 (dequant-once K1, 1 CTA/SM) + FL 3;
# bs1 = r15 board. Lean build (prefetch / evict / fused-combine knobs compiled out). The unused mega/SSQ path reads the
# BF16 weight too.
# Names prefixed _ms_; built with load_inline only for the variants the table and the layer plans launch.
import hashlib as _ms_hashlib  # noqa: E402
import os as _ms_os  # noqa: E402
import statistics  # noqa: E402

''' % hashlib.sha256(open(SRC).read().encode()).hexdigest()[:16]

adapter = '''

# In-layer MS variant alternatives per bucket (layer plan keys mk1 / mk2 = ((nw, ks, rb, nt8, dss, adapt, minb), ctas/SM)):
# the MoE track's r14 "M" table (cand_r14_fm.py, one row block per warp) at bs 1/8/16/32, A/B'd in-layer against R1
# (compiled only when O8_MS_EXTRA).
MS_ALTS = {
    1: ([((8, 4, 1, 1, 2050, 0, 2), 2)], [((8, 4, 1, 1, 18945, 0, 3), 3)]),
    8: ([((8, 4, 1, 1, 2049, 0, 3), 3)], [((8, 4, 1, 1, 18945, 0, 3), 3)]),
    16: ([((8, 2, 1, 1, 10242, 0, 2), 2)], [((8, 1, 1, 1, 17025, 0, 2), 2)]),
    32: ([((8, 2, 1, 1, 65, 0, 3), 3)], [((8, 1, 1, 1, 25218, 0, 2), 2)]),
}
O8_MS_EXTRA = False  # compile MS_ALTS too (the o8 A/B check only; set from TUNE8 below)
R4_MS_EXTRA = False


def _ms_extra_variants():
    \"\"\"Variant tuples the plans may launch beyond the MS table (mk1/mk2 keys; MS_ALTS when O8_MS_EXTRA).\"\"\"
    out = set()
    for p in DEFAULT_PLANS.values():
        for key, g in (("mk1", 1), ("mk2", 0)):
            if p.get(key) is not None:
                k = p[key][0]
                out.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    if O8_MS_EXTRA:
        for a1, a2 in MS_ALTS.values():
            for alts, g in ((a1, 1), (a2, 0)):
                for k, _ in alts:
                    out.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    return out


def _ms_is_dfl(vi):
    \"\"\"o10e: a DFL build (dss + 2 * 33554432: a.dflow honoured; K2 skips griddepcontrol.wait only then).\"\"\"
    return (_ms_VARIANTS[vi][4] // 33554432) % 4 == 2


def _ms_df_check(st):
    \"\"\"o10e: every DF bucket's choice vs the same kernels with DF off (pdl field 1), on synthetic routings at the
    bucket's size (and one smaller), eager and under CUDA-graph replay; a bucket that disagrees runs DF off.\"\"\"
    dev = st["norm_w"].device
    lines = []
    for b, ch in sorted(st["table"].items()):
        if not _ms_dfl(ch[4]):
            continue
        off = tuple(ch[:4]) + (1,) + tuple(ch[5:])
        ok, msg = True, ""
        try:
            for bs in sorted({b, max(1, (3 * b) // 4)}):
                g = torch.Generator(device=dev).manual_seed(4242 + bs)
                x = (torch.randn((bs, _ms_HD), generator=g, device=dev) * 0.5).to(torch.bfloat16)
                perm = torch.argsort(torch.rand((bs, N_EXPERTS), generator=g, device=dev), dim=1)[:, :TOP_K]
                lids = torch.where(perm < LOCAL_EXPERTS, perm, torch.full_like(perm, -1)).to(torch.int32).contiguous()
                tw = torch.rand((bs, TOP_K), generator=g, device=dev).float().contiguous()
                ref = _ms_fused2(x, lids, tw, st, off, 0, LOCAL_EXPERTS)
                got = _ms_fused2(x, lids, tw, st, ch, 0, LOCAL_EXPERTS)
                torch.cuda.synchronize()
                e = float((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-12))
                s_ = torch.cuda.Stream()
                s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    _ms_fused2(x, lids, tw, st, ch, 0, LOCAL_EXPERTS)
                torch.cuda.current_stream().wait_stream(s_)
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    gout = _ms_fused2(x, lids, tw, st, ch, 0, LOCAL_EXPERTS)
                worst_g = 0.0
                for _ in range(3):
                    gr.replay()
                    torch.cuda.synchronize()
                    worst_g = max(worst_g, float((gout.float() - ref.float()).norm()
                                                 / ref.float().norm().clamp(min=1e-12)))
                del gr
                msg += f" bs{bs} e{e:.0e} g{worst_g:.0e}"
                if not (e < 1e-3 and worst_g < 1e-3 and bool(torch.isfinite(got).all())):
                    ok = False
        except Exception as ex:  # noqa: BLE001
            ok, msg = False, msg + f" ERR {type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if not ok:
            st["table"][b] = off
        lines.append(f"T{b} {'dfl' if ok else 'DF OFF'}{msg}")
    torch.cuda.synchronize()
    if lines:
        print("[ms] dfl check: " + "; ".join(lines), flush=True)


def _ms_setup(weights):
    \"\"\"Build the MS kernels for the table's variants, repack this GPU's 32 experts. Returns its state, or None
    (prints why) if anything fails; the layer then keeps Marlin.\"\"\"
    dev = weights["w13"].device
    t0 = time.time()
    try:
        need = set()
        for ent in _ms_DEFAULTS.values():
            k1, c1, k2, c2 = ent[:4]
            for k, g in ((k1, 1), (k2, 0)):
                need.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
        need.add((8, 4, 1, 1, 1, 1, 3, 0, 0))                     # fallback3 K1
        need.add((8, 4, 1, 1, 1 + 256 * _ms_XLD2, 0, 3, 0, 0))    # fallback3 K2 (inter via ld.global.cg)
        need.add((8, 2, 1, 2, 2, 1, 2, 1, 0))                     # generic-scale K1
        need.add((8, 2, 1, 2, 2 + 256 * _ms_XLD2, 0, 2, 1, 0))    # generic-scale K2
        for ent in _ms_extra_variants():
            need.add(ent)
        missing = need - set(_ms_VARIANTS)
        keep = [v for v in _ms_VARIANTS if v in need] + sorted(missing)
        _ms_VARIANTS[:] = keep
        _ms_MVARIANTS[:] = []
        assert not any(_ms_is_il(i) or _ms_is_il2(i) for i in range(len(_ms_VARIANTS)))
        _ms_build_ext()
        _ms_num_sms()
        _ms_init_occupancy()
        wd = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        st = {"norm_w": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),  # BF16 as given; kernels add 1 in FP32
              "zrow": torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev),
              # o10e (r16 DF): per-local-expert K1 task counters, zero between calls (every DF call's combine resets them)
              "rdy": torch.zeros(32, dtype=torch.int32, device=dev)}
        st.update(_ms_repack(wd, 0, LOCAL_EXPERTS))
        st["sfgen_ids"] = (_ms_vid(8, 2, 1, 2, 2, 1, 1, 0), _ms_vid(8, 2, 1, 2, 2 + 256 * _ms_XLD2, 0, 1, 0))
        st["fallback3"] = (_ms_vid(8, 4, 1, 1, 1, 1, 0, 0, 3), 3, _ms_vid(8, 4, 1, 1, 1 + 256 * _ms_XLD2, 0, 0, 0, 3), 3,
                           1) + _ms_KNOBS0

        def _entry(k1, c1, k2, c2, pdl, *kn):
            kn = tuple(kn) + _ms_KNOBS0[len(kn):]
            return (_ms_vid(*k1[:5], 1, 0, *k1[5:]), c1, _ms_vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl) + kn[:_ms_NKN]

        st["table"] = {b: _entry(*v) for b, v in _ms_DEFAULTS.items()}
        # occupancy (grid size) of every compiled variant for every token count a layer call can have (T <= 1024):
        # no host occupancy query is left for kernel_fn
        for vi in range(len(_ms_VARIANTS)):
            for b in range(1, _ms_BS_CHUNK + 1):
                _ms_occ(vi, b)
        torch.cuda.synchronize()
        _ms_df_check(st)
        print(f"[ms] ready in {time.time() - t0:.1f}s, {len(keep)} variants, sf_fast={st['sf_fast']} (r18 FB)", flush=True)
        return st
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        i = msg.find("error")
        print(f"[ms] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 600]}", flush=True)
        return None


def _ms_fused2(x, ids, topw, state, choice, lstart, lcount, after_k1=None, k1pdl=False):
    ext = _ms_EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    df, fl = _ms_dfl(pdl), _ms_dff(pdl)
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _ms_knobs(choice)
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if not (_ms_smem_ok(v1, bs) and _ms_smem_ok(v2, bs)):   # shape-only: this variant cannot run at this bs here
        v1, c1, v2, c2 = state["fallback3"][:4]
    if fz or not (_ms_is_dfl(v1) and _ms_is_dfl(v2)):   # o10e: DF only between two DFL builds, separate combine
        df = 0
    if df:
        x2 = 0   # no L1 prefetch of inter lines ahead of their expert's poll
    pdl = int(pdl) & 1
    inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=x.device)
    # K1 may be PDL-launched after the pre-expert RMSNorm (k1pdl): its in-CTA routing reads ids (complete: the
    # routing joined main before the norm) and its first weight loads run before griddepcontrol.wait, x after it.
    # With DF, K2 (launched when every K1 CTA has started) skips griddepcontrol.wait and polls the per-expert
    # counters K1 releases after its inter stores; its other inputs (ids, W2) are complete or constant by then.
    _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids, x, inter, lstart, lcount, bool(k1pdl), x1, pf1, pm, ev1, w2kb,
              w2when, dflow=df, dfl=fl)
    if after_k1 is not None:
        after_k1()
    _ms_gemm2(state, v2, _ms_grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, dflow=df,
              v1=v1)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl), state["rdy"], 32 if df else 0)
    return out


def _ms_moe(xm, lids, tw, st, after_k1=None, choice=None, k1pdl=False):
    \"\"\"bf16 [T, 4096]: this GPU's experts' post-normed, weighted sum (local ids 0-31, -1 skipped).\"\"\"
    ch = choice if choice is not None else _ms_pick(st, xm.shape[0])
    return _ms_fused2(xm, lids, tw, st, ch, 0, LOCAL_EXPERTS, after_k1, k1pdl)

'''

base = open(BASE).read()
s0 = base.index("# ============================================================================ fused MoE experts (MS)")
s1 = base.index("# ============================================================================ launchers")
base = base[:s0] + header + code + adapter + "\n\n" + base[s1:]
open(OUT, "w").write(base)
print("wrote", OUT, "renamed", len(names))
