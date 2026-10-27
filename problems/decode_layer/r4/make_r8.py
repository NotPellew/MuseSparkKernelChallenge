"""Round 4: replace the layer's _ms_ MoE block with the MoE track's round-8 kernels (pinned r4/ms_snapshot_r8.py =
problems/moe_w4a16/cand_r8_f1cpa.py, sha256 bb13fcc6...: lean build with every optional knob compiled out, BF16
post-expert-norm weight, K3 y loads after griddepcontrol.wait, cp.async weight ring at bs 128/256).
Every top-level name of the snapshot's CUDA/driver part is prefixed _ms_ (as make_r2b.py did for r2a).

usage: python make_r8.py <moe_snapshot.py> <base_cand.py> <out.py>
The adapter keeps the layer's interface (_ms_setup / _ms_moe / _ms_pick / _ms_vid / _ms_KNOBS0 / MS_ALTS /
_ms_extra_variants) and K1's PDL launch (k1pdl). Extra variants compiled for the in-layer A/B: R4_MS_EXTRA.
Not a submission."""
import io
import re
import sys
import tokenize

SRC, BASE, OUT = sys.argv[1:4]

ms = open(SRC).read()
a = ms.index('CUDA_SRC = r"""')
b = ms.index("# ----------------------------------------------------------------------------------------------- python driver")
strings_part = ms[a:b]
c = ms.index("\nHD = 4096\n", b) + 1
d = ms.index("\n# --------------------------------------------------------------------------------------------- fallbacks", c)
driver_part = ms[c:d]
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
          "k", "x", "y", "g", "n", "v", "r", "d", "p", "global"}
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

header = '''# ============================================================================ fused MoE experts (MS)
# Snapshot of the MoE track's round-8 kernels (problems/moe_w4a16/cand_r8_f1cpa.py, pinned copy %s; judge checks
# a4e2cc35372e4944 1.642x, 22f682fdee9147f0): K1 = per-CTA routing + W13 NVFP4 GEMM (mma.sync, lossless repacked
# weights) + SwiGLU, K2 = W2 GEMM, K3 = post-expert norm (BF16 weight, 1 + w in FP32) + weighted sum; lean build
# (prefetch / evict / fused-combine knobs compiled out), cp.async weight ring at bs 128/256, K3's y loads issued after
# griddepcontrol.wait (ld.global.cg). Names prefixed _ms_; built with load_inline only for the variants the table and
# the layer plans launch.
import hashlib as _ms_hashlib  # noqa: E402
import os as _ms_os  # noqa: E402
import statistics  # noqa: E402

''' % SRC.split("/")[-1]

adapter = '''

# In-layer MS variant alternatives per bucket (layer plan keys mk1 / mk2 = ((nw, ks, rb, nt8, dss, adapt, minb), ctas/SM)):
# the r2-era table entries the layer ran before round 4 at bs 128/256 (k2a4 / k1r2a4 + k2r2n2), A/B'd in-layer
# against r8's cp.async ring.
MS_ALTS = {
    128: ([((8, 2, 1, 4, 1, 1, 2), 2)], [((8, 2, 1, 4, 1, 1, 2), 2)]),
    256: ([((8, 1, 2, 4, 1, 1, 1), 1)], [((8, 2, 2, 2, 1, 0, 2), 2)]),
}
R4_MS_EXTRA = False  # compile MS_ALTS too (the r4 sweep check only)


def _ms_extra_variants():
    """Variant tuples the plans may launch beyond the MS table (mk1/mk2 keys; MS_ALTS when R4_MS_EXTRA)."""
    out = set()
    for p in DEFAULT_PLANS.values():
        for key, g in (("mk1", 1), ("mk2", 0)):
            if p.get(key) is not None:
                k = p[key][0]
                out.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    if R4_MS_EXTRA:
        for a1, a2 in MS_ALTS.values():
            for alts, g in ((a1, 1), (a2, 0)):
                for k, _ in alts:
                    out.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    return out


def _ms_setup(weights):
    """Build the MS kernels for the table's variants, repack this GPU's 32 experts. Returns its state, or None
    (prints why) if anything fails; the layer then keeps Marlin."""
    dev = weights["w13"].device
    t0 = time.time()
    try:
        need = set()
        for ent in _ms_DEFAULTS.values():
            k1, c1, k2, c2 = ent[:4]
            for k, g in ((k1, 1), (k2, 0)):
                need.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
        for g in (1, 0):
            need.add((8, 4, 1, 1, 1, g, 3, 0, 0))   # fallback3
            need.add((8, 2, 1, 2, 2, g, 2, 1, 0))   # generic-scale variants
        for ent in _ms_extra_variants():
            need.add(ent)
        missing = need - set(_ms_VARIANTS)
        keep = [v for v in _ms_VARIANTS if v in need] + sorted(missing)
        _ms_VARIANTS[:] = keep
        _ms_MVARIANTS[:] = []
        _ms_build_ext()
        _ms_num_sms()
        _ms_init_occupancy()
        wd = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        st = {"norm_w": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),  # BF16 as given; kernels add 1 in FP32
              "zrow": torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev)}
        st.update(_ms_repack(wd, 0, LOCAL_EXPERTS))
        st["sfgen_ids"] = (_ms_vid(8, 2, 1, 2, 2, 1, 1, 0), _ms_vid(8, 2, 1, 2, 2, 0, 1, 0))
        st["fallback3"] = (_ms_vid(8, 4, 1, 1, 1, 1, 0, 0, 3), 3, _ms_vid(8, 4, 1, 1, 1, 0, 0, 0, 3), 3, 1) + _ms_KNOBS0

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
        print(f"[ms] ready in {time.time() - t0:.1f}s, {len(keep)} variants, sf_fast={st['sf_fast']} (r8)", flush=True)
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
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _ms_knobs(choice)
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if not (_ms_smem_ok(v1, bs) and _ms_smem_ok(v2, bs)):   # shape-only: this variant cannot run at this bs here
        v1, c1, v2, c2 = state["fallback3"][:4]
    inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=x.device)
    # K1 may be PDL-launched after the pre-expert RMSNorm (k1pdl): its in-CTA routing reads ids (complete: the
    # routing joined main before the norm) and its first weight loads run before griddepcontrol.wait, x after it.
    _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids, x, inter, lstart, lcount, bool(k1pdl), x1, pf1, pm, ev1, w2kb,
              w2when)
    if after_k1 is not None:
        after_k1()
    _ms_gemm2(state, v2, _ms_grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl))
    return out


def _ms_moe(xm, lids, tw, st, after_k1=None, choice=None, k1pdl=False):
    """bf16 [T, 4096]: this GPU's experts' post-normed, weighted sum (local ids 0-31, -1 skipped)."""
    ch = choice if choice is not None else _ms_pick(st, xm.shape[0])
    return _ms_fused2(xm, lids, tw, st, ch, 0, LOCAL_EXPERTS, after_k1, k1pdl)

'''

base = open(BASE).read()
s0 = base.index("# ============================================================================ fused MoE experts (MS)")
s1 = base.index("# ============================================================================ launchers")
base = base[:s0] + header + code + adapter + "\n\n" + base[s1:]
open(OUT, "w").write(base)
print("wrote", OUT, "renamed", len(names), sorted(names))
