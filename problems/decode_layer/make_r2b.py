"""Build a layer candidate whose MoE block is the MoE track's round-2 kernels (pinned snapshot), replacing the
C2-era _ms_ block of the base candidate. Every top-level name of the snapshot's CUDA/driver part is prefixed _ms_.

usage: python make_r2b.py <moe_snapshot.py> <base_cand.py> <out.py> [--table "<python dict literal>"]

--table: per-bucket MoE entries in the snapshot's DEFAULTS format
  {bs: (k1 (nw,ks,rb,nt8,dss,adapt,minb), c1, k2, c2, pdl, x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when)}
  (default: the snapshot's own DEFAULTS). Only the variants that table (plus the fallbacks) launches are compiled.
Not a submission."""
import io
import re
import sys
import tokenize

args = sys.argv[1:]
table_override = None
if "--table" in args:
    i = args.index("--table")
    table_override = args[i + 1]
    del args[i:i + 2]
SRC, BASE, OUT = args

ms = open(SRC).read()
a = ms.index('CUDA_SRC = r"""')
b = ms.index("# ----------------------------------------------------------------------------------------------- python driver")
strings_part = ms[a:b]
c = ms.index("\nHD = 4096\n", b) + 1
d = ms.index("\n# --------------------------------------------------------------------------------------------- fallbacks", c)
driver_part = ms[c:d]
code = strings_part + "\n\n" + driver_part

names = set()
for m in re.finditer(r"^(?:def |class )?([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\()", code, re.M):
    names.add(m.group(1))
for m in re.finditer(r"^for (_[A-Za-z0-9_]+)", code, re.M):
    names.add(m.group(1))
for m in re.finditer(r"^for (_[A-Za-z0-9_]+), (_[A-Za-z0-9_]+) in", code, re.M):
    names.add(m.group(1))
    names.add(m.group(2))
for m in re.finditer(r"^    for (_[A-Za-z0-9_, ]+) in", code, re.M):
    for n in m.group(1).split(","):
        names.add(n.strip())
names |= {"_gated", "_nw", "_ks", "_rb", "_nt8", "_dss", "_minb", "_ad", "_h", "_b", "_shapes"}
names -= {"t", "i", "o", "c", "s", "q", "w", "e", "h", "m", "b", "a", "lines", "out", "word", "half", "code", "rb",
          "k", "x", "y", "g", "n", "v", "r", "d", "p"}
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
if table_override is not None:
    i0 = code.index("_ms_DEFAULTS = {")
    i1 = code.index("\n}\n", i0) + 3
    code = code[:i0] + "_ms_DEFAULTS = " + table_override.strip() + "\n" + code[i1:]

header = '''# ============================================================================ fused MoE experts (MS)
# Snapshot of the MoE track's round-2 kernels (problems/moe_w4a16, pinned copy %s): K1 = per-CTA routing +
# W13 NVFP4 GEMM (mma.sync, lossless repacked weights) + SwiGLU (+ optional in-kernel W prefetch / W2->L2
# prefetch knobs), K2 = W2 GEMM, K3 = post-expert norm + weighted sum. Names prefixed _ms_; built with
# load_inline only for the variants the table launches.
import hashlib as _ms_hashlib  # noqa: E402
import os as _ms_os  # noqa: E402
import statistics  # noqa: E402

''' % SRC.split("/")[-1]

adapter = '''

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
        missing = need - set(_ms_VARIANTS)
        keep = [v for v in _ms_VARIANTS if v in need] + sorted(missing)
        _ms_VARIANTS[:] = keep
        _ms_MVARIANTS[:] = []
        _ms_build_ext()
        _ms_num_sms()
        _ms_init_occupancy()
        wd = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        st = {"norm_w": (weights["post_expert_norm"].float() + 1.0).contiguous(),
              "zrow": torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev)}
        st.update(_ms_repack(wd, 0, LOCAL_EXPERTS))
        st["sfgen_ids"] = (_ms_vid(8, 2, 1, 2, 2, 1, 1, 0), _ms_vid(8, 2, 1, 2, 2, 0, 1, 0))
        st["fallback3"] = (_ms_vid(8, 4, 1, 1, 1, 1, 0, 0, 3), 3, _ms_vid(8, 4, 1, 1, 1, 0, 0, 0, 3), 3, 1) + _ms_KNOBS0

        def _entry(k1, c1, k2, c2, pdl, *kn):
            kn = tuple(kn) + _ms_KNOBS0[len(kn):]
            return (_ms_vid(*k1[:5], 1, 0, *k1[5:]), c1, _ms_vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl) + kn[:9]

        st["table"] = {b: _entry(*v) for b, v in _ms_DEFAULTS.items()}
        torch.cuda.synchronize()
        print(f"[ms] ready in {time.time() - t0:.1f}s, {len(keep)} variants, sf_fast={st['sf_fast']}", flush=True)
        return st
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        i = msg.find("error")
        print(f"[ms] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 600]}", flush=True)
        return None


def _ms_fused2(x, ids, topw, state, choice, lstart, lcount, after_k1=None):
    ext = _ms_EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when = _ms_knobs(choice)
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=x.device)
    _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when)
    if after_k1 is not None:
        after_k1()
    _ms_gemm2(state, v2, _ms_grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl))
    return out


def _ms_moe(xm, lids, tw, st, after_k1=None, choice=None):
    """bf16 [T, 4096]: this GPU's experts' post-normed, weighted sum (local ids 0-31, -1 skipped)."""
    ch = choice if choice is not None else _ms_pick(st, xm.shape[0])
    return _ms_fused2(xm, lids, tw, st, ch, 0, LOCAL_EXPERTS, after_k1)

'''

base = open(BASE).read()
s0 = base.index("# ============================================================================ fused MoE experts (MS)")
s1 = base.index("# ============================================================================ launchers")
base = base[:s0] + header + code + adapter + "\n\n" + base[s1:]
open(OUT, "w").write(base)
print("wrote", OUT, "renamed", len(names))
