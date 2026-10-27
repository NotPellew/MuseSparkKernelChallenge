"""(r14: defaults moe_cuda_src_r14.py + driver_r14.py; pf2 = PL2 kept) Freeze a round-2 check's tuned [table] into a TUNE=False candidate compiling only the gemm shapes it launches.
usage: python freeze_r3.py <log file | check.json> <out.py> [--src moe_cuda_src_r3.py] [--drv driver_r3.py]
       [--override BS=<python tuple>] ...   (replace one bucket's entry, e.g. to drop a knob)
[table] entries: bs -> (k1, c1, k2, c2, pdl, x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when[, fz]),
k = (nw, ks, rb, nt8, dss, adapt, minb)."""
import ast
import json
import sys

args = sys.argv[1:]
src, out = args.pop(0), args.pop(0)
srcf, drvf = "moe_cuda_src_r14.py", "driver_r14.py"
over = {}
noknobs = False
strip = False
while args:
    a = args.pop(0)
    if a == "--src":
        srcf = args.pop(0)
    elif a == "--drv":
        drvf = args.pop(0)
    elif a == "--strip":
        strip = True
    elif a == "--noknobs":
        noknobs = True
    elif a == "--override":
        k, v = args.pop(0).split("=", 1)
        over[int(k)] = ast.literal_eval(v)
txt = open(src).read()
if src.endswith(".json"):
    txt = json.loads(txt)["result"]["log_tail"]
line = [l for l in txt.splitlines() if l.startswith("[table] ")][-1]
table = ast.literal_eval(line[len("[table] "):])
if noknobs:   # drop the L2-prefetch / eviction / W2-prefetch / x-prefetch / fused-combine knobs (C4: none helps)
    table = {b: tuple(e[:5]) for b, e in table.items()}
table.update(over)
import re as _re
_drv_txt = open(drvf).read()
_xld2 = int(_re.search(r"^XLD2 = (\d+)", _drv_txt, _re.M).group(1))
fb = (8, 4, 1, 1, 1, 3, 0)
k1s, k2s = {fb}, {(8, 4, 1, 1, 1 + 256 * _xld2, 3, 0)}   # fallback3 (K2 in the driver's safe inter-load flavor)
for b, ent in table.items():
    for k, dst in ((ent[0], k1s), (ent[2], k2s)):
        nw, ks, rb, nt8, dss, ad, minb = k
        dst.add((nw, ks, rb, nt8, dss, minb, ad))
drv = open(drvf).read()
a = drv.index("_K1_SHAPES = (")
b = drv.index("VARIANTS = []")
drv = (drv[:a] + "_K1_SHAPES = (  # frozen from " + src.split("/")[-1] + "\n" + "".join(f"    {s},\n" for s in sorted(k1s))
       + ")\n_K2_SHAPES = (\n" + "".join(f"    {s},\n" for s in sorted(k2s)) + ")\n"
       + f"# K2 reads inter only after griddepcontrol.wait, never via ld.global.nc (fallback/generic K2 flavor)\nXLD2 = {_xld2}\n"
       + drv[b:])
def _kn(ent):
    k = tuple(ent[5:]) + (0,) * 10
    return k[:10]   # x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz
kns = [_kn(e) for e in table.values()]
# r14: K2's pf2 knob is PL2 (pre-wait L2 bulk prefetch of the first task), only active with the old own-weight
# L2-prefetch feature compiled out -> PF stays 0; K1's pf1 must be 0
assert all(k[2] == 0 for k in kns), "r14 freeze: pf1 (own-weight L2 prefetch) is not supported"
feats = {"PF": 0, "EVF": int(any(k[5] or k[6] for k in kns)),
         "W2PF": int(any(k[7] for k in kns)), "XPF": int(any(k[0] or k[1] for k in kns)), "FUSE": int(any(k[9] for k in kns))}
a = drv.index("FEATURES = {")
b = drv.index("\n", a)
drv = drv[:a] + f"FEATURES = {feats!r}" + drv[b:]
a = drv.index("DEFAULTS = {")
b = drv.index("BUCKETS = tuple(sorted(DEFAULTS))")
body = "".join(f"    {k}: {v!r},\n" for k, v in sorted(table.items()))
drv = drv[:a] + "DEFAULTS = {  # tuned on H200, " + src.split("/")[-1] + "\n" + body + "}\n" + drv[b:]
if strip:   # drop the in-prepare tuning harness (TUNE=False never reaches it): graph timing helpers + sweep
    a = drv.index("# --------------------------------------------------------------------------------------------- timing")
    b = drv.index("# --------------------------------------------------------------------------------------------- API")
    drv = drv[:a] + drv[b:]
    tb = """        if TUNE:
            try:
                _tuned = _tune(state, weights)
                state["tuned"] = _tuned
                if not TUNE_KEEP_DEFAULTS:   # lab checks: print the sweep, time the frozen DEFAULTS
                    state["table"] = _tuned
            except Exception as e:  # noqa: BLE001
                _log(f"[tune] failed, keeping the default table: {type(e).__name__}: {str(e)[:200]}")
                torch.cuda.synchronize()
"""
    assert drv.count(tb) == 1
    drv = drv.replace(tb, "")
    a = drv.index("EXP_BYTES = {")
    drv = (drv[:a] + "def _fmt_v(i):\n    nw, ks, rb, nt8, dss, gt, minb, sfgen, ad = VARIANTS[i]\n"
           "    xs = {1: 'x2', 2: 'x4', 3: 'x1'}.get((dss // 64) % 4, '') + {1: 'cg', 2: 'ca'}.get((dss // 256) % 4, '') + {1: 'xr', 2: 'xs', 3: 'xs3'}.get((dss // 1024) % 4, '')\n    d = dss % 64\n"
           "    return f\"{'w4' if nw == 4 else ''}k{ks}r{rb}{'a' if ad else 'n'}{nt8}{'d' if d < 16 else 's'}{d % 16}m{minb}{xs}\"\n")
hdr = ('# okc: problem=muse_moe_w4a16\n'
       '"""Fused W4A16 NVFP4 MoE for H200 (Muse Spark routed experts, EP8 rank with 32 local experts).\n\n'
       'Kernels chained with PDL: route+gemm1+SwiGLU, route+gemm2 (optionally with the per-token RMSNorm + weighted sum\n'
       'folded in), else a separate norm/combine kernel. prepare() repacks the 32 local experts losslessly (same NVFP4\n'
       'bytes, fragment-ordered), compiles the kernels with nvcc via torch load_inline, self-tests against an fp32 torch\n'
       'path and falls back (SGLang Marlin, else torch) if anything is unavailable. Per-batch-size configs (DEFAULTS)\n'
       'were tuned on synthetic routings on H200."""\n')
body_cu = open(srcf).read().split('"""', 2)[2]
if strip:   # lab-only per-CTA timer probe: no host setter in a frozen file (a.tim stays nullptr, MOE_TIM 0)
    assert body_cu.count('m.def("set_tim", &set_tim);\n') == 1
    body_cu = body_cu.replace('m.def("set_tim", &set_tim);\n', "")
    old_tim = ("static unsigned long long* g_tim = nullptr;\n"
               "void set_tim(int64_t p) { g_tim = reinterpret_cast<unsigned long long*>(p); }\n")
    assert body_cu.count(old_tim) == 1
    body_cu = body_cu.replace(old_tim, "static unsigned long long* const g_tim = nullptr;\n")
with open(out, "w") as f:
    f.write(hdr + body_cu + drv + "\nTUNE = False\n")
print(f"wrote {out}: K1 {len(k1s)} K2 {len(k2s)} shapes (+2 generic-scale); buckets {sorted(table)}; features {feats}")
