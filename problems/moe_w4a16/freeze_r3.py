"""Freeze a round-2 check's tuned [table] into a TUNE=False candidate compiling only the gemm shapes it launches.
usage: python freeze_r3.py <log file | check.json> <out.py> [--src moe_cuda_src_r3.py] [--drv driver_r3.py]
       [--override BS=<python tuple>] ...   (replace one bucket's entry, e.g. to drop a knob)
[table] entries: bs -> (k1, c1, k2, c2, pdl, x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when[, fz]),
k = (nw, ks, rb, nt8, dss, adapt, minb)."""
import ast
import json
import sys

args = sys.argv[1:]
src, out = args.pop(0), args.pop(0)
srcf, drvf = "moe_cuda_src_r3.py", "driver_r3.py"
over = {}
while args:
    a = args.pop(0)
    if a == "--src":
        srcf = args.pop(0)
    elif a == "--drv":
        drvf = args.pop(0)
    elif a == "--override":
        k, v = args.pop(0).split("=", 1)
        over[int(k)] = ast.literal_eval(v)
txt = open(src).read()
if src.endswith(".json"):
    txt = json.loads(txt)["result"]["log_tail"]
line = [l for l in txt.splitlines() if l.startswith("[table] ")][-1]
table = ast.literal_eval(line[len("[table] "):])
table.update(over)
fb = (8, 4, 1, 1, 1, 3, 0)
k1s, k2s = {fb}, {fb}
for b, ent in table.items():
    for k, dst in ((ent[0], k1s), (ent[2], k2s)):
        nw, ks, rb, nt8, dss, ad, minb = k
        dst.add((nw, ks, rb, nt8, dss, minb, ad))
drv = open(drvf).read()
a = drv.index("_K1_SHAPES = (")
b = drv.index("VARIANTS = []")
drv = (drv[:a] + "_K1_SHAPES = (  # frozen from " + src.split("/")[-1] + "\n" + "".join(f"    {s},\n" for s in sorted(k1s))
       + ")\n_K2_SHAPES = (\n" + "".join(f"    {s},\n" for s in sorted(k2s)) + ")\n" + drv[b:])
a = drv.index("DEFAULTS = {")
b = drv.index("BUCKETS = tuple(sorted(DEFAULTS))")
body = "".join(f"    {k}: {v!r},\n" for k, v in sorted(table.items()))
drv = drv[:a] + "DEFAULTS = {  # tuned on H200, " + src.split("/")[-1] + "\n" + body + "}\n" + drv[b:]
hdr = ('# okc: problem=muse_moe_w4a16\n'
       '"""Fused W4A16 NVFP4 MoE for H200 (Muse Spark routed experts, EP8 rank with 32 local experts).\n\n'
       'Kernels chained with PDL: route+gemm1+SwiGLU, route+gemm2 (optionally with the per-token RMSNorm + weighted sum\n'
       'folded in), else a separate norm/combine kernel. prepare() repacks the 32 local experts losslessly (same NVFP4\n'
       'bytes, fragment-ordered), compiles the kernels with nvcc via torch load_inline, self-tests against an fp32 torch\n'
       'path and falls back (SGLang Marlin, else torch) if anything is unavailable. Per-batch-size configs (DEFAULTS)\n'
       'were tuned on synthetic routings on H200."""\n')
body_cu = open(srcf).read().split('"""', 2)[2]
with open(out, "w") as f:
    f.write(hdr + body_cu + drv + "\nTUNE = False\n")
print(f"wrote {out}: K1 {len(k1s)} K2 {len(k2s)} shapes (+2 generic-scale); buckets {sorted(table)}")
