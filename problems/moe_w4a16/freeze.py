"""Freeze a check's tuned table into a TUNE=False candidate that compiles only the variants it uses.

usage: python freeze.py <check.json | log file> <out.py>
[table] entries: bs -> (k1, c1, k2, c2, pdl, x1, x2) with k = (nw,ks,rb,nt8,dss,adapt,minb), or
k1 = ("mega", nw, ks, dss, minb) and k2 = None for the single-kernel path."""
import ast
import json
import sys

src, out = sys.argv[1], sys.argv[2]
txt = open(src).read()
if src.endswith(".json"):
    txt = json.loads(txt)["result"]["log_tail"]
line = [l for l in txt.splitlines() if l.startswith("[table] ")][-1]
table = ast.literal_eval(line[len("[table] "):])
shapes = {(8, 4, 1, 1, 1, 3, 0)}          # fallback3 (3-kernel path when the single-kernel path is unavailable)
used = {(8, 4, 1, 1, 1, 3, 0, 1), (8, 4, 1, 1, 1, 3, 0, 0)}   # (shape, gated) pairs launched: fallback3 K1, K2
mvars = []
for b, ent in table.items():
    k1, k2 = ent[0], ent[2]
    if k1[0] == "mega":
        if tuple(k1[1:]) not in mvars:
            mvars.append(tuple(k1[1:]))
        continue
    for k, gated in ((k1, 1), (k2, 0)):
        nw, ks, rb, nt8, dss, ad, minb = k
        shapes.add((nw, ks, rb, nt8, dss, minb, ad))
        used.add((nw, ks, rb, nt8, dss, minb, ad, gated))
shapes = sorted(shapes)
used = sorted(used)
drv = open("driver_part.py").read()
a = drv.index("_SHAPES = (")
b = drv.index("VARIANTS = []")
drv = drv[:a] + "_SHAPES = (  # frozen from " + src.split("/")[-1] + "\n" + "".join(f"    {s},\n" for s in shapes) + ")\n" + drv[b:]
# compile only the (shape, gated) pairs the frozen table launches, plus the generic-scale variants (sfgen)
a = drv.index("# single-kernel (cooperative")
drv = (drv[:a] + "_USED = {  # (nw, ks, rb, nt8, dss, minb, adapt, gated) launched by DEFAULTS / fallback3\n"
       + "".join(f"    {u},\n" for u in used) + "}\n"
       + "VARIANTS = [v for v in VARIANTS if v[7] or (v[0], v[1], v[2], v[3], v[4], v[6], v[8], v[5]) in _USED]\n\n\n"
       + drv[a:])
a = drv.index("MVARIANTS = [")
b = drv.index("\n", a)
drv = drv[:a] + f"MVARIANTS = {mvars!r}" + drv[b:]
a = drv.index("DEFAULTS = {")
b = drv.index("BUCKETS = tuple(sorted(DEFAULTS))")
body = "".join(f"    {k}: {v!r},\n" for k, v in sorted(table.items()))
drv = drv[:a] + "DEFAULTS = {  # tuned on H200, " + src.split("/")[-1] + "\n" + body + "}\n" + drv[b:]
src_cu = open("moe_cuda_src.py").read()
hdr = ('# okc: problem=muse_moe_w4a16\n'
       '"""Fused W4A16 NVFP4 MoE for H200 (Muse Spark routed experts, EP8 rank with 32 local experts).\n\n'
       + ('Small batches: one cooperative kernel (gemm1+SwiGLU -> grid barrier -> gemm2 -> barrier -> norm/combine).\n'
          'Otherwise three kernels chained with PDL: route+gemm1+SwiGLU, route+gemm2, per-slot RMSNorm + weighted sum.\n'
          if mvars else
          'Three kernels chained with PDL: route+gemm1+SwiGLU, route+gemm2, per-slot RMSNorm + weighted sum.\n') +
       'prepare() repacks the 32 local experts losslessly (same NVFP4 bytes, fragment-ordered), compiles the kernels\n'
       'with nvcc via torch load_inline, self-tests against an fp32 torch path and falls back (SGLang Marlin, else\n'
       'torch) if anything is unavailable. Per-batch-size configs were tuned on synthetic routings (DEFAULTS)."""\n')
body_cu = src_cu.split('"""', 2)[2]
with open(out, "w") as f:
    f.write(hdr + body_cu + drv + "\nTUNE = False\n")
print(f"wrote {out}: {len(shapes)} gemm shapes, {len(used)} (shape, gated) variants + 2 generic-scale, "
      f"mega {mvars}; buckets {sorted(table)}")
