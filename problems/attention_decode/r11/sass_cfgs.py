"""Compile WV9 device code (no torch host part) for sm_90a with explicit instantiations; report regs/spills and the
consumer main-loop size per config (the SASS block with the most QGMMA between two backward branches).
usage: python r11/sass_cfgs.py <wv9 .cu> <outdir> "bn,st,nld,mode,var;..." """
import os, re, subprocess, sys
src, outd, cfgs = sys.argv[1:4]
s = open(src).read()
dev = s[:s.index("// ------------------------------------------------------------------------------------------------ host")]
inst = "\n".join(f"template __global__ void wv9::wv9_kernel<{c}>(const wv9::Params);" for c in cfgs.split(";"))
os.makedirs(outd, exist_ok=True)
cu = os.path.join(outd, "k.cu")
open(cu, "w").write(dev + "\n" + inst + "\n")
nv = "/usr/local/cuda-13.4/bin/"
r = subprocess.run([nv + "nvcc", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-cubin", "-o", os.path.join(outd, "k.cubin"), cu,
                    "-Xptxas", "-v"], capture_output=True, text=True)
if r.returncode:
    print(r.stderr[-4000:]); sys.exit(1)
for line in r.stderr.splitlines():
    if "registers" in line or "spill" in line:
        if "spill" in line and " 0 bytes spill stores, 0 bytes spill loads" in line:
            continue
        print(line.strip())
sass = subprocess.run([nv + "cuobjdump", "-sass", os.path.join(outd, "k.cubin")], capture_output=True, text=True).stdout
open(os.path.join(outd, "k.sass"), "w").write(sass)
# split per function
funcs = re.split(r"\n\s+Function : ", sass)
for f in funcs[1:]:
    name = f.split("\n", 1)[0]
    m = re.search(r"wv9_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E", name)
    if not m: continue
    ins = re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", f)
    ops = [(int(a, 16), t.strip()) for a, t in ins]
    # innermost loop with >= 4 GMMA (the tile loop); forward skips inside it = rare blocks (mask, slow max, rescale)
    best = None
    for i, (a, t) in enumerate(ops):
        mm = re.search(r"BRA (?:\w+, )?0x([0-9a-f]+)", t)
        if mm:
            tgt = int(mm.group(1), 16)
            if tgt < a:
                body = [x for x in ops if tgt <= x[0] <= a]
                ng = sum("QGMMA" in x[1] or "HGMMA" in x[1] for x in body)
                nmu = sum("MUFU" in x[1] for x in body)
                if ng >= 4 and (best is None or len(body) < len(best[0])):
                    best = (body, ng, nmu, tgt, a)
    tot = len(ops)
    if best:
        body, ng, nmu, tgt, a = best
        skips = []
        for (ad, t) in body:
            mm = re.search(r"BRA (?:\w+, )?(?:!?P\d, )?0x([0-9a-f]+)", t)
            if mm and t.startswith("@"):
                tg = int(mm.group(1), 16)
                if ad < tg <= a:
                    skips.append((ad, tg))
        # outermost non-overlapping skips
        skips.sort(key=lambda x: (x[0], -x[1]))
        outer = []
        for sk in skips:
            if outer and sk[0] < outer[-1][1]:
                continue
            outer.append(sk)
        inskip = lambda ad: any(s0 < ad < s1 for s0, s1 in outer)
        fast = [x for x in body if not inskip(x[0])]
        sizes = [sum(1 for x in body if s0 < x[0] < s1) for s0, s1 in outer]
        cnt = {}
        for _, t in fast:
            o = t.split()[0] if not t.startswith("@") else t.split()[1]
            o = o.split(".")[0]
            cnt[o] = cnt.get(o, 0) + 1
        top = ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:14])
        nmf = sum("MUFU" in x[1] for x in fast)
        print(f"<{','.join(m.groups())}> total {tot} | tile loop {len(body)} instr (GMMA {ng}, MUFU {nmu}); "
              f"skipped blocks {sizes}; common path {len(fast)} (MUFU {nmf}) | {top}")
    else:
        print(f"<{','.join(m.groups())}> total {tot} | no loop found")
