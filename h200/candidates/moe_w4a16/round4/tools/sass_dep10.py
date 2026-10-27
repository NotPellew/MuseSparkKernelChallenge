"""sm_90 SASS PDL-order audit of a candidate (MOE_ARCH=9.0 dev_compile.py <cand> first).
K3 (moe_combine<true>): no 128-bit y load before ACQBULK (griddepcontrol.wait).
K2 (moe_gemm, GATED=false): no inter (x) load before ACQBULK; x loads are 128-bit LDG without .NA (weights use
L1::no_allocate -> LDG.E.NA.128.CONSTANT, cp.async -> LDGSTS); x loads through the non-coherent path
(LDG.E.128.CONSTANT) are reported (nc = K1 output read through the read-only cache).
usage: python r10/sass_dep10.py <cand.py>   (exit 1 on a hoisted load, or an nc K2 load unless --allow-nc)"""
import importlib.util, sys, hashlib, subprocess, re, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
c = sys.argv[1]
allow_nc = "--allow-nc" in sys.argv
sp = importlib.util.spec_from_file_location('c', c); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
src = m.build_source(m.VARIANTS, m.MVARIANTS, getattr(m, 'FEATURES', None))
h = hashlib.sha1((src + '90').encode()).hexdigest()[:12]
d = f"/tmp/moe_w4a16_{h}"
so = [f for f in os.listdir(d) if f.endswith('.so')][0]
out = subprocess.run(["cuobjdump", "-sass", os.path.join(d, so)], capture_output=True, text=True).stdout
funcs = re.split(r"\n\s+Function : ", out)
bad = nc = 0
XL = re.compile(r"\bLDG\.E\.128(\.STRONG\.GPU|\.CONSTANT)?\b")
for f in funcs[1:]:
    name = f.split("\n", 1)[0].strip()
    lines = [l for l in f.split("\n") if re.search(r"/\*[0-9a-f]{4}\*/", l)]
    acq = [i for i, l in enumerate(lines) if "ACQBULK" in l]
    if "moe_combine" in name:
        ld = [i for i, l in enumerate(lines) if "LDG.E.128" in l or "LD.E.128" in l]
        pre = [i for i in ld if acq and i < acq[0]]
        print("K3", name[:40], "ACQBULK at", acq[:1], "128-bit loads", len(ld), "before ACQBULK:", len(pre))
        bad += len(pre) if "ILb1E" in name else 0
        continue
    mm = re.search(r"moe_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)ELi(\d+)", name)
    if not mm or mm.group(6) != "0":
        continue
    xl = [(i, XL.search(l).group(0)) for i, l in enumerate(lines) if XL.search(l)]
    if (int(mm.group(5)) // 1024) % 4:   # r11 x ring: inter arrives by cp.async (LDGSTS); the weights use registers
        xl += [(i, "LDGSTS") for i, l in enumerate(lines) if "LDGSTS" in l]
    pre = [i for i, k in xl if not acq or i < acq[0]]
    kinds = sorted(set(k for _, k in xl))
    has_nc = any(k.endswith("CONSTANT") for k in kinds)
    nc += has_nc
    bad += len(pre)
    print("K2", "<" + ",".join(mm.groups()) + ">", "ACQBULK at", acq[:1], "x loads", len(xl), kinds,
          "before ACQBULK:", len(pre), "(nc!)" if has_nc else "")
print("build", d, "hoisted dependent loads:", bad, "K2 variants with nc inter loads:", nc)
sys.exit(1 if bad or (nc and not allow_nc) else 0)
