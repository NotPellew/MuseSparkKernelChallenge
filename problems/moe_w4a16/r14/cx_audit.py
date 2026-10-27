"""sm_90 PDL-order audit for r14 CX K2 variants (cp.async weight ring + shared x ring): the prologue weight copies
(LDGSTS.E.BYPASS = cp.async.cg) may precede ACQBULK; every inter copy (LDGSTS.E.128 without BYPASS = cp.async.ca,
xld 2) and every LDG.E.128 x load must follow it. usage: python r14/cx_audit.py <cand.py> (build with MOE_ARCH=9.0 first)"""
import importlib.util, sys, hashlib, subprocess, re, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
c = sys.argv[1]
sp = importlib.util.spec_from_file_location('c', c); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
src = m.build_source(m.VARIANTS, m.MVARIANTS, getattr(m, 'FEATURES', None))
d = f"/tmp/moe_w4a16_{hashlib.sha1((src + '90').encode()).hexdigest()[:12]}"
so = [f for f in os.listdir(d) if f.endswith('.so')][0]
out = subprocess.run(["cuobjdump", "-sass", os.path.join(d, so)], capture_output=True, text=True).stdout
bad = 0
for f in re.split(r"\n\s+Function : ", out)[1:]:
    name = f.split("\n", 1)[0].strip()
    mm = re.search(r"moe_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)", name)
    if not mm or mm.group(6) != "0":
        continue
    dss = int(mm.group(5))
    if not (dss % 64 >= 16 and (dss // 1024) % 4 == 2):
        continue
    L = [l for l in f.split("\n") if re.search(r"/\*[0-9a-f]{4}\*/", l)]
    acq = [i for i, l in enumerate(L) if "ACQBULK" in l]
    x = [i for i, l in enumerate(L) if re.search(r"LDGSTS\.E\.128|LDG\.E\.128(\.STRONG\.GPU|\.CONSTANT)?\b", l)]
    w = [i for i, l in enumerate(L) if "LDGSTS.E.BYPASS" in l]
    pre_x = [i for i in x if not acq or i < acq[0]]
    bad += len(pre_x)
    print("K2 CX", mm.groups()[:5], "ACQ", acq[:1], "weight cp.async before ACQ", sum(1 for i in w if acq and i < acq[0]),
          "x loads", len(x), "x before ACQ", len(pre_x))
print("CX hoisted inter loads:", bad)
sys.exit(1 if bad else 0)
