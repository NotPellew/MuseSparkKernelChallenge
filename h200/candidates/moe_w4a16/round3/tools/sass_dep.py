"""sm_90 build dir of a candidate (MOE_ARCH=9.0 dev_compile.py first): for moe_combine<true> print the position of ACQBULK
and of every global load; any 128-bit load (y) before ACQBULK is the K3 hoisting bug."""
import importlib.util, sys, hashlib, subprocess, re, os
sys.path.insert(0, os.getcwd())   # run with cwd = problems/moe_w4a16 (nvfp4.py, harness_local.py)
c = sys.argv[1]
sp = importlib.util.spec_from_file_location('c', c); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
src = m.build_source(m.VARIANTS, m.MVARIANTS, getattr(m, 'FEATURES', None)) if 'features' in m.build_source.__code__.co_varnames else m.build_source(m.VARIANTS, m.MVARIANTS)
h = hashlib.sha1((src + '90').encode()).hexdigest()[:12]
d = f"/tmp/moe_w4a16_{h}"
so = [f for f in os.listdir(d) if f.endswith('.so')][0]
out = subprocess.run(["cuobjdump", "-sass", os.path.join(d, so)], capture_output=True, text=True).stdout
funcs = re.split(r"\n\s+Function : ", out)
bad = 0
for f in funcs[1:]:
    name = f.split("\n", 1)[0].strip()
    lines = [l for l in f.split("\n") if re.search(r"/\*[0-9a-f]{4}\*/", l)]
    acq = [i for i, l in enumerate(lines) if "ACQBULK" in l]
    if "moe_combine" in name:
        ld = [i for i, l in enumerate(lines) if "LDG.E.128" in l or "LD.E.128" in l]
        pre = [i for i in ld if acq and i < acq[0]]
        print(name[:60], "ACQBULK at", acq[:1], "128-bit loads", len(ld), "before ACQBULK:", len(pre))
        bad += len(pre) if "ILb1E" in name else 0
print("build", d, "K3 hoisted y loads:", bad)
