"""PDL load-order audit (lesson 2): compile a CUDA source string of a candidate for sm_90a and list, per kernel,
every global load that precedes the first ACQBULK (griddepcontrol.wait).
usage: python sass_pdl.py <cand.py> <VAR> [<VAR2> ...]   (VAR = name of a r\"\"\"...\"\"\" CUDA source in the file;
       VAR may be 'expr:<python expr>' evaluated after importing the module, e.g. expr:_ms_build_source(_ms_VARIANTS))
"""
import importlib.util, os, re, subprocess, sys, tempfile

cand, vars_ = sys.argv[1], sys.argv[2:]
src_text = open(cand).read()
mod = None
parts = []
for v in vars_:
    if v.startswith("expr:"):
        if mod is None:
            sp = importlib.util.spec_from_file_location("c", cand)
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
        parts.append(eval(v[5:], vars(mod)))
    else:
        m = re.search(r"^%s = r(\"\"\"|''')(.*?)\1" % re.escape(v), src_text, re.S | re.M)
        assert m, v
        parts.append(m.group(2))
code = "\n".join(parts)
d = tempfile.mkdtemp(prefix="sasspdl_")
cu = os.path.join(d, "k.cu")
open(cu, "w").write(code)
inc = []
if "torch/extension.h" in code:
    import torch.utils.cpp_extension as ce
    inc = sum((["-I", p] for p in ce.include_paths(device_type="cuda")), [])
    import sysconfig
    inc += ["-I", sysconfig.get_paths()["include"]]
nvcc = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4"), "bin", "nvcc")
r = subprocess.run([nvcc, "-cubin", "-arch=sm_90a", "-O3", "-std=c++20", "--expt-relaxed-constexpr", *inc,
                    "-o", os.path.join(d, "k.cubin"), cu], capture_output=True, text=True)
if r.returncode:
    print(r.stderr[-3000:]); sys.exit(1)
out = subprocess.run([os.path.join(os.path.dirname(nvcc), "cuobjdump"), "-sass", os.path.join(d, "k.cubin")],
                     capture_output=True, text=True).stdout
funcs = re.split(r"\n\s+Function : ", out)
for f in funcs[1:]:
    name = f.split("\n", 1)[0].strip()
    lines = [l for l in f.split("\n") if re.search(r"/\*[0-9a-f]{4}\*/", l)]
    acq = [i for i, l in enumerate(lines) if "ACQBULK" in l]
    lds = [(i, re.sub(r"\s+", " ", l.split("/*")[1].split("*/")[1]).strip()) for i, l in enumerate(lines)
           if re.search(r"\b(LDG|LD|LDGSTS|LDGDEPBAR|UBLKCP|UTMALDG)\b", l)]
    pre = [x for x in lds if acq and x[0] < acq[0]]
    dem = subprocess.run(["c++filt"], input=name, capture_output=True, text=True).stdout.strip()
    print(f"== {dem[:150]}\n   ninstr={len(lines)} ACQBULK at {acq[:3]} global loads={len(lds)} before ACQBULK={len(pre)}")
    for i, t in pre:
        print(f"     {i:5d}: {t[:110]}")
