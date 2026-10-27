import hashlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
import types

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
CAND = os.path.join(ROOT, "problems/decode_layer/cand_o10f_frozen.py")
CZ = os.path.join(ROOT, "problems/decode_layer/cand_o10f_cz_frozen.py")
OUT = os.path.join(ROOT, "dev/research/kimi_o10f_sass")
os.makedirs(OUT, exist_ok=True)
os.environ["CUDA_HOME"] = "/usr/local/cuda-13.4"
os.environ["MOE_ARCH"] = "9.0"

spec = importlib.util.spec_from_file_location("o10f_sass", CAND)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class StopBuild(Exception):
    pass

mod._ms_build_ext = lambda: (_ for _ in ()).throw(StopBuild())
try:
    mod._ms_setup({"w13": types.SimpleNamespace(device="cpu")})
except StopBuild:
    pass
assert len(mod._ms_VARIANTS) == 13, len(mod._ms_VARIANTS)
msrc = mod._ms_build_source(mod._ms_VARIANTS, mod._ms_MVARIANTS, mod._ms_FEATURES)

specz = importlib.util.spec_from_file_location("o10f_cz_sass", CZ)
z = importlib.util.module_from_spec(specz)
specz.loader.exec_module(z)
assert z._CZ_SRC

sources = {
    "ms": (msrc, "ms90"),
    "lsk_bnd": (mod._LSK_SRC, "plain"),
    "csl2": (mod._C1_CU + "\n" + mod._SL2_CU, "plain"),
    "swv_mt": (mod._SL_CU + "\n" + mod._WV8_CU + "\n" + mod._WV9_CU + "\n" + mod._MT_CU, "plain"),
    "cz": (z._CZ_SRC, "plain"),
}
import torch.utils.cpp_extension as ce
inc = sum((["-I", p] for p in ce.include_paths(device_type="cuda")), [])
inc += ["-I", sysconfig.get_paths()["include"]]
nvcc = "/usr/local/cuda-13.4/bin/nvcc"
cuobjdump = "/usr/local/cuda-13.4/bin/cuobjdump"
jobs = []
for name, (source, flavor) in sources.items():
    print("SOURCE", name, len(source), hashlib.sha256(source.encode()).hexdigest(), flush=True)
    cupath = os.path.join(OUT, name + ".cu")
    with open(cupath, "w") as f:
        f.write(source)
    arches = ["sm_90a"] if name == "swv_mt" else ["sm_90", "sm_90a"]
    for arch in arches:
        jobs.append((name, arch, flavor, cupath))
for name, arch, flavor, cupath in jobs:
    cubin = os.path.join(OUT, f"{name}.{arch}.cubin")
    cmd = [nvcc, "-cubin", f"-arch={arch}", "-O3", "-std=c++20", *inc, "-o", cubin, cupath]
    if flavor == "ms90":
        cmd[1:1] = ["--expt-relaxed-constexpr", "-lineinfo"]
    print("BUILD", name, arch, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-8000:], flush=True)
        raise RuntimeError((name, arch, r.returncode))
    for option, suffix in (("-sass", ".sass"), ("-res-usage", ".res")):
        r = subprocess.run([cuobjdump, option, cubin], capture_output=True, text=True, check=True)
        with open(os.path.join(OUT, f"{name}.{arch}{suffix}"), "w") as f:
            f.write(r.stdout)
    print("DONE", name, arch, os.path.getsize(cubin), flush=True)
print("SASS_BUILD_OK", len(jobs), flush=True)
