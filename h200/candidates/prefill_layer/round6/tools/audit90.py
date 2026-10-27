# sm_90a PDL audit of the prefill port's fused kernels: in every non-PW K2 (moe_gemm<..., gated=false>) and in
# moe_combine, no 128-bit non-constant global load / cp.async.ca (inter / y: predecessor outputs) before ACQBULK.
import importlib.util, sys, subprocess, re, sysconfig
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
import torch.utils.cpp_extension as E
src = M._fx_build_source(M.FX_VARIANTS, (), M.FX_FEATURES)
open("/tmp/pf_r6/xc/full.cu", "w").write("#include <torch/extension.h>\n" + src)
inc = [f"-I{p}" for p in E.include_paths(device_type="cuda")] + ["-I" + sysconfig.get_paths()["include"]]
r = subprocess.run(["/usr/local/cuda-13.4/bin/nvcc", "-cubin", "-O3", "-std=c++20", "-gencode=arch=compute_90,code=sm_90",
                    "--expt-relaxed-constexpr", "-D_GLIBCXX_USE_CXX11_ABI=1", "-o", "/tmp/pf_r6/xc/full.cubin",
                    "/tmp/pf_r6/xc/full.cu"] + inc, capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
out = subprocess.run(["/usr/local/cuda-13.4/bin/cuobjdump", "-sass", "/tmp/pf_r6/xc/full.cubin"], capture_output=True, text=True).stdout
bad = 0
for f in re.split(r"\n\s+Function : ", out)[1:]:
    name = f.split("\n", 1)[0].strip()
    mm = re.search(r"moe_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)", name)
    comb = "moe_combine" in name
    if not comb and (not mm or mm.group(6) != "0"):
        continue
    L = [l for l in f.split("\n") if re.search(r"/\*[0-9a-f]{4}\*/", l)]
    acq = [i for i, l in enumerate(L) if "ACQBULK" in l]
    first = acq[0] if acq else len(L)
    pw = bool(mm) and (int(mm.group(5)) // 16384) % 2 == 1
    pre = [L[i].split(";")[0].strip()[-90:] for i in range(first)
           if re.search(r"\bLDG\.E\.(64|128)(?!\.CONSTANT)|\bLDGSTS\.E(?!\.BYPASS)|\bLD\.E\.(64|128)", L[i])]
    tag = "combine" if comb else f"K2 {mm.groups()[:5]}{' PW' if pw else ''}"
    print(f"{tag}: ACQBULK at {first if acq else None}, wide non-nc loads before it: {len(pre)}")
    for p in pre[:4]:
        print("    ", p)
    if not pw:
        bad += len(pre)
    if not acq:
        print("   (no ACQBULK)")
print("non-PW hoisted wide loads:", bad)
