"""Compile-only (CPU, nothing launched): the WGS (main) MoE build of a decode candidate for sm_90a, as its own
_ma_ext would on the judge (capability patched to (9, 0), its own defines + the PRMT weight suffix). Writes the .cu
and the nvcc command; the cubin is built by the caller.
usage: python3 moe_sass.py <cand.py> <outdir>"""
import importlib.util, os, pathlib, sys, json
cand, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
import torch, torch.utils.cpp_extension as ce
torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
cap = {}
def fake_li(*a, **k):
    cap.update(k); raise SystemExit("captured")
ce.load_inline = fake_li
spec = importlib.util.spec_from_file_location("cand_mod", cand)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod.load_inline = fake_li
mod._MA_SFX = mod._MA_SFX_IF_PRMT
defs = tuple(mod._main_defines(mod._MA_SFX)) + tuple(mod._MA_SFX)
try:
    mod._ma_ext(defs if not getattr(mod, "DQ7", False) else defs)
except SystemExit:
    pass
src = cap["cuda_sources"]; src = src if isinstance(src, str) else "\n".join(src)
(out / "moe_main.cu").write_text(src)
inc = " ".join(f"-I{p}" for p in ce.include_paths(device_type="cuda")) if "device_type" in ce.include_paths.__code__.co_varnames else " ".join(f"-I{p}" for p in ce.include_paths(cuda=True))
import sysconfig
inc += f" -I{sysconfig.get_paths()['include']}"
flags = " ".join(cap["extra_cuda_cflags"])
cmd = f"nvcc -cubin -std=c++20 -D_GLIBCXX_USE_CXX11_ABI=1 {inc} {flags} -o {out}/moe_main.cubin {out}/moe_main.cu"
(out / "nvcc.sh").write_text(cmd + "\n")
json.dump({"name": cap["name"], "defines": defs, "flags": cap["extra_cuda_cflags"]}, open(out / "build.json", "w"), indent=1)
print(cap["name"]); print(flags)
