import importlib.util
import json
import os
import re
import subprocess

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import mangle_type
from triton.tools.tensor_descriptor import TensorDescriptor

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
WORK = os.path.join(ROOT, "dev/research/r10c_review_work/pdl")
os.makedirs(WORK, exist_ok=True)
spec = importlib.util.spec_from_file_location("r10c_pdl_review", os.path.join(ROOT, "dev/r10/cand_r10_c.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
NVCC = "/usr/local/cuda-13.4/bin/nvcc"
CUOBJDUMP = "/usr/local/cuda-13.4/bin/cuobjdump"


class Dummy:
    dtype = torch.bfloat16

    def data_ptr(self):
        return 16


def desc(rows, cols, br, bc):
    return TensorDescriptor(Dummy(), [rows, cols], [cols, 1], [br, bc])


def disassemble(path):
    run = subprocess.run([CUOBJDUMP, "-sass", path], check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sass = run.stdout
    with open(path + ".sass", "w") as f:
        f.write(sass)
    return sass


def summarize(name, sass, consumer):
    lines = sass.splitlines()
    mnemonic = "ACQBULK" if consumer else "PREEXIT"
    grid = [i for i, line in enumerate(lines) if mnemonic in line]
    atom = [i for i, line in enumerate(lines) if re.search(r"\b(ATOM[A-Z]*|RED[A-Z]*)\.", line)]
    stores = [i for i, line in enumerate(lines) if re.search(r"\bSTG(\.|\s)", line)]
    result = {"name": name, "wait_mnemonic" if consumer else "trigger_mnemonic": mnemonic,
              "pdl_lines": len(grid), "atomic_lines": len(atom), "store_lines": len(stores)}
    if consumer:
        result["all_atomics_after_wait"] = bool(grid and atom and min(atom) > max(grid))
        assert result["all_atomics_after_wait"], name
    else:
        result["all_zero_stores_after_trigger"] = bool(grid and stores and min(stores) > max(grid))
        assert result["all_zero_stores_after_trigger"], name
    interesting = sorted(set(grid + atom + stores))
    excerpts = []
    for i in interesting:
        excerpts.extend(lines[max(0, i - 2):min(len(lines), i + 3)])
    with open(os.path.join(WORK, name + ".ordering.txt"), "w") as f:
        f.write("\n".join(excerpts) + "\n" + json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


results = []
configs = sorted({c for (layer, m), c in mod.RK_TABLE.items() if c[0] == "tmap"})
for arch in (90,):
    target = GPUTarget("cuda", arch, 32)
    for ci, c in enumerate(configs):
        bm, bn, bk, split, nw, ns, sw, at = c[1]
        signature = {
            "x_desc": mangle_type(desc(128, 8192, bm, bk)),
            "w_desc": mangle_type(desc(256, 8192, bn, bk)),
            "w2_desc": mangle_type(desc(256, 8192, bn, bk)),
            "out_ptr": "*fp32", "M": "i32", "nkb": "i32", "split": "i32", "stride_om": "i32",
            "BM": "constexpr", "BN": "constexpr", "BK": "constexpr", "SWAP": "constexpr",
        }
        src = ASTSource(mod._tmap_kernel, signature, {"BM": bm, "BN": bn, "BK": bk, "SWAP": bool(sw)})
        compiled = triton.compile(src, target=target, options={"num_warps": nw, "num_stages": ns, "launch_pdl": True})
        name = f"tmap_sm{arch}_bm{bm}_bn{bn}_bk{bk}_s{split}_ns{ns}_swap{sw}"
        ptx = compiled.asm["ptx"]
        assert ptx.count("griddepcontrol.wait") == 1, (name, ptx.count("griddepcontrol.wait"))
        cubin_path = os.path.join(WORK, name + ".cubin")
        with open(cubin_path, "wb") as f:
            f.write(compiled.asm["cubin"])
        with open(os.path.join(WORK, name + ".ptx"), "w") as f:
            f.write(ptx)
        sass = disassemble(cubin_path)
        result = summarize(name, sass, True)
        result.update({"arch": arch, "config": c[1], "ptx_wait_count": ptx.count("griddepcontrol.wait")})
        results.append(result)

for arch in (90, "90a"):
    source_path = os.path.join(WORK, f"rk_sm{arch}.cu")
    cubin_path = os.path.join(WORK, f"rk_sm{arch}.cubin")
    with open(source_path, "w") as f:
        f.write(mod._RK_SRC)
    subprocess.run([NVCC, "-std=c++17", "-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                    "-cubin", source_path, "-o", cubin_path], check=True)
    sass = disassemble(cubin_path)
    assert "rk_zero" in sass
    assert "rk_kernel" not in sass  # RK_VARIANTS is empty in this frozen artifact.
    result = summarize(f"rk_zero_sm{arch}", sass, False)
    result.update({"arch": arch, "native_rk_kernel_instantiated": False})
    results.append(result)

with open(os.path.join(WORK, "pdl_results.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)
print(f"PDL_REVIEW ALL OK {len(results)} cubins", flush=True)
