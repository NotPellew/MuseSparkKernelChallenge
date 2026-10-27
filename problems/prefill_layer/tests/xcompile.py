"""Cross-compile a Triton kernel for sm_90a (no H200 needed) and report wgmma usage, regs, spills, smem."""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget


import subprocess, tempfile
PTXAS = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")


def ptxas_info(ptx, arch=90):
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx)
        name = f.name
    out = subprocess.run([PTXAS, "-v", f"-arch=sm_{arch}a", name, "-o", "/dev/null"], capture_output=True, text=True)
    txt = out.stdout + out.stderr
    regs = re.findall(r"Used (\d+) registers", txt)
    spill = re.findall(r"(\d+) bytes spill stores", txt)
    return dict(regs=int(regs[-1]) if regs else None, spill=int(spill[-1]) if spill else None,
                err=None if out.returncode == 0 else txt[-300:])


def xcompile(fn, signature, constexprs, num_warps=4, num_stages=3, arch=90, attrs=None, dump=None, nodiv=None, **opts):
    sig = dict(signature)
    for k in constexprs:
        sig[k] = "constexpr"
    if attrs is None:  # what the JIT launcher specializes: 16-aligned pointers and multiples of 16
        nodiv = set(nodiv or ())
        attrs = {(fn.arg_names.index(n),): [["tt.divisibility", 16]] for n, t in signature.items()
                 if n not in nodiv and (t.startswith("*") or t in ("i32", "i64"))}
    src = ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs)
    k = triton.compile(src, target=GPUTarget("cuda", arch, 32), options=dict(num_warps=num_warps, num_stages=num_stages, **opts))
    ttgir = k.asm["ttgir"]
    ptx = k.asm["ptx"]
    info = dict(
        wgmma=len(re.findall(r"wgmma.mma_async", ptx)),
        wg_dot=len(re.findall(r"warp_group_dot", ttgir)),
        mma_sync=len(re.findall(r"mma.sync", ptx)),
        cp_async=len(re.findall(r"cp.async", ptx)),
        tma=len(re.findall(r"cp.async.bulk.tensor", ptx)),
        smem=k.metadata.shared,
    )
    info.update(ptxas_info(ptx, arch))
    if dump:
        with open(dump + ".ttgir", "w") as f:
            f.write(ttgir)
        with open(dump + ".ptx", "w") as f:
            f.write(ptx)
    return info, k
