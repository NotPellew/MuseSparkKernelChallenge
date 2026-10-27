"""LOCAL: cross-compile lab_exp.py kernels for sm_90a (H200) and summarise the generated code. No GPU needed.

  .venv-judge/bin/python dev/compress/sass90.py [--dump DIR]

Per kernel/config: MMA kind (wgmma vs mma.sync), shared-memory layout conversions, local_load/store counts in TTGIR,
SASS size, and instruction-class counts (all SASS, whole kernel) to see what the decode costs per K step.
"""
import argparse
import collections
import importlib.util
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "h200_lab"))
import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

spec = importlib.util.spec_from_file_location("lab_exp", os.path.join(HERE, "lab_exp.py"))
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
TGT = GPUTarget("cuda", 90, 32)
DIV16 = {"M", "K", "nkb", "stride_xm", "stride_om", "stride_wn", "N"}


def comp(fn, sig, consts, num_warps=4, num_stages=4):
    """Specialise like the JIT does for our launches: every pointer and every int arg named in DIV16 divisible by 16."""
    names = list(sig)
    attrs = {(i,): ([["tt.divisibility", 16]] if (sig[n].startswith("*") or n in DIV16) else [])
             for i, n in enumerate(names)}
    src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
    return triton.compile(src, target=TGT, options=dict(num_warps=num_warps, num_stages=num_stages))


def sass_of(cubin):
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(cubin)
        p = f.name
    out = subprocess.run(["/usr/local/cuda-13.4/bin/nvdisasm", "-c", p], capture_output=True, text=True).stdout
    os.unlink(p)
    return out


def summarize(name, k, dump=None):
    ttg = k.asm["ttgir"]
    sass = sass_of(k.asm["cubin"])
    ins = re.findall(r"^\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)", sass, re.M)
    ops = collections.Counter(i.split(".")[0] for i in ins)
    mma = "wgmma" if "warp_group_dot" in ttg or "WGMMA" in ops or "HGMMA" in ops else (
        "mma.sync" if "HMMA" in ops else "?")
    cvt = ttg.count("ttg.convert_layout")
    lload = ttg.count("ttg.local_load")
    lstore = ttg.count("ttg.local_store") + ttg.count("ttg.local_alloc")
    keys = ["HGMMA", "HMMA", "LDS", "STS", "LDSM", "LDG", "LDGSTS", "PRMT", "LOP3", "SHF", "IADD3", "IMAD", "BAR",
            "SYNCS", "F2FP", "UTMALDG"]
    print(f"{name}: {mma} sass={len(ins)} instr ({len(k.asm['cubin']) // 1024} KB cubin) ttgir cvt={cvt} "
          f"local_load={lload} local_store/alloc={lstore} | " + " ".join(f"{q}={ops[q]}" for q in keys if ops[q]))
    if dump:
        os.makedirs(dump, exist_ok=True)
        open(os.path.join(dump, name + ".ttgir"), "w").write(ttg)
        open(os.path.join(dump, name + ".sass"), "w").write(sass)
        open(os.path.join(dump, name + ".ptx"), "w").write(k.asm["ptx"])


CG_SIG = dict(x_ptr="*bf16", s_ptr="*u8", c_ptr="*u8", out_ptr="*bf16", ws_ptr="*fp32", cnt_ptr="*i32",
              pr_ptr="*i32", pc_ptr="*i32", pv_ptr="*bf16", M="i32", K="i32", nkb="i32", split="i32", b4="i32",
              bm1="i32", stride_xm="i32", stride_om="i32", BLOCK_N="constexpr", BLOCK_M="constexpr",
              BLOCK_K="constexpr", ECAP="constexpr", PATCH="constexpr", DEC="constexpr", EVICT="constexpr")
INC_SIG = dict(x_ptr="*bf16", w_ptr="*bf16", w2_ptr="*bf16", out_ptr="*bf16", ws_ptr="*fp32", cnt_ptr="*i32",
               M="i32", N="i32", nkb="i32", split="i32", stride_xm="i32", stride_wn="i32", stride_om="i32",
               BLOCK_N="constexpr", BLOCK_M="constexpr", BLOCK_K="constexpr", HILO="constexpr",
               EVICT="constexpr", ATOMIC="constexpr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=None)
    ap.add_argument("--bm", type=int, default=16)
    ap.add_argument("--bk", type=int, default=256)
    ap.add_argument("--stages", type=int, default=4)
    a = ap.parse_args()
    bm, bk, st = a.bm, a.bk, a.stages
    k = comp(L._skinny_kernel, INC_SIG, dict(BLOCK_N=64, BLOCK_M=bm, BLOCK_K=bk, HILO=False, EVICT=False,
                                             ATOMIC=False), num_stages=st)
    summarize(f"inc_64_{bm}_{bk}_st{st}", k, a.dump)
    for dec in (1, 0, 3, 4, 2):
        for patch in ((1, 0) if dec == 1 else (1,)):
            k = comp(L._cgemm_kernel, CG_SIG, dict(BLOCK_N=64, BLOCK_M=bm, BLOCK_K=bk, ECAP=64, PATCH=patch,
                                                   DEC=dec, EVICT=False), num_stages=st)
            summarize(f"comp_d{dec}p{patch}_64_{bm}_{bk}_st{st}", k, a.dump)


if __name__ == "__main__":
    main()
