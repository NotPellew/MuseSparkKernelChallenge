"""sm_90a SASS of decode _SL2_CU, base file vs the o12 attention port (CPU-only builds, no GPU needed): every kernel of the
base module must have IDENTICAL SASS in the port module (old instantiations gain only default template arguments), and
the port's new kernels are listed with registers / spills.
usage (repo root): OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python problems/decode_layer/o15/sass_sl2.py <base.py> <port.py>"""
import ast
import glob
import os
import re
import subprocess
import sys
import tempfile
import time

NV = "/usr/local/cuda-13.4/bin/"


def grab(path):
    tree = ast.parse(open(path).read())
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("_SL2_CU", "_SL2_DECL")
                                                for t in node.targets):
            exec(compile(ast.Module([node], []), "x", "exec"), ns)
    return ns["_SL2_CU"], ns["_SL2_DECL"]


def build(cu, decl, tag):
    from torch.utils.cpp_extension import load_inline
    t0 = time.time()
    load_inline(name=f"sass_sl2_{tag}", cpp_sources=decl, cuda_sources=cu, functions=["sl_launch", "sl_clusters"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v"], verbose=False)
    so = glob.glob(os.path.join(os.environ["TORCH_EXTENSIONS_DIR"], f"sass_sl2_{tag}", "*.so"))[0]
    print(f"[sass] {tag} built in {time.time() - t0:.1f}s", flush=True)
    sass = subprocess.run([NV + "cuobjdump", "-sass", so], capture_output=True, text=True).stdout
    res = subprocess.run([NV + "cuobjdump", "-res-usage", so], capture_output=True, text=True).stdout
    funcs = {}
    for f in re.split(r"\n\s+Function : ", sass)[1:]:
        name = f.split("\n", 1)[0].strip()
        ins = [t.strip() for _a, t in re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", f)]
        funcs[name] = ins
    return funcs, res


def key(name):
    # sl_kernel<VER, NW, MB[, PIPE, SW, UNR]>: the port's old instantiations carry three trailing `false`s
    return re.sub(r"(ILb[01]ELi\d+ELi\d+E)Lb0ELb0ELb0E", r"\1", name)


def main():
    os.environ["TORCH_EXTENSIONS_DIR"] = tempfile.mkdtemp(prefix="sass_sl2_")
    base_cu, base_decl = grab(sys.argv[1])
    port_cu, port_decl = grab(sys.argv[2])
    fb, _rb = build(base_cu, base_decl, "base")
    fp, rp = build(port_cu, port_decl, "port")
    bad = 0
    pk = {key(n): n for n in fp}
    for n, ins in sorted(fb.items()):
        m = pk.get(key(n))
        if m is None:
            print(f"FAIL base kernel {n} missing in the port", flush=True)
            bad += 1
            continue
        same = fp[m] == ins
        bad += not same
        print(f"{'SAME' if same else 'DIFF'} {n} ({len(ins)} instr){'' if same else f' port {len(fp[m])} instr'}",
              flush=True)
    new = [n for n in fp if key(n) not in {key(x) for x in fb}]
    for n in new:
        print(f"NEW  {n} ({len(fp[n])} instr)", flush=True)
    for line in rp.splitlines():
        if "REG" in line or "Function" in line:
            if any(x in line for x in ("Lb1E", "REG")):
                pass
    print(rp[-3000:], flush=True)
    print("SASS ALL SAME" if bad == 0 else f"SASS {bad} DIFFER", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
