"""Host-only size check of the MoE builds' dynamic shared memory (sizeof(okc::Smem) and okc_smem_bytes()) for a
rebase candidate, with each decode build's defines (sm_90a flags as _ma_ext passes them). Compiles a tiny host
program per build with nvcc; nothing runs on a GPU.
usage: python3 moe_smem_size.py <candidate.py>"""
import ast
import pathlib
import re
import subprocess
import sys
import tempfile

cand = pathlib.Path(sys.argv[1]).resolve()
tree = ast.parse(cand.read_text())
consts = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        try:
            consts[node.targets[0].id] = ast.literal_eval(node.value)
        except Exception:  # noqa: BLE001
            pass
src = consts["MOE_CUDA_SRC"]
cut = src.index("#include <torch/extension.h>")
body = src[:cut]
fn = re.search(r"static size_t okc_smem_bytes\(\) \{.*?\n\}", src, re.S).group(0)
main = body + "\n#include <cstdio>\n" + fn + """
int main() { printf("%zu %zu\\n", sizeof(okc::Smem), okc_smem_bytes()); return 0; }
"""
sfx = tuple(consts.get("_MA_SFX_IF_PRMT", ()))
builds = {"tiny": consts["MOE_TINY_DEFINES"], "tiny2": consts["MOE_TINY2_DEFINES"], "mid": consts["MOE_MID_DEFINES"],
          "main": consts["MOE_DEFINES"]}
with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d) / "s.cu"
    p.write_text(main)
    for name, defs in builds.items():
        defs = tuple(defs) + sfx + (("-DOKC_DQ7=1",) if consts.get("DQ7") else ())
        flags = list(defs)
        if not any(f.startswith("-DOKC_NS=") for f in flags):
            flags.append("-DOKC_NS=3")
        flags.append("-DOKC_FNST=4")
        if not any(f.startswith("-DOKC_NSF=") for f in flags):
            flags.append("-DOKC_NSF=3")
        exe = pathlib.Path(d) / name
        r = subprocess.run(["nvcc", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", *flags, str(p), "-o", str(exe)],
                           capture_output=True, text=True)
        if r.returncode:
            print(name, "COMPILE FAILED", r.stderr[-1500:])
            continue
        # sizes are compile-time constants: evaluate on the host (the binary's host code needs no GPU)
        out = subprocess.run([str(exe)], capture_output=True, text=True).stdout.split()
        sm, tot = int(out[0]), int(out[1])
        print(f"{name:6s} sizeof(Smem) {sm:7d}  dynamic smem {tot:7d}  slack to 232448 (227 KB opt-in) {232448 - tot:7d}")
