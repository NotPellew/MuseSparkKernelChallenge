"""CPU-only compile check of a lab file's _l12 module source (sm_90a), without importing the lab file.
usage: python r12/build_check.py <lab.py> <fn_sources> <func,func,...>"""
import ast, sys, time
src = open(sys.argv[1]).read()
tree = ast.parse(src)
want = {"_WV9_CU", "_SL_CU", "_WV9_DECL", "_SL_DECL", "_L12_WV9_OLD", "_L12_WV9_NEW", "_WV9_CU_R12", "_SL_CU_R12"}
ns = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in want for t in node.targets):
        exec(compile(ast.Module([node], []), "x", "exec"), ns)
    if isinstance(node, ast.FunctionDef) and node.name == sys.argv[2]:
        exec(compile(ast.Module([node], []), "x", "exec"), ns)
cu, decl = ns[sys.argv[2]]()
open("/tmp/r12/lab_mod.cu", "w").write(cu)
from torch.utils.cpp_extension import load_inline
t0 = time.time()
m = load_inline(name=f"chk_{int(t0)}", cpp_sources=decl, cuda_sources=cu, functions=sys.argv[3].split(","),
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
print("built OK in", round(time.time() - t0, 1), "s:", [f for f in sys.argv[3].split(",") if hasattr(m, f)])
