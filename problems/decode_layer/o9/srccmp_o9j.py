"""o9j: byte-identity of every CUDA / C++ source string (and of every other string constant >= 200 chars) between a base
file and its o9j-patched file, by AST (no import). Also lists which top-level functions / assignments changed.
usage: python srccmp_o9j.py <base.py> <patched.py>"""
import ast
import hashlib
import sys

a_path, b_path = sys.argv[1:3]
A, B = open(a_path).read(), open(b_path).read()
ta, tb = ast.parse(A), ast.parse(B)


def consts(tree):
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def named(tree, text):
    """module-level NAME = <expr> whose name marks a source (_CU / _SRC / _DECL / _CPP / _PYBIND / _CU_*)"""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            k = n.targets[0].id
            if any(s in k for s in ("_CU", "_SRC", "_DECL", "_CPP", "PYBIND", "_TMPL", "_HDR")):
                out.setdefault(k, []).append(ast.get_source_segment(text, n.value))
    return out


na, nb = named(ta, A), named(tb, B)
bad = 0
for k in sorted(set(na) | set(nb)):
    same = na.get(k) == nb.get(k)
    bad += not same
    h = hashlib.sha256("".join(na.get(k, [])).encode()).hexdigest()[:12]
    print(f"{'SAME' if same else 'DIFF'} {k} ({sum(len(x) for x in na.get(k, []))} chars, sha256 {h})")

ca, cb = consts(ta), consts(tb)
long_a = [s for s in ca if len(s) >= 200]
sb = set(cb)
missing = [s for s in long_a if s not in sb]
src_like = [s for s in ca if any(m in s for m in ("__global__", "#include", "at::Tensor", "asm volatile"))]
src_missing = [s for s in src_like if s not in sb]
print(f"named source assignments: {len(na)} in base, {len(nb)} in patched, {bad} differ")
print(f"string constants >= 200 chars in base: {len(long_a)}, missing / changed in patched: {len(missing)}")
print(f"CUDA/C++-like string constants in base: {len(src_like)}, missing / changed in patched: {len(src_missing)}")
for s in missing:
    print("  CHANGED:", s[:120].replace("\n", " | "))

fa = {n.name: ast.get_source_segment(A, n) for n in ta.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
fb = {n.name: ast.get_source_segment(B, n) for n in tb.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
# a name defined several times (prepare in a cz twin): compare the list of all definitions
def defs(tree, text):
    d = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            d.setdefault(n.name, []).append(ast.get_source_segment(text, n))
    return d


da, db = defs(ta, A), defs(tb, B)
print("functions changed:", sorted(k for k in set(da) & set(db) if da[k] != db[k]))
print("functions added:", sorted(set(db) - set(da)), "removed:", sorted(set(da) - set(db)))
sys.exit(1 if bad or src_missing else 0)
