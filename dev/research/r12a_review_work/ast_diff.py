"""AST-level delta check: cand_r12_a.py vs cand_r11_b.py."""
import ast
import sys
import hashlib

BASE = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/r11/cand_r11_b.py"
CAND = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/r12/cand_r12_a.py"


def load(p):
    src = open(p, "rb").read()
    return src, ast.parse(src.decode())


def node_name(n):
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return f"def {n.name}"
    if isinstance(n, ast.Assign):
        try:
            return "assign " + ", ".join(ast.unparse(t) for t in n.targets)
        except Exception:
            return "assign ?"
    if isinstance(n, ast.AnnAssign):
        return "annassign " + ast.unparse(n.target)
    if isinstance(n, ast.If):
        return "if " + ast.unparse(n.test)[:60]
    if isinstance(n, ast.Try):
        return "try"
    if isinstance(n, ast.Expr):
        return "expr " + ast.unparse(n.value)[:50]
    return type(n).__name__


bsrc, bmod = load(BASE)
csrc, cmod = load(CAND)
print("base bytes", len(bsrc), "cand bytes", len(csrc), "delta", len(csrc) - len(bsrc))
print("base md5", hashlib.md5(bsrc).hexdigest())
print("cand md5", hashlib.md5(csrc).hexdigest())

# 1. prefix identity at AST level
nb = len(bmod.body)
prefix_same = all(ast.dump(bmod.body[i]) == ast.dump(cmod.body[i]) for i in range(nb))
print(f"top-level nodes base={nb} cand={len(cmod.body)} prefix identical={prefix_same}")
if not prefix_same:
    for i in range(nb):
        if ast.dump(bmod.body[i]) != ast.dump(cmod.body[i]):
            print("  first differing node", i, node_name(bmod.body[i]), "<->", node_name(cmod.body[i]))
            break

print("\nappended top-level nodes:")
for n in cmod.body[nb:]:
    print(f"  line {n.lineno:5d}  {node_name(n)}")

# 2. the prefix must be a byte prefix too (pure append, no edits above)
print("\nbyte-prefix check:", csrc.startswith(bsrc))
if not csrc.startswith(bsrc):
    i = next(i for i in range(min(len(bsrc), len(csrc))) if bsrc[i] != csrc[i])
    print("  first byte diff at", i)

# 3. names rebound by the tail, vs names the base defines/uses later
import symtable
bound = set()
for n in cmod.body[nb:]:
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
        bound.add(n.name)
    elif isinstance(n, ast.Assign):
        for t in n.targets:
            if isinstance(t, ast.Name):
                bound.add(t.id)
print("\nnames (re)bound by the tail:", sorted(bound))
base_names = set()
for n in bmod.body:
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        base_names.add(n.name)
    elif isinstance(n, ast.Assign):
        for t in n.targets:
            if isinstance(t, ast.Name):
                base_names.add(t.id)
print("rebinding existing base names:", sorted(bound & base_names))
print("new names:", sorted(bound - base_names))

# 4. every module-level name the tail calls that it does not define must exist in the base
tail_mod = ast.Module(body=cmod.body[nb:], type_ignores=[])
defined_here = bound
used = set()
for node in ast.walk(tail_mod):
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        used.add(node.id)
import builtins
missing = sorted(n for n in used - defined_here - base_names - set(dir(builtins))
                 if n not in {"torch", "F", "os", "sys", "time", "math", "np", "re", "json", "ast", "hashlib"})
print("tail free names not defined in base:", missing)

# 5. does the tail import anything?
print("tail imports:", [ast.unparse(n) for n in tail_mod.body if isinstance(n, (ast.Import, ast.ImportFrom))])
print("tail strings with forbidden words:",
      [s for s in (ast.literal_eval(x) for x in ast.walk(tail_mod)
                   if isinstance(x, ast.Constant) and isinstance(x.value, str))
       if any(w in s for w in ("reference", "subprocess", "socket", "urllib", "okc "))][:5])
