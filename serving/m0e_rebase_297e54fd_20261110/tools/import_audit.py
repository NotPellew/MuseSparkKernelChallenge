"""Every `from sglang.X import Y` in the patched files (package + the three base files' added lines), resolved in a base tree.

usage: python3 -I -B import_audit.py <tree with patch applied> <label>
For each import: the module file exists (X.py or X/__init__.py) and Y is a top-level name of that module (def, class,
assignment or import) or a submodule. Source-level, no execution."""
import ast, sys
from pathlib import Path
tree = Path(sys.argv[1]); label = sys.argv[2]
py = tree / "python"
files = sorted((tree / "python/sglang/srt/layers/moe/muse_spark_wgs").glob("*.py")) + [
    tree / "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py", tree / "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"]
def modfile(mod):
    p = py.joinpath(*mod.split("."))
    return p.with_suffix(".py") if p.with_suffix(".py").exists() else (p / "__init__.py" if (p / "__init__.py").exists() else None)
def names(f):
    t = ast.parse(f.read_text()); out = set()
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)): out.add(n.name)
        elif isinstance(n, ast.Assign): out |= {x.id for x in n.targets if isinstance(x, ast.Name)}
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name): out.add(n.target.id)
        elif isinstance(n, ast.ImportFrom) and n.module and any(a.name == "*" for a in n.names):
            star = modfile(n.module)  # `from M import *`: M's names (one level)
            out |= names(star) if star is not None and star != f else set()
        elif isinstance(n, (ast.Import, ast.ImportFrom)): out |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return out
bad = 0
for f in files:
    if not f.exists(): print("NO FILE", f); bad += 1; continue
    for n in ast.walk(ast.parse(f.read_text())):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("sglang"):
            mf = modfile(n.module)
            for a in n.names:
                sub = modfile(f"{n.module}.{a.name}")
                ok = mf is not None and (a.name in names(mf) or sub is not None)
                bad += not ok
                print(f"{'OK     ' if ok else 'MISSING'} {f.relative_to(tree)}:{n.lineno}  from {n.module} import {a.name}")
print(f"# {label}: {bad} unresolved")
