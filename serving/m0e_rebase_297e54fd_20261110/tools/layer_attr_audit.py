"""Which attributes of the experts layer does the fast-MoE package read, and does each base define them?

usage: python3 -I -B layer_attr_audit.py <tree> <label>   (tree = a full base tree with the patch applied, or a base
       tree plus the package)
Collects every `layer.X`, `layer._parameters.get("X")`/`["X"]`, `layer._modules[...]`/`.get(...)` the package's Python
files read (AST, names bound to the experts layer: `layer`), then looks for a definition of each name in the base:
`self.X = ...`, `register_buffer("X"` / `register_parameter(name` loops in muse_spark_fp4_moe.py and
muse_spark_nvfp4_moe.py, the model's `self.experts.X = ...` in models/muse_spark.py, and class attributes.
Prints one line per attribute: DEFINED (where) or MISSING. A source-level audit, not an execution."""
import ast, re, sys
from pathlib import Path
tree = Path(sys.argv[1]); label = sys.argv[2]
srt = tree / "python/sglang/srt"
pkg = srt / "layers/moe/muse_spark_wgs"
reads = {}
for f in sorted(pkg.glob("*.py")):
    t = ast.parse(f.read_text())
    for node in ast.walk(t):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "layer":
            reads.setdefault(node.attr, set()).add(f.name)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name) \
                and node.value.value.id == "layer" and isinstance(node.slice, ast.Constant):
            reads.setdefault(f"{node.value.attr}[{node.slice.value!r}]", set()).add(f.name)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" \
                and isinstance(node.func.value, ast.Attribute) and isinstance(node.func.value.value, ast.Name) \
                and node.func.value.value.id == "layer" and node.args and isinstance(node.args[0], ast.Constant):
            reads.setdefault(f"{node.func.value.attr}[{node.args[0].value!r}]", set()).add(f.name)
cand = [p for p in (srt / "layers/muse_spark/muse_spark_fp4_moe.py", srt / "layers/muse_spark_fp4_moe.py",
                    srt / "layers/muse_spark/muse_spark_nvfp4_moe.py", srt / "layers/quantization/muse_spark_nvfp4_moe.py",
                    srt / "models/muse_spark.py") if p.exists()]
src = {p.relative_to(tree).as_posix(): p.read_text() for p in cand}
created = set()
for rel, s in src.items():
    for m in re.finditer(r'\(\s*"(\w+)",\s*\([^)]*\)\s*,\s*torch\.\w+\)', s):  # create_weights' (name, shape, dtype) table
        created.add(m.group(1))
def where(name):
    base = name.split("[")[1].strip("'\"]") if "[" in name else name
    hits = []
    for rel, s in src.items():
        pats = [rf"self\.{re.escape(base)}\s*=", rf"register_buffer\(\s*\"{re.escape(base)}\"", rf"self\.experts\.{re.escape(base)}\s*=",
                rf"^\s+{re.escape(base)}\s*=", rf"def {re.escape(base)}\b"]
        for p in pats:
            for m in re.finditer(p, s, re.M):
                hits.append(f"{rel}:{s[:m.start()].count(chr(10)) + 1}")
    if base in created:
        hits.append("create_weights table")
    if name.startswith("_parameters[") and base in created:
        hits.append("(registered parameter)")
    if name.startswith("_modules[") and any(f"self.experts.{base} =" in s for s in src.values()):
        hits.append("(nn.Module attribute -> _modules)")
    return hits
special = {"_buffers": "nn.Module", "_parameters": "nn.Module", "_modules": "nn.Module", "register_buffer": "nn.Module",
           "fast_moe": "the patch (base file hunk)"}
print(f"# {label}: {len(reads)} attributes read by {pkg.relative_to(tree)}")
missing = 0
for name in sorted(reads):
    if name in special:
        print(f"DEFINED  {name:40s} {special[name]}  read in {sorted(reads[name])}"); continue
    h = where(name)
    if h:
        print(f"DEFINED  {name:40s} {', '.join(sorted(set(h))[:4])}  read in {sorted(reads[name])}")
    else:
        missing += 1
        print(f"MISSING  {name:40s} read in {sorted(reads[name])}")
print(f"# {label}: {missing} missing")
