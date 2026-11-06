#!/usr/bin/env python3
"""Measured line counts of the M0e patch against frozen M0d (stdlib only).
  python3 -I serving/m0e_20261105_v3/tools/line_counts.py --tree <M0e tree> > serving/m0e_20261105_v3/tests/out/line_counts.json"""
import argparse
import ast
import collections
import io
import json
import re
import sys
import tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "tests"))
from prove_device_code import M0D_PATCH, m0d_module_text  # noqa: E402


def numstat(patch: str) -> dict:
    out, cur = collections.OrderedDict(), None
    for ln in patch.splitlines():
        if ln.startswith("diff --git"):
            cur = ln.split(" b/", 1)[1]
            out[cur] = [0, 0]
        elif cur and ln.startswith("+") and not ln.startswith("+++"):
            out[cur][0] += 1
        elif cur and ln.startswith("-") and not ln.startswith("---"):
            out[cur][1] += 1
    return out


def py_categories(text: str, embedded=()) -> dict:
    lines = text.splitlines()
    tree = ast.parse(text)
    emb = set()
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in embedded for t in n.targets):
            emb.update(range(n.lineno, n.end_lineno + 1))
    comment = {t.start[0] for t in tokenize.generate_tokens(io.StringIO(text).readline)
               if t.type == tokenize.COMMENT and not lines[t.start[0] - 1][: t.start[1]].strip()}
    doc = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body:
            z = n.body[0]
            if isinstance(z, ast.Expr) and isinstance(z.value, ast.Constant) and isinstance(z.value.value, str):
                doc.update(range(z.lineno, z.end_lineno + 1))
    c = collections.Counter()
    for i, v in enumerate(lines, 1):
        c["embedded CUDA/C++/child" if i in emb else "blank" if not v.strip() else "comment" if i in comment
          else "docstring" if i in doc else "code"] += 1
    c["total"] = len(lines)
    return dict(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    a = ap.parse_args()
    tree = Path(a.tree)
    m0e_patch = (REPO / "serving/m0e_20261105_v3/patch.diff").read_text()
    m0d_patch = M0D_PATCH.read_text()
    rec = {"m0d": {"files": numstat(m0d_patch)}, "m0e": {"files": numstat(m0e_patch)}}
    for k in ("m0d", "m0e"):
        f = rec[k]["files"]
        rec[k]["added"], rec[k]["removed"] = sum(v[0] for v in f.values()), sum(v[1] for v in f.values())
    rec["m0d"]["module_categories"] = py_categories(m0d_module_text(m0d_patch), ("CUDA_SRC", "CPP_SRC", "_CHILD_SRC"))
    pkg = tree / "python/sglang/srt/layers/moe/muse_spark_wgs"
    rec["m0e"]["python_categories"] = {p.name: py_categories(p.read_text()) for p in sorted(pkg.glob("*.py"))}
    rec["m0e"]["csrc_lines"] = {p.name: len(p.read_text().splitlines()) for p in sorted((pkg / "csrc").iterdir())}
    tot = collections.Counter()
    for c in rec["m0e"]["python_categories"].values():
        tot.update({k: v for k, v in c.items()})
    rec["m0e"]["python_total"] = dict(tot)
    m0d_host = {k: v for k, v in rec["m0d"]["module_categories"].items() if k not in ("embedded CUDA/C++/child",)}
    rec["comparison"] = {
        "m0d_host_python_lines (module minus embedded sources)": m0d_host["total"] - rec["m0d"]["module_categories"]["embedded CUDA/C++/child"],
        "m0e_host_python_lines (package .py)": tot["total"],
        "m0d_host_code_lines": m0d_host["code"], "m0e_host_code_lines": tot["code"],
        "cuda_cpp_lines_m0d_payload": 3058 + 6, "cuda_cpp_lines_m0e_files": sum(rec["m0e"]["csrc_lines"].values()),
        "csrc_header_lines (not compiled)": sum(rec["m0e"]["csrc_lines"].values()) - (3058 + 6) - 1,
    }
    sel = (pkg / "selftest.py").read_text()
    t = ast.parse(sel)
    rec["m0e"]["selftest_functions"] = {n.name: n.end_lineno - n.lineno + 1 for n in t.body if isinstance(n, ast.FunctionDef)}
    old = ast.parse(m0d_module_text(m0d_patch))
    names = ("_synthetic", "_isolation", "_dequant", "_bf16", "_stock_first", "_oracle_gemm", "_oracle_expert", "_reference",
             "_rel_l2", "_row_rel", "_gate", "_gate_rows", "_gate_pooled", "_self_test")
    rec["m0d"]["selftest_functions"] = {n.name: n.end_lineno - n.lineno + 1 for n in old.body if isinstance(n, ast.FunctionDef) and n.name in names}
    b = ast.parse((pkg / "build.py").read_text())
    rec["m0e"]["build_loader_functions"] = {n.name: n.end_lineno - n.lineno + 1 for n in b.body if isinstance(n, ast.FunctionDef)}
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
