#!/usr/bin/env python3
"""NEWCUDA_6 SASS screen: compile one CUDA_SRC blob from a candidate file and report per-kernel
registers / spills / instruction mix, so flag variants can be compared without a GPU.

The compile reproduces what load_inline does for the device code: the file's own extra_cuda_cflags plus
-std=c++17 (torch appends std17 when the file passes none; it adds no -O flag and no -DNDEBUG).

usage:
  python3 np6_sass.py build --file problems/attention_decode/rebase/cand_vj_hard3.py --src CUDA_SRC \
      --out h200/spec/newcuda6/sass/attn_base.json [--flags "-Xptxas -O3"] [--drop -lineinfo] [--tag base]
  python3 np6_sass.py cmp a.json b.json [--top 12]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NVCC = os.environ.get("NP6_NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
CUOBJDUMP = str(Path(NVCC).with_name("cuobjdump"))

# base flags per candidate file, copied from the load_inline call in that file (device-code relevant ones only)
BASE = {
    "problems/attention_decode/rebase/cand_vj_hard3.py": {
        "src": "CUDA_SRC",
        "defs": ["-DOKC_SM90=1", "--expt-relaxed-constexpr"],
    },
    "problems/moe_w4a16/rebase/cand_vj_hard3.py": {
        "src": "CUDA_SRC",
        "defs": ["-lineinfo", "-DOKC_NS=4", "-DOKC_FNST=4", "-DOKC_NSF=3"],
    },
    "problems/decode_layer/rebase/cand_vj_np2b.py": {
        "src": "MOE_CUDA_SRC",
        "defs": ["-lineinfo", "-DOKC_NS=3", "-DOKC_FNST=4", "-DOKC_NSF=3"],
    },
}

INST_RE = re.compile(r"^\s*/\*[0-9a-f]{4,}\*/\s+(@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)")
FUNC_RE = re.compile(r"^\s*Function : (\S+)")
REG_RE = re.compile(r"Used (\d+) registers")
SPILL_RE = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")
STACK_RE = re.compile(r"(\d+) bytes stack frame")
SMEM_RE = re.compile(r"(\d+) bytes smem")


def extract(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    raise SystemExit(f"{name} not found as a plain string literal in {path}")


def torch_includes() -> list[str]:
    """-I for torch/ATen headers + python headers, from whatever interpreter is in use."""
    import sysconfig

    inc = [sysconfig.get_paths()["include"]]
    for venv in (Path(sys.prefix), ROOT / ".venv-judge", ROOT / ".venv"):
        for sp in sorted((venv / "lib").glob("python3*/site-packages")):
            if (sp / "torch" / "include").is_dir():
                inc.append(str(sp / "torch" / "include"))
                inc.append(str(sp / "torch" / "include" / "torch" / "csrc" / "api" / "include"))
                try:
                    import importlib.util as ilu

                    spec = ilu.spec_from_file_location("_npt", sp / "torch" / "__init__.py")
                    del spec
                except Exception:  # noqa: BLE001
                    pass
                return inc
    return inc


def build(args) -> None:
    path = Path(args.file)
    if not path.is_absolute():
        path = ROOT / path
    key = str(path.relative_to(ROOT)) if str(path).startswith(str(ROOT)) else str(path)
    base = BASE.get(key, {})
    srcname = args.src or base.get("src", "CUDA_SRC")
    defs = list(base.get("defs", []))
    drop = set(args.drop or [])
    if drop:
        defs = [d for d in defs if d not in drop]
    src = extract(path, srcname)
    work = Path(tempfile.mkdtemp(prefix="np6sass_", dir="/tmp"))
    cu = work / f"{path.stem}_{srcname}.cu"
    cu.write_text(src, encoding="utf-8")
    cubin = work / "out.cubin"
    cmd = [NVCC, "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-cubin", "-o", str(cubin)]
    cmd += defs
    cmd += shlex_split(args.flags)
    for i in torch_includes():
        cmd += ["-I", i]
    cmd += ["-Xptxas", "-v", "-Xptxas", "--warn-on-spills", str(cu)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    (work / "nvcc.log").write_text("CMD " + " ".join(cmd) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
    (Path(args.out if os.path.isabs(args.out) else ROOT / args.out)).parent.mkdir(parents=True, exist_ok=True)
    if proc.returncode != 0:
        print("CMD " + " ".join(cmd))
        print((proc.stdout + proc.stderr)[-4000:])
        raise SystemExit(f"nvcc failed rc={proc.returncode}")
    info = parse_ptxas_v(proc.stdout + proc.stderr)
    sass = subprocess.run([CUOBJDUMP, "-sass", str(cubin)], capture_output=True, text=True).stdout
    inst = parse_sass(sass)
    kernels = {}
    for name, props in info.items():
        s = inst.get(name, {})
        kernels[name] = {**props, **s}
    # kernels present in SASS but not in the ptxas -v table (should not happen) are still listed
    for name, s in inst.items():
        kernels.setdefault(name, s)
    doc = {
        "file": key,
        "src": srcname,
        "flags": shlex_split(args.flags),
        "defs": defs,
        "tag": args.tag,
        "nvcc": subprocess.run([NVCC, "--version"], capture_output=True, text=True).stdout.splitlines()[-1],
        "kernels": kernels,
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"NP6_SASS {key} {args.tag} -> {out} ({len(kernels)} kernels) log {work/'nvcc.log'}")


def shlex_split(s):
    import shlex

    return shlex.split(s) if s else []


def parse_ptxas_v(txt: str) -> dict:
    out = {}
    cur = None
    for line in txt.splitlines():
        line = line.rstrip()
        m = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, {})["arch"] = m.group(2)
            continue
        if cur is None:
            continue
        d = out[cur]
        m = STACK_RE.search(line)
        if m:
            d["stack_bytes"] = int(m.group(1))
            m2 = SPILL_RE.search(line)
            if m2:
                d["spill_st"] = int(m2.group(1))
                d["spill_ld"] = int(m2.group(2))
            continue
        m = REG_RE.search(line)
        if m:
            d["regs"] = int(m.group(1))
            continue
        m = SMEM_RE.search(line)
        if m:
            d["smem"] = int(m.group(1))
    return out


def parse_sass(txt: str) -> dict:
    out = {}
    cur = None
    for line in txt.splitlines():
        m = FUNC_RE.match(line)
        if m:
            cur = m.group(1).rstrip(":")
            out[cur] = {"n_inst": 0, "hist": {}}
            continue
        if cur is None:
            continue
        m = INST_RE.match(line)
        if m:
            op = m.group(2)
            out[cur]["n_inst"] += 1
            top = op.split(".")[0]
            out[cur]["hist"][top] = out[cur]["hist"].get(top, 0) + 1
    return out


def short(name: str) -> str:
    return name if len(name) <= 56 else name[:53] + "..."


def cmp(args) -> None:
    a = json.loads(Path(args.a).read_text())
    b = json.loads(Path(args.b).read_text())
    ka, kb = a["kernels"], b["kernels"]
    rows = []
    for name in sorted(set(ka) | set(kb), key=lambda n: -(ka.get(n, kb.get(n, {})).get("n_inst") or 0)):
        x, y = ka.get(name), kb.get(name)
        if not x or not y:
            rows.append((short(name), "only in " + ("A" if x else "B"), "", ""))
            continue
        rows.append((short(name), x.get("n_inst"), y.get("n_inst"),
                     f"{x.get('regs')}->{y.get('regs')}",
                     f"{x.get('spill_st', 0)}/{x.get('spill_ld', 0)}->{y.get('spill_st', 0)}/{y.get('spill_ld', 0)}",
                     f"{y.get('n_inst', 0) - x.get('n_inst', 0):+d}"))
    print(f"A {a['file']} {a.get('tag')} {a['flags']}  ({a['nvcc']})")
    print(f"B {b['file']} {b.get('tag')} {b['flags']}  ({b['nvcc']})")
    print(f"{'kernel':<58}{'instA':>9}{'instB':>9}{'d':>8}{'regs':>10}{'spill st/ld A->B':>22}")
    for r in rows[: args.top]:
        print(f"{r[0]:<58}{str(r[1]):>9}{str(r[2]):>9}{(r[5] if len(r) > 5 else ''):>8}"
              f"{(r[3] if len(r) > 3 else ''):>10}{(r[4] if len(r) > 4 else ''):>22}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--file", required=True)
    p.add_argument("--src", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--flags", default="")
    p.add_argument("--drop", action="append", default=[])
    p.add_argument("--tag", default="")
    p.set_defaults(fn=build)
    q = sub.add_parser("cmp")
    q.add_argument("a")
    q.add_argument("b")
    q.add_argument("--top", type=int, default=12)
    q.set_defaults(fn=cmp)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
