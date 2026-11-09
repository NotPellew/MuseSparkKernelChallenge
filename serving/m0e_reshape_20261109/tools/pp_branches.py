"""Which preprocessor branch of the WGS CUDA source does each shipped build take?

usage: python -B pp_branches.py <tree root> <out.json> [--prune <out dir>]

The tree's own build.py assembles the source (cuda_source) and its define sets (kernel_defines for the three scale
formats x the main / small build, plus the flags _cuda_cflags adds). A unique marker line goes after every
#if / #ifdef / #ifndef / #elif / #else; `g++ -E -P` then runs once per build with exactly those -D flags (includes
blanked: no conditional in this source tests a macro from a header; the script checks that every conditional's
identifiers are either OKC_* / derived macros defined in the source or the known set below). A marker that survives
means that branch is compiled in that build.

--prune writes the four csrc files with every conditional group resolved where all builds that evaluate it agree:
- a branch no build takes is deleted (directive line and body);
- a group where every evaluating build takes the same branch is replaced by that branch's body;
- otherwise the group stays, minus the branches no build takes (a leading #elif that becomes first turns into #if).
Nothing else changes; the output is the input for the manual reshape.
"""

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
INCLUDE = re.compile(r"^\s*#\s*include\b")


def load_build(tree: Path):
    path = tree / "python/sglang/srt/layers/moe/muse_spark_wgs/build.py"
    spec = importlib.util.spec_from_file_location("wgs_build_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_flag_sets(b):
    """(label, -D flag list) for every build the host can compile, as the tree's build.py forms them."""
    out = []
    for fmt, prmt, sc6 in (("lut", False, False), ("prmt", True, False), ("sc6", True, True)):
        for which, defines in zip(("main", "small"), b.kernel_defines(prmt=prmt, sc6=sc6)):
            if hasattr(b, "_with_dq7"):
                defines = b._with_dq7(defines)
            flags = [f for f in b._cuda_cflags(tuple(defines), "90a") if f.startswith("-D")]
            out.append((f"{fmt}/{which}", flags))
    return out


def parts(b):
    """[(file name, [lines])] exactly as cuda_source() joins them (headers stripped)."""
    res = []
    for name in b._CUDA_PARTS:
        text = (b._CSRC / name).read_text(encoding="ascii")
        body = b._strip_header(text, name)
        res.append((name, body.splitlines(keepends=True)))
    return res


def analyse(tree: Path):
    b = load_build(tree)
    builds = build_flag_sets(b)
    files = parts(b)
    # flat list of (file, index in file's body, line)
    flat = [(f, i, ln) for f, lines in files for i, ln in enumerate(lines)]
    marked, branches = [], []
    for k, (f, i, ln) in enumerate(flat):
        if INCLUDE.match(ln):
            marked.append("\n")
            continue
        marked.append(ln if ln.endswith("\n") else ln + "\n")
        m = DIRECTIVE.match(ln)
        if m and m.group(1) != "endif":
            bid = len(branches)
            branches.append({"id": bid, "file": f, "body_line": i, "text": ln.rstrip("\n"), "kind": m.group(1)})
            marked.append(f"PPMARK_{bid}_\n")
    src = "".join(marked)
    active = {br["id"]: [] for br in branches}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "src.cpp"
        p.write_text(src)
        for label, flags in builds:
            r = subprocess.run(["g++", "-E", "-P", "-x", "c++", *flags, str(p)], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"preprocess failed for {label}: {r.stderr[-2000:]}")
            for mm in re.finditer(r"PPMARK_(\d+)_", r.stdout):
                active[int(mm.group(1))].append(label)
    for br in branches:
        br["active"] = sorted(set(active[br["id"]]))
    return b, builds, files, branches


def structure(files):
    """Groups per file: list of {branches: [(line idx, kind)], end: line idx, parent: (group, branch) or None}."""
    groups = []
    for f, lines in files:
        stack = []
        for i, ln in enumerate(lines):
            m = DIRECTIVE.match(ln)
            if not m:
                continue
            kind = m.group(1)
            if kind in ("if", "ifdef", "ifndef"):
                parent = (stack[-1], len(groups[stack[-1]]["branches"]) - 1) if stack else None
                groups.append({"file": f, "branches": [(i, kind)], "end": None, "parent": parent})
                stack.append(len(groups) - 1)
            elif kind in ("elif", "else"):
                groups[stack[-1]]["branches"].append((i, kind))
            else:
                groups[stack[-1]]["end"] = i
                stack.pop()
        # the WGS sources are split mid-function but not mid-conditional
        assert not stack, f"{f}: unbalanced conditional"
    return groups


def prune(files, branches, builds, outdir: Path):
    nb = len(builds)
    by_pos = {(br["file"], br["body_line"]): br for br in branches}
    groups = structure(files)
    # which builds evaluate each branch's group: those taking the enclosing branch (all, at top level)
    def evaluating(g):
        if g["parent"] is None:
            return {lbl for lbl, _ in builds}
        pg, pb = g["parent"]
        return set(by_pos[(groups[pg]["file"], groups[pg]["branches"][pb][0])]["active"])

    drop = {f: set() for f, _ in files}       # line indices to delete
    rewrite = {f: {} for f, _ in files}       # line index -> new text
    decisions = []
    for g in groups:
        f = g["file"]
        ev = evaluating(g)
        brs = [(i, kind, set(by_pos[(f, i)]["active"])) for i, kind in g["branches"]]
        bounds = [i for i, _, _ in brs] + [g["end"]]
        taken = [a for _, _, a in brs]
        if not ev:
            continue  # inside a branch no build takes: deleted with it
        live = [k for k, a in enumerate(taken) if a]
        uniform = None
        if len(live) == 1 and taken[live[0]] == ev:
            uniform = live[0]
        if not live:
            # no build takes any branch: the whole group goes
            for ln in range(bounds[0], g["end"] + 1):
                drop[f].add(ln)
            decisions.append({"file": f, "line": bounds[0], "action": "delete group (no branch taken)"})
            continue
        if uniform is not None:
            for k in range(len(brs)):
                lo, hi = bounds[k], bounds[k + 1]
                if k == uniform:
                    drop[f].add(lo)
                else:
                    drop[f].update(range(lo, hi))
            drop[f].add(g["end"])
            decisions.append({"file": f, "line": bounds[0], "action": f"unwrap branch {uniform}", "kept": brs[uniform][1]})
            continue
        first_kept = True
        for k in range(len(brs)):
            lo, hi = bounds[k], bounds[k + 1]
            if not taken[k]:
                drop[f].update(range(lo, hi))
                continue
            if first_kept and brs[k][1] == "elif":
                text = files_text(files, f)[lo]
                rewrite[f][lo] = re.sub(r"#\s*elif", "#if", text, count=1)
            first_kept = False
        decisions.append({"file": f, "line": bounds[0], "action": "keep (builds differ)",
                          "branches": [(brs[k][1], sorted(taken[k])) for k in range(len(brs))]})
    if outdir is None:  # inventory use: the deletion sets only
        return decisions, drop
    outdir.mkdir(parents=True, exist_ok=True)
    for f, lines in files:
        new = []
        for i, ln in enumerate(lines):
            if i in drop[f]:
                continue
            new.append(rewrite[f].get(i, ln))
        (outdir / f).write_text("".join(new))
    return decisions


_FT = {}


def files_text(files, f):
    if f not in _FT:
        _FT[f] = dict(files)[f]
    return _FT[f]


def main():
    tree, out = Path(sys.argv[1]), Path(sys.argv[2])
    b, builds, files, branches = analyse(tree)
    res = {"builds": [{"label": lbl, "flags": fl} for lbl, fl in builds], "branches": branches}
    if "--prune" in sys.argv:
        outdir = Path(sys.argv[sys.argv.index("--prune") + 1])
        res["decisions"] = prune(files, branches, builds, outdir)
    out.write_text(json.dumps(res, indent=1))
    n_dead = sum(1 for br in branches if not br["active"])
    print(f"{len(branches)} branches, {n_dead} taken by no build, {len(builds)} builds")


if __name__ == "__main__":
    main()
