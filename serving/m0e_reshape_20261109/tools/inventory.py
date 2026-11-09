"""Inventory of the CUDA the reshape removed, in line numbers of the ORIGINAL patch (P:n, b40bb0c6).

usage: .venv-judge/bin/python -B inventory.py <pre-reshape tree> <original patch.diff> <reach_pruned1.txt> <out.json> <out.md>

Two layers, both computed, not hand-listed:
1. preprocessor: every line pp_branches.py drops because no shipped build takes its branch (directive lines of resolved
   groups included), as contiguous ranges of the original files;
2. functions: every definition cuda_reach.py reports UNREACHABLE in the pruned source (pruned1), mapped back to the
   original lines it came from. wgs_pack8 is excluded (namespace-scope constexpr use the walk does not see; it stays).
"Code lines" = non-blank lines that are not only a // comment.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pp_branches as PB  # noqa: E402


def patch_offsets(patch_text):
    """file path -> patch line number of the file's line 1 (new files: the line after the @@ header)."""
    lines = patch_text.split("\n")
    out, cur = {}, None
    for i, ln in enumerate(lines, 1):
        m = re.match(r"^\+\+\+ b/(\S+)$", ln)
        if m:
            cur = m.group(1)
        elif cur and ln.startswith("@@ -0,0 +1,"):
            out[cur] = i + 1
            cur = None
    return out


def is_code(ln):
    s = ln.strip()
    return bool(s) and not s.startswith("//")


def ranges(idxs):
    out, start, prev = [], None, None
    for i in sorted(idxs):
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append((start, prev))
            start = prev = i
    if start is not None:
        out.append((start, prev))
    return out


def main():
    tree, patch, reach, out_json, out_md = (Path(a) for a in sys.argv[1:6])
    b, builds, files, branches = PB.analyse(tree)
    _, drop = PB.prune(files, branches, builds, None)
    offs = patch_offsets(patch.read_text())
    csrc = "python/sglang/srt/layers/moe/muse_spark_wgs/csrc/"
    hdr = {}
    for f, _ in files:
        full = (b._CSRC / f).read_text().splitlines()
        hdr[f] = next(i for i, ln in enumerate(full) if ln == "// clang-format off") + 1  # header lines
    body = dict(files)

    def pline(f, idx):  # body index -> patch line
        return offs[csrc + f] + hdr[f] + idx

    inv = {"preprocessor": [], "functions": [], "totals": {}}
    tot_pp = tot_pp_code = 0
    for f, lines in files:
        for a, z in ranges(drop[f]):
            seg = lines[a:z + 1]
            n, nc = len(seg), sum(is_code(x) for x in seg)
            tot_pp += n
            tot_pp_code += nc
            inv["preprocessor"].append({"file": f, "P": [pline(f, a), pline(f, z)], "lines": n, "code_lines": nc,
                                        "first": seg[0].strip()[:90]})
    kept = {f: [i for i in range(len(lines)) if i not in drop[f]] for f, lines in files}
    tot_fn = tot_fn_code = 0
    for ln in reach.read_text().splitlines():
        m = re.match(r"UNREACHABLE (\S+)\s+(\S+):(\d+)-(\S+):(\d+)", ln)
        if not m or m.group(1) == "wgs_pack8":
            continue
        name, f1, a, f2, z = m.group(1), m.group(2), int(m.group(3)), m.group(4), int(m.group(5))
        spans = [(f1, a, z)] if f1 == f2 else [(f1, a, len(kept[f1])), (f2, 1, z)]
        for f, a1, z1 in spans:
            idxs = [kept[f][k - 1] for k in range(a1, z1 + 1)]
            seg = [body[f][i] for i in idxs]
            n, nc = len(seg), sum(is_code(x) for x in seg)
            tot_fn += n
            tot_fn_code += nc
            inv["functions"].append({"name": name, "file": f, "P": [pline(f, idxs[0]), pline(f, idxs[-1])], "lines": n,
                                     "code_lines": nc})
    # the fat path's WG<1..8> wgmma wrappers (struct specializations, not functions): pruned1 wgs_pipelines.cuh 33-127,
    # the same range build_pruned2 deleted
    f = "wgs_pipelines.cuh"
    idxs = [kept[f][k - 1] for k in range(33, 128)]
    seg = [body[f][i] for i in idxs]
    assert seg[0].startswith("template <int NTT> struct WG;") and seg[-1].startswith("};"), (seg[0], seg[-1])
    n, nc = len(seg), sum(is_code(x) for x in seg)
    tot_fn += n
    tot_fn_code += nc
    inv["functions"].append({"name": "WG<1..8> (fat-path wgmma wrappers)", "file": f, "P": [pline(f, idxs[0]), pline(f, idxs[-1])],
                             "lines": n, "code_lines": nc})
    all_lines = sum(len(lines) for _, lines in files)
    all_code = sum(is_code(x) for _, lines in files for x in lines)
    inv["totals"] = {"compiled_lines_original": all_lines, "code_lines_original": all_code,
                     "preprocessor_removed_lines": tot_pp, "preprocessor_removed_code_lines": tot_pp_code,
                     "function_removed_lines": tot_fn, "function_removed_code_lines": tot_fn_code}
    out_json.write_text(json.dumps(inv, indent=1))
    md = ["| layer | file | original patch lines | lines | code lines | what |", "|---|---|---|---|---|---|"]
    for r in inv["preprocessor"]:
        md.append(f"| preprocessor | {r['file']} | P:{r['P'][0]}-{r['P'][1]} | {r['lines']} | {r['code_lines']} | `{r['first'].replace('|', '/')}` |")
    for r in inv["functions"]:
        md.append(f"| unreachable function | {r['file']} | P:{r['P'][0]}-{r['P'][1]} | {r['lines']} | {r['code_lines']} | `{r['name']}` |")
    out_md.write_text("\n".join(md) + "\n")
    print(json.dumps(inv["totals"], indent=1))


if __name__ == "__main__":
    main()
