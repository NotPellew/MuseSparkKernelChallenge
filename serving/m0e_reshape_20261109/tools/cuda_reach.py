"""Name-based reachability over the joined WGS CUDA source (an inventory aid; the SASS comparison is the proof).

usage: python3 -B cuda_reach.py <csrc dir> [root ...]   (default roots: the kernel and the host entry points)

Joins the four parts in build order (headers stripped as build.py does), strips comments and string literals,
finds every top-level function definition (brace matched) and every name each body mentions, then walks from the
roots. Prints each definition with its physical-line span, line count and REACHABLE / UNREACHABLE. Overloads and
templates share a name, so a name is reachable if any of its definitions is referenced.
"""
import re
import sys
from pathlib import Path

PARTS = ("wgs_prologue.cuh", "wgs_pipelines.cuh", "wgs_kernel.cuh", "wgs_launch.cu")
HEADER_END = "// clang-format off\n"
KEYWORDS = set("if for while switch return sizeof case do else static_cast reinterpret_cast const_cast".split())


def strip(text):
    out, i, n = [], 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i)); i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2) + 2
            out.append("".join(c if c == "\n" else " " for c in text[i:j])); i = j
        elif text[i] == '"':
            j = i + 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append('"' + " " * (j - i - 1) + '"'); i = j + 1
        elif text[i] == "'":
            j = i + 1
            while text[j] != "'":
                j += 2 if text[j] == "\\" else 1
            out.append(" " * (j - i + 1)); i = j + 1
        else:
            out.append(text[i]); i += 1
    return "".join(out)


def main():
    d = Path(sys.argv[1])
    roots = sys.argv[2:] or None
    src, where = "", []
    for name in PARTS:
        t = (d / name).read_text()
        if HEADER_END in t:
            head, _, body = t.partition(HEADER_END)
            off = head.count("\n") + 1
        else:
            body, off = t, 0
        for k, _ in enumerate(body.splitlines(True)):
            where.append((name, off + k + 1))
        src += body
    s = strip(src)
    line_of = [0] * (len(s) + 1)
    ln = 0
    for i, c in enumerate(s):
        line_of[i] = ln
        if c == "\n":
            ln += 1
    # top-level scan: depth 0 or namespace bodies
    defs = []
    depth, ns_depths = 0, []
    i = 0
    tok = re.compile(r"[A-Za-z_]\w*")
    while i < len(s):
        c = s[i]
        if c == "{":
            # what precedes: a function signature "name(...) ... {" at namespace scope?
            pre = s[max(0, s.rfind(";", 0, i), s.rfind("}", 0, i), s.rfind("{", 0, i)) + 1:i]
            if depth == len(ns_depths) and re.search(r"\bnamespace\b", pre):
                ns_depths.append(depth + 1); depth += 1; i += 1; continue
            m = re.search(r"([A-Za-z_]\w*)\s*\((?:[^()]|\([^()]*\))*\)\s*(?:const)?\s*(?:->\s*[\w:<>]+)?\s*$", pre, re.S)
            if depth == len(ns_depths) and m and m.group(1) not in KEYWORDS and not re.search(r"\b(struct|class|enum|union)\b", pre):
                # brace match the body
                k, dd = i, 0
                while True:
                    if s[k] == "{": dd += 1
                    elif s[k] == "}":
                        dd -= 1
                        if dd == 0: break
                    k += 1
                start = i - len(pre) + (len(pre) - len(pre.lstrip()))
                defs.append({"name": m.group(1), "start": start, "end": k, "body": s[i:k + 1]})
                i = k + 1; continue
            depth += 1
        elif c == "}":
            if ns_depths and depth == ns_depths[-1]:
                ns_depths.pop()
            depth -= 1
        i += 1
    names = {}
    for dfn in defs:
        names.setdefault(dfn["name"], []).append(dfn)
    # macro bodies can name functions too: treat every #define as referencing what it mentions, reachable if used
    macros = {}
    for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+(\w+)(.*)$", s, re.M):
        macros[m.group(1)] = set(tok.findall(m.group(2)))
    refs = {n: set() for n in names}
    for n, ds in names.items():
        for dfn in ds:
            body_names = set(tok.findall(dfn["body"]))
            sig = s[dfn["start"]:dfn["start"] + dfn["body"].__len__()]
            refs[n] |= body_names
    def expand(ns):
        out, todo = set(), list(ns)
        while todo:
            x = todo.pop()
            if x in out: continue
            out.add(x)
            todo.extend(macros.get(x, ()))
        return out
    roots = roots or ["moe_fused", "okc_run", "okc_set_pdl", "okc_attrs", "okc_smem_bytes"]
    seen, todo = set(), [r for r in roots if r in names]
    while todo:
        n = todo.pop()
        if n in seen: continue
        seen.add(n)
        for x in expand(refs[n]):
            if x in names and x not in seen and x != n:
                todo.append(x)
    tot_dead = 0
    for dfn in sorted(defs, key=lambda x: x["start"]):
        a, b = where[line_of[dfn["start"]]], where[line_of[dfn["end"]]]
        nl = line_of[dfn["end"]] - line_of[dfn["start"]] + 1
        st = "REACHABLE" if dfn["name"] in seen else "UNREACHABLE"
        if st == "UNREACHABLE": tot_dead += nl
        print(f"{st:11s} {dfn['name']:28s} {a[0]}:{a[1]}-{b[0]}:{b[1]} ({nl} lines)")
    print(f"unreachable function lines: {tot_dead}")


if __name__ == "__main__":
    main()
