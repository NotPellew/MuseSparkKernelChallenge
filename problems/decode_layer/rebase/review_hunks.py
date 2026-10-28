"""Print the numbered hunk table (markdown) of <new> against <old> (default: cand_vj_base.py), for the REVIEW GUIDE.

usage: python3 review_hunks.py <new.py> [old.py]
"""
import difflib
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
new = pathlib.Path(sys.argv[1]).read_text().splitlines()
old = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "cand_vj_base.py").read_text().splitlines()
sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
print("| # | new lines | old lines | tag | first new line |")
print("|---|---|---|---|---|")
n = 0
for op, a0, a1, b0, b1 in sm.get_opcodes():
    if op == "equal":
        continue
    n += 1
    chunk = new[b0:b1]
    tag = ""
    for ln in chunk:
        m = re.search(r"NotPellew (h1b?|h2) ([A-Z]\d)", ln)
        if m:
            tag = f"{m.group(1)} {m.group(2)}"
            break
    first = next((ln.strip() for ln in chunk if ln.strip()), "(deleted)" if not chunk else "")
    first = first.replace("|", "\\|")[:90]
    print(f"| {n} | {b0 + 1}–{b1} | {a0 + 1}–{a1} | {tag} | `{first}` |")
