"""Freeze a sweep candidate: parse the '[plan] k:v; k:v' line from a run log, write <out> with TUNE=False and
TUNED = {...}.   usage: python tests/freeze.py <cand.py> <run.log> <out.py>"""
import ast, re, sys

src, log, out = sys.argv[1:4]
text = open(log).read()
m = re.findall(r"^\[plan\] (.*)$", text, flags=re.M)
if not m:
    sys.exit("no [plan] line")
line = m[-1]
tuned = {}
for part in line.split("; "):
    if not part.strip():
        continue
    # key is a tuple repr, value a repr: split at the '):' that closes the key tuple
    i = part.index("):") + 1
    k = ast.literal_eval(part[:i])
    try:
        v = ast.literal_eval(part[i + 1:])
    except ValueError:
        v = {"True": True, "False": False}.get(part[i + 1:].strip(), part[i + 1:].strip())
    tuned[k] = v
s = open(src).read()
s = s.replace("TUNE = True\n", "TUNE = False\n", 1)
s = s.replace("TUNED: dict = {}\n", "TUNED: dict = " + repr(tuned) + "\n", 1)
open(out, "w").write(s)
print(f"{len(tuned)} entries -> {out}")
for k, v in sorted(tuned.items(), key=str):
    print(" ", k, v)
