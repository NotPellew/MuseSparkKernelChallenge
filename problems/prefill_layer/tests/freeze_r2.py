"""Freeze a round-2 sweep candidate: take the last '[plan] k:v; ...' line of a run log, write <out> with TUNE=False,
TUNED = {...}, and cand_f0.py's _validate_frozen (MoE-only + whole-layer graph replays, fallback to Marlin).
usage: python tests/freeze_r2.py <cand.py> <run.log> <out.py> [key=value overrides as python literals ...]"""
import ast, os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src, log, out = sys.argv[1:4]
text = open(log).read()
m = re.findall(r"^\[plan\] (.*)$", text, flags=re.M)
if not m:
    sys.exit("no [plan] line")
tuned = {}
for part in m[-1].split("; "):
    if not part.strip():
        continue
    i = part.index("):") + 1
    k = ast.literal_eval(part[:i])
    try:
        v = ast.literal_eval(part[i + 1:])
    except ValueError:
        v = part[i + 1:].strip()
    tuned[k] = v
for ov in sys.argv[4:]:
    k, v = ov.split("=", 1)
    k = ast.literal_eval(k)
    if v == "DEL":
        tuned.pop(k, None)
    else:
        tuned[k] = ast.literal_eval(v)
s = open(os.path.join(HERE, src) if not os.path.exists(src) else src).read()
f0 = open(os.path.join(HERE, "cand_f0.py")).read()
def func(text, name):
    i = text.index(name)
    j = text.index("\nTUNED: dict", i) if "VALIDATE_T" in name else text.index("\n\n\ndef ", i + 10)
    return i, j
i0, j0 = f0.index("VALIDATE_T = 16384"), f0.index("\n\n\ndef prepare(")
i1, j1 = s.index("def _validate_frozen(state):"), s.index("\n\n\ndef prepare(")
s = s[:i1] + f0[i0:j0] + s[j1:]
assert s.count("TUNE = True\n") == 1
s = s.replace("TUNE = True\n", "TUNE = False\n", 1)
s = re.sub(r"^TUNED: dict = .*$", "TUNED: dict = " + repr(tuned).replace("\\", "\\\\"), s, count=1, flags=re.M)
# strip the H200 lab / diagnosis code (prepare never runs it with TUNE=False; the submitted file stays clean)
if "# ------------------------------------------------------------------ H200 diagnosis" in s:
    a = s.index("# ------------------------------------------------------------------ H200 diagnosis")
    b = s.index("# ------------------------------------------------------------------ post-expert norm weighted sum")
    s = s[:a] + s[b:]
    s = s.replace("""    try:
        _diag_counts(state, lines, bad)
    except Exception as e:  # noqa: BLE001
        bad.append(f"ERR diag {type(e).__name__}: {str(e)[:100]}")
    state["cnt"].zero_()
    torch.cuda.synchronize()
""", "", 1)
if "def _lab_deepgemm(" in s:
    a = s.index("LAB_DG_T = ")
    b = s.index("def _tune(state):")
    s = s[:a] + s[b:]
    s = s.replace("""    if time.time() - t0 < LAB_DG_MAX_ELAPSED:
        try:
            _lab_deepgemm(state, lines, t0)
        except Exception as e:  # noqa: BLE001
            lines.append(f"LAB dg ERR {type(e).__name__}: {str(e)[:160]}")
        torch.cuda.synchronize()
""", "", 1)
assert "_diag_counts" not in s and "_lab_deepgemm" not in s and "LAB_DG" not in s, "lab code left"
open(out, "w").write(s)
print(f"{len(tuned)} entries -> {out}")
for k, v in sorted(tuned.items(), key=str):
    print(" ", k, v)
