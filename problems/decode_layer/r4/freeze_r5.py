"""Freeze a round-4b sweep run (patch_r5.py file: TUNE5 = SL PDL A/B):
    python freeze_r5.py <src.py> <judge log> <out.py> [job id]
[plans_r5] line -> R5_PLANS (applied after the R4_PLANS block), TUNE5 = False. Nothing else changes."""
import ast
import sys

src, log, out = sys.argv[1:4]
job = sys.argv[4] if len(sys.argv) > 4 else "?"
key = "[plans_r5] "
line = [ln for ln in open(log, errors="replace") if ln.startswith(key)]
assert len(line) == 1, f"{len(line)} {key} lines"
plans = ast.literal_eval(line[0][len(key):].strip())
SWEEP = {1: (1, 1), 8: (1, 8), 16: (16, 1), 32: (32, 1), 128: (16, 8), 256: (32, 8)}
table_upd = {}
for b, p in plans.items():
    if isinstance(p.get("sl", 0), tuple):  # forced SL config for the bucket's sweep shape -> SL_TABLE entry
        bt, ql = SWEEP[b]
        table_upd[(bt, ql, 1)] = p["sl"]
        p["sl"] = 1
s = open(src).read()
assert s.count("\nTUNE5 = True\n") == 1
s = s.replace("\nTUNE5 = True\n", "\nTUNE5 = False\n")
anchor = "DEFAULT_PLANS.update({b: dict(p) for b, p in R4_PLANS.items()})\n"
assert s.count(anchor) == 1
body = "".join(f"    {b}: {p!r},\n" for b, p in sorted(plans.items()))
s = s.replace(anchor, anchor + f"\n# Round 4b FROZEN: the plans check {job}'s in-prepare A/B adopted ([plans_r5] line: SL PDL / qkv PDL mode).\n"
              "R5_PLANS = {\n" + body + "}\nDEFAULT_PLANS.update({b: dict(p) for b, p in R5_PLANS.items()})\n"
              + (f"SL_TABLE.update({table_upd!r})  # SL configs check {job} adopted\n" if table_upd else ""))
open(out, "w").write(s)
for b, p in sorted(plans.items()):
    print(b, {k: p.get(k) for k in ("qkv", "o", "pdl", "sl", "sl_pdl")})
print("SL_TABLE update", table_upd)
