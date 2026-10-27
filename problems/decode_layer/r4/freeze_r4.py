"""Freeze a round-4 sweep run (cand_r4_tune.py: TUNE3C lsk-PDL / cublasT A/B, then TUNE4 SL A/B):
    python freeze_r4.py <src.py> <judge log> <out.py> [job id]
Takes the log's [plans_r4] line (TUNE4 runs after TUNE3C, so it holds both adoptions) -> R4_PLANS (applied over
DEFAULT_PLANS after the R3B block), TUNE3C = TUNE4 = False. An adopted SL tuple (forced config for the bucket's sweep
shape) becomes an SL_TABLE entry for that (batch, q_len, page 1) and the plan's sl = 1. SL is built only if a plan
uses it. Nothing else changes."""
import ast
import sys

src, log, out = sys.argv[1:4]
job = sys.argv[4] if len(sys.argv) > 4 else "?"
SWEEP = {1: (1, 1), 8: (1, 8), 16: (16, 1), 32: (32, 1), 128: (16, 8), 256: (32, 8)}
key = "[plans_r4] "
line = [ln for ln in open(log, errors="replace") if ln.startswith(key)]
assert len(line) == 1, f"{len(line)} {key} lines"
plans = ast.literal_eval(line[0][len(key):].strip())
s = open(src).read()
for flag in ("TUNE3C", "TUNE4"):
    assert s.count(f"\n{flag} = True\n") == 1, flag
    s = s.replace(f"\n{flag} = True\n", f"\n{flag} = False\n")
table_upd = {}
for b, p in plans.items():
    sl = p.get("sl", 0)
    if isinstance(sl, tuple):
        bt, ql = SWEEP[b]
        table_upd[(bt, ql, 1)] = sl
        p["sl"] = 1
    assert not p.get("mk1") and not p.get("mk2"), "MoE LAB rows are never adopted"
anchor = "DEFAULT_PLANS.update({b: dict(p) for b, p in R3B_PLANS.items()})\n"
assert s.count(anchor) == 1
body = "".join(f"    {b}: {p!r},\n" for b, p in sorted(plans.items()))
block = (anchor + f"\n# Round 4 FROZEN: the plans check {job}'s in-prepare A/B adopted ([plans_r4] line: lsk PDL mode /"
         f" cuBLAS-T (TUNE3C) and SL attention (TUNE4)).\nR4_PLANS = {{\n" + body
         + "}\nDEFAULT_PLANS.update({b: dict(p) for b, p in R4_PLANS.items()})\n")
if table_upd:
    block += f"SL_TABLE.update({table_upd!r})  # SL configs check {job} adopted for the scored sliding shapes\n"
s = s.replace(anchor, block)
use_sl = any(p.get("sl", 0) for p in plans.values())
assert s.count("\nSL_ENABLE = True\n") == 1
if not use_sl:
    s = s.replace("\nSL_ENABLE = True\n", "\nSL_ENABLE = False  # no plan uses SL\n")
open(out, "w").write(s)
for b, p in sorted(plans.items()):
    print(b, {k: p.get(k) for k in ("qkv", "o", "pooler", "unpooler", "router", "cbnd", "sl")})
print("SL_TABLE update", table_upd, "SL built:", use_sl)
