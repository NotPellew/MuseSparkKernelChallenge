"""Freeze an O8 tune run: python freeze_o8.py <guess.py (patch_o8 frozen mode)> <judge log> <out.py> [job id]
Takes the MoE keys (k1pdl, mk1, mk2) of every bucket from the log's [plans_o8] line into O8_PLANS; nothing else changes
(TUNE8 stays False, so only the adopted M variants, if any, get compiled via _ms_extra_variants)."""
import ast
import sys

src, log, out = sys.argv[1:4]
job = sys.argv[4] if len(sys.argv) > 4 else "?"
key = "[plans_o8] "
line = [ln for ln in open(log, errors="replace") if ln.startswith(key)]
assert len(line) == 1, f"{len(line)} {key} lines"
plans = ast.literal_eval(line[0][len(key):].strip())
upd = {}
for b, p in sorted(plans.items()):
    u = {"k1pdl": int(p.get("k1pdl", 0))}
    for k in ("mk1", "mk2"):
        if p.get(k) is not None:
            u[k] = p[k]
    upd[b] = u
s = open(src).read()
assert s.count("\nTUNE8 = False\n") == 1
old = "O8_PLANS = {128: dict(k1pdl=0), 256: dict(k1pdl=0)}\n"
assert s.count(old) == 1
new = (f"# Frozen from check {job}'s in-prepare A/B ([plans_o8] line: MoE keys k1pdl / mk1 / mk2 per bucket).\n"
       f"O8_PLANS = {upd!r}\n")
s = s.replace(old, new)
open(out, "w").write(s)
print(new)
