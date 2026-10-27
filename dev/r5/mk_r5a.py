"""cand_r5a.py = base_r3f1.py + wg.py + wg_sweep.py (WG_TUNE on: in-prepare A/B on the judge)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "base_r3f1.py")).read()
for f in ("wg.py", "wg_sweep.py"):
    src += f"\n\n# ======== appended: {f}\n" + open(os.path.join(HERE, f)).read()
import sys; out = sys.argv[1] if len(sys.argv) > 1 else "cand_r5a.py"; open(os.path.join(HERE, out), "w").write(src)
print("wrote", out, len(src.splitlines()))
