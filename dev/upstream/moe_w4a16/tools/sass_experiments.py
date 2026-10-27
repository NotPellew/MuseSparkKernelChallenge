"""Why the cleaned sources keep the board build's parameter block and the K2 L2-warm-up: two clean-ups that were tried and that change the SASS.
  A  drop the 14 `unused_*` members of GemmArgs (the parameter block shrinks)
  B  drop the K2 L2-warm-up block (`a.pfd`, never enabled by the dispatch table)
Each variant is built (load_inline, board flags, sm_90) from a temporary copy of csrc/ and compared with the board kernels, like run_sass_compare.sh.
usage: python sass_experiments.py A|B [BOARD_SRC_DIR] > evidence/sass_experiment_<A|B>.txt      (CPU only)"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
which = sys.argv[1]
board = (sys.argv[2] if len(sys.argv) > 2 else "/tmp/moe_board_src") + "/board_full.cu"
tmp = tempfile.mkdtemp(prefix=f"moe_sass_exp{which}_")
csrc = os.path.join(tmp, "csrc")
shutil.copytree(os.path.join(HERE, "..", "csrc"), csrc)
p = os.path.join(csrc, "moe_w4a16.cuh")
s = open(p).read()
if which == "A":
    s = re.sub(r"\n  [^\n]*unused_[^\n]*;[^\n]*", "", s)
elif which == "B":
    a = s.index("  if constexpr (!GATED) {\n    // K2 only, run-time off")
    b = s.index("  // PDL wait. K1: pdl == 0")
    s = s[:a] + s[b:]
else:
    sys.exit("A or B")
open(p, "w").write(s)
print(f"# experiment {which}: {'GemmArgs without the unused_* members' if which == 'A' else 'without the K2 L2-warm-up block'}")
r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "sass_compare.py"), "--board", board, "--clean", os.path.join(csrc, "moe_w4a16_ext.cu"),
                    "--clean-include", csrc, "--pairs", os.path.join(HERE, "pairs_moe.txt"), "--workdir", f"/tmp/moe_sass_exp{which}", "--showdiff", "1"],
                   capture_output=True, text=True)
for line in r.stdout.splitlines():
    if re.match(r"(IDENTICAL|DIFFERENT|MISSING)", line):
        print(line[:150])
print(r.stderr[-300:] if r.returncode not in (0, 1) else "")
