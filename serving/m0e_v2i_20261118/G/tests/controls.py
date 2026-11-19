"""Run the inherited 47 destructive controls only inside the private stage tree."""
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import B, REPO, TESTS, load

s = Path(os.environ["DEV_JOB_SCRATCH"])
load()
source = REPO / "serving/m0e_v2g_20261116/tools/negative_controls_v2g.sh"
text = source.read_text()
replacements = [
    ("                total_rows=hidden_states.shape[0],\n            )\n' '            )\n'", 
     "                pooled_rows, total_rows=num_tokens\n            )\n' '                pooled_rows\n            )\n'"),
    ('SRC="$(cd "$(dirname "$0")/../../.." && pwd)"', 'SRC="$V2I_REPO"'),
    ('  bash "$SRC/serving/m0e_v2g_20261116/tools/run_tests_v2g.sh" "$W/n6_work"',
     '  bash "$DEV_JOB_SCRATCH/${V2I_STAGE_DIR}_suites.sh" "$W/n6_work"'),
    ('"$V/tests/prove_device_code.py" --tree "$1"', '"$V2I_PROOF" --tree "$1"'),
]
for before, after in replacements:
    assert text.count(before) == 1, before
    text = text.replace(before, after)
stage = os.environ.get("V2I_STAGE_DIR", "stage1")
script = s / (stage + "_controls.sh")
script.write_text(text)
control_name = stage + "_controls"
work = s / control_name
log = B / "evidence" / control_name
work.mkdir()
log.mkdir()
applied = s / stage / "repo/serving/m0e_v2g_20261116/patch.diff"
assert applied.read_bytes() == (B / "patch.diff").read_bytes(), "controls require the selected positive tree"
os.environ.update(V2I_STAGE_DIR=stage, V2I_REPO=str(REPO), V2I_ADAPTER=str(TESTS / "stage1.py"), V2I_PROOF=str(TESTS / "source_proof.py"),
                  SGL_REPO=str(s / "base"), SGL_ARCHIVE=str(s / "base.tgz"), LINT_BIN=str(s / "lint/bin"))
subprocess.run(["bash", str(script), str(s / stage), str(work), str(log)], check=True)
