"""Run the inherited 47 mutation controls against the candidate's private stage tree."""
import os
from pathlib import Path
import subprocess
import sys

s = Path(os.environ['DEV_JOB_SCRATCH'])
packet = Path(__file__).resolve().parents[1]
repo = packet.parents[1]
source = repo/'serving/m0e_v2g_20261116/tools/negative_controls_v2g.sh'
text = source.read_text()
def replace(a,b):
    global text
    assert text.count(a)==1
    text=text.replace(a,b)
replace('SRC="$(cd "$(dirname "$0")/../../.." && pwd)"', 'SRC="$V2I_REPO"')
replace('  bash "$SRC/serving/m0e_v2g_20261116/tools/run_tests_v2g.sh" "$W/n6_work"', '  bash "$DEV_JOB_SCRATCH/suites.sh" "$W/n6_work"')
script = s/'controls.sh'
script.write_text(text)
stage = os.environ.get('V2I_STAGE_DIR', 'stage1')
applied = s / stage / "repo/serving/m0e_v2g_20261116/patch.diff"
if applied.read_bytes() != (packet / "patch.diff").read_bytes():
    sys.exit("Superseded patch. Controls must run on the selected patch after its positive suite.")
os.environ.update(V2I_REPO=str(repo), V2I_ADAPTER=str(packet/'tests/stage1.py'), SGL_REPO=str(s/'base'),
                  SGL_ARCHIVE=str(s/'base.tgz'), LINT_BIN=str(s/'lint/bin'))
subprocess.run(['bash', str(script),str(s/stage),str(s/'controls'),str(packet/'evidence/controls')],check=True)
