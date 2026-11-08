import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

REPO = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
GUARD = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v6/box/idle_guard.sh')
OUT = Path(os.environ['DEV_JOB_ARTIFACTS'])
rows = []

def start(flag, res, until):
    env = dict(os.environ, IDLE_FLAG=str(flag), IDLE_GUARD_GRACE='1', IDLE_GUARD_EVERY='1', CUDA_VISIBLE_DEVICES='')
    return subprocess.run(['bash', str(GUARD), 'start', str(res), str(until)], env=env,
                          capture_output=True, text=True, timeout=10)

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    flag = root / 'NO_IDLE_SHUTDOWN'
    res = root / 'results'
    res.mkdir()
    r = start(flag, res, int(time.time()) + 1)
    time.sleep(4)
    row = {'case': 'normal acquisition and expiry control', 'start_rc': r.returncode,
           'flag_after_expiry': flag.exists(), 'state_after_expiry': Path(str(flag) + '.m0e3').exists(),
           'stdout': r.stdout, 'stderr': r.stderr}
    row['contract_ok'] = r.returncode == 0 and not row['flag_after_expiry'] and not row['state_after_expiry']
    rows.append(row)
    print(json.dumps(row), flush=True)

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    flag = root / 'NO_IDLE_SHUTDOWN'
    res = root / 'results'
    res.mkdir()
    owner = Path(str(flag) + '.m0e3.guard')
    owner.mkdir()  # acquisition fails at echo "$id" > "$OWNER", before setsid ... expire
    r = start(flag, res, int(time.time()) + 1)
    time.sleep(4)  # no operator release: model its SSH failure by doing none
    state = Path(str(flag) + '.m0e3')
    row = {'case': 'OWNER write fails before expiry releaser; operator release absent', 'start_rc': r.returncode,
           'flag_after_would_be_expiry': flag.exists(), 'state_after_would_be_expiry': state.exists(),
           'owner_is_directory': owner.is_dir(), 'stdout': r.stdout, 'stderr': r.stderr}
    row['contract_ok'] = r.returncode != 0 and not row['flag_after_would_be_expiry'] and not row['state_after_would_be_expiry']
    rows.append(row)
    print(json.dumps(row), flush=True)

(OUT / 'adversarial_idle.json').write_text(json.dumps(rows, indent=2) + '\n')
print('SUMMARY', json.dumps({'cases': len(rows), 'contract_failures': [r['case'] for r in rows if not r['contract_ok']]}))
