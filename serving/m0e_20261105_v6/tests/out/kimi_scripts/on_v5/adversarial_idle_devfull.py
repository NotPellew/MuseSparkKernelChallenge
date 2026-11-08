import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

REPO = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
GUARD = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v5/box/idle_guard.sh')
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    flag = root / 'NO_IDLE_SHUTDOWN'
    state = Path(str(flag) + '.m0e3')
    owner = Path(str(flag) + '.m0e3.guard')
    owner.symlink_to('/dev/full')
    res = root / 'results'
    res.mkdir()
    env = dict(os.environ, IDLE_FLAG=str(flag), IDLE_GUARD_GRACE='1', IDLE_GUARD_EVERY='1', CUDA_VISIBLE_DEVICES='')
    start = subprocess.run(['bash', str(GUARD), 'start', str(res), str(int(time.time()) + 1)],
                           env=env, capture_output=True, text=True, timeout=10)
    time.sleep(4)
    row = {'case': 'OWNER write ENOSPC before releaser, no operator release',
           'start_rc': start.returncode, 'stderr': start.stderr,
           'flag_after_would_be_expiry': flag.exists(), 'state_after_would_be_expiry': state.exists()}
    release = subprocess.run(['bash', str(GUARD), 'release'], env=env, capture_output=True, text=True, timeout=10)
    row.update({'manual_cleanup_release_rc': release.returncode,
                'flag_after_manual_cleanup': flag.exists(), 'state_after_manual_cleanup': state.exists()})
    row['contract_ok'] = (start.returncode != 0 and not row['flag_after_would_be_expiry']
                          and not row['state_after_would_be_expiry'])
    print(json.dumps(row, indent=2))
    out = Path(os.environ['DEV_JOB_ARTIFACTS']) / 'adversarial_idle_devfull.json'
    out.write_text(json.dumps(row, indent=2) + '\n')
