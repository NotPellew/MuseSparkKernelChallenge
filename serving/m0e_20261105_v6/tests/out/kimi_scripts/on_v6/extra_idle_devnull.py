import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

GUARD = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v6/box/idle_guard.sh')
OUT = Path(os.environ['DEV_JOB_ARTIFACTS'])


def releasers(flag):
    out = []
    for d in Path('/proc').iterdir():
        try:
            if (d.name.isdigit() and b'idle_guard.sh\0expire\0' in (d / 'cmdline').read_bytes()
                    and f'IDLE_FLAG={flag}'.encode() in (d / 'environ').read_bytes().split(b'\0')):
                out.append(int(d.name))
        except OSError:
            pass
    return out


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    flag = root / 'NO_IDLE_SHUTDOWN'
    state = Path(str(flag) + '.m0e3')
    owner = Path(str(flag) + '.m0e3.guard')
    owner.symlink_to('/dev/null')
    res = root / 'results'
    res.mkdir()
    env = dict(os.environ, IDLE_FLAG=str(flag), IDLE_GUARD_GRACE='1', IDLE_GUARD_EVERY='1', CUDA_VISIBLE_DEVICES='')
    t0 = time.time()
    r = subprocess.run(['bash', str(GUARD), 'start', str(res), str(int(t0) + 1)], env=env,
                       capture_output=True, text=True, timeout=10)
    time.sleep(max(0, t0 + 4 - time.time()))
    row = {'case': 'B3m OWNER accepts the id but reads back empty (/dev/null), no operator release',
           'start_rc': r.returncode, 'flag_after_would_be_expiry': flag.exists(),
           'state_after_would_be_expiry': state.exists(), 'owner_is_symlink': owner.is_symlink(),
           'releasers_after_would_be_expiry': releasers(flag), 'stdout': r.stdout, 'stderr': r.stderr}
    row['contract_ok'] = not flag.exists() and not state.exists()
    for p in (state, flag):
        p.unlink(missing_ok=True)
    (OUT / 'extra_idle_devnull.json').write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row, indent=2))
