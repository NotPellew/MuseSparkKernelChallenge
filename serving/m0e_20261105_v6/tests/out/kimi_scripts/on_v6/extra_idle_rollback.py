import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

GUARD = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v6/box/idle_guard.sh')
OUT = Path(os.environ['DEV_JOB_ARTIFACTS'])


def children(flag):
    out = []
    for d in Path('/proc').iterdir():
        try:
            if (d.name.isdigit() and b'idle_guard.sh\0expire\0' in (d / 'cmdline').read_bytes()
                    and f'IDLE_FLAG={flag}'.encode() in (d / 'environ').read_bytes().split(b'\0')):
                out.append(int(d.name))
        except OSError:
            pass
    return out


def kill_children(flag):
    for d in Path('/proc').iterdir():
        try:
            if d.name.isdigit() and f'IDLE_FLAG={flag}'.encode() in (d / 'environ').read_bytes().split(b'\0'):
                os.kill(int(d.name), 9)
        except OSError:
            pass


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    flag = root / 'NO_IDLE_SHUTDOWN'
    state = Path(str(flag) + '.m0e3')
    owner = Path(str(flag) + '.m0e3.guard')
    res = root / 'results'
    res.mkdir()
    (res / 'idle_guard.pid').mkdir()
    stub = root / 'bin'
    stub.mkdir()
    rm = stub / 'rm'
    rm.write_text('''#!/usr/bin/env bash
for a in "$@"; do
  if [[ "$a" == "$TEST_STATE" ]]; then
    args=()
    for b in "$@"; do [[ "$b" == "$TEST_STATE" ]] || args+=("$b"); done
    /usr/bin/rm "${args[@]}"
    exit 1
  fi
  [[ "$a" != "$TEST_FLAG" ]] || exit 1
done
exec /usr/bin/rm "$@"
''')
    rm.chmod(0o755)
    env = dict(os.environ, IDLE_FLAG=str(flag), IDLE_GUARD_GRACE='1', IDLE_GUARD_EVERY='1',
               CUDA_VISIBLE_DEVICES='', TEST_FLAG=str(flag), TEST_STATE=str(state),
               PATH=str(stub) + ':' + os.environ['PATH'])
    t0 = time.time()
    r = subprocess.run(['bash', str(GUARD), 'start', str(res), str(int(t0) + 1)], env=env,
                       capture_output=True, text=True, timeout=10)
    immediate_releasers = children(flag)
    time.sleep(max(0, t0 + 4 - time.time()))
    late_releasers = children(flag)
    row = {'case': 'B3l rollback cannot remove state or flag; no operator release',
           'start_rc': r.returncode, 'immediate_releasers': immediate_releasers,
           'flag_after_would_be_expiry': flag.exists(), 'state_after_would_be_expiry': state.exists(),
           'owner_after_would_be_expiry': owner.exists(), 'releasers_after_would_be_expiry': late_releasers,
           'stdout': r.stdout, 'stderr': r.stderr}
    row['contract_ok'] = (r.returncode != 0 and not row['flag_after_would_be_expiry']
                          and not row['state_after_would_be_expiry'])
    kill_children(flag)
    for p in (state, owner, flag):
        p.unlink(missing_ok=True)
    (OUT / 'extra_idle_rollback.json').write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row, indent=2))
