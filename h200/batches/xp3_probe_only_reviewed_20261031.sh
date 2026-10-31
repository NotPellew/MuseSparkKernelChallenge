#!/usr/bin/env bash
# Exact reviewer invocation; only result parent relocated for batch fetch. No timing.
set -euo pipefail
python3 -B -I - <<'PY'
import datetime, hashlib, json, os, pathlib, signal, subprocess, sys, tempfile
root = pathlib.Path.cwd()
x = root / 'dev/research/h200_explore_2026-10-31/xp3_compression'
expected = '640eda2ee675151778fd60ceb99c7faa'

def check_pins():
    data = (x / 'MD5SUMS').read_bytes()
    if hashlib.md5(data).hexdigest() != expected:
        raise RuntimeError('XP3 manifest anchor mismatch')
    for line in data.decode().splitlines():
        want, name = line.split(maxsplit=1)
        p = (x / name).resolve()
        if hashlib.md5(p.read_bytes()).hexdigest() != want:
            raise RuntimeError('XP3 dependency mismatch: ' + name)

check_pins()
results = root / 'h200/results/xp3_probe_only_20261031_attempt1'
results.mkdir(parents=True, exist_ok=True)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out = pathlib.Path(tempfile.mkdtemp(prefix='xp3_probe_only_' + stamp + '_', dir=results))
(out / 'MD5SUMS.pinned').write_bytes((x / 'MD5SUMS').read_bytes())
(out / 'pins.before.txt').write_text(expected + ' all 18 entries MATCH\n')
print('XP3 PROBE-ONLY output:', out, flush=True)

def abort(sig, frame):
    raise SystemExit(128 + sig)
signal.signal(signal.SIGTERM, abort)
signal.signal(signal.SIGINT, abort)

def bounded(cmd, seconds, log):
    with (out / log).open('wb') as f:
        p = subprocess.Popen(cmd, cwd=root, start_new_session=True, stdout=f, stderr=subprocess.STDOUT,
                             env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        try:
            try:
                return p.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                return 124
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()

try:
    if bounded(['nvcc', '--version'], 10, 'nvcc_version.log') != 0:
        raise RuntimeError('compiler receipt failed')
    if 'V13.0.88' not in (out / 'nvcc_version.log').read_text():
        raise RuntimeError('expected CUDA compiler V13.0.88')
    if bounded(['nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv'],
               10, 'device_driver.csv') != 0:
        raise RuntimeError('device/driver identity receipt failed')
    cmd = ['nvcc', '-O3', '-std=c++17', '-gencode', 'arch=compute_90a,code=sm_90a',
           '--shared', '-Xcompiler', '-fPIC', '-ldl', '-o', str(out / 'xp3_vmm.so'), str(x / 'xp3_vmm.cu')]
    if bounded(cmd, 360, 'build_vmm.log') != 0:
        raise RuntimeError('helper build failed/timed out; stop, no retry')
    (out / 'helper_md5.txt').write_text(hashlib.md5((out / 'xp3_vmm.so').read_bytes()).hexdigest() + '\n')
    rc = bounded([sys.executable, '-B', '-I', str(x / 'xp3_run.py'), '--mode', 'probe',
                  '--so1', str(out / 'UNUSED_IN_PROBE_MODE'), '--so3', str(out / 'xp3_vmm.so'),
                  '--out', str(out)], 120, 'probe.log')
    (out / 'probe_exit.json').write_text(json.dumps({'raw_exit': rc, 'scope': 'PROBE_ONLY_MANUAL_ADJUDICATION'}))
    print('XP3 PROBE-ONLY raw_exit=', rc, '; inspect probe.json and probe.log; STOP is not automatically unsupported', flush=True)
    raise SystemExit(rc)
finally:
    check_pins()
    (out / 'pins.after.txt').write_text(expected + ' all 18 entries MATCH\n')
PY
