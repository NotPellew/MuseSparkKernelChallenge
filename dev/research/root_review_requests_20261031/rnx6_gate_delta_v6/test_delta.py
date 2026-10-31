"""Focused CPU-only regression checks; no source seal or release is modified."""
import ast
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
OLD = ROOT / 'dev/research/portable_jobs_2026-10-31/j1b_v5'
RESULTS = []


def record(name, ok, **facts):
    RESULTS.append(dict(name=name, passed=bool(ok), **facts))
    print(('PASS ' if ok else 'FAIL ') + name, flush=True)
    assert ok, facts


def wrapper(path, blocked, tag):
    with tempfile.TemporaryDirectory(dir=HERE / '.cache') as tmp:
        d = Path(tmp)
        job = d / 'job.sh'
        job.write_text('rm -- "$J1B_RUN_LOG"\nexit 0\n')
        env = dict(os.environ, J1B_RUN_JOB=str(job), J1B_RUN_LOG=str(d / 'job.log'),
                   J1B_RUN_DEADLINE_S='1', J1B_RUN_TAG=tag)
        rd = wr = None
        if blocked:
            rd, wr = os.pipe()
            os.set_blocking(wr, False)
            while True:
                try:
                    os.write(wr, b'x' * 4096)
                except BlockingIOError:
                    break
            os.set_blocking(wr, True)
        t0 = time.monotonic()
        p = subprocess.Popen([sys.executable, str(path)], env=env, stdout=wr if blocked else subprocess.PIPE,
                             stderr=subprocess.PIPE, start_new_session=True)
        try:
            if blocked:
                try:
                    p.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    pass
                return dict(rc=p.poll(), elapsed=time.monotonic()-t0, blocked=True)
            out, err = p.communicate(timeout=2)
            return dict(rc=p.returncode, elapsed=time.monotonic()-t0, stdout=out.decode(), stderr=err.decode())
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=2)
            if blocked:
                os.close(wr)
                os.close(rd)
            if p.stdout:
                p.stdout.close()
            p.stderr.close()


def decoder(path):
    tree = ast.parse(path.read_text())
    wanted = {'NonFiniteJSON', '_no_const', '_finite_float', 'loads_strict'}
    ns = dict(json=json, math=math)
    code = ast.Module(body=[n for n in tree.body if getattr(n, 'name', None) in wanted], type_ignores=[])
    exec(compile(code, str(path), 'exec'), ns)
    return ns['loads_strict']


def main():
    before = {name: hashlib.md5((OLD/name).read_bytes()).hexdigest()
              for name in ('j1b_run_v5.py', 'gate_v5.py')}
    old = wrapper(OLD/'j1b_run_v5.py', True, 'J3')
    new = wrapper(HERE/'j1b_run_v5.py', True, 'J3')
    record('old exception blocks on full stdout', old['rc'] is None, **old)
    record('new exception exits invalid despite full stdout', new['rc'] == 3 and new['elapsed'] < 1.5, **new)
    free = wrapper(HERE/'j1b_run_v5.py', False, 'J3')
    record('new exception diagnostic preserves actual J3 tag', free['rc'] == 3 and
           'J3 RUN VERDICT INVALID wrapper exception FileNotFoundError' in free['stdout'], **free)
    loads = decoder(HERE/'gate_v5.py')
    for token in ('NaN', 'Infinity', '-Infinity', '1e999', '-1e999'):
        for text in (token, '{"records":[{"t":'+token+'}]}'):
            try:
                loads(text)
            except ValueError:
                continue
            raise AssertionError('nonfinite accepted: '+text)
    record('all literal and overflow nonfinites rejected at decoder', True, cases=10)
    record('finite boundary retains ordinary JSON semantics',
           loads('{"t":1e308,"negative":-1e-300,"n":17}') == dict(t=1e308, negative=-1e-300, n=17))

    # Execute actual gate CLIs against the reviewer's known positive CPU fixtures.
    sys.path.insert(0, str(ROOT/'problems/decode_layer/stack/stack10r'))
    import test_stack10r6_cpu as A
    for mode in ('warm', 'cold'):
        r = A.Run6(A.NEW, mode)
        try:
            for version, token, expected in (('old','1e999',0), ('new','123.0',0),
                                              ('new','NaN',3), ('new','1e999',3), ('new','-1e999',3)):
                r.S = dict(A.NEW, gate=str(HERE/'gate_v5.py')) if version == 'new' else A.NEW
                def edit(_):
                    p = Path(r.hc)
                    p.write_text(p.read_text().replace('"what": "ninja.build"',
                                 '"t": '+token+', "what": "ninja.build"'))
                rc, line, err = A.cli(r, r.production(), edit)
                record(f'{mode} actual {version} gate hook {token}', rc == expected,
                       rc=rc, expected=expected, line=line, stderr=err)
        finally:
            r.close()
    record('CUDA remains uninitialized', not A.torch.cuda.is_initialized())
    record('sealed old source unchanged', before == {n: hashlib.md5((OLD/n).read_bytes()).hexdigest() for n in before})
    (HERE/'results.json').write_text(json.dumps(RESULTS, indent=2)+'\n')


if __name__ == '__main__':
    main()
