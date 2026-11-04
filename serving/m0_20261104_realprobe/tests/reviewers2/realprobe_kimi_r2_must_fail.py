import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

FIX = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/tests/fixtures_cpu.py')
spec = importlib.util.spec_from_file_location('rp_r2_fixtures', FIX)
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)
DIRS = {'q1': '02_q1', 'q2': '04_q2', 'q3': '03_q3', 'q4': '05_q4', 'q5build': '01_q5build'}
results = []


def run(name, fn, expect_zero=False):
    root = Path(tempfile.mkdtemp(prefix='rp_kimi_r2_'))
    try:
        fx.complete_tree(root)
        if fn:
            fn(root)
        rc, s = fx.summarize(root)
        ok = (rc == 0) if expect_zero else (rc != 0)
        results.append((name, ok, rc))
        why = (s['blockers'] + s['invalid'] + s['stop_tell_t3'] + s['incomplete'])[:1]
        print(('OK  ' if ok else 'FAIL-OPEN ') + name + f': rc={rc}; {why}', flush=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def mutate(root, stage, fn):
    fx.mutate(root, DIRS[stage], stage, fn)


run('complete control passes', None, expect_zero=True)
run('Q1 producer INCOMPLETE contradicts 32 clean FAST items', lambda d: mutate(d, 'q1', lambda r: r.update(verdict='INCOMPLETE')))
run('Q2 producer INCOMPLETE contradicts 60 clean measured layers', lambda d: mutate(d, 'q2', lambda r: r.update(verdict='INCOMPLETE')))
run('Q3 producer INCOMPLETE contradicts 32 clean FAST ranks', lambda d: mutate(d, 'q3', lambda r: r.update(verdict='INCOMPLETE')))
run('Q4 wrong-variant row accepted as M0d evidence', lambda d: mutate(d, 'q4', lambda r: r['cases'][0].update(variant='m0c')))
run('Q5 producer build_failure_ranks contradicts all clean ranks', lambda d: mutate(d, 'q5build', lambda r: r.update(build_failure_ranks=[0])))
run('Q1 define pair is not the exact frozen pair', lambda d: mutate(d, 'q1', lambda r: r['items'][0]['defines'][0].append('-DOKC_NW=32')))
run('Q5 define pair is not the exact frozen pair', lambda d: mutate(d, 'q5build', lambda r: r['ranks'][0]['defines'][0].append('-DOKC_NW=32')))
run('Q3 route-density evidence absent from every per-rank case', lambda d: mutate(d, 'q3', lambda r: [c.pop('local_routes', None) for i in r['items'] for c in i['cases']]))
run('Q5 forward has a wrong shape', lambda d: mutate(d, 'q5build', lambda r: r['ranks'][0]['forwards'][0].update(shape=[999, 999])))
run('Q1 forward has a wrong shape', lambda d: mutate(d, 'q1', lambda r: r['items'][0]['forwards'][0].update(shape=[999, 999])))
run('Q3 eight-rank sum lacks its rank inventory', lambda d: mutate(d, 'q3', lambda r: [c.pop('ranks', None) for c in r['layer_sums']]))

bad = [x for x in results if not x[1]]
print(f'NEW_MUST_FAIL {len(results) - len(bad)}/{len(results)} behaved as required; {len(bad)} fail-open', flush=True)
raise SystemExit(1 if bad else 0)
