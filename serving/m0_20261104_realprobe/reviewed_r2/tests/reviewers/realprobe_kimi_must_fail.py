import contextlib
import importlib.util
import io
import json
import shutil
import tempfile
from pathlib import Path

REPO = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
FIX = REPO / 'serving/m0_20261104_realprobe/tests/fixtures_cpu.py'
spec = importlib.util.spec_from_file_location('rp_existing_fixtures', FIX)
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)
rs = fx.rp_summary
results = []


def fresh():
    root = Path(tempfile.mkdtemp(prefix='rp_kimi_review_'))
    fx.clean_tree(root)
    return root


def run(name, mutate, expected, allow=(1, 3, 4)):
    root = fresh()
    mutate(root)
    with contextlib.redirect_stdout(io.StringIO()):
        rc = rs.main(['--results', str(root)])
    summary = json.loads((root / 'SUMMARY.json').read_text())
    closed = rc in allow if expected == 'nonzero' else rc == 0
    results.append((name, closed, rc, summary['blockers'][:1], summary['incomplete'][:1], summary['reports'][:1]))
    print(('OK  ' if closed else 'FAIL-OPEN ') + name + f': rc={rc}; blockers={summary["blockers"][:1]}; '
          f'incomplete={summary["incomplete"][:1]}; reports={summary["reports"][:1]}', flush=True)


def mutate_json(root, d, name, fn):
    p = root / d / f'run/stage_{name}.json'
    rec = json.loads(p.read_text())
    fn(rec)
    p.write_text(json.dumps(rec))


def stock_crash(root):
    (root / '01b_stockwarm/exitcode').write_text('4\n')
    mutate_json(root, '01b_stockwarm', 'stockwarm', lambda r: r.update(verdict='CRASH', error='torch.OutOfMemoryError: CUDA out of memory'))


def stock_missing(root):
    shutil.rmtree(root / '01b_stockwarm')


def q3_empty_rank(root):
    mutate_json(root, '03_q3', 'q3', lambda r: r['items'][0].update(cases=[]))


def q3_no_sums(root):
    mutate_json(root, '03_q3', 'q3', lambda r: r.update(layer_sums=[]))


def q1_missing_measurements(root):
    def change(r):
        r['items'][0].pop('replay', None)
        r['items'][0]['forwards'] = []
    mutate_json(root, '02_q1', 'q1', change)


def early_illegal(root):
    p = root / '05_q4/q4.log'
    p.write_text('RuntimeError: CUDA error: an illegal memory access was encountered\n' + 'x' * 400_001)


def item_oom(d, name, key):
    def change(root):
        mutate_json(root, d, name, lambda r: r['items'][0].update({key: 'ERROR', 'error': 'torch.OutOfMemoryError: CUDA out of memory'}))
    return change


def q4_oom(root):
    (root / '05_q4/exitcode').write_text('4\n')
    mutate_json(root, '05_q4', 'q4', lambda r: r.update(verdict='CRASH', error='torch.OutOfMemoryError: CUDA out of memory'))


def q5_oom(root):
    def change(r):
        r['ranks'][0].update(rc=4, verdict='CRASH', error='torch.OutOfMemoryError: CUDA out of memory')
    mutate_json(root, '01_q5build', 'q5build', change)


def q1_fallback(root):
    mutate_json(root, '02_q1', 'q1', lambda r: r['items'][0].update(path='FALLBACK', reason='stock Marlin (self-test)'))


def q3_fallback(root):
    mutate_json(root, '03_q3', 'q3', lambda r: r['items'][0].update(status='FALLBACK', prepare_log=['stock Marlin (self-test)']))


def q3_cap_compute(root):
    (root / '03_q3/exitcode').write_text('124\n')
    (root / '03_q3/run/progress.txt').write_text('gpu:q3:L59.r0\n')


def q1_cap_wait(root):
    (root / '02_q1/exitcode').write_text('124\n')
    (root / '02_q1/run/progress.txt').write_text('wait:L59.r0\n')


def q4_partial(root):
    mutate_json(root, '05_q4', 'q4', lambda r: r.update(numerics_verdict='FAIL', numerics_why=['10 of 322 expected m0d cases missing'], soak_complete=False))


def fetch_budget(root):
    (root / 'fetch/FETCH_ABORT.json').write_text(json.dumps({'kind': 'budget', 'error': 'cap exceeded'}))


def q5_all_stock(root):
    def change(r):
        for rank in r['ranks']:
            rank.update(verdict='NOT FAST', path='FALLBACK', reason='post_expert_norm gain refused')
        r['verdict'] = 'FAIL'
        r['build_failure_ranks'] = []
    mutate_json(root, '01_q5build', 'q5build', change)


run('must-not-pass: stockwarm OOM/crash', stock_crash, 'nonzero')
run('must-not-pass: stockwarm stage absent', stock_missing, 'nonzero')
run('must-not-pass: FAST Q3 rank has zero case rows', q3_empty_rank, 'nonzero')
run('must-not-pass: all 8-rank Q3 sums absent', q3_no_sums, 'nonzero')
run('must-not-pass: FAST Q1 item has no replay or forward rows', q1_missing_measurements, 'nonzero')
run('must-not-pass: illegal access before the last 400000 log chars', early_illegal, 'nonzero')
run('must-block: Q1 CUDA OOM item', item_oom('02_q1', 'q1', 'path'), 'nonzero')
run('must-block: Q3 CUDA OOM item', item_oom('03_q3', 'q3', 'status'), 'nonzero')
run('must-block: Q4 CUDA OOM stage', q4_oom, 'nonzero')
run('must-block: Q5 CUDA OOM rank', q5_oom, 'nonzero')
run('must-block: real-layer stock fallback', q1_fallback, 'nonzero')
run('must-block: Q3 silently took stock', q3_fallback, 'nonzero')
run('must-block: Q3 stage cap while computing', q3_cap_compute, 'nonzero')
run('must-not-pass: Q1 stage cap while waiting', q1_cap_wait, 'nonzero')
run('must-not-pass: partial Q4 sweep', q4_partial, 'nonzero')
run('must-not-pass: fetch byte-cap abort', fetch_budget, 'nonzero')
run('documented report-only: every Q5 synthetic rank stock', q5_all_stock, 'zero')

bad = [r for r in results if not r[1]]
print(f'REVIEW_FIXTURES {len(results) - len(bad)}/{len(results)} behaved as required; {len(bad)} fail-open', flush=True)
