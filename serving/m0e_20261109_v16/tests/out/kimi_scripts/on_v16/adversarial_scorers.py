import copy
import importlib.util
import json
import os
import tempfile
from pathlib import Path

REPO = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
P = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v16')
OUT = Path(os.environ['DEV_JOB_ARTIFACTS'])
rows = []

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

f = load('kimi_s3_fixtures', P / 'tests/fixtures_scorer.py')
g = load('kimi_s2_fixtures', P / 'tests/fixtures_stage2b.py')

def record(row):
    rows.append(row)
    print(json.dumps(row, sort_keys=True), flush=True)

def s3(name, want, mutate=None, **kw):
    w, a, b = f.warm_record(), f.part_a_items(), f.part_b_items()
    if mutate:
        mutate(w, a, b)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        f.write(d, w, a, b, **kw)
        rc = f.S.final(d)
        summary = json.loads((d / 'summary.json').read_text())
    got = summary['verdict']
    record({'suite': 'stage3', 'case': name, 'expected': want, 'actual': got, 'exit': rc,
            'contract_ok': got == want and rc == f.S.CODES[want],
            'findings': summary['findings'][:8]})

s3('complete explicit-null control', 'PASS')
s3('absent expert_swap value, valid witness remains', 'INVALID',
   lambda w, a, b: b[f.B[8]]['mixed'].pop('expert_swap'))
s3('explicit null expert_swap with same valid witness', 'PASS')
s3('boolean unselected excess is not a finite statistic', 'INVALID',
   lambda w, a, b: f.defect(b[f.B[9]], 'Q-expert', 'main').update(excess=True))
s3('infinite unselected bias is not finite', 'INVALID',
   lambda w, a, b: f.defect(b[f.B[9]], 'K-scale16', 't32').update(bias=float('inf')))   # v14: the 32-row calls (v12: 'small'; v13: 'main')
s3('negative zero mixed clean is a nonnegative zero control', 'PASS',
   lambda w, a, b: b[f.B[9]]['mixed'].update(clean=-0.0))
s3('empty defect list on one held-out item', 'INCOMPLETE',
   lambda w, a, b: b[f.B[10]].update(defects=[]))
s3('duplicate defect record', 'INVALID',
   lambda w, a, b: b[f.B[10]]['defects'].append(copy.deepcopy(b[f.B[10]]['defects'][0])))
s3('items_done field absent', 'INCOMPLETE', b_stage={'items_done': '__DROP__'})

def s2(name, want, mutate=None):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d, w = g.build(root)
        if mutate:
            mutate(w, d)
        g.write(d, w)
        rc = g.S.final(root)
        score = json.loads((d / 'score.json').read_text())
    got = score['verdict']
    record({'suite': 'stage2b', 'case': name, 'expected': want, 'actual': got, 'exit': rc,
            'contract_ok': got == want and rc == (0 if want == 'STAGE 2 PASS' else 1),
            'package_findings': [x[1] for x in score['findings'] if x[0] == 'package'],
            'log_findings': [x[1] for x in score['findings'] if x[0] == 'log'],
            'agreement_status': score['agreement_status']})

s2('complete real-shaped control', 'STAGE 2 PASS')
s2('stock scheduler pythonpath field absent (not an explicit null)', 'STAGE 2 FAIL',
   lambda w, d: g.proc(w, 'stock_b', 'sglang::scheduler').pop('pythonpath'))
s2('patched scheduler pythonpath field absent (not the required recorded None)', 'STAGE 2 FAIL',
   lambda w, d: g.proc(w, 'patched', 'sglang::scheduler').pop('pythonpath'))

def other_so(w, d):
    tc = next(iter(g.SO))
    other = 'srt/rust_extensions/_server.cpython-312-x86_64-linux-gnu.so'
    digest = '2' * 32
    w['overlay']['so_image'][other] = digest
    w['overlay']['so_overlay'][other] = digest
    q = g.proc(w, 'patched', 'sglang::scheduler')
    q['mapped'] = [f'{g.OVL}/{other}' if m == f'{g.OVL}/{tc}' else m for m in q['mapped']]
    w['arms']['patched']['rec']['proof']['mapped_package_files'] = [{'path': f'{g.OVL}/{other}', 'md5': digest}]

s2('scheduler maps another bundled .so but no TreeCore .so', 'STAGE 2 FAIL', other_so)

def stock_log(w, d):
    w['arms']['patched']['log'] = '\n'.join(
        ln for ln in w['arms']['patched']['log'].splitlines() if '[fast-moe]' not in ln) + '\n'

s2('genuine stock log with the otherwise valid overlay TreeCore proof', 'STAGE 2 FAIL', stock_log)

def other_so_and_stock_log(w, d):
    other_so(w, d)
    stock_log(w, d)

s2('other bundled .so plus genuine stock log: condition 3 backstop', 'STAGE 2 FAIL', other_so_and_stock_log)

(OUT / 'adversarial_scorers.json').write_text(json.dumps(rows, indent=2) + '\n')
print('SUMMARY', json.dumps({'cases': len(rows), 'contract_failures': [r['case'] for r in rows if not r['contract_ok']]}))
