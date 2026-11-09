import importlib.util
import json
import os
import tempfile
from pathlib import Path

P = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v15')
OUT = Path(os.environ['DEV_JOB_ARTIFACTS'])
spec = importlib.util.spec_from_file_location('extra_stage2b_fixtures', P / 'tests/fixtures_stage2b.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
rows = []


def stage2b(name, value):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d, w = g.build(root)
        w['arms']['patched']['rec']['pythonpath_given'] = value
        g.write(d, w)
        rc = g.S.final(root)
        score = json.loads((d / 'score.json').read_text())
    row = {'case': name, 'expected': 'STAGE 2 FAIL', 'actual': score['verdict'], 'exit': rc,
           'contract_ok': score['verdict'] == 'STAGE 2 FAIL' and rc == 1,
           'package_findings': [x[1] for x in score['findings'] if x[0] == 'package']}
    rows.append(row)
    print(json.dumps(row), flush=True)


stage2b('patched pythonpath_given is boolean false, not the overlay path', False)
stage2b('patched pythonpath_given is an empty string, not the overlay path', '')
(OUT / 'extra_scorers.json').write_text(json.dumps(rows, indent=2) + '\n')
print('SUMMARY', json.dumps({'cases': len(rows), 'contract_failures': [r['case'] for r in rows if not r['contract_ok']]}))
