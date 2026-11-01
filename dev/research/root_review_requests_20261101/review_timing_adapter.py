"""Root's focused stdlib-only independent adapter proof; no runtime imports."""
import ast
import hashlib
import json
from pathlib import Path
import datetime

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / 'h200/batches/testfirst_timing_adapter_20261101'
checks = []
def need(value, name):
    if not value:
        raise AssertionError(name)
    checks.append(name)
def digest(path, alg='sha256'):
    return hashlib.new(alg, path.read_bytes()).hexdigest()
need(digest(D/'ARTIFACTS.sha256') == '0444ca0c9900720ff379f28e75a08acf0d39e0848043ca90ff1c9c94ef97e186', 'exact author envelope')
for line in (D/'ARTIFACTS.sha256').read_text().splitlines():
    seal, name = line.split(maxsplit=1)
    target = D/name.lstrip('*')
    if not target.is_file():
        target = ROOT/name.lstrip('*')
    need(digest(target) == seal, 'envelope '+name)
oldg = (ROOT/'h200/batches/testfirst_host_queued_20261031.py').read_text()
newg = (D/'testfirst_host_queued_timing_v1.py').read_text()
need(newg == oldg.replace("('raw-counters','correctness')", "('raw-counters','correctness','timing')"), 'guard exact one-literal delta')
oldw = (ROOT/'h200/batches/testfirst_window_20261031.py').read_text()
neww = (D/'testfirst_window_timing_v1.py').read_text()
expected = oldw.replace('h200/batches/testfirst_host_queued_20261031.py', 'h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py').replace('8a04fe0727caa19d857c405183491f44','59cd12fcdd471baaa0df4ae087055e21')
need(neww == expected, 'window exact guard path/pin delta')
predicates = [n.test for n in ast.walk(ast.parse(newg)) if isinstance(n, ast.Assert) and "CFG['purpose']" in ast.unparse(n.test)]
need(len(predicates) == 1, 'one purpose predicate')
predicate = compile(ast.Expression(predicates[0]), '<predicate>', 'eval')
for purpose in ('timing','correctness','raw-counters'):
    need(eval(predicate, {'CFG': {'purpose': purpose}}), 'accept '+purpose)
for purpose in ('submit','unknown','',None,0):
    need(not eval(predicate, {'CFG': {'purpose': purpose}}), 'reject '+repr(purpose))
plan = json.loads((D/'pending_plan.json').read_text())
B = ROOT/'dev/research/problem_owners_2026-10-31/bf16'
stage = json.loads((B/'graph_timing_release_v1/STAGING_FILES.json').read_text())
commands = json.loads((B/'graph_timing_release_v1/COMMANDS.json').read_text())
need(len(plan['jobs']) == 2 and plan['sum_hard_caps_s'] == 5040, 'two declared caps')
allowed = set()
for job, key in zip(plan['jobs'], ('I1','I2')):
    need(job['purpose'] == 'timing' and job['limit_s'] == 2520, key+' timing purpose/cap')
    need(digest(ROOT/job['manifest'],'md5') == job['manifest_md5'], key+' manifest')
    records = job['sync_files']
    need(len(records) == len({r['path'] for r in records}), key+' no duplicate staging')
    need({r['path']:r['sha256'] for r in records} == stage[key]['files'], key+' exact selected staging')
    for row in records:
        need(digest(ROOT/row['path']) == row['sha256'], key+' staging '+row['path'])
        allowed.add(row['path'])
    need(not (ROOT/job['out']).exists(), key+' fresh output absent')
    need(not (B/'graph_timing_v1'/key/'ONCE.json').exists(), key+' claim absent')
    # Compare every command token with the independent release authority.
    authority = commands[key]
    argv = authority['argv'] if isinstance(authority,dict) else authority
    need(job['argv'] == argv, key+' exact release argv')
intake = json.loads((D/'sync_intake.json').read_text())
need(intake['status'] == 'SOURCE_PINS_MATCH' and not intake['mismatches_or_missing'], 'intake clear')
need(intake['plan_sha256'] == digest(D/'pending_plan.json'), 'intake exact plan')
need(intake['sync_list_sha256'] == digest(D/'sync_files.txt'), 'intake exact list')
rows = intake['files_sha256']
need(isinstance(rows,list) and len(rows) == len({x['path'] for x in rows}), 'schema2 unique records')
need(set((D/'sync_files.txt').read_text().splitlines()) == {x['path'] for x in rows}, 'list/inventory exact set')
for row in rows:
    need(digest(ROOT/row['path']) == row['sha256'], 'inventory '+row['path'])
    if row['path'].startswith('h200/results/'):
        need(row['path'] in allowed, 'selected results only '+row['path'])
need(digest(ROOT/'h200/batches/testfirst_followup2_20261101.json') == 'd49075dc787bb8f14f4a6247cb81b3733b472b53cf90dd5b5113e2e3e62073fc', 'existing13 unchanged')
out = {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'FOCUSED_ROOT_CLEAR','checks':checks,'check_count':len(checks),'envelope_sha256':digest(D/'ARTIFACTS.sha256'),'scope':'Adapter/source staging only. Existing independent Grok report supplies packet review. No execution/performance/serving result.'}
(Path(__file__).with_suffix('.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:out[k] for k in ('status','check_count','envelope_sha256')}))
