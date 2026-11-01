import hashlib, json, pathlib
S=pathlib.Path(__file__).resolve().parent
report=S.parent/'rnx7_kpip24_review_sol.md'
before=json.loads((S/'closure_before.json').read_text())
after=json.loads((S/'closure_after.json').read_text())
assert before['files']==after['files'] and not before['errors'] and not after['errors']
for rel,info in after['files'].items():
 data=pathlib.Path(rel).read_bytes()
 assert hashlib.md5(data).hexdigest()==info['md5'],rel
 assert hashlib.sha256(data).hexdigest()==info['sha256'],rel
checks=json.loads((S/'independent_results.json').read_text())
entries=json.loads((S/'entry_guard_results.json').read_text())
assert len(checks)==41 and len(entries)==4 and all(x['pass'] for x in checks+entries)
assert 'PREWARM_CPU PASS 9 cases' in (S/'kpip_supplied_cpu9.log').read_text()
assert not (S/'REPORT_INITIAL_SEAL.json').exists()
data=report.read_bytes()
seal={'report':str(report.relative_to(pathlib.Path.cwd())), 'md5':hashlib.md5(data).hexdigest(),
 'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),
 'independent_checks':45,'supplied_fake_cases':9,'closure_files':len(after['files']),
 'closure_final_recheck':'PASS','peer_comparison_before_seal':False,
 'verdicts':{'WARM':'CLEAR','COLD':'CLEAR','KPIP':'CLEAR'}}
with (S/'REPORT_INITIAL_SEAL.json').open('x') as f: json.dump(seal,f,indent=2); f.write('\n')
items=[report]+sorted(p for p in S.iterdir() if p.is_file() and p.name not in ('EVIDENCE.sha256',))
with (S/'EVIDENCE.sha256').open('x') as f:
 for p in items: f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(pathlib.Path.cwd()))+'\n')
print(json.dumps(seal,indent=2))
