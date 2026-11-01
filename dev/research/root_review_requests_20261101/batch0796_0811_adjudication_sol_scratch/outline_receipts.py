import json,pathlib
R=pathlib.Path('h200/results/testfirst_execute_now_20261101T0334Z_jobs')
for p in sorted(R.glob('*_packet')):
 print('\nPACKET',p.name)
 print('top:',', '.join(x.name for x in sorted(p.iterdir())))
 for name in ['final.json','summary.json','verdict.json','receipt.json','analysis.json','result.json','supervisor.json']:
  q=p/name
  if q.exists():
   d=json.loads(q.read_text()); print(name,json.dumps(d)[:4500])
