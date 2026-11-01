import json,pathlib
R=pathlib.Path.cwd();W=R/'h200/results/testfirst_execute_now_20261101T0334Z_jobs';S=pathlib.Path(__file__).parent
plan=json.loads((R/'h200/batches/testfirst_followup2_sixteen_20261101.json').read_text());diffs=[]
for j in plan['jobs']:
 c=json.loads((W/(j['label']+'.json')).read_text())
 for key,v in j.items():
  if c.get(key)!=v:diffs.append({'label':j['label'],'key':key,'plan':v,'actual':c.get(key)})
(S/'config_compare.json').write_text(json.dumps(diffs,indent=2));print(json.dumps(diffs,indent=2))
