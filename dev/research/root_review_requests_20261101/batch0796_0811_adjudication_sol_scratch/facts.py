import pathlib,json
W=pathlib.Path('h200/results/testfirst_execute_now_20261101T0334Z_jobs');load=lambda p:json.loads(p.read_text())
def diff(a,b,path=''):
 if type(a)!=type(b):return [(path,'type',type(a).__name__,type(b).__name__)]
 if isinstance(a,dict):return [v for k in a.keys()|b.keys() for v in (diff(a.get(k),b.get(k),path+'/'+str(k)))]
 if isinstance(a,list):return [] if a==b else [(path,'list',str(a)[:300],str(b)[:300])]
 return [] if a==b else [(path,a,b)]
for n in ['rplace','smallt']:
 d=load(W/(n+'-contact-v2_packet')/'warmup.json');print(n,'keys',list(d));print('status',d['status'],d.get('error'));rs=d.get('rows',[]);print('cells',[(r.get('shape'),r.get('arm'),list(r.get('phases',{}))) for r in rs])
 for k in ['input_fp','fresh_fp','local_start_fp']:
  print(k,'diffs',diff(rs[0].get(k),rs[1].get(k)))
 for r in rs:print(r['arm'],'numeric',[(k,v['official']['ok']) for k,v in r['phases'].items()])
p=W/'x2-attribution-v4_packet'
for line in (p/'warmup.facts.jsonl').read_text().splitlines():
 d=json.loads(line);print('X2',json.dumps(d))
p=W/'bf16-i4-recipe-v4_packet'
for name in ['contact_resources.json','contact_prepared.json']:
 d=load(p/name);print(name,{k:v for k,v in d.items() if k not in ['allocations','compiler_evidence','source']})
