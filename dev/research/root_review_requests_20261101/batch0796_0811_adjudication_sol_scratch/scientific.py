import pathlib,json,collections
W=pathlib.Path('h200/results/testfirst_execute_now_20261101T0334Z_jobs');load=lambda p:json.loads(p.read_text())
for name in ['rnx6-warm-v7','rnx6-cold-v7']:
 for a in ['rnx6w','rnx6']:
  p=W/(name+'_packet')/a;d=load(p/'j1b_info.json');rows=[json.loads(s) for s in (p/'results.jsonl').read_text().splitlines()];rec=d['receipt_post']
  print(name,a,'rows',len(rows),'example',rows[0], 'prepare_s',d['prepare_full_s'],'receipt', {k:rec.get(k) for k in ['qualifying','qualifying_why','layouts_held','path_class','within_budget','live_threads','failed_why','sgl_jit','bfp_disabled','step_errors']});print('gate', (p/'gate.log').read_text() if (p/'gate.log').exists() else str(list(p.glob('*gate*')))[-2500:]);print('cold',[(k,v) for k,v in d.items() if 'cache' in k or 'uuid' in k]);
for i in range(1,5):
 p=W/f'moe-m{i}-contact-v2_packet';d=load(p/'check.json');print('MOE',i,'keys',d.keys());print('closure',load(p/'closure.json'))
 print('rows',len(d['rows']),[(r['bs'],r['kind'],r['lo'],r['queued_replays_per_arm'],r['checks']) for r in d['rows']]);print('extras',{k:v for k,v in d.items() if k!='rows'})
for idea in ['A','C']:
 p=W/f'attention-{idea}-numeric-v3_packet'
 for f in sorted(p.glob('*.json')):
  print(idea,f.name,json.dumps(load(f))[:10000])
p=W/'bf16-i4-recipe-v4_packet'
for f in sorted(p.glob('contact*.json')):print('I4',f.name,json.dumps(load(f))[:6500])
p=W/'kpip-v24_packet'
for f in ['job_status.json','B_L5wF.manifest.json','verdict.json']:
 d=load(p/f);print('KPIP',f,json.dumps({k:v for k,v in d.items() if k!='cells'})[:6000])
for name in ['rplace-contact-v2','smallt-contact-v2']:
 print(name,json.dumps(load(W/(name+'_packet')/'warmup.json'))[:18000])
p=W/'prefill-i0-build-v3_packet';print('I0',load(p/'VERDICT.json'));print('I0 files',[(str(f.relative_to(p)),f.stat().st_size) for f in p.rglob('*') if f.is_file() and f.suffix not in ['.so','.o']][:70])
