import json,pathlib,collections,hashlib
R=pathlib.Path.cwd();S=R/'dev/research/root_review_requests_20261101/batch0796_0811_adjudication_sol_scratch';W=R/'h200/results/testfirst_execute_now_20261101T0334Z_jobs';load=lambda p:json.loads(p.read_text());out={};errors=[]
def ck(v,msg):
 if not v:errors.append(msg)
for typ in ['warm','cold']:
 pp=W/('rnx6-'+typ+'-v7_packet');data={}
 for arm in ['rnx6w','rnx6']:
  p=pp/arm;d=load(p/'j1b_info.json');r=d['receipt_post'];rows=[json.loads(s) for s in (p/'results.jsonl').read_text().splitlines()];keys={(x['case'],x['seed'],x['mode']) for x in rows};ck(len(rows)==len(keys)==72 and all(x['status']=='PASS' for x in rows),typ+arm+' checks');ck({x['seed'] for x in rows}=={1,2,3} and {x['mode'] for x in rows}=={'eager','graph'},'rnx coverage');ck(not r['live_threads'] and not r['step_errors'] and not r['builds_err'] and not r['builds_late'] and r['within_budget'] and r['sgl_jit']==typ,'rnx prepare');gate=p/('gate.log' if typ=='warm' else 'j3_gate.log');ck(('J1B GATE RESULT PASS' if typ=='warm' else 'J3 RESULT PASS') in gate.read_text(),'rnx gate');ck(r['qualifying']==(arm=='rnx6w'),'rnx qualify');ck(r['path_class']==('normal_wgs' if arm=='rnx6w' else 'diagnostic_multi'),'rnx path');data[arm]={'rows':len(rows),'prepare_s':d['prepare_full_s'],'path_class':r['path_class'],'layouts':r['layouts_held'],'qualifying':r['qualifying'],'modes':dict(collections.Counter(x['mode'] for x in rows))}
 out['RNX_'+typ]=data
for i,count in [(1,5),(2,5),(3,4),(4,5)]:
 p=W/f'moe-m{i}-contact-v2_packet';d=load(p/'check.json');warm=load(p/'warm.json');cl=load(p/'closure.json');ck(cl['cases']==len(d['rows'])==count,'M'+str(i)+' count');ck(d['verdict']=='PASS_FIRST_CONTACT_ONLY' and cl['verdict']==d['verdict'],'MoE final');ph=collections.Counter();maxerr=0
 for r in d['rows']:
  ck(r['queued_replays_per_arm']==8 and set(r['checks'])=={'capture','direct','last_queued_replay'},'MoE phase')
  for phase,arms in r['checks'].items():
   for a,check in arms.items():ck(check['check_pass'] and check['finite'],'MoE numeric');ph[phase]+=1;maxerr=max(maxerr,check['rel_l2_vs_ref'])
 out['M'+str(i)]={'cases':[(r['bs'],r['kind'],r['lo']) for r in d['rows']],'check_counts':dict(ph),'max_ref_l2':maxerr,'warm_verdict':warm['verdict'],'check_verdict':d['verdict']}
for i,variant in [('A','sliding'),('C','ready')]:
 p=W/f'attention-{i}-numeric-v3_packet';d={}
 for arm in ['control',variant]:
  stress=load(p/(arm+'_stress.json'));warm=load(p/(arm+'_warm.json'));ck(stress['queued_replays']==2000 and stress['synced_banks']==4 and stress['worst_relative_l2']<stress['screen']==0.01 and warm['reference_ok'],'att numeric');d[arm]={'stress':stress,'warm':warm}
 out['attention_'+i]=d
p=W/'bf16-i4-recipe-v4_packet';contacts={}
for f in p.glob('contact_fresh_*.json'):
 d=load(f);ck(d['ok'] and d['finite'] and d['launch_rc']==0 and not d['fallback'] and d['feed']==0 and d['poisoned'],'I4 contact');contacts[f.name]={k:d[k] for k in ['ok','message','seed','shape']}
res=load(p/'contact_resources.json');pr=load(p/'contact_prepared.json');ck(res['both_arm_prepare_guard'] and res['resources']['full_attribute_rc']==res['resources']['feed_attribute_rc']==0 and res['resources']['full_active_blocks']==res['resources']['feed_active_blocks']==1 and pr['prepare_rc']==0 and pr['roundtrip_exact'],'I4 resources');final=load(p/'final.json');ck(final['verdict']=='CONTACT_PASS' and load(p/'compiler_result.json')['compiler_invocations']==1 and load(p/'compiler_result.json')['compiler_rc']==0,'I4 final');ck(hashlib.sha256((p/'i4.so').read_bytes()).hexdigest()==res['provenance']['library_sha256'],'I4 binary');out['I4']={'contacts':contacts,'resource':res['resources'],'fixture':pr['fixture_kind'],'roundtrip':pr['roundtrip_elements'],'final_verdict':final['verdict']}
p=W/'kpip-v24_packet';job=load(p/'job_status.json');v=load(p/'verdict.json');ck(job['state']=='done' and not job['aborted'] and all(x['rc']==0 and not x['timed_out'] for x in job['steps']) and not job['final_kill'],'KPIP terminal');arms={}
for f in p.glob('*.manifest.json'):
 d=load(f);arms[f.name]={k:d.get(k) for k in ['status','label','launches','shapes','correctness','receipt_diag','receipt_diff']};ck(d['status']=='done','KPIP collection')
out['KPIP']={'steps':len(job['steps']),'verdict_keys':list(v),'verdict':{k:x for k,x in v.items() if k not in ['cells','diagnostics']},'arms':arms}
p=W/'x2-attribution-v4_packet';facts=[json.loads(s) for s in (p/'warmup.facts.jsonl').read_text().splitlines()];r=load(p/'result.json');ck(len(facts)==26 and [x['seq'] for x in facts]==list(range(1,27)),'X2 facts');ck(hashlib.sha256((p/'warmup.facts.jsonl').read_bytes()).hexdigest()==r['facts'][0]['sha256']==r['facts'][0]['receipt_sha256'],'X2 hash');ck(r['status']=='FAIL' and r['failing']['relative_l2']==0.0012473991373553872 and r['failing']['comparator']=='full_component' and r['failing']['phase']=='fresh_replay' and r['failing']['arm']=='A','X2 gate');out['X2']={'facts':len(facts),'official':[(x['seq'],x['phase'],x['ok']) for x in facts if x['kind']=='official'],'arm_kinds':[(x['seq'],x.get('arm'),x['kind'],x.get('phase')) for x in facts],'failing':r['failing']};out['errors']=errors
(S/'scientific_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
