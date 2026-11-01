import pathlib,json,csv,os
S=pathlib.Path(__file__).parent;R=pathlib.Path.cwd();C=R/'h200/results/testfirst_execute_now_20261101T0334Z_control';W=R/'h200/results/testfirst_execute_now_20261101T0334Z_jobs';load=lambda p:json.loads(p.read_text());proof={}
cg=pathlib.Path('/sys/fs/cgroup')/pathlib.Path(pathlib.Path('/proc/self/cgroup').read_text().strip().split('::',1)[1]).relative_to('/')
proof['review_execution']={'cgroup':str(cg),'memory_max':(cg/'memory.max').read_text().strip(),'swap_max':(cg/'memory.swap.max').read_text().strip(),'env':{k:os.environ.get(k) for k in ['OKC_MEM','OKC_NOLOCK','OKC_SKIP_STALE_LOCK_CLEANUP','MAX_JOBS','TMPDIR']}}
assert proof['review_execution']['memory_max']=='1073741824' and proof['review_execution']['swap_max']=='0'
for name in ['audit.json','trace_audit.json','scientific_audit.json']:assert load(S/name)['errors']==[]
b=load(W/'BATCH_DONE.json');assert len(b['rows'])==16 and len({x['host_receipt']['queue_id'] for x in b['rows']})==16 and all(float(x['price']['usd_per_gpu_h'])<2 for x in b['rows'])
k=load(W/'kpip-v24_packet/job_status.json');assert all(x['state']=='COLLECTED' for x in k['arms'].values()) and k['p4']['meaning']=='VALID' and k['analyzer']['rc']==0
assert (R/'h200/HOLD_START').exists() and load(C/'STOP_CONFIRMED.json')['state']=='STOPPED' and not load(C/'ACTIVE_OPERATIONAL_OWNER.json')['active'];proof['closure']={'HOLD_START':True,'STOP_CONFIRMED':load(C/'STOP_CONFIRMED.json'),'fuse_readback':(C/'fuse_disarm_readback.log').read_text()}
for idea in ['A','C']:
 cfg=load(W/f'attention-{idea}-numeric-v3.json');assert load(W/f'attention-{idea}-numeric-v3_packet/outcome.json')['seal']==cfg['manifest_md5']
proof['raw_ncu_rows']={}
for f in (W/'kpip-v24_packet').glob('*.raw.csv'):
 with f.open() as h:
  rows=list(csv.DictReader(h));proof['raw_ncu_rows'][f.name]={'all':len(rows),'nonempty_ID':sum(bool(r['ID']) for r in rows)}
(S/'final_checks.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof,indent=2))
