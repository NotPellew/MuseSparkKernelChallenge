import pathlib,json,hashlib,csv,statistics,math,itertools,collections,sqlite3,re,datetime,os
R=pathlib.Path.cwd();S=R/'dev/research/root_review_requests_20261101/batch0796_0811_adjudication_sol_scratch';W=R/'h200/results/testfirst_execute_now_20261101T0334Z_jobs';C=R/'h200/results/testfirst_execute_now_20261101T0334Z_control';P=W/'bf16-i1-graph-v1_packet'
load=lambda p:json.loads(pathlib.Path(p).read_text())
def digest(p,alg='sha256'):
 h=hashlib.new(alg)
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
out={}; errors=[]
def ck(x,msg):
 if not x:errors.append(msg)
inv=load(R/'h200/results/testfirst_followup2_sixteen_20261101T0308Z_intake/sync_intake.json')
for v in inv['files_sha256']:ck(digest(R/v['path'])==v['sha256'],'inventory:'+v['path'])
for v in inv['checks']:ck(digest(R/v['path'],v['algorithm'])==v['expected'],'pin:'+v['path'])
out['inventory']={'files':len(inv['files_sha256']),'pins':len(inv['checks']),'plan_sha256':digest(R/'h200/batches/testfirst_followup2_sixteen_20261101.json')}
lines=(C/'ARTIFACTS.sha256').read_text().splitlines()
for line in lines:
 h,p=line.split('  ',1);ck(digest(R/p)==h,'artifact:'+p)
out['control_artifacts']={'references':len(lines),'coverage':'control files and host receipts; does not inventory whole raw packet trees'}
plan=load(R/'h200/batches/testfirst_followup2_sixteen_20261101.json');batch=load(W/'BATCH_DONE.json');ctx=load(C/'actual_context.json');canary=load(C/'guard_canary/receipt.json')
ck(digest(C/'guard_canary/receipt.json')==ctx['canary_sha256'],'canary hash');ck(canary['status']=='PASS' and not canary['survivors'],'canary containment')
ops=[]
for n,(j,row) in enumerate(zip(plan['jobs'],batch['rows']),796):
 label=j['label'];cfg=load(W/(label+'.json'));h=load(W/(label+'_host/host_receipt.json'));log=(W/(label+'_host/packet.log')).read_text();qout=(W/(label+'_host/queue.stdout')).read_text().strip()
 ck(h==row['host_receipt'],label+':host copy');ck(h['config_sha256']==digest(W/(label+'.json')),label+':config');ck(h['container_id']==ctx['container_id'] and len(h['container_id'])==64,label+':CID');ck(h['container_image']==canary['main_container']['image'],label+':image');ck(h['canary_sha256']==ctx['canary_sha256'],label+':canary');ck(h['timer_readback']==['t',str(h['absolute_workload_end_us'])],label+':timer');ck('docker kill '+ctx['container_id'] in h['kill_service_readback'],label+':kill');ck(h['budget_s']==j['limit_s'] and h['workload_elapsed_s']<j['limit_s'],label+':budget');ck(h['queue_id']==f'{n:04d}-{label}' and qout==h['queue_id'],label+':queue');ck(h['queue_submit_rc']==0 and h['queue_submission_uncertain'] is False,label+':certain');ck(row['host_fetch_rc']==row['packet_fetch_rc']==0 and h['container_stopped'] is True,label+':fetch/cleanup');ck(('end ' in log and f"rc={h['inner_client_rc']}" in log),label+':actual inner');ck(row['guard_ssh_rc']==(0 if h['inner_client_rc']==0 else 3),label+':outer');
 # Exact sealed manifest and all its entries, in addition to intake references.
 ck(digest(R/j['manifest'],'md5')==j['manifest_md5'],label+':manifest')
 ops.append({'queue':n,'label':label,'outer':row['guard_ssh_rc'],'inner':h['inner_client_rc'],'state':h['queue_state'],'elapsed_s':h['workload_elapsed_s'],'fetch':[row['host_fetch_rc'],row['packet_fetch_rc']],'stopped':h['container_stopped']})
out['host_joint']=ops
c=load(R/'dev/research/problem_owners_2026-10-31/bf16/graph_timing_v1/I1/prereg.json');meds={};workers=[];pids=[];p4details=[]
expected=[('warm',-1,'A')]+[('clean',i,a) for i,order in enumerate(itertools.permutations(['A','B','AA'])) for a in order]+[('profile',i,a) for i,a in enumerate(['A','B','B','A'])]
for idx,(stage,b,arm) in enumerate(expected):
 d=P/f'{idx:02d}-{stage}-{b}-{arm}';r=load(d/'worker.json');pids.append(r['pid']);ck((r['stage'],r['block'],r['arm'])==(stage,b,arm),'I1 schedule');ck(load(d/'worker.log.command.json')['rc']==0 and r['verdict']==stage.upper()+'_PASS',str(d)+':rc');ck(digest(d/(c['module']+'.so'))==r['native_sha256']==c['binary_sha256'],'I1 binary');ck(r['sample_count']==(1 if stage=='warm' else 8192),'I1 count');ck([x['phase'] for x in r['checks']]==['eager','poisoned_graph','changed_graph','final_graph'] and all(x['ok'] for x in r['checks']),'I1 checks');mode=int(arm=='B');path=r['path'];ck(path['mode']==mode and path['m']==1 and path['format']=='bf16_raw' and not path['fallback'] and path['geometry']==c['geometry'][str(mode)] and path['symbol']==c['symbols'][str(mode)],'I1 path');desc=r['bindings']['kernel_descriptor'];ck(desc['symbol']==path['symbol'] and desc['mode']==mode and desc['grid']==path['geometry']['grid'] and desc['block']==path['geometry']['block'] and desc['binary_version']==90,'I1 ABI');ck(r['mapping_before']==r['mapping_after'] and all(x['path']==r['native_path'] for x in r['mapping_before']) and any(x['lo']<=desc['kernel_pointer']<x['hi'] and 'x' in x['permissions'] for x in r['mapping_before']),'I1 mapped inode');ck(r['flush_bytes']==1073741824 and r['flush_bytes']>r['l2_bytes']>0,'I1 flush');
 if stage=='clean':
  v=r['gross_graph_us'];ck(len(v)==8192 and all(x>0 and math.isfinite(x) for x in v),'I1 raw');meds[b,arm]=statistics.median(v)
 if stage!='warm':
  p4=load(d/'p4.p4.json');ck(p4['verdict']=='VALID' and p4['n_busy']>0 and p4['sm_min']==p4['sm_max']==1830 and p4['mem_min']==p4['mem_max']==3201 and not p4['slowdown_samples'],'P4 verdict')
  for side in ['before','after']:
   ck(load(d/(side+'.readback.txt.command.json'))['rc']==0 and load(d/(side+'.supported.txt.command.json'))['rc']==0,'clock rc')
  p4details.append({'dir':d.name,'busy':r['busy_window_epoch_ns'],'p4':p4,'first_csv':(d/'p4.csv').read_text().splitlines()[:2],'last_csv':(d/'p4.csv').read_text().splitlines()[-1]})
 workers.append({k:v for k,v in r.items() if k not in ('gross_graph_us','mapping_before','mapping_after')})
ck(len(set(pids))==23,'I1 fresh pids')
for b in range(6):
 group=[r for r in workers if r['stage']=='clean' and r['block']==b]
 for key in ['w_sha256','x_sha256','payload_sha256','tables','layout']:ck(len({json.dumps(r[key],sort_keys=True) for r in group})==1,'I1 same input:'+key)
for key in ['w_sha256','x_sha256','payload_sha256','tables','layout']:ck(len({json.dumps(r[key],sort_keys=True) for r in workers if r['stage']=='profile'})==1,'I1 profile same input:'+key)
with (S/'I1_independent_medians.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['block','A_us','B_us','AA_us','A_over_B','A_over_AA'])
 for b in range(6):w.writerow([b,meds[b,'A'],meds[b,'B'],meds[b,'AA'],meds[b,'A']/meds[b,'B'],meds[b,'A']/meds[b,'AA']])
def ci(v):
 logs=[math.log(x) for x in v];mean=math.fsum(logs)/6;se=math.sqrt(math.fsum((x-mean)**2 for x in logs)/5/6);t=2.5705818366147395
 return {'estimate':math.exp(mean),'low':math.exp(mean-t*se),'high':math.exp(mean+t*se),'ratios':v}
out['I1']={'ab':ci([meds[b,'A']/meds[b,'B'] for b in range(6)]),'aa':ci([meds[b,'A']/meds[b,'AA'] for b in range(6)]),'pids':pids,'checks':dict(collections.Counter(r['arm'] for r in workers for check in r['checks'] if r['stage']=='clean')),'worker_count':len(workers)}
(S/'I1_workers_compact.json').write_text(json.dumps(workers,indent=2));(S/'I1_p4_details.json').write_text(json.dumps(p4details,indent=2));out['errors']=errors
(S/'audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
