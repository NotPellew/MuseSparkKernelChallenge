import importlib.util, tempfile, json, copy
from pathlib import Path
p=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/tests/fixtures_cpu.py')
s=importlib.util.spec_from_file_location('fx',p); f=importlib.util.module_from_spec(s); s.loader.exec_module(f)
root=Path(tempfile.mkdtemp(prefix='realprobe_review2_sol_delta_'))

def enrich(d):
 def q1(x):
  for i in x['items']:
   i['own_key']=[0,*copy.deepcopy(i['defines'])]
   i['admission_expected']=i['admission_mode']
   i['admission_seed']='first layer' if i['layer']==1 else 'layer 1 passed SC6'
   parts=[]; short=[]
   for g in i['replay']['gates']:
    lab=g['label']
    if lab=='empty': part='empty:0'
    elif lab=='T<8 pooled': part=f"T<8x28:{g['batch']:.1e}"
    elif lab.startswith('iso'): part=f"{lab}:{g['batch']:.1e}/r{g['row']:.1e}/e{g['expert']:.1e}"
    elif int(lab[1:])<8:
     g.setdefault('batch',7e-4); part=f"{lab}:r{g['row']:.1e}"
    else: part=f"{lab}:{g['batch']:.1e}/r{g['row']:.1e}"
    g['part']=part; parts.append(part)
    if lab in ('T16','T128','iso32','iso128','empty'): short.append(part)
   i['replay'].update(summary=' '.join(parts),summary_short=' '.join(short),short_pass=True)
   i['selftest_logged']=i['replay']['summary' if i['admission_mode']=='full' else 'summary_short']
 def q3(x):
  for i in x['items']:
   for c in i['cases']:
    iso=c['case'].startswith('iso'); T=int(c['case'][3:-1]) if iso else int(c['case'][1:])
    c.update(T=T,local_routes=T,tokens_routed=T,max_abs_vs_marlin=1e-3,marlin_bit_equal_routed_rows=.96)
    c['stock_aa'].update(max_abs=5e-4,bit_routed_rows=.995)
    if iso or (c['case'][0]=='R' and T in (1,8,32,128,256)):
     c.update(vs_oracle=7e-4,row_vs_oracle=2e-3,oracle_vs_marlin=5e-4,row_oracle_vs_marlin=2e-3)
    if iso:
     c['expert_vs_marlin']=8e-4; c['stock_aa']['expert']=2e-4
  for c in x['layer_sums']:
   c['ranks']=list(range(8))
   if c['case'][0]=='R' and c['T'] in (1,8,32,128,256):
    c.update(vs_oracle=7e-4,row_vs_oracle=2e-3,oracle_vs_marlin=5e-4,row_oracle_vs_marlin=2e-3)
 def q5(x):
  x.update(ready_ranks=list(range(8)),memory_gate={'free_gib':138.6,'need_gib':48},t_go=1000)
  x['memory'].update(samples=100,free_before_gib=138.6,used_before_gib=1.2)
  for rank in x['ranks']:
   rank.update(t_hook_start=1000.02,t_hook_end=1130)
   for fw in rank['forwards']: fw['shape']=[fw['T'],4096]
 def q4(x):
  x['soak_prepares']=[dict(next(p for p in x['prepares'] if p['kind']=='board@96'),config=cfg) for cfg in ('default','swapped')]
  for c in x['cases']: c['stock']='marlin'
  for c in x['soak']: c.update(synced_vs_oracle_max=9e-4,synced_spread_max=0.0)
 for dd,n,fn in [('02_q1','q1',q1),('03_q3','q3',q3),('01_q5build','q5build',q5),('05_q4','q4',q4)]:
  f.mutate(d,dd,n,fn)

def run(name, stage=None, fn=None):
 d=root/name; d.mkdir(); f.complete_tree(d); enrich(d)
 if stage: f.mutate(d,stage[0],stage[1],fn)
 rc,x=f.summarize(d)
 print(name,'rc',rc,'B',x['blockers'][:2],'X',x['invalid'][:2],'I',x['incomplete'][:1])
 return d
run('control')
run('q3_missing_oracles_density_isolation',('03_q3','q3'),lambda x: [(c.pop(k,None)) for i in x['items'] for c in i['cases'] for k in ('vs_oracle','row_vs_oracle','oracle_vs_marlin','row_oracle_vs_marlin','expert_vs_marlin','local_routes','tokens_routed')])
run('q3_incomplete_sum_membership',('03_q3','q3'),lambda x: [c.update(ranks=[0]) for c in x['layer_sums']])
run('q1_FALSE_log_identity',('02_q1','q1'),lambda x: x['items'][0].update(selftest_logged='self-test FAILURE',replay_matches_module_log=True))
run('q1_wrong_serving_mode',('02_q1','q1'),lambda x: x['items'][8].update(build='PRMT', expected_build='PRMT', scale_bytes={'bytes':100663296,'below_0x40':1,'outside_prmt':0}, defines=[[v for v in d if v!='-DOKC_SC6W=1'] for d in f.DEFS],admission_mode='short',admission_expected='short',admission_seed='layer 1 passed SC6'))
run('q2_no_guard_outcomes',('04_q2','q2'),lambda x: [y.pop('refusal') for l in x['layers'] for y in l['ranks']])
run('q5_no_race_no_peak_samples',('01_q5build','q5build'),lambda x: x.update(ready_ranks=[0],memory_gate={'free_gib':1,'need_gib':48},memory={'peak_used_gib':0,'samples':0}))
run('q4_failed_soak_path',('05_q4','q4'),lambda x: x.update(soak_prepares=[{'path_ok':False}],soak_complete=False,verdict='FAIL',numerics_why=['path gate']))
run('q3_stock_nonfinite_reportonly',('03_q3','q3'),lambda x: x['items'][0]['cases'][0].update(nonfinite={'m0d':0,'stock_a1':1,'stock_a2':0,'stock_b':0},vs_marlin=float('nan'),row_vs_marlin=float('nan'),stock_aa={'batch':float('nan'),'row':float('nan'),'bit':0.995}))
run('q4_synced_oracle_bound_hidden',('05_q4','q4'),lambda x: x['soak'][0].update(synced_vs_oracle_max=1.0,synced_spread_max=1.0))
print('RESULTS',root)
