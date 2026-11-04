import importlib.util,sys,json,tempfile,copy
from pathlib import Path
REPO=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
P=REPO/'serving/m0_20261104_realprobe'
sys.path.insert(0,str(P/'box'))
s=importlib.util.spec_from_file_location('fixtures',P/'tests/fixtures_cpu.py'); fx=importlib.util.module_from_spec(s); s.loader.exec_module(fx)
ROOT=Path(tempfile.mkdtemp(prefix='realprobe_sol_adversarial_'))
results=[]
def run(name,fn,want):
 d=ROOT/name; d.mkdir(); fx.clean_tree(d); fn(d); rc,res=fx.summarize(d)
 results.append(dict(name=name,rc=rc,want=want,blockers=res['blockers'],incomplete=res['incomplete'],reports=res['reports'],root=str(d)))
 print(name, 'actual_exit='+str(rc), 'must_reject='+str(want), res['verdict'])
def mutate(d,name,fn):
 dirs={'q1':'02_q1','q2':'04_q2','q3':'03_q3','q4':'05_q4','q5build':'01_q5build'}
 fx.mutate(d,dirs[name],name,fn)
run('provided_positive_is_already_partial',lambda d:None,True)
run('q1_duplicate_offsets',lambda d:mutate(d,'q1',lambda r:r.update(items=[copy.deepcopy(r['items'][0]) for _ in range(24)])),True)
run('q1_missing_replay_and_forwards',lambda d:mutate(d,'q1',lambda r:[(i.pop('replay'),i.pop('forwards')) for i in r['items']]),True)
def badreplay(d):
 def f(r):
  r['items'][0]['replay']['gates'][0].update(row=1.0,pass_=False)
  r['items'][0]['replay']['gates'][0]['pass']=False
  r['items'][0]['replay']['all_pass']=False
  r['items'][0]['replay_matches_module_log']=False
 mutate(d,'q1',f)
run('q1_replay_bound_failure',badreplay,True)
run('q1_wrong_det_defines',lambda d:mutate(d,'q1',lambda r:r['items'][0].update(defines=[['-DOKC_DET=0']],expected_build='LUT')),True)
run('q3_no_cases_or_layer_sums',lambda d:mutate(d,'q3',lambda r:([i.update(cases=[]) for i in r['items']],r.update(layer_sums=[]))),True)
run('q2_raw_guard_refusal',lambda d:mutate(d,'q2',lambda r:r['layers'][0].update(guards_pass_all_ranks=False,ranks=[dict(rank=0,refusal='global scales must be finite and positive')],any_outside_prmt=True)),True)
run('q2_zero_rows_claimed_60',lambda d:mutate(d,'q2',lambda r:r.update(layers=[])),True)
run('q4_no_rows_but_complete',lambda d:mutate(d,'q4',lambda r:r.update(cases=[],expected_inventory=[],soak=[],soak_complete=True)),True)
def q4bad(d):
 def f(r):
  r.update(verdict='FAIL',numerics_verdict='FAIL',soak_verdict='FAIL')
  r['cases'][0].update(vs_oracle=1.0,indep_bit_equal=0.0)
  r['soak'][0].update(queued_bits_differ=1,fail=1)
 mutate(d,'q4',f)
run('q4_bad_raw_metrics_and_fail_verdict',q4bad,True)
run('q5_duplicate_rank_no_forwards',lambda d:mutate(d,'q5build',lambda r:r.update(ranks=[dict(rank=0,rc=0,verdict='OK',build='SC6',forwards=[]) for _ in range(8)])),True)
run('q5_giveup_not_in_derived_failures',lambda d:mutate(d,'q5build',lambda r:r['ranks'][0].update(verdict='NOT FAST',give_up=['extension build/load: OOM'],forwards=[])),True)
def stockerror(d):
 (d/'01b_stockwarm/exitcode').write_text('4\n')
 (d/'01b_stockwarm/stockwarm.log').write_text('RuntimeError: CUDA error: an illegal memory access was encountered\n')
run('stockwarm_illegal_access',stockerror,True)
run('missing_fetch_state',lambda d:(d/'fetch/fetch_state.json').unlink(),True)
run('control_q1_compute_timeout',lambda d:((d/'02_q1/exitcode').write_text('124\n'),(d/'02_q1/run/progress.txt').write_text('gpu:q1:L59.r0\n')),True)
run('control_q1_wait_timeout',lambda d:((d/'02_q1/exitcode').write_text('124\n'),(d/'02_q1/run/progress.txt').write_text('wait:q1:L59.r0\n')),True)
run('control_q4_skipped',lambda d:(d/'05_q4.skipped').write_text('no time'),True)
(ROOT/'results.json').write_text(json.dumps(results,indent=2))
print('EVIDENCE',ROOT)
print('UNREJECTED',sum(x['want'] and x['rc']==0 for x in results),'of',len(results))
