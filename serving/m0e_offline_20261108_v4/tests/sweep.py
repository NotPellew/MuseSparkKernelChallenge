"""Rule-derived schema sweep: vacuity, contradictory representations, and count/type domains. CPU only."""
import argparse,copy,json,pathlib,subprocess,sys,tempfile
ap=argparse.ArgumentParser(); ap.add_argument('--packet',type=pathlib.Path,required=True); ap.add_argument('--out',type=pathlib.Path,required=True); a=ap.parse_args()
P=a.packet.resolve(); sys.path[:0]=[str(P),str(P/'tests')]
import summary as S
from fixtures import records
base=records()
# Canonical counts are taken from the fixed i%4 construction in the rule, not from the producer/scorer.
for name in ('widths','handoffs'):
 for r in base[name]['rows']: r['rows_with_local_route']=r['T']-((r['T']+3)//4)
for r in base['decode-ka']['rows']: r['sc6']=r['family']=='prmt_sc6'
cases=[]
def add(label,name,edit,want='INCOMPLETE'):
 d=copy.deepcopy(base[name]); edit(d); cases.append((label,name,d,want))
for name in base:
 add(name+'_valid',name,lambda d:None,'PASS')
for name in ('widths','handoffs'):
 for index in (0,len(base[name]['rows'])-1):
  T=base[name]['rows'][index]['T']; empty=(T+3)//4
  for field,bad in [('rows_with_local_route',[None,True,1.0,-1,T+1,0]),('zero_nonzero',[None,True,1.0,-1,empty*4096+1])]:
   for x in bad:
    # T1 zero-route count is required, not an invalid zero case.
    if field=='rows_with_local_route' and x==0 and type(x) is int and T==1: continue
    add(f'{name}_{index}_{field}_{x!r}',name,lambda d,i=index,f=field,x=x:d['rows'][i].__setitem__(f,x))
  for x in (True,1.0,0,385):
   add(f'{name}_{index}_launch_count_{x!r}',name,lambda d,i=index,x=x:d['rows'][i]['launches'][0].__setitem__(0,x))
  add(f'{name}_{index}_contradictory_all_empty',name,lambda d,i=index:d['rows'][i].__setitem__('all_empty',not d['rows'][i]['all_empty']))
 add(name+'_derived_false_aggregate',name,lambda d:d.__setitem__('all_empty_widths',[r['T'] for r in d['rows']]))
add('empty_mixed_nonzero_stat','widths',lambda d:d['rows'][0].__setitem__('mixed',0.01))
for index in (0,5):
 size=base['decode-ka']['rows'][index]['T']*4096
 for field in ('nonzero_elements','differing_elements','oracle_differing_elements'):
  for x in (None,True,1.0,-1,size+1):
   add(f'decode_{index}_{field}_{x!r}','decode-ka',lambda d,i=index,f=field,x=x:d['rows'][i].__setitem__(f,x))
 for field in ('scale_min','scale_max'):
  for x in (256,True,-1,1.0): add(f'decode_{index}_{field}_{x!r}','decode-ka',lambda d,i=index,f=field,x=x:d['rows'][i].__setitem__(f,x))
 add(f'decode_{index}_missing_family_flag','decode-ka',lambda d,i=index:d['rows'][i].pop('sc6'))
 add(f'decode_{index}_zero_signal','decode-ka',lambda d,i=index:d['rows'][i].__setitem__('nonzero_elements',0),'FAIL')
 # The acceptance rule supplies T, exact integer domains and complete per-fault inventory.
 T=base['decode-ka']['rows'][index]['T']
 for field in base['decode-ka']['rows'][index]['mutant_tokens']:
  for x in (None,True,-1,T+1,float(T)):
   add(f'decode_{index}_fault_{field}_{x!r}','decode-ka',lambda d,i=index,f=field,x=x:d['rows'][i]['mutant_tokens'].__setitem__(f,x))
  for x in (0,T-1):
   add(f'decode_{index}_vacuous_fault_{field}_{x}','decode-ka',lambda d,i=index,f=field,x=x:d['rows'][i]['mutant_tokens'].__setitem__(f,x),'FAIL')
 for x in (None,True,-1,size+1,0.0):
  add(f'decode_{index}_replica_count_{x!r}','decode-ka',lambda d,i=index,x=x:d['rows'][i].__setitem__('replica_differing_elements',x))
 add(f'decode_{index}_replica_disagrees','decode-ka',lambda d,i=index:d['rows'][i].__setitem__('replica_differing_elements',1),'FAIL')
 for x in (-13,20,None,True,8.0):
  add(f'decode_{index}_input_power_{x!r}','decode-ka',lambda d,i=index,x=x:d['rows'][i]['input_exponents'].__setitem__(0,x))
 for field in ('input_exponents','mutant_tokens'):
  add(f'decode_{index}_empty_{field}','decode-ka',lambda d,i=index,f=field:d['rows'][i].__setitem__(f,[] if f=='input_exponents' else {}))
 for x in ([0],[8],[True],[1,1]):
  add(f'decode_{index}_bad_subnormal_{x!r}','decode-ka',lambda d,i=index,x=x:d['rows'][i]['subnormal_bytes'].__setitem__('gate',x))
add('decode_no_sensitive_subnormal','decode-ka',lambda d:[r.__setitem__('subnormal_bytes',dict(gate=[],up=[],down=[])) for r in d['rows']],'FAIL')
add('decode_contradictory_non_lut_subnormal','decode-ka',lambda d:d['rows'][-1]['subnormal_bytes'].__setitem__('gate',[1]))
for field,limit in (('distinct_scale_experts',32),('differing_elements',32*4096),('elements',32*4096),('lo',224)):
 for x in (None,True,1.0,-1,limit+1):
  add(f'global_{field}_{x!r}','global-scale',lambda d,f=field,x=x:d['rows'][0].__setitem__(f,x))
add('global_empty_output','global-scale',lambda d:d['rows'][0].__setitem__('elements',0))
add('global_zero_control','global-scale',lambda d:d['rows'][0].__setitem__('distinct_scale_experts',0),'FAIL')
for name in ('drop_second_route','weight_pairing','expert_swap'):
 for v,w,want in ((0.0,'exact-zero violation','INCOMPLETE'),(0.25,'nonfinite output, reference or statistic','INCOMPLETE'),(None,None,'INCOMPLETE'),(None,'exact-zero violation','PASS'),(0.0,None,'FAIL'),(2**-4,None,'PASS')):
  add(f'mutant_{name}_{v!r}_{w!r}','mutants',lambda d,n=name,v=v,w=w:d['cases'][n].update(mixed=v,rejected=w),want)
 add(f'mutant_{name}_cross_kind_fields','mutants',lambda d,n=name:d['cases'][n].__setitem__('error','inverse mismatch'))
for where in ('clean','blind_spot'):
 for f in ('bias','excess'):
  add(f'{where}_{f}_empty','mutants',lambda d,w=where,f=f:d[w].__setitem__(f,[]))
for f in ('bias','excess'):
 for x in (None,True,'0',float('nan'),float('inf')):
  add(f'block_{f}_{x!r}','mutants',lambda d,f=f,x=x:d['cases']['norm_channel'][f].__setitem__(0,x))
add('negative_excess','mutants',lambda d:d['cases']['norm_channel']['excess'].__setitem__(0,-1.0))
# Every required leaf in the canonical record must be present. Producer verdict is explicitly ignored.
def leaf_paths(d,path=()):
 if isinstance(d,dict):
  for k,v in d.items():
   if k=='verdict': continue
   if isinstance(v,(dict,list)): yield from leaf_paths(v,path+(k,))
   else: yield path+(k,)
 elif isinstance(d,list):
  for i,v in enumerate(d):
   if isinstance(v,(dict,list)): yield from leaf_paths(v,path+(i,))
   else: yield path+(i,)
for name,d in base.items():
 for path in leaf_paths(d):
  # Removing a scalar list entry can produce a valid changed statistic; only dictionary field absence is a schema check.
  if not isinstance(path[-1],str): continue
  def remove(d,path=path):
   for k in path[:-1]: d=d[k]
   del d[path[-1]]
  add(name+'_absent_'+repr(path),name,remove)
results=[]
for label,name,d,want in cases:
 got=S.judge(name,d); results.append(dict(case=label,expected=want,actual=got,pass_=got==want))
# Test duplicate JSON keys and missing own .rc through the real CLI, using a complete disk fixture.
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
from fix_round_helper import complete
for label,alter,want in (
 ('duplicate_statistic_key',lambda out:(out/'widths.json').write_text((out/'widths.json').read_text().replace('"mixed": 0.0','"mixed": 0.0, "mixed": 0.0',1)),'INCOMPLETE'),
 ('empty_warm_inventory',lambda out:(out/'warm.json').write_text('{"builds": []}'),'INCOMPLETE'),
 ('duplicate_cleanup_flag',lambda out:(out/'cleanup_receipt.json').write_text('{"container_absent": false,"container_absent": true,"scratch_absent": true}'),'INCOMPLETE'),
 ('fail_with_missing_own_exit',lambda out:None,'FAIL')):
 with tempfile.TemporaryDirectory() as td:
  out=pathlib.Path(td); complete(P,base,out)
  if label=='fail_with_missing_own_exit':
   r=copy.deepcopy(base['widths']); r['rows'][0]['zero_nonzero']=1; (out/'widths.json').write_text(json.dumps(r)); (out/'widths.rc').unlink()
  else: alter(out)
  p=subprocess.run([sys.executable,'-B',str(P/'summary.py'),str(out)],capture_output=True,text=True,timeout=5)
  d=json.loads((out/'summary.json').read_text()); got=d['verdict']
  results.append(dict(case=label,expected=want,actual=got,pass_=got==want,cli_exit=p.returncode))
rec=dict(scope='CPU fabricated records only',packet=str(P),cases=len(results),passed=sum(r['pass_'] for r in results),failed=[r for r in results if not r['pass_']],results=results)
a.out.write_text(json.dumps(rec,indent=2)+'\n'); print(json.dumps({k:v for k,v in rec.items() if k!='results'},indent=2)); raise SystemExit(bool(rec['failed']))
