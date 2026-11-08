"""Kimi reproductions with rule-derived assertions; --packet selects unchanged v1 or v2. CPU only."""
import argparse,ast,importlib.util,json,pathlib,subprocess,sys,tempfile,types,unittest
ap=argparse.ArgumentParser(); ap.add_argument('--packet',type=pathlib.Path,required=True); args,rest=ap.parse_known_args(); sys.argv=[sys.argv[0]]+rest
P=args.packet.resolve(); sys.path[:0]=[str(P),str(P/'tests')]
import summary as S
from fixtures import records

def complete(out):
 for n,r in records().items(): (out/(n+'.json')).write_text(json.dumps(r)); (out/(n+'.rc')).write_text('0')
 proof=json.loads((P/'tests/out/device_code_proof.json').read_text())
 (out/'warm.json').write_text(json.dumps({'builds':[dict(family=f,defines=b['defines'],name=b['name']) for f,r in proof['builds'].items() for b in r['builds']]})); (out/'warm.rc').write_text('0')
 (out/'cleanup_receipt.json').write_text(json.dumps(dict(container_absent=True,scratch_absent=True)))
def cli(alter):
 with tempfile.TemporaryDirectory() as td:
  out=pathlib.Path(td); complete(out); alter(out)
  r=subprocess.run([sys.executable,'-B',str(P/'summary.py'),str(out)],capture_output=True,text=True,timeout=5)
  return r.returncode,json.loads((out/'summary.json').read_text())
def all_empty(d):
 for r in d['rows']: r.update(rows_with_local_route=0,all_empty=True,mixed=0.0,zero_nonzero=0,rejected=None)
 return d

def packed_code(which,row):
 # Evaluate the ACTUAL row-byte assignment expression on CPU scalar indices; never create a layer or CUDA tensor.
 tree=ast.parse((P/'qualify_offline.py').read_text()); fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check_decode_ka')
 stmt=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) and isinstance(t.value,ast.Attribute) and t.value.attr==which for t in n.targets))
 expr=stmt.value
 if isinstance(expr,ast.Call) and isinstance(expr.func,ast.Attribute) and expr.func.attr=='to': expr=expr.func.value
 helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('ka_code','ka_gate_up_code')]; env={}; exec(compile(ast.Module(body=helpers,type_ignores=[]),'helper','exec'),env)
 env.update(rows=row,j=row,k=row%4096)
 val=eval(compile(ast.Expression(expr),'ka_assignment','eval'),env)
 return (val>>(4*(row%2)))&15
class Findings(unittest.TestCase):
 def test_B1_widths_all_empty(self): self.assertEqual(S.judge('widths',all_empty(records()['widths'])),'INCOMPLETE')
 def test_B1_handoffs_all_empty(self): self.assertEqual(S.judge('handoffs',all_empty(records()['handoffs'])),'INCOMPLETE')
 def test_B1_full_cli(self):
  def alter(out):
   for n in ('widths','handoffs'):
    p=out/(n+'.json'); p.write_text(json.dumps(all_empty(json.loads(p.read_text()))))
  rc,d=cli(alter); self.assertEqual((rc,d['verdict']),(3,'INCOMPLETE'))
 def test_B2_contradictory_numeric_witness(self):
  d=records()['mutants']; d['cases']['drop_second_route'].update(mixed=0.0,rejected='exact-zero violation'); self.assertEqual(S.judge('mutants',d),'INCOMPLETE')
 def test_B2_valid_null_witness(self):
  d=records()['mutants']; d['cases']['drop_second_route'].update(mixed=None,rejected='exact-zero violation'); self.assertEqual(S.judge('mutants',d),'PASS')
 def test_B2_valid_numeric_escape(self):
  d=records()['mutants']; d['cases']['drop_second_route'].update(mixed=0.0,rejected=None); self.assertEqual(S.judge('mutants',d),'FAIL')
 def test_B2_numeric_at_bound_caught(self):
  d=records()['mutants']; d['cases']['drop_second_route'].update(mixed=2**-4,rejected=None); self.assertEqual(S.judge('mutants',d),'PASS')
 def test_B3_decode_impossible(self):
  d=records()['decode-ka']; d['rows'][0]['nonzero_elements']=32*4096+1; self.assertEqual(S.judge('decode-ka',d),'INCOMPLETE')
 def test_B3_global_impossible(self):
  d=records()['global-scale']; d['rows'][0]['distinct_scale_experts']=33; self.assertEqual(S.judge('global-scale',d),'INCOMPLETE')
 def test_B4_nonzero_products(self):
  for T in (32,64):
   zero=[]
   for i in range(T):
    k=(61*i)%4096
    if any(packed_code('gate_up_proj',r)%8==0 for r in (k,4096+k)): zero.append(i)
   self.assertEqual(zero,[],f'T{T}: every sampled gate and up code must have nonzero FP4 magnitude')
 def test_B4_down_nonzero_codes(self):
  self.assertTrue(all(packed_code('down_proj',i)%8!=0 for i in range(64)))
 def test_B5_no_final_command_at_boundary(self):
  tree=ast.parse((P/'box/operator/session.py').read_text()); fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cleanup')
  sp_spec=importlib.util.spec_from_file_location('sp',P/'box/operator/stop_plan.py'); sp=importlib.util.module_from_spec(sp_spec); sp_spec.loader.exec_module(sp)
  with tempfile.TemporaryDirectory() as td:
   for state in ('UNKNOWN','STOPPED'):
    root=pathlib.Path(td); (root/'h200').mkdir(exist_ok=True); (root/'h200/HOLD_START').write_text('held')
    calls=[]; now=[1800.0]
    def cmd(label,*a,**kw): calls.append(label); return 0,b'',b''
    env=dict(ssh=['fake'],remote='/fake',armed=True,started=True,remoteop=None,hold=False,root=root,ops=root,final_verified=False,newresult=None,start_epoch=0,fuse='fake',
     SP=types.SimpleNamespace(stop_sequence=lambda *a:(state,1),CONFIRM_END=1800,command_timeout=lambda S,t,cap:max(0,min(cap,S+1800-t))),
     time=types.SimpleNamespace(time=lambda:now[0],sleep=lambda s:None),event=lambda *a,**k:None,mark=lambda *a:None,cmd=cmd,cloud=lambda *a:state,print=lambda *a,**k:None)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'cleanup','exec'),env); env['cleanup']()
    self.assertEqual(calls,[],state)
    self.assertTrue(env['armed'],'late cleanup must preserve the already armed fuse')
if __name__=='__main__': unittest.main(verbosity=2)
