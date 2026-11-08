"""CPU scorer and endpoint readback controls; expected outcomes come from the standard-fault rule."""
import argparse,ast,pathlib,sys,types,unittest
import torch
ap=argparse.ArgumentParser();ap.add_argument('--packet',type=pathlib.Path,required=True);a,rest=ap.parse_known_args();sys.argv=[sys.argv[0]]+rest
P=a.packet.resolve();sys.path[:0]=[str(P),str(P/'tests')]
import summary as S
from fixtures import records
class Round4(unittest.TestCase):
 def test_complete_fault_matrix(self):self.assertEqual(S.judge('decode-ka',records()['decode-ka']),'PASS')
 def test_every_mutant_every_token(self):
  for name in records()['decode-ka']['rows'][0]['mutant_tokens']:
   d=records()['decode-ka'];d['rows'][0]['mutant_tokens'][name]=31;self.assertEqual(S.judge('decode-ka',d),'FAIL')
 def test_missing_mutant(self):
  d=records()['decode-ka'];del d['rows'][0]['mutant_tokens']['layout_next_block'];self.assertEqual(S.judge('decode-ka',d),'INCOMPLETE')
 def test_mutant_count_domain(self):
  for x in (True,-1,33,32.0,None):
   d=records()['decode-ka'];d['rows'][0]['mutant_tokens']['gate_byte']=x;self.assertEqual(S.judge('decode-ka',d),'INCOMPLETE')
 def test_input_power_domain(self):
  for x in (-13,20,8.0,True,None):
   d=records()['decode-ka'];d['rows'][0]['input_exponents'][0]=x;self.assertEqual(S.judge('decode-ka',d),'INCOMPLETE')
 def test_replica_mismatch(self):
  d=records()['decode-ka'];d['rows'][0]['replica_differing_elements']=1;self.assertEqual(S.judge('decode-ka',d),'FAIL')
 def test_subnormal_coverage_required(self):
  d=records()['decode-ka']
  for r in d['rows']:r['subnormal_bytes']={'gate':[],'up':[],'down':[]}
  self.assertEqual(S.judge('decode-ka',d),'FAIL')
 def test_subnormal_domain(self):
  for values in ([0],[8],[True],[1,1]):
   d=records()['decode-ka'];d['rows'][0]['subnormal_bytes']['gate']=values;self.assertEqual(S.judge('decode-ka',d),'INCOMPLETE')
 def test_non_lut_subnormal_contradiction(self):
  d=records()['decode-ka'];d['rows'][-1]['subnormal_bytes']['gate']=[1]
  self.assertEqual(S.judge('decode-ka',d),'INCOMPLETE')
 def test_endpoint_reads_tensor(self):
  tree=ast.parse((P/'qualify_offline.py').read_text());fn=next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='scale_endpoints'),None)
  layer=types.SimpleNamespace(gate_up_proj_weight_scale=torch.tensor([17,23],dtype=torch.uint8).view(torch.float8_e4m3fn),down_proj_weight_scale=torch.tensor([19,29],dtype=torch.uint8).view(torch.float8_e4m3fn))
  if fn:
   env={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'endpoint','exec'),env);got=env['scale_endpoints'](layer)
  else:
   # Evaluate the original producer's actual constant-valued record expressions (the v3 defect).
   call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and getattr(n.func,'id','')=='dict' and any(k.arg=='scale_min' for k in n.keywords))
   fields={k.arg:k.value for k in call.keywords};env=dict(s_lo=1,s_hi=63,lo_byte=1,hi_byte=63)
   got=tuple(eval(compile(ast.Expression(fields[k]),'old_endpoint','eval'),env) for k in ('scale_min','scale_max'))
  self.assertEqual(got,(17,29))
if __name__=='__main__':unittest.main(verbosity=2)
