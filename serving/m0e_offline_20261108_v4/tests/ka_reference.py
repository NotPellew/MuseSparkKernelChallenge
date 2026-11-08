"""Exact producer construction on CPU, pinned independent stock-scale FP64 reference, every token nonzero.
Only device arguments become CPU; the norm stub exposes the exact effective BF16 gain that make_norm asserts.
No kernel, compiler, GPU, stock Marlin, external network or weight file is used.
"""
import argparse,ast,copy,gc,hashlib,importlib.util,json,pathlib,types
import torch
ap=argparse.ArgumentParser(); ap.add_argument('--packet',type=pathlib.Path,required=True); ap.add_argument('--out',type=pathlib.Path,required=True); a=ap.parse_args()
P=a.packet.resolve(); R=P.parents[1]; torch.set_num_threads(1); torch.set_grad_enabled(False)
Bpath=R/'serving/m0_20261103/box/m0_box.py'
pin=next(line.split()[0] for line in (P/'PINS.md5').read_text().splitlines() if line.endswith('serving/m0_20261103/box/m0_box.py'))
assert hashlib.md5(Bpath.read_bytes()).hexdigest()==pin,'independent reference pin'
spec=importlib.util.spec_from_file_location('independent_m0_box',Bpath); B=importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
source=(P/'qualify_offline.py').read_text(); tree=ast.parse(source)
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check_decode_ka')
family_loop=next(n for n in fn.body if isinstance(n,ast.For))
setup=[]
for n in family_loop.body:
 if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='build_fast':break
 setup.append(n)
token_loop=next(n for n in family_loop.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='T')
inputs=[]
for n in token_loop.body:
 if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='traced_run':break
 inputs.append(n)
class CPU(ast.NodeTransformer):
 def visit_keyword(self,node):
  if node.arg=='device' and isinstance(node.value,ast.Constant) and node.value.value=='cuda':node.value=ast.Constant(value='cpu')
  return self.generic_visit(node)
def code(nodes):return compile(ast.fix_missing_locations(CPU().visit(ast.Module(body=copy.deepcopy(nodes),type_ignores=[]))),'producer_cpu','exec')
helper_names={'synthetic_layer','ka_code','ka_gate_up_code','configure_decode_ka','decode_magnitudes','scale_endpoints'}
import sys
sys.path.insert(0,str(P))
import ka_math as KM
env=dict(KM=KM,B=B,types=types,torch=torch,GS_GATE=2**-9,GS_UP=2**-8,
         make_norm=lambda dev,eff:types.SimpleNamespace(_get_effective_weight=lambda:eff))
exec(code([n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in helper_names]),env)
synthetic=env['synthetic_layer']; env['synthetic_layer']=lambda dev,**kw:synthetic('cpu',**kw)
setup_code=code(setup); input_code=code(inputs); rows=[]
for fam,(s_lo,s_hi) in {'lut':(1,63),'prmt':(8,63),'prmt_sc6':(64,126)}.items():
 env.update(fam=fam,s_lo=s_lo,s_hi=s_hi);exec(setup_code,env); layer=env['layer']; lo=layer.local_expert_offset
 for T in (32,64):
  env['T']=T;exec(input_code,env); x,ids,tw=env['x'],env['ids'],env['tw']; eff=layer._modules['post_expert_norm']._get_effective_weight()
  ref=B.ref_reference(layer,eff,x,ids,tw,lo,torch.float64,stock_first=True)
  nz=(ref!=0).sum(1); zeros=(nz==0).nonzero().flatten().tolist()
  rows.append(dict(family=fam,T=T,zero_tokens=zeros,zero_count=len(zeros),nonzero_elements=int(nz.sum()),
                   nonzero_per_token=nz.tolist(),finite=bool(torch.isfinite(ref.float()).all()),pass_=bool((nz==1).all() and torch.isfinite(ref.float()).all())))
  print(f'{fam} T{T}: {len(zeros)} zero answers',flush=True)
 del layer; env.pop('layer'); gc.collect()
rec=dict(scope='CPU independent reference; no GPU correctness claim',producer_sha256=hashlib.sha256(source.encode()).hexdigest(),independent_reference_md5=pin,
         total_tokens=sum(r['T'] for r in rows),total_zero_tokens=sum(r['zero_count'] for r in rows),cases=rows,passed=sum(r['pass_'] for r in rows))
a.out.write_text(json.dumps(rec,indent=2)+'\n');raise SystemExit(0 if all(r['pass_'] for r in rows) else 1)
