"""Review's source/index reproduction, including signed-zero FP4; no tensor allocation or GPU."""
import argparse,ast,json,pathlib
ap=argparse.ArgumentParser(); ap.add_argument('--packet',type=pathlib.Path,required=True); ap.add_argument('--out',type=pathlib.Path,required=True); a=ap.parse_args()
tree=ast.parse((a.packet/'qualify_offline.py').read_text()); fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check_decode_ka')
stmt=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) and isinstance(t.value,ast.Attribute) and t.value.attr=='gate_up_proj' for t in n.targets))
expr=stmt.value.func.value; env={}; helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('ka_code','ka_gate_up_code')]; exec(compile(ast.Module(body=helpers,type_ignores=[]),'helper','exec'),env)
code=compile(ast.Expression(expr),'row_code','eval')
def at(row):
 return (eval(code,dict(env,rows=row,k=row%4096))>>(4*(row%2)))&15
rows=[]
for T in (32,64):
 codes=[(at(61*i%4096),at(4096+61*i%4096)) for i in range(T)]
 rows.append(dict(T=T,zero_code_tokens=[i for i,(g,u) in enumerate(codes) if g==0 and u==0],zero_magnitude_tokens=[i for i,(g,u) in enumerate(codes) if g%8==0 or u%8==0],gate_up_codes=codes))
a.out.write_text(json.dumps(rows,indent=2)+'\n'); print(json.dumps([{k:v for k,v in r.items() if k!='gate_up_codes'} for r in rows]))
