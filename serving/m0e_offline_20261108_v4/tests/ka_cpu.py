"""CPU source extraction shared by round-4 fixtures. No native CUDA build/import or real checkpoint."""
import ast,copy,hashlib,importlib.util,types
import torch
FAMILIES={'lut':(1,63),'prmt':(8,63),'prmt_sc6':(64,126)}
def reference(packet):
    repo=packet.parents[1];path=repo/'serving/m0_20261103/box/m0_box.py'
    pin=next(l.split()[0] for l in (packet/'PINS.md5').read_text().splitlines() if l.endswith('serving/m0_20261103/box/m0_box.py'))
    assert hashlib.md5(path.read_bytes()).hexdigest()==pin
    spec=importlib.util.spec_from_file_location('pinned_reference',path);B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
    return B,pin
class CPU(ast.NodeTransformer):
    def visit_Constant(self,n):
        return ast.copy_location(ast.Constant('cpu'),n) if n.value=='cuda' else n

def producer(packet,fam,B):
    tree=ast.parse((packet/'qualify_offline.py').read_text());env=dict(torch=torch,types=types,GS_GATE=2**-9,GS_UP=2**-8,B=B,
      make_norm=lambda dev,eff:types.SimpleNamespace(_get_effective_weight=lambda:eff))
    if (packet/'ka_math.py').exists():
        spec=importlib.util.spec_from_file_location('producer_ka_math',packet/'ka_math.py');KM=importlib.util.module_from_spec(spec);spec.loader.exec_module(KM);env['KM']=KM
    names={'synthetic_layer','ka_code','ka_gate_up_code','configure_decode_ka','decode_magnitudes','scale_endpoints'}
    fns=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.fix_missing_locations(CPU().visit(ast.Module(body=copy.deepcopy(fns),type_ignores=[]))),'producer','exec'),env)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check_decode_ka');loop=next(n for n in fn.body if isinstance(n,ast.For))
    prefix=[]
    for n in loop.body:
        if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and getattr(n.value.func,'id','')=='build_fast':break
        prefix.append(n)
    s_lo,s_hi=FAMILIES[fam];env.update(fam=fam,s_lo=s_lo,s_hi=s_hi)
    exec(compile(ast.fix_missing_locations(CPU().visit(ast.Module(body=copy.deepcopy(prefix),type_ignores=[]))),'setup','exec'),env)
    inner=next(n for n in loop.body if isinstance(n,ast.For) and getattr(n.target,'id','')=='T');inp=[]
    for n in inner.body:
        if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and getattr(n.value.func,'id','')=='traced_run':break
        inp.append(n)
    return env,compile(ast.fix_missing_locations(CPU().visit(ast.Module(body=copy.deepcopy(inp),type_ignores=[]))),'inputs','exec')
