"""CPU doubles of the real prepare/kernel control path; no numerical/GPU claim."""
import ast, json
from pathlib import Path
from types import SimpleNamespace
import torch

torch.set_num_threads(1)
here=Path(__file__).resolve().parent
src=(here/'cand_keell_p.py').read_text(); tree=ast.parse(src)
ns={'torch':torch,'DQ7':True,'_REG_HJ':[(0,0),(1,0),(0,2),(1,2)]}
want={'_sc6_ok','_scales_prmt_exact','_kperm_src','_kperm_rows','prepare','kernel_fn'}
# The first kernel_fn is the actual timed body; the second adds context binding.
nodes=[]
for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name in want:
        nodes.append(node);want.remove(node.name)
exec(compile(ast.Module(body=nodes,type_ignores=[]),'candidate-host-extract','exec'),ns)
class TorchCPU:
    def __getattr__(self,name):return getattr(torch,name)
    cuda=SimpleNamespace(get_device_properties=lambda d:SimpleNamespace(multi_processor_count=132),synchronize=lambda:None)
ns.update(torch=TorchCPU(),HIDDEN=4096,TOP_K=8,LOCAL_START=0,LOCAL_EXPERTS=32,PRMT_SCALES=True,SC6_WGS=True,
          MAIN_DEFINES=('-DOKC_NW=16','-DOKC_FAST1=0','-DOKC_EPI4=0','-DOKC_WGS=1'),CHUNK_TOKENS=384,
          _make_scratch=lambda dev:[],_wgs_copy=lambda codes,sf,rows,sc6:torch.tensor([codes,int(sc6)],dtype=torch.uint8))
class Codes:
    device=torch.device('cpu')
    def __init__(self,shape):self.shape=shape
    def __getitem__(self,e):return e
class Ext:
    def __init__(self,key):self.key=key;self.calls=[]
    def okc_run(self,w,scratch,x,ids,tw,out,lo,cnt,grid):self.calls.append((x.shape[0],lo,cnt,grid))
mods={}
ns['_ext']=lambda key:mods.setdefault(key,Ext(key))
results=[]
for byte,expected in [(0x60,('PRMT','SC6')),(0x20,('PRMT',)),(0x01,())]:
    weights={'w13':Codes((32,8192,2048)),'w2':Codes((32,4096,2048)),
             'w13_sf':torch.full((32,8),byte,dtype=torch.uint8),'w2_sf':torch.full((32,8),byte,dtype=torch.uint8),
             'w13_gs':torch.ones(32),'w2_gs':torch.ones(32),'post_norm_w':torch.zeros(4096,dtype=torch.bfloat16)}
    state=ns['prepare'](weights)
    assert ('-DOKC_PRMTSC=1' in state['sfxm'])==('PRMT' in expected)
    assert ('-DOKC_SC6W=1' in state['sfxm'])==('SC6' in expected)
    bank_indices=(0,1,3,4,8,9,10,11,12,13)
    assert len({state['w'][i].untyped_storage().data_ptr() for i in bank_indices})==2
    # Weight scales belong to this layer, never the first layer's singleton.
    assert state['ext'].key==tuple(ns['MAIN_DEFINES'])+state['sfxm']
    states_keys=set(state)
    for M in (0,1,4,7,8,9,16,17,32,33,128,256,257,384,385,777):
        x=torch.empty((M,4096),dtype=torch.bfloat16)
        ids=torch.zeros((M,8),dtype=torch.int32);tw=torch.ones((M,8))
        before=len(state['ext'].calls)
        out=ns['kernel_fn']({'hidden_states':x,'topk_ids':ids,'topk_weights':tw,'config':{'local_start':0,'local_count':32}},state)
        calls=state['ext'].calls[before:]
        assert out.shape==(M,4096) and out.dtype==torch.bfloat16
        assert sum(r[0] for r in calls)==M and all(r[0]<=384 for r in calls)
        assert len(calls)==(M+383)//384 and set(state)==states_keys
    results.append({'scale_byte':byte,'suffix':state['sfxm'],'layouts':1,'shape_chunk_cases':16,'pass':True})
assert len(mods)==3
print(json.dumps({'scope':'CPU real host-body tests with fake packer/extensions; no GPU numerics','layer_cases':results,'distinct_suffix_modules':len(mods)},indent=2))
