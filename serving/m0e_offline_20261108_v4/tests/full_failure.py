"""Fail-first closest test: the pinned full reference must react on every token.

The rule, not the producer's verdict or scalar replica, supplies the expected T.
Final all-fault/all-case coverage is independently exercised by sensitivity.py --full-mutants.
"""
import argparse,json,pathlib,sys
import torch
ap=argparse.ArgumentParser()
ap.add_argument('--packet',type=pathlib.Path,required=True)
ap.add_argument('--family',required=True,choices=('lut','prmt','prmt_sc6'))
ap.add_argument('--T',type=int,choices=(32,64),default=32)
ap.add_argument('--mutant',default='y_x2')
ap.add_argument('--out',type=pathlib.Path,required=True)
a=ap.parse_args()
P=a.packet.resolve()
sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[1]),str(pathlib.Path(__file__).resolve().parent)]
import ka_math as KM
from ka_cpu import reference,producer
from full_faults import reference_fault
torch.set_num_threads(4);torch.set_grad_enabled(False)
B,pin=reference(P);env,inp=producer(P,a.family,B);env['T']=a.T;exec(inp,env)
L=env['layer'];x,ids,tw=env['x'],env['ids'],env['tw'];ch=KM.Chain(L,a.T,B)
base=B.ref_reference(L,L._modules['post_expert_norm']._get_effective_weight(),x,ids,tw,L.local_expert_offset,torch.float64,stock_first=True)
changed=reference_fault(B,L,x,ids,tw,ch,a.mutant)
n=int((changed.view(torch.int16)!=base.view(torch.int16)).any(1).sum())
rec=dict(scope='CPU full pinned reference, no scalar expected answer',family=a.family,T=a.T,
         mutant=a.mutant,expected_reacting=a.T,measured_reacting=n,reference_md5=pin,pass_=n==a.T)
a.out.write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec))
assert n==a.T, 'every token must react to every standard planted decode mutant'
