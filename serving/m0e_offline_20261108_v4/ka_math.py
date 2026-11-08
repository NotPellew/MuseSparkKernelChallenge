"""Offline numerical construction support, never part of patch.diff.
One-product chain using only the pinned independent reference's decode/rounding helpers.
The CPU qualification cross-checks the complete pinned reference body and required mutants.
"""
import torch

STANDARD = ('y_x2','up_global_col','gate_byte','up_byte','down_byte','gate_fp4','up_fp4','down_fp4',
            'next_expert_scales','layout_next_block','up_sign_flip')

def neighbour(byte):
    return torch.where(byte > 1, byte - 1, byte + 1)

def magnitude_step(code):
    return (code & 8) | torch.where((code & 7) < 7, (code & 7) + 1, (code & 7) - 1)

class Chain:
    def __init__(self,L,T,B):
        self.L,self.T,self.B=L,T,B
        dev=L.gate_up_proj.device
        self.le=torch.arange(T,device=dev)%32;self.c=torch.arange(T,device=dev)*61%4096;self.blk=self.c//16
        b13=L.gate_up_proj_weight_scale.view(torch.uint8);b2=L.down_proj_weight_scale.view(torch.uint8)
        self.sg=b13[self.le,self.c,self.blk].long();self.su=b13[self.le,4096+self.c,self.blk].long();self.sd=b2[self.le,self.c,self.blk].long()
        self.cg=(L.gate_up_proj[self.le,self.c,self.c//2].long()>>(4*(self.c%2)))&15
        self.cu=(L.gate_up_proj[self.le,4096+self.c,self.c//2].long()>>(4*(self.c%2)))&15
        self.cd=(L.down_proj[self.le,self.c,self.c//2].long()>>(4*(self.c%2)))&15
        self.gs13=B.ref_bf16(L.gate_up_proj_weight_scale_2.double());self.gs2=B.ref_bf16(L.down_proj_weight_scale_2.double())
        self.eff=L._modules['post_expert_norm']._get_effective_weight().double()[self.c]

    def fp4(self,c):
        table=torch.tensor(self.B.REF_E2M1,dtype=torch.float64,device=c.device)
        return torch.where(c>=8,-table[c&7],table[c&7])
    def e4(self,b):
        return self.B.ref_e4m3(b.to(torch.uint8).view(torch.float8_e4m3fn))
    def answer(self,x,**kw):
        B=self.B
        sg,su,sd=(kw.get(n,getattr(self,n)) for n in ('sg','su','sd'))
        cg,cu,cd=(kw.get(n,getattr(self,n)) for n in ('cg','cu','cd'))
        le=kw.get('le',self.le)
        ag=x*(self.fp4(cg)*self.e4(sg));au=x*(self.fp4(cu)*self.e4(su))
        gate=B.ref_bf16(B.ref_stock_first(ag)*self.gs13[le,kw.get('gate_col',0)])
        up=B.ref_bf16(B.ref_stock_first(au)*self.gs13[le,kw.get('up_col',0)])
        act=B.ref_bf16(gate/(1+torch.exp(-gate))*up)
        acc2=act*(self.fp4(cd)*self.e4(sd))
        y=B.ref_bf16(B.ref_stock_first(acc2)*self.gs2[le])*kw.get('y_mult',1.0)
        z=y*self.eff
        ans=B.ref_bf16(torch.zeros_like(z)+z*torch.rsqrt(z*z/4096+1e-8)*0.125).to(torch.bfloat16)
        return ans,dict(gemm1_gate=ag,gemm1_up=au,gate=gate,up=up,act=act,gemm2=acc2,y=y,z=z,square=z*z)
    def mutations(self):
        le2=(self.le+1)%32;b13=self.L.gate_up_proj_weight_scale.view(torch.uint8);b2=self.L.down_proj_weight_scale.view(torch.uint8)
        nxt=(self.blk+1)%256
        return {'y_x2':dict(y_mult=2.0),'up_global_col':dict(up_col=1),
          'gate_byte':dict(sg=neighbour(self.sg)),'up_byte':dict(su=neighbour(self.su)),'down_byte':dict(sd=neighbour(self.sd)),
          'gate_fp4':dict(cg=magnitude_step(self.cg)),'up_fp4':dict(cu=magnitude_step(self.cu)),'down_fp4':dict(cd=magnitude_step(self.cd)),
          'next_expert_scales':dict(sg=b13[le2,self.c,self.blk].long(),su=b13[le2,4096+self.c,self.blk].long(),sd=b2[le2,self.c,self.blk].long(),le=le2),
          'layout_next_block':dict(sg=b13[self.le,self.c,nxt].long(),su=b13[self.le,4096+self.c,nxt].long(),sd=b2[self.le,self.c,nxt].long()),
          'up_sign_flip':dict(cu=self.cu^8)}
    def responses(self,x):
        base,_=self.answer(x)
        return base,{n:self.answer(x,**p)[0] for n,p in self.mutations().items()}

def select_inputs(ch):
    """Largest feasible power-of-two per token in [-12,19]. Never accept partial sensitivity."""
    best=torch.full((ch.T,),-1000,dtype=torch.int64,device=ch.c.device)
    for k in range(19,-13,-1):
        x=torch.full((ch.T,),2.0**k,dtype=torch.float64,device=ch.c.device)
        base,mut=ch.responses(x)
        ok=(base!=0)&torch.isfinite(base.float())
        for v in mut.values():ok &= (v.view(torch.int16)!=base.view(torch.int16))&torch.isfinite(v.float())
        best=torch.where((best==-1000)&ok,torch.full_like(best,k),best)
    if bool((best==-1000).any()):
        raise ValueError('No fully sensitive input within fixed exponent range: '+str((best==-1000).nonzero().flatten().tolist()))
    return torch.pow(2.0,best.double()),best

def subnormal_coverage(ch,base,mutants):
    coverage={}
    for role,byte,code in (('gate',ch.sg,ch.cg),('up',ch.su,ch.cu),('down',ch.sd,ch.cd)):
        active=(byte>=1)&(byte<=7)&((code&7)!=0)&(base!=0)
        active &= mutants[role+'_byte'].view(torch.int16)!=base.view(torch.int16)
        coverage[role]=sorted(set(byte[active].tolist()))
    return coverage
