"""Required decode-fault injection into inputs of the pinned independent reference (CPU fixtures only).
The up-only wrong-column fault injects its per-row global-scale reader; the body and every rounding helper remain pinned.
"""
import copy
import torch

def reference_fault(B,L,x,ids,tw,ch,name):
    M=copy.copy(L);kw=ch.mutations()[name];restore=None
    if name=='y_x2':M.down_proj_weight_scale_2=L.down_proj_weight_scale_2*2
    elif name=='up_global_col':
        original=B.ref_global_scales
        def wrong(layer):
            gs,down=original(layer)
            g=gs[:,None].expand(-1,8192).clone()
            g[:,4096:]=B.ref_bf16(layer.gate_up_proj_weight_scale_2[:,1].double())[:,None]
            return g,down
        B.ref_global_scales=wrong;restore=original
    elif name=='next_expert_scales':
        for attr in ('gate_up_proj_weight_scale','down_proj_weight_scale'):
            setattr(M,attr,getattr(L,attr).view(torch.uint8).roll(-1,dims=0).view(torch.float8_e4m3fn))
        for attr in ('gate_up_proj_weight_scale_2','down_proj_weight_scale_2'):
            setattr(M,attr,getattr(L,attr).roll(-1,dims=0))
    else:
        roles={'sg':('gate_up_proj_weight_scale',0),'su':('gate_up_proj_weight_scale',4096),'sd':('down_proj_weight_scale',0)}
        for key,(attr,offset) in roles.items():
            if key not in kw:continue
            if getattr(M,attr) is getattr(L,attr):setattr(M,attr,getattr(L,attr).clone())
            getattr(M,attr).view(torch.uint8)[ch.le,offset+ch.c,ch.blk]=kw[key].to(torch.uint8)
        roles={'cg':('gate_up_proj',0),'cu':('gate_up_proj',4096),'cd':('down_proj',0)}
        for key,(attr,offset) in roles.items():
            if key not in kw:continue
            t=getattr(L,attr).clone();old=t[ch.le,offset+ch.c,ch.c//2].long();shift=4*(ch.c%2)
            t[ch.le,offset+ch.c,ch.c//2]=((old&~(15<<shift))|(kw[key]<<shift)).to(torch.uint8)
            setattr(M,attr,t)
    try:
        return B.ref_reference(M,L._modules['post_expert_norm']._get_effective_weight(),x,ids,tw,L.local_expert_offset,torch.float64,stock_first=True)
    finally:
        if restore is not None:B.ref_global_scales=restore
