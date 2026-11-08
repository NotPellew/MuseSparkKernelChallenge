"""Native range files only, outside results. No pickle, credential or network code."""
import json, math
from pathlib import Path
TENSORS=('gate_up_proj','gate_up_proj_weight_scale','down_proj','down_proj_weight_scale')
def load_layer(weights,tag,dev):
    import torch, types
    from qualify_offline import make_norm
    plan=json.loads((Path(__file__).parent/'manifest/fetch_plan.json').read_text())
    byid={r['id']:r for r in plan['items']}
    L,r=map(int,tag.replace('L','').replace('r','').split('.')); lo=32*r
    def get(i):
        it=byid[i]; path=weights/(i+'.bin'); size=it['end']-it['start']
        if path.is_symlink() or path.stat().st_size!=size: raise ValueError('range size or path')
        dtype={'U8':torch.uint8,'F8_E4M3':torch.float8_e4m3fn,'BF16':torch.bfloat16,'F32':torch.float32}[it['dtype']]
        return torch.from_file(str(path),shared=False,size=size,dtype=torch.uint8).view(dtype).reshape(it['shape']).to(dev)
    ts={n:get(tag+'.'+n) for n in TENSORS}
    for n in ('gate_up_proj_weight_scale_2','down_proj_weight_scale_2'):
        ts[n]=get(f'L{L}.'+n)[lo:lo+32].contiguous()
    w=get(f'L{L}.post_expert_norm.weight')
    # Exactly the production zero-centred gamma, centre one: FP32 addition rounded to BF16.
    eff=(1.0+w.float()).to(torch.bfloat16)
    return types.SimpleNamespace(**ts,local_expert_offset=lo,global_num_experts=256,_modules={'post_expert_norm':make_norm(dev,eff)})
