#!/usr/bin/env python3
"""H200-only REPORT-ONLY numerical probes. Unrun on GPU; CPU fixtures do not establish coverage.
GPU code is patch.diff unchanged. Check rules and inventories live in PREREG.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import types
import plan as P
import ka_math as KM
from summary import judge
from pathlib import Path

WIDTHS, HANDOFFS = P.WIDTHS, P.HANDOFFS
M0D_CUDA_SHA256 = "2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527"
M0D_CUDA_SHA1_TAG = "43628f2d"
GS_GATE, GS_UP = 2.0**-9, 2.0**-8  # distinct on purpose: a mutant that swaps them must change the numbers


def mods():
    from sglang.srt.layers.moe.muse_spark_wgs import admission, build, packing, runner, selftest

    return admission, build, packing, runner, selftest


def make_norm(dev, eff_bf16):
    """The real post-expert norm (zero-centred, gain centre one) with a given effective weight; never torch.empty."""
    import torch
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    with torch.device(dev):
        norm = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                                post_norm_gain_center_type="one", residual_id=4)
    norm = norm.to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_((eff_bf16.float() - norm.gain_center).to(torch.bfloat16))
    norm.precompute_effective_weight()
    assert torch.equal(norm._get_effective_weight().to(torch.bfloat16), eff_bf16.to(dev, torch.bfloat16)), "norm gain not exact"
    return norm


def synthetic_layer(dev, *, scale_lo, scale_hi, seed=3, lo=64):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    u8 = lambda *s: torch.randint(0, 256, s, generator=gen, dtype=torch.uint8).to(dev)  # noqa: E731
    sc = lambda *s: torch.randint(scale_lo, scale_hi + 1, s, generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn).to(dev)  # noqa: E731
    # Effective gain 1 + small BF16 offsets: finite, inside the kernel norm contract (1 + w' == eff exactly).
    eff = (1.0 + (torch.randn(4096, generator=gen) * 0.05).to(torch.bfloat16).float()).to(torch.bfloat16)
    return types.SimpleNamespace(gate_up_proj=u8(32, 8192, 2048), gate_up_proj_weight_scale=sc(32, 8192, 256), down_proj=u8(32, 4096, 2048),
                                 down_proj_weight_scale=sc(32, 4096, 256),
                                 gate_up_proj_weight_scale_2=torch.tensor([[GS_GATE, GS_UP]] * 32, device=dev),
                                 down_proj_weight_scale_2=torch.full((32,), 2.0**-9, device=dev), local_expert_offset=lo,
                                 _modules={"post_expert_norm": make_norm(dev, eff)}, global_num_experts=256)


def build_fast(layer):
    adm, bd, pk, rn, st = mods()
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = pk.scales_prmt_exact(s13, s2)
    sc6 = prmt and pk.scales_sc6_exact(s13, s2)
    defines = bd.kernel_defines(prmt=prmt, sc6=sc6)
    exts = tuple(bd.load_kernel(d, deadline=time.monotonic() + bd.BUILD_TIMEOUT_S) for d in defines)
    banks = pk.build_banks(layer, sc6=sc6)
    assert pk.verify_banks(layer, banks=banks, sc6=sc6) is None
    norm = layer._modules["post_expert_norm"]
    norm_w = adm._kernel_norm_weight(norm)
    assert norm_w is not None, "norm gain outside the kernel contract"
    fast = rn.FastMoe(weights=adm._weight_slots(layer, banks=banks, norm_w=norm_w), local_start=layer.local_expert_offset,
                      defines=defines, exts=exts, post_expert_norm=norm, device=layer.gate_up_proj.device)
    return fast, banks, sc6


class Trace:
    def __init__(self, ext, which, launches):
        self.ext, self.which, self.launches = ext, which, launches
    def okc_run(self, *args):
        self.launches.append([int(args[2].shape[0]), self.which])
        return self.ext.okc_run(*args)

def traced_run(fast, x, ids, tw):
    original=fast.exts; launches=[]
    fast.exts=tuple(Trace(e,k,launches) for e,k in zip(original,('main','small')))
    try: return mods()[3].run(fast,x=x,ids=ids,tw=tw), launches
    finally: fast.exts=original

def reference(layer, fast, x, ids, tw, *, gs13=None):
    st = mods()[4]
    return st._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.weights[2] if gs13 is None else gs13, gs2=fast.weights[5],
                         eff=1.0 + fast.weights[7].double(), lo=layer.local_expert_offset, check_time=lambda s: None)


# ------------------------------------------------------------------------------------------------ checks
def ka_code(row, multiplier=1):
    # FP4 0 and 8 are +0 and -0. Cycle all fourteen nonzero magnitudes/sign codes.
    c = 1 + (row * multiplier) % 14
    return c + (c >= 8)

def ka_gate_up_code(row):
    # Positive gate avoids SiLU underflow; up retains all fourteen nonzero signed FP4 codes.
    return (row < 4096) * (1 + row % 7) + (row >= 4096) * ka_code(row)


def configure_decode_ka(layer, s_lo, s_hi):
    """Sparse KA inputs: one nonzero answer per token, with every numerical comparator unchanged."""
    import torch
    dev = layer.gate_up_proj.device
    for tensor in (layer.gate_up_proj, layer.down_proj):
        tensor.zero_()
    rows = torch.arange(8192, device=dev)
    k = rows % 4096
    layer.gate_up_proj[:, rows, k // 2] = (ka_gate_up_code(rows) << (4 * (k % 2))).to(torch.uint8)
    j = torch.arange(4096, device=dev)
    layer.down_proj[:, j, j // 2] = (ka_code(j, 5) << (4 * (j % 2))).to(torch.uint8)
    # Keep every drawn block-scale byte, including E4M3 subnormals. Endpoints are unread.
    for sf in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        b = sf.view(torch.uint8)
        b[0, 0, 255] = s_lo
        b[0, 1, 255] = s_hi


def decode_magnitudes(layer, T, B):
    return KM.select_inputs(KM.Chain(layer, T, B))[0]


def scale_endpoints(layer):
    import torch
    return (min(int(sf.view(torch.uint8).min()) for sf in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale)),
            max(int(sf.view(torch.uint8).max()) for sf in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale)))


def check_decode_ka(a) -> dict:
    """One nonzero code per row and one-hot tokens: GEMM1 output = one dequantized weight x the global scale."""
    import torch

    rn = mods()[3]
    rows_out=[]
    B=independent(a)
    for fam, (s_lo, s_hi) in {"lut": (0x01, 0x3F), "prmt": (0x08, 0x3F), "prmt_sc6": (0x40, 0x7E)}.items():
        layer = synthetic_layer("cuda", scale_lo=s_lo, scale_hi=s_hi)
        configure_decode_ka(layer, s_lo, s_hi)
        lo = layer.local_expert_offset
        fast, _, sc6 = build_fast(layer)
        for T in (32,64):
            x = torch.zeros((T,4096),dtype=torch.bfloat16,device="cuda")
            x[torch.arange(T,device='cuda'),torch.arange(T,device='cuda')*61%4096]=decode_magnitudes(layer, T, B).to(torch.bfloat16)
            ids=torch.full((T,8),(lo+136)%256,dtype=torch.int32,device='cuda')
            ids[:,0]=lo+torch.arange(T,device='cuda')%32
            tw=torch.full((T,8),0.125,device='cuda')
            got, launches=traced_run(fast,x,ids,tw)
            own=reference(layer,fast,x,ids,tw)
            eff=layer._modules['post_expert_norm']._get_effective_weight().to(torch.bfloat16)
            ref=B.ref_reference(layer,eff,x,ids,tw,lo,torch.float64,stock_first=True)
            chain=KM.Chain(layer,T,B)
            mag=x[torch.arange(T,device='cuda'),chain.c].double()
            scalar, mutant_answers=chain.responses(mag)
            scalar_full=torch.zeros_like(ref);scalar_full[torch.arange(T,device='cuda'),chain.c]=scalar
            lo_byte,hi_byte=scale_endpoints(layer)
            rows_out.append(dict(family=fam,T=T,defines=[list(d) for d in fast.defines],sc6=sc6,
              scale_min=lo_byte,scale_max=hi_byte,
              subnormal_bytes=KM.subnormal_coverage(chain,scalar,mutant_answers),
              mutant_tokens={name:int((answer.view(torch.int16)!=scalar.view(torch.int16)).sum()) for name,answer in mutant_answers.items()},
              replica_differing_elements=int((scalar_full.view(torch.int16)!=ref.view(torch.int16)).sum()),
              input_exponents=torch.log2(mag).to(torch.int64).tolist(),launches=launches,libraries=[e.__name__ for e in fast.exts],finite=bool(torch.isfinite(got.float()).all()),
              reference_finite=bool(torch.isfinite(ref.float()).all()),nonzero_elements=int((got!=0).sum()),
              differing_elements=int((got.view(torch.int16)!=ref.view(torch.int16)).sum()),
              oracle_differing_elements=int((own.view(torch.int16)!=ref.view(torch.int16)).sum())))
        del fast,layer
    return {'rows':rows_out}


def _mixed(T, fast, layer):
    import torch

    rn, st = mods()[3], mods()[4]
    lo = layer.local_expert_offset
    x, ids, tw, n_local = st.mixed_batch(T, 256, lo, 4646 + T, "cuda")
    got, launches = traced_run(fast, x, ids, tw)
    ref = reference(layer, fast, x, ids, tw)
    rec = {"T": T, "finite": bool(torch.isfinite(got.float()).all()), "rows_with_local_route": int((n_local > 0).sum()),
           "all_empty": bool((n_local == 0).all()), "launches": launches, "libraries": [e.__name__ for e in fast.exts],
           "reference_finite": bool(torch.isfinite(ref.float()).all()), "zero_nonzero": int((got[n_local==0]!=0).sum()),
           "rejected": None, "mixed": 0.0}
    try:
        # All-empty widths: mixed_statistic checks exact zero and returns 0.0 (no reduction over an empty set).
        rec["mixed"] = st.mixed_statistic(out=got, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)
    except st.AdmissionRejected as exc:
        rec["rejected"] = str(exc)
    return rec


def check_widths(a, widths=WIDTHS) -> dict:
    st = mods()[4]
    layer = synthetic_layer("cuda", scale_lo=0x40, scale_hi=0x48)
    fast, _, _ = build_fast(layer)
    rows = [_mixed(T, fast, layer) for T in widths]
    return {'rows': rows, 'bound': st.MIXED_BOUND}



def check_handoffs(a) -> dict:
    return check_widths(a, widths=HANDOFFS)


def independent(a):
    import importlib.util
    spec=importlib.util.spec_from_file_location('m0_box',Path(a.repo)/'serving/m0_20261103/box/m0_box.py')
    B=importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
    return B

def check_global_scale(a):
    import torch
    from real_items import load_layer
    B=independent(a); st=mods()[4]; rows=[]
    for tag in P.ITEMS:
        layer=load_layer(Path(a.weights),tag,'cuda')
        # No packing/build necessary: both references independently derive semantics from native tensors.
        gs13=layer.gate_up_proj_weight_scale_2[:,0].to(torch.bfloat16).float()
        gs2=layer.down_proj_weight_scale_2.to(torch.bfloat16).float()
        eff=layer._modules['post_expert_norm']._get_effective_weight().to(torch.bfloat16)
        x,ids,tw=st._isolation(32,256,layer.local_expert_offset,8024,'cuda')
        own=st._reference(layer=layer,x=x,ids=ids,tw=tw,gs13=gs13,gs2=gs2,eff=eff.double(),lo=layer.local_expert_offset,check_time=lambda s:None)
        ind=B.ref_reference(layer,eff,x,ids,tw,layer.local_expert_offset,torch.float64,stock_first=True)
        scales=layer.gate_up_proj_weight_scale_2
        rows.append(dict(item=tag,lo=layer.local_expert_offset,elements=own.numel(),
          distinct_scale_experts=int((scales[:,0].to(torch.bfloat16)!=scales[:,1].to(torch.bfloat16)).sum()),
          finite=bool(torch.isfinite(own.float()).all()),reference_finite=bool(torch.isfinite(ind.float()).all()),
          differing_elements=int((own.view(torch.int16)!=ind.view(torch.int16)).sum())))
        del layer
    return dict(rows=rows)

def check_mutants(a):
    import torch
    adm,bd,pk,rn,st=mods()
    layer=synthetic_layer('cuda',scale_lo=0x40,scale_hi=0x48)
    fast,banks,sc6=build_fast(layer); lo=layer.local_expert_offset
    x,ids,tw=st._isolation(1024,256,lo,8024,'cuda')
    ref=reference(layer,fast,x,ids,tw)
    def stats(got,ref):
        bias,excess=st.block_stats(got,ref,blocks=32)
        return dict(bias=bias.tolist(),excess=excess.tolist())
    clean=stats(rn.run(fast,x=x,ids=ids,tw=tw),ref)
    mx,mi,mw,nlocal=st.mixed_batch(784,256,lo,4646,'cuda')
    mr=reference(layer,fast,mx,mi,mw)
    def mixed(i,w):
        got=rn.run(fast,x=mx,ids=i,tw=w)
        if not bool(torch.isfinite(got.float()).all() and torch.isfinite(mr.float()).all()):
            return dict(kind='mixed',mixed=None,rejected='nonfinite output, reference or statistic')
        if bool((got[nlocal==0]!=0).any()): return dict(kind='mixed',mixed=None,rejected='exact-zero violation')
        return dict(kind='mixed',mixed=st.mixed_statistic(out=got,ref=mr,ids=mi,tw=mw,lo=lo,n_local=nlocal),rejected=None)
    clean.update(finite=bool(torch.isfinite(ref.float()).all()),mixed=mixed(mi,mw)['mixed'])
    cases={}; saved=banks[0].clone()
    banks[0][12345]^=0x10
    cases['bank_byte']=dict(kind='inverse',error=pk.verify_banks(layer,banks=banks,sc6=sc6))
    banks[0].copy_(saved); per=saved.numel()//32
    banks[0][:per].copy_(saved[per:2*per]); banks[0][per:2*per].copy_(saved[:per])
    cases['bank_expert_swap']=dict(kind='inverse',error=pk.verify_banks(layer,banks=banks,sc6=sc6))
    banks[0].copy_(saved)
    w=list(fast.weights); up=layer.gate_up_proj_weight_scale_2[:,1].to(torch.bfloat16).float().contiguous()
    assert bool((up!=w[2]).all()), 'wrong-column mutant is a no-op'
    fast.weights=w[:2]+[up]+w[3:]
    got=rn.run(fast,x=x,ids=ids,tw=tw)
    cases['wrong_global_column']=dict(kind='block',**stats(got,ref))
    blind=stats(got,reference(layer,fast,x,ids,tw,gs13=up))
    fast.weights=w
    nw=w[7].clone(); nw[401]=(nw.float()[401]+0.5).to(torch.bfloat16)
    fast.weights=w[:7]+[nw]+w[8:]
    cases['norm_channel']=dict(kind='block',**stats(rn.run(fast,x=x,ids=ids,tw=tw),ref))
    fast.weights=w
    local=(mi>=lo)&(mi<lo+32); ordinal=local.cumsum(1)
    drop=torch.where(local&(ordinal>1),torch.full_like(mi,(lo+64)%256),mi)
    pairing=mw.roll(1,dims=1)
    swap=torch.where(local,lo+(mi-lo+16)%32,mi)
    for name,(i,t) in {'drop_second_route':(drop,mw),'weight_pairing':(mi,pairing),'expert_swap':(swap,mw)}.items(): cases[name]=mixed(i,t)
    return dict(clean=clean,cases=cases,blind_spot=blind)


def check_warm(a):
    bd=mods()[1]; rows=[]
    for f,(prmt,sc6) in zip(P.FAMILIES,((False,False),(True,False),(True,True))):
        for d in bd.kernel_defines(prmt=prmt,sc6=sc6):
            ext=bd.load_kernel(d,deadline=time.monotonic()+bd.BUILD_TIMEOUT_S)
            rows.append(dict(family=f,defines=list(d),name=ext.__name__))
    # A throwaway actual call in a separate process from the checks, after restart.
    layer=synthetic_layer('cuda',scale_lo=0x40,scale_hi=0x48); fast,_,_=build_fast(layer)
    _mixed(8,fast,layer)
    return dict(builds=rows,verdict='RECORDED')


CHECKS={'widths':check_widths,'handoffs':check_handoffs,'decode-ka':check_decode_ka,'global-scale':check_global_scale,'mutants':check_mutants,'warm':check_warm}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('check',choices=CHECKS); ap.add_argument('--out',required=True); ap.add_argument('--weights',default='/nonexistent')
    ap.add_argument('--repo',default=str(Path(__file__).resolve().parents[2])); a=ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0) and 'H200' in torch.cuda.get_device_name(), 'one H200 required'
    assert hashlib.sha256(mods()[1].cuda_source().encode()).hexdigest()==P.CUDA_SHA256
    try:
        res=CHECKS[a.check](a)
        res['verdict']='RECORDED' if a.check=='warm' else judge(a.check,res)
    except Exception as exc:
        # No fallback, re-run or bound change. Missing fields cause INCOMPLETE at the independent summary.
        res=dict(verdict='INCOMPLETE',error_type=type(exc).__name__)
        import traceback; traceback.print_exc()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    tmp=out/(a.check+'.tmp'); tmp.write_text(json.dumps(res,indent=1,allow_nan=False)+'\n'); tmp.replace(out/(a.check+'.json'))
    print(a.check+': '+res['verdict'])
    return 0 if res['verdict'] in ('PASS','RECORDED') else 1 if res['verdict']=='FAIL' else 3
if __name__=='__main__': raise SystemExit(main())
