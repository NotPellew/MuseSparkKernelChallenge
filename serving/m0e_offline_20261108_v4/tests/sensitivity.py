"""CPU sensitivity proof against the pinned independent reference; exact scalar chain is cross-checked.
--full-mutants reruns the pinned reference for every required fault when the fast screen passes.
Untouched v2/v3 deliberately fail the screen, before those expensive confirmations.
"""
import argparse,copy,gc,hashlib,json,pathlib,sys
import torch
ap=argparse.ArgumentParser();ap.add_argument('--packet',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);ap.add_argument('--full-mutants',action='store_true');ap.add_argument('--candidate',action='store_true');a=ap.parse_args()
P=a.packet.resolve();sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[1]),str(pathlib.Path(__file__).resolve().parent)]
import ka_math as KM
from ka_cpu import producer,reference,FAMILIES
B,pin=reference(P);torch.set_num_threads(4);torch.set_grad_enabled(False)
from full_faults import reference_fault
rows=[]
for fam in FAMILIES:
 env,inp=producer(P,fam,B);L=env['layer']
 # Desk feasibility only: undo v3's hot-byte move by rebuilding from its unchanged synthetic generator.
 if a.candidate:
  s_lo,s_hi=FAMILIES[fam];L=env['synthetic_layer']('cpu',scale_lo=s_lo,scale_hi=s_hi)
  L.gate_up_proj.zero_();L.down_proj.zero_();rr=torch.arange(8192);kk=rr%4096
  L.gate_up_proj[:,rr,kk//2]=(env['ka_gate_up_code'](rr)<<(4*(kk%2))).to(torch.uint8)
  jj=torch.arange(4096);L.down_proj[:,jj,jj//2]=(env['ka_code'](jj,5)<<(4*(jj%2))).to(torch.uint8)
  for sf in (L.gate_up_proj_weight_scale,L.down_proj_weight_scale):sf.view(torch.uint8)[0,0,255]=s_lo;sf.view(torch.uint8)[0,1,255]=s_hi
 for T in (32,64):
  env['T']=T;exec(inp,env);x,ids,tw=env['x'],env['ids'],env['tw'];ch=KM.Chain(L,T,B)
  if a.candidate:
   mag,exp=KM.select_inputs(ch);x.zero_();x[torch.arange(T),ch.c]=mag.to(torch.bfloat16)
  mag=x[torch.arange(T),ch.c].double();base,mut=ch.responses(mag)
  ref=B.ref_reference(L,L._modules['post_expert_norm']._get_effective_weight(),x,ids,tw,L.local_expert_offset,torch.float64,stock_first=True)
  scalar=torch.zeros_like(ref);scalar[torch.arange(T),ch.c]=base
  exact=bool(torch.equal(scalar.view(torch.int16),ref.view(torch.int16)))
  counts={n:int((v.view(torch.int16)!=base.view(torch.int16)).sum()) for n,v in mut.items()}
  coverage={role:sorted(set(v[(v<8)&(base!=0)&((code&7)!=0)&(mut[role+'_byte'].view(torch.int16)!=base.view(torch.int16))].tolist()))
    for role,v,code in [('gate',ch.sg,ch.cg),('up',ch.su,ch.cu),('down',ch.sd,ch.cd)]}
  _,mid=ch.answer(mag)
  maxima={k:float(v.abs().max()) for k,v in mid.items()}
  assert bool((ch.eff.abs()<2).all()), 'norm-gain bound'
  representable=bool(torch.equal(mag.to(torch.bfloat16).double(),mag) and torch.isfinite(x.float()).all())
  finite_intermediate=all(bool(torch.isfinite(v.float()).all()) for v in mid.values())
  assert representable and finite_intermediate

  rec=dict(family=fam,T=T,replica_equals_pinned=exact,zero_tokens=int((base==0).sum()),mutant_tokens=counts,
    subnormal_bytes=coverage,input_min=float(mag.min()),input_max=float(mag.max()),input_exponents=torch.log2(mag).to(torch.int64).tolist(),input_exact_bf16=representable,intermediate_max_abs=maxima,finite_fp32_intermediates=finite_intermediate,bf16_max=float(torch.finfo(torch.bfloat16).max),fp32_max=float(torch.finfo(torch.float32).max),
    pass_=exact and bool(((ref!=0).sum(1)==1).all()) and all(n==T for n in counts.values()))
  if a.full_mutants and rec['pass_']:
   full_counts={};equal={}
   for name in KM.STANDARD:
    changed_ref=reference_fault(B,L,x,ids,tw,ch,name)
    full_counts[name]=int((changed_ref.view(torch.int16)!=ref.view(torch.int16)).any(1).sum())
    expect=torch.zeros_like(ref);expect[torch.arange(T),ch.c]=mut[name]
    equal[name]=bool(torch.equal(changed_ref.view(torch.int16),expect.view(torch.int16)))
    print(f'{fam} T{T} pinned mutant {name}: {full_counts[name]}/{T}, exact={equal[name]}',flush=True)
   rec['pinned_mutant_tokens']=full_counts;rec['replica_equals_pinned_mutants']=equal
   rec['pass_'] &= all(n==T for n in full_counts.values()) and all(equal.values())
  rows.append(rec);print(json.dumps(rec),flush=True)
 del L;env.pop('layer',None);gc.collect()
coverage=sorted({b for r in rows if r['family']=='lut' for vals in r['subnormal_bytes'].values() for b in vals})
rec=dict(scope='CPU model only; emulated decode faults, no kernel execution',producer_sha256=hashlib.sha256((P/'qualify_offline.py').read_bytes()).hexdigest(),reference_md5=pin,
  candidate=a.candidate,full_mutants_requested=a.full_mutants,subnormal_pass_=coverage==list(range(1,8)),sensitivity_pass_=all(r['pass_'] for r in rows),mutants=list(KM.STANDARD),rows=rows,subnormal_covered=coverage,passed=sum(r['pass_'] for r in rows))
a.out.write_text(json.dumps(rec,indent=2)+'\n')
if a.full_mutants and any('pinned_mutant_tokens' not in r for r in rows):print('FAST_SCREEN_FAILED: pinned mutant confirmation not reached',flush=True)
raise SystemExit(0 if all(r['pass_'] for r in rows) and coverage==list(range(1,8)) else 1)
