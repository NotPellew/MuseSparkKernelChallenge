"""Cold-L2, graph-replay streaming experiment on the reference's actual tables.

All metadata preparation below is explicitly diagnostic, outside timing. The
real mode fetches the original page table inside every timed tile. Sorting and
identity tables are locality controls, not candidate implementations.
"""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.dont_write_bytecode=True
sys.path[:0]=[str(HERE),str(HERE.parent),str(ROOT/'h200')]

def main():
    import torch
    import reference
    import replica_core as rc
    import bench
    ap=argparse.ArgumentParser()
    ap.add_argument('--block',type=int,default=0)
    ap.add_argument('--reps',type=int,default=15)
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--ncu',default='')
    ap.add_argument('--production',action='store_true')
    ap.add_argument('--only',nargs='*',default=[])
    a=ap.parse_args()
    m=bench._module()
    sms=torch.cuda.get_device_properties(0).multi_processor_count
    timer=rc.Timer(flush_mb=512,gate_us=300)
    overhead=timer.overhead(reps=20)['overhead_ns']
    result={'block':a.block,'gpu':str(torch.cuda.get_device_properties(0)), 'torch':torch.__version__,'cuda':torch.version.cuda,'overhead_ns':overhead,'shapes':{}}
    shapes=[(32,8)] if a.quick or a.ncu else [(16,8),(32,8),(16,1),(32,1)]
    for B,L in shapes:
        seed=5100+(B==32)+a.block*100
        data=reference.generate_input(batch=B,ctx=80000,heads='tp8',layer='full',seed=seed,q_len=L,spread='agentic',dist='coherent',page=1)
        # Past rows only: production creates the L new rows on-chip. No padding counted.
        lengths=data['seq_lens'].cpu().tolist(); width=data['page_table'].shape[1]
        desc=[[b*width,s,min(64,n-s),n] for b,n in enumerate(lengths) for s in range(0,n,64)]
        tiles=torch.tensor(desc,dtype=torch.int32,device='cuda')
        orig=data['page_table']; sorted_pt=orig.clone(); linear_pt=orig.clone()
        start=0
        for b,n in enumerate(lengths):
            sorted_pt[b,:n]=orig[b,:n].sort().values
            linear_pt[b,:n]=torch.arange(start,start+n,device='cuda',dtype=torch.int32)
            start+=n
        pts={'real':orig,'sorted':sorted_pt,'linear':linear_pt}
        # uint32 modular sum over every past byte, for complete dataflow validation.
        refs={}
        for layout,pt in pts.items():
            total=0
            for b,n in enumerate(lengths):
                idx=pt[b,:n].long()
                for k in ('k_cache','v_cache'):
                    total+=data[k].view(torch.int32).reshape(-1,32)[idx].long().sum().item()
            refs[layout]=total%(2**32)
        arms=[]
        for mode in (0,1,2):
            for depth in (1,2,4,5,6,8):
                if mode==0 and depth>4: continue # avoid intentional register spill windows
                for ctas in (1,2,4):
                    natural=0 if mode==0 else depth*16384
                    pad=max(natural, (228*1024)//ctas-2048)
                    if pad>227*1024: continue
                    # Don't call a deep buffer a 2/4-CTA configuration if it cannot fit.
                    if natural+2048>(228*1024)//ctas: continue
                    arms.append((f'{mode}_d{depth}_c{ctas}',mode,depth,ctas,pad,'real',1))
        # Unpadded, many-CTA split-KV upper bound; same bytes, different partition count.
        for mode,depth in ((0,2),(1,2),(1,4),(2,2),(2,4)):
            for waves in (4,8):
                arms.append((f'{mode}_d{depth}_grid{waves}',mode,depth,waves,0,'real',1))
        # Locality and larger contiguous transfer controls (GROUP>1 only linear).
        for layout in ('sorted','linear'):
            for mode,depth in ((0,2),(1,4),(2,4)):
                arms.append((f'{layout}_{mode}_d{depth}',mode,depth,2,112*1024,layout,1))
        for mode in (3,4):
            for depth in (2,4,8):
                c=1 if depth==8 else 2
                arms.append((f'linear_{mode}_d{depth}',mode,depth,c,0,'linear',1))
        for depth in (2,4,8):
            arms.append((f'tma_single_d{depth}',5,depth,1 if depth==8 else 2,0,'real',1))
        # Remove checksum loads, retaining volatile copies/waits. Compare to checked versions.
        for mode,depth in ((1,4),(1,6),(2,4)):
            arms.append((f'{mode}_d{depth}_nosink',mode,depth,2,112*1024,'real',0))
        for depth in (1,2,4):
            arms.append((f'0_d{depth}_c2_nosink',0,depth,2,112*1024,'real',0))
            for waves in (4,8):
                arms.append((f'0_d{depth}_grid{waves}_nosink',0,depth,waves,0,'real',0))
        for layout in ('sorted','linear'):
            arms.append((f'{layout}_0_d2_grid8_nosink',0,2,8,0,layout,0))
        # Occupancy controls with production-like non-KV shared memory included.
        arms.append(('1_d4_grid8_prod_nosink',1,4,8,112*1024,'real',0))
        arms.append(('1_d2_grid8_qunion_nosink',1,2,8,63*1024,'real',0))
        arms.append(('1_d2_grid4_qunion_nosink',1,2,4,63*1024,'real',0))
        arms.append(('1_d2_grid4_singlevt_nosink',1,2,4,56*1024,'real',0))
        if a.only: arms=[x for x in arms if x[0] in a.only]
        if a.ncu: arms=[x for x in arms if x[0]==a.ncu]
        graphs={}; sinks={}; meta={}
        for name,mode,depth,c,pad,layout,consume in arms:
            out=torch.empty(c*sms*128,dtype=torch.int32,device='cuda')
            args=(data['k_cache'],data['v_cache'],pts[layout],tiles,out,mode,depth,c*sms,pad,consume)
            active=m.run(*args,True)
            g,_=rc.capture(lambda args=args:m.run(*args,False))
            g.replay(); torch.cuda.synchronize()
            checksum=int(out.long().sum().item())%(2**32)
            if consume and checksum!=refs[layout]:
                raise RuntimeError(f'CHECKSUM {name}: {checksum} != {refs[layout]}')
            graphs[name]=g; sinks[name]=out
            smem=max(pad,0 if mode==0 else depth*16384)
            meta[name]={'mode':mode,'depth':depth,'grid':c*sms,'resident_blocks_limit':active,'allocated_smem':smem,'layout':layout,'checksum':checksum,'checked':bool(consume),'window_bytes_per_sm':None if mode==0 else min(active,c)*depth*16384,'ldg_unroll':depth if mode==0 else None}
        print('CHECKSUM_OK',B,L,len(graphs),flush=True)
        if a.ncu:
            torch.cuda.profiler.start()
            graphs[a.ncu].replay(); torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            return
        if a.production:
            sys.path.insert(0,str(HERE.parent/'fullq8'))
            import phase0
            # These existing, independently measured lab builds are untouched.
            production={n:phase0.load(n) for n in ('base','nocomp') if L==8 or n=='base'}
            for n,mod in production.items():
                name='production_'+n
                graphs[name],sinks[name]=rc.capture(lambda mod=mod:mod.kernel_fn(data))
                meta[name]={'mode':'production','layout':'real','checked':'existing base gates; nocomp timing-only'}
        names=list(graphs); times={n:[] for n in names}
        for rep in range(a.reps):
            order=names[rep%len(names):]+names[:rep%len(names)]
            if (rep+a.block)%2: order=order[::-1]
            for n in order: times[n].append((timer.time_graph(graphs[n])-overhead)/1000)
        nbytes=sum(lengths)*256
        for name in names:
            us=statistics.median(times[name]); meta[name].update(median_us=us,tbps=nbytes/us/1e6,times_us=times[name])
            print(f'{B=} {L=} {name:25} {us:8.2f} us {nbytes/us/1e6:.3f} TB/s active={meta[name].get("resident_blocks_limit","NA")}',flush=True)
        result['shapes'][f'b{B}q{L}']={'seed':seed,'bytes':nbytes,'lengths':lengths,'page_table_sha256':hashlib.sha256(orig.cpu().numpy().tobytes()).hexdigest(),'arms':meta}
        (HERE/'results'/f'block{a.block}.json').write_text(json.dumps(result,indent=1))
        del graphs,sinks,data,pts,orig,sorted_pt,linear_pt,tiles
        torch.cuda.synchronize(); torch.cuda.empty_cache()
    print('LOADPATH_RUN_OK',flush=True)

if __name__=='__main__': main()
