"""Attribute captured nodes via original CUDA graph node IDs and host NVTX scopes."""
import bisect
import collections
import csv
import gzip
import html
import json
from pathlib import Path
import sqlite3
import sys

from layers import intervals, write_layers, MARK

def need(value, why):
    if not value: raise ValueError(why)

def host_process(tid):
    return tid & ~0xffffff

class Scopes:
    def __init__(self, rows):
        self.starts=[]
        self.scope=[]
        self.parent=[]
        ancestors=[]
        for start,end,text in sorted(rows,key=lambda x:(x[0],-x[1])):
            while ancestors and self.scope[ancestors[-1]][1] <= start:
                ancestors.pop()
            self.starts.append(start)
            self.scope.append((start,end,text))
            self.parent.append(ancestors[-1] if ancestors else -1)
            ancestors.append(len(self.scope)-1)

    def at(self,t):
        i=bisect.bisect_right(self.starts,t)-1
        labels=[]
        while i>=0:
            a,b,text=self.scope[i]
            if a<=t<b: labels.append(text)
            i=self.parent[i]
        return labels

def exclusive(rows,lo,hi):
    events=collections.defaultdict(collections.Counter)
    for r in rows:
        events[r['start_ns']][r['phase']]+=1
        events[r['end_ns']][r['phase']]-=1
    active=collections.Counter();last=lo
    result=collections.Counter(); segments=[]
    for t,delta in sorted(events.items())+[(hi,{})]:
        phases=[p for p,v in active.items() if v>0]
        phase=phases[0] if len(phases)==1 else 'overlap' if phases else 'idle'
        if t>last:
            result[phase]+=t-last
            if segments and segments[-1][2]==phase:segments[-1]=(segments[-1][0],t,phase)
            else: segments.append((last,t,phase))
        active.update(delta);last=t
    need(sum(result.values())==hi-lo,'interval accounting')
    return {k:v/1e6 for k,v in result.items()},segments

def analyze(dbpath,out,arm,devices=8,smoke=False):
    db=sqlite3.connect(f'{Path(dbpath).resolve().as_uri()}?mode=ro&immutable=1',uri=True)
    db.row_factory=sqlite3.Row
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    strings=dict(db.execute('select id,value from StringIds'))
    groups=collections.defaultdict(list); windows=[];chunks=collections.defaultdict(list)
    for a,b,text,idx,tid in db.execute('select start,end,text,textId,globalTid from NVTX_EVENTS where end is not null'):
        text=text or strings.get(idx,'')
        if text=='E/first-token': windows.append((a,b))
        if text.startswith('E/'): groups[tid].append((a,b,text))
    need(len(windows)==1,'exactly one first token range required')
    lo,hi=windows[0]
    for tid,ranges in groups.items():
        chunks[host_process(tid)].extend((a,text) for a,b,text in ranges if lo <= a < hi and text.startswith('E/chunk/'))
    scopes={tid:Scopes(ranges) for tid,ranges in groups.items()}
    def lookup(tid,t): return scopes[tid].at(t) if tid in scopes else []
    api={};host=[]
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if table not in tables:continue
        for a,b,tid,corr,idx in db.execute(f'select start,end,globalTid,correlationId,nameId from {table} where start>=? and start<=?',(lo,hi)):
            val=(a,b,tid,strings.get(idx,''));api[host_process(tid),corr]=val
            host.append((*val,corr))
    # A node clone references its original node. Resolve within the same worker
    # since independent ranks can emit identical CUDA graph IDs.
    clones={}; origins={}
    if 'CUDA_GRAPH_NODE_EVENTS' in tables:
        for t,tid,node,original in db.execute('select start,globalTid,graphNodeId,originalGraphNodeId from CUDA_GRAPH_NODE_EVENTS order by start'):
            key=host_process(tid),node
            if original is not None and node!=original:clones[key]=original
            labels=lookup(tid,t)
            if labels and key not in origins:origins[key]=labels
    def resolve(pid,node):
        seen=set()
        fallback=[]
        while node and node not in seen:
            seen.add(node)
            if labels:=origins.get((pid,node)):
                if any(x.startswith('E/src/') for x in labels):return labels
                if not fallback:fallback=labels
            node=clones.get((pid,node))
        return fallback
    ops=[]
    for table,kind in [('CUPTI_ACTIVITY_KIND_KERNEL','kernel'),('CUPTI_ACTIVITY_KIND_MEMCPY','copy'),('CUPTI_ACTIVITY_KIND_MEMSET','set')]:
        if table not in tables:continue
        cols={r[1] for r in db.execute(f'pragma table_info({table})')}
        fields=['start','end','deviceId','streamId','globalPid','correlationId','graphNodeId' if 'graphNodeId' in cols else '0','demangledName' if kind=='kernel' else '0','bytes' if 'bytes' in cols else '0','copyKind' if 'copyKind' in cols else '0']
        for a,b,device,stream,pid,corr,node,name,byte,ck in db.execute(f"select {','.join(fields)} from {table} where end>? and start<?",(lo,hi)):
            label=strings.get(name,'') if kind=='kernel' else f'{kind}/{ck}'
            submit=api.get((pid,corr))
            live=lookup(submit[2],submit[0]) if submit else []
            source=resolve(pid,node) if node else []
            labels=source+live
            phase=next((x.removeprefix('E/src/') for x in labels if x.startswith('E/src/')),'other')
            for outer in ('attn_input_gather','attn_scatter','router_gather','final_gather'):
                if f'E/src/{outer}' in labels: phase=outer
            if phase.startswith('attention/'):
                layer=int(phase.split('/')[1]);phase='attention_full' if layer%4==1 else 'attention_swa'
            kernel=label.lower()
            if any(s in kernel for s in ('nccl','allreduce','all_reduce','reducescatter','allgather','all_gather','reduce_scatter')) and phase not in ('pool_gather','unpool_gather','expert_scatter','expert_allreduce','tp_ar','attn_input_gather','attn_scatter','router_gather','final_gather'):
                phase='other_collective'
            if 'grouped_projection' in kernel or 'grouped_gather' in kernel or 'marlin' in kernel: phase='experts'
            if phase=='other' and ('rmsnorm' in kernel or 'rms_norm' in kernel): phase='norm'
            if MARK.search(label): phase='diagnostic_marker'
            ops.append(dict(device=device,pid=pid,stream=stream,start_ns=max(lo,a),end_ns=min(hi,b),duration_ns=min(hi,b)-max(lo,a),kind=kind,name=label,bytes=byte,phase=phase,origin='graph' if source else 'live' if live else 'kernel-only',submit_ns=submit[0] if submit else None,graph_node=node,chunk=next((s for s in live if s.startswith('E/chunk/')),''),layer=next((s for s in labels if s.startswith('E/layer/')),'')))
    lanes=collections.defaultdict(list);dev=collections.defaultdict(list)
    for r in ops:
        lanes[r['device'],r['stream']].append(r);dev[r['device']].append(r)
    need(set(dev)==set(range(devices)),'incomplete physical GPU trace')
    for gpu,rows in dev.items():
        kernels=[r for r in rows if r['kind']=='kernel']
        need(kernels,'no kernels')
        if arm in ('B','E') or smoke: need(any(r['graph_node'] for r in kernels),'no graph-node activity')
        if smoke:
            need(any(r['phase']=='attention-test' and r['origin']=='graph' for r in kernels),'lost child graph provenance')
        pids={r['pid'] for r in kernels}
        expected=[f'E/chunk/{n}/{min(16384,74160-n)}' for n in range(0,74160,16384)]
        need(any([s for t,s in sorted(chunks[pid])]==expected for pid in pids),f'GPU {gpu} chunk inventory')
        ranks={name for tid,ranges in groups.items() if host_process(tid) in pids
               for a,b,name in ranges if lo<=a<hi and name.startswith('E/rank/')}
        need(ranks=={f'E/rank/{gpu}'},f'physical GPU {gpu} vs target TP rank {ranks}')
        observed=collections.defaultdict(set)
        for r in kernels:
            observed[r['chunk'],r['phase']].add(r['layer'])
        for chunk_label in expected:
            for phase in ('qkv','out_proj','attention_full','attention_swa'):
                required={f'E/layer/{i}' for i in range(6) if phase not in ('attention_full','attention_swa')
                          or (i%4==1)==(phase=='attention_full')}
                need(required<=observed[chunk_label,phase],f'GPU {gpu} incomplete {chunk_label} {phase} graph coverage')
        if smoke:continue
        names=[r['name'].lower() for r in kernels]
        need(any('grouped_projection' in n for n in names) if arm in ('B','E') else any('marlin' in n for n in names) and all('grouped_projection' not in n for n in names),f'GPU {gpu} expert path')
        marker='grouped_projection' if arm in ('B','E') else 'marlin'
        for chunk_label in expected:
            need(any(r['chunk']==chunk_label and marker in r['name'].lower() for r in kernels),
                 f'GPU {gpu} {chunk_label} no {marker} launch')
        for phase in ('attention_swa','attention_full','qkv','out_proj','router'):
            need(any(r['phase']==phase for r in rows),f'GPU {gpu} missing {phase}')
        if arm in ('B','E'):
            for phase in (('pool_gather','attn_input_gather','expert_scatter') if arm=='E' else ('pool_gather','unpool_gather','expert_scatter')):
                need(any(r['phase']==phase for r in rows),f'GPU {gpu} missing {phase}')
    out=Path(out)
    marks=intervals(ops,devices)
    write_layers(out/'layers.csv',marks)
    if arm=='E' and not smoke:
        for gpu in range(devices):
            for i in range(5):
                chunk=f'E/chunk/{16384*i}/{min(16384,74160-16384*i)}'
                actual={r['layer'] for r in dev[gpu] if r['chunk']==chunk and r['phase']=='attn_input_gather' and r['kind']=='kernel' and r['graph_node']}
                need(actual=={f'E/layer/{l}' for l in range(6)},('E residual path',gpu,i,actual))
    clock0=lo
    with gzip.open(out/'operations.csv.gz','wt') as f:
        writer=csv.DictWriter(f,list(ops[0])+['gap_before_ns','gap_after_ns','gap_basis','subsequent_gap_basis','link_floor_ns'])
        writer.writeheader()
        for lane,rows in sorted(lanes.items()):
            rows.sort(key=lambda r:r['start_ns'])
            def gap(left,right):
                if left is None or right is None:return 'window boundary'
                if right['submit_ns'] is None:return 'submission unavailable'
                return 'later host submission' if right['submit_ns']>left['end_ns'] else 'already submitted; dependency or device scheduling unresolved'
            for i,r in enumerate(rows):
                before=rows[i-1] if i else None
                after=rows[i+1] if i+1<len(rows) else None
                hostcopy=r['name'] in ('copy/1','copy/2')
                writer.writerow(dict(**r,gap_before_ns=max(0,r['start_ns']-(before['end_ns'] if before else lo)),gap_after_ns=max(0,(after['start_ns'] if after else hi)-r['end_ns']),gap_basis=gap(before,r),subsequent_gap_basis=gap(r,after),link_floor_ns=r['bytes']/64 if hostcopy else ''))
    with gzip.open(out/'host-apis.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['start_ns','end_ns','thread','api','correlation']);w.writerows(sorted(host))
    time,segments=exclusive(ops,lo,hi)
    per={};bars=[]
    for gpu,rows in sorted(dev.items()):
        per[gpu],seg=exclusive(rows,lo,hi)
        bars.append((str(gpu),seg))
    colors={'idle':'#eee','overlap':'#9e9ea8','experts':'#156b72','attention_full':'#e58431','attention_swa':'#ffd298','other':'#575c66'}
    # Zoomable full-resolution vector lanes; duration is measured wall time.
    with gzip.open(out/'lanes.svg.gz','wt') as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {30+len(bars)*23}">')
        for i,(gpu,segs) in enumerate(bars):
            y=12+23*i;f.write(f'<text x="2" y="{y+12}">GPU {gpu}</text>')
            for a,b,ph in segs:
                color=colors.get(ph,'#5689b4')
                f.write(f'<rect x="{65+1120*(a-lo)/(hi-lo):.3f}" y="{y}" width="{1120*(b-a)/(hi-lo):.4f}" height="14" fill="{color}"><title>{html.escape(ph)} {(b-a)/1e6:.4f} ms</title></rect>')
        f.write('</svg>')
    # Stream boxes are clipped to the client window. The raw report retains
    # CUDA event dependencies; a time coincidence is insufficient for an arrow.
    with gzip.open(out/'streams.svg.gz','wt') as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {25+len(lanes)*18}">')
        for i,((device,stream),rows) in enumerate(sorted(lanes.items())):
            y=5+i*18
            f.write(f'<text x="1" y="{y+11}" font-size="10">GPU {device} s{stream}</text>')
            for r in rows:
                x=85+1100*(r['start_ns']-lo)/(hi-lo)
                w=1100*r['duration_ns']/(hi-lo)
                color=colors.get(r['phase'],'#5689b4')
                f.write(f'<rect x="{x:.4f}" y="{y}" width="{w:.4f}" height="12" fill="{color}"><title>{html.escape(r["phase"])} {r["duration_ns"]} ns</title></rect>')
        f.write('</svg>')
    if 'OSRT_API' in tables:
        with gzip.open(out/'host-os-waits.csv.gz','wt') as f:
            w=csv.writer(f);w.writerow(['start_ns','end_ns','thread','api'])
            for a,b,tid,idx in db.execute('select start,end,globalTid,nameId from OSRT_API where end>? and start<?',(lo,hi)):
                w.writerow([a,b,tid,strings.get(idx,'')])
    if 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION' in tables:
        with gzip.open(out/'synchronization.csv.gz','wt') as f:
            cur=db.execute('select * from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where end>? and start<?',(lo,hi))
            w=csv.writer(f);w.writerow([c[0] for c in cur.description]);w.writerows(cur)
    with gzip.open(out/'by-chunk.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['gpu','chunk','phase','count','sum_op_ns'])
        work=collections.defaultdict(lambda:[0,0])
        for r in ops:
            cell=work[r['device'],r['chunk'],r['phase']]
            cell[0]+=1;cell[1]+=r['duration_ns']
        for k,v in sorted(work.items()):w.writerow([*k,*v])
    phase_floors(ops,out,arm)
    emit_collectives(ops,out)
    starts=collections.defaultdict(list)
    for r in ops:starts[r['start_ns']].append(r)
    with gzip.open(out/'idle.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['start_ns','end_ns','ns','next_gpu','next_submit_ns','observation'])
        for a,b,phase in segments:
            if phase!='idle':continue
            for nxt in starts.get(b,[{}]):
                submit=nxt.get('submit_ns')
                why='window edge or no correlation' if submit is None else 'successor submitted during gap' if submit>a else 'successor already submitted'
                w.writerow([a,b,b-a,nxt.get('device'),submit,why])
    result=dict(ms=(hi-lo)/1e6,exclusive_ms=time,per_device=per,ops=len(ops),window=[lo,hi])
    (out/'phase.json').write_text(json.dumps(result,indent=2))
    db.close()
    return result,marks
def phase_floors(ops,out,arm):
    buckets=collections.defaultdict(list)
    for r in ops:
        buckets[r['device'],r['chunk'],r['layer'],r['phase']].append((r['start_ns'],r['end_ns']))
    with gzip.open(out/'phase-floors.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['gpu','chunk','layer','phase','ops','union_ns','reference_ns','union_over_reference','basis'])
        for key,rows in sorted(buckets.items()):
            gpu,chunk,layer,phase=key
            end=-1;busy=0
            for a,b in sorted(rows):
                busy+=max(0,b-max(a,end));end=max(end,b)
            ref=0;basis='geometry unavailable or shared fused operation'
            if chunk and layer:
                prefix,t=map(int,chunk.split('/')[-2:])
                if phase in ('attention_full','attention_swa'):
                    pairs=t*(2*prefix+t+1)//2
                    if phase=='attention_swa':
                        cold=max(0,min(t,2048-prefix))
                        pairs=cold*(2*prefix+cold+1)//2+(t-cold)*2048
                    ref=4*1024*pairs/1979e3;basis='useful QK+PV at dense FP8 peak; excludes softmax'
                elif phase in ('pool','unpool','qkv','out_proj','router'):
                    work={'pool':2*8192*4096,'unpool':2*8192*4096,'qkv':2*8192*2304,
                          'out_proj':2*1024*8192,'router':4*8192*256}[phase]
                    rows_used=(t+7)//8 if arm in ('B','E') and phase in ('pool','unpool') else t
                    ref=work*rows_used/989.5e3;basis='useful GEMM geometry at dense BF16 peak'
                elif phase in ('tp_ar','pool_gather','unpool_gather','expert_scatter','expert_allreduce','attn_input_gather','attn_scatter','router_gather','final_gather'):
                    width=8192 if phase in ('tp_ar','unpool_gather','attn_input_gather','attn_scatter','router_gather','final_gather') else 4096
                    factor=2 if phase in ('tp_ar','expert_allreduce') else 1
                    ref=2*t*width*(7/8)*factor/450;basis='one ring-equivalent transfer per rank at 450 GB/s; algorithm-dependent'
                elif phase=='experts':
                    basis='local real route counts unavailable'
            w.writerow([*key,len(rows),busy,ref or '',busy/ref if ref else '',basis])

def emit_collectives(ops,out):
    # Only align identified launches of the same kernel in the same logical
    # call. Missing labels or a different per-rank count leave no skew estimate.
    grouped=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in ops:
        if r['kind']=='kernel' and r['phase'] in ('pool_gather','unpool_gather','expert_scatter','expert_allreduce','tp_ar','other_collective','attn_input_gather','attn_scatter','router_gather','final_gather'):
            key=(r['chunk'],r['layer'],r['phase'],r['name'])
            grouped[key][r['device']].append((r['start_ns'],r['end_ns']))
    with gzip.open(out/'collective-arrivals.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['chunk','layer','phase','kernel','ordinal','ranks','entry_skew_ns','all_active_ns','exit_skew_ns'])
        for key,gpus in grouped.items():
            if not all(key[:2]) or set(gpus)!=set(range(8)) or len({len(v) for v in gpus.values()})!=1:
                w.writerow([*key,'',len(gpus),'','','']);continue
            for index,intervals in enumerate(zip(*(sorted(v) for v in gpus.values()))):
                a,b=zip(*intervals)
                w.writerow([*key,index,8,max(a)-min(a),max(0,min(b)-max(a)),max(b)-min(b)])

if __name__=='__main__':analyze(sys.argv[1],sys.argv[2],sys.argv[3])
