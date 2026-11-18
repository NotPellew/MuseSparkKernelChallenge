"""Attribute the retained v28 single-H200 MoE trace by ordered device activity."""
import csv
import json
from pathlib import Path
import re
import sqlite3
import statistics
import sys

db, out = map(Path, sys.argv[1:])
c = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
events = []
for st, en, stream, corr, name in c.execute("""
select start,end,streamId,correlationId,value from CUPTI_ACTIVITY_KIND_KERNEL
join StringIds on demangledName=id"""):
    events.append((st,en,stream,corr,'kernel',name,None))
for st, en, stream,corr,n,kind in c.execute("select start,end,streamId,correlationId,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"):
    events.append((st,en,stream,corr,'copy',str(kind),n))
for st, en, stream,corr,n in c.execute("select start,end,streamId,correlationId,bytes from CUPTI_ACTIVITY_KIND_MEMSET"):
    events.append((st,en,stream,corr,'memset','memset',n))
api = {k:(s,e,n) for k,s,e,n in c.execute("select correlationId,start,end,value from CUPTI_ACTIVITY_KIND_RUNTIME join StringIds on nameId=id")}
regions = c.execute("select text,start,end from NVTX_EVENTS where end is not null").fetchall()
summary=[]
with (out/'h200_ops.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow('arm,op,name,stream,relative_start_us,execution_us,gap_before_us,gap_after_us,preceding_gap_evidence,following_gap_evidence,API,bytes,roofline_floor_us,execution_over_floor,floor_basis'.split(','))
    for arm,left,right in regions:
        if not arm or not re.fullmatch(r'[GL] (8192|16384) [US] [0-9]+', arm):
            continue
        ops = sorted(e for e in events if left <= e[0] and e[1] <= right)
        assert len({e[2] for e in ops})==1
        plan = [e-s for name,s,e in regions if name=='plan' and left<=s<e<=right]
        wgs = [i for i in ops if 'muse_wgs::' in i[5]]
        def gap_reason(op, prev):
            submitted=api.get(op[3])
            if not submitted: return "no matching host API"
            return "host submitted after preceding activity" if submitted[0] > prev else "already submitted; device scheduling or dependency unresolved"
        for j,op in enumerate(ops):
            start,end,stream,corr,kind,name,n=op
            prev = ops[j-1][1] if j else left
            nxt = ops[j+1] if j+1<len(ops) else None
            bytes_hbm=2*n if kind=='copy' and name=='8' else None
            if kind=='memset': bytes_hbm=n
            floor=bytes_hbm/4.8e6 if bytes_hbm is not None else None
            basis='cold memory, byte count from CUPTI' if floor is not None else 'unknown; allocation size or operation count absent from trace'
            if kind=='kernel' and arm.startswith('G ') and 'muse_wgs::' in name and corr in api:
                a,b,_=api[corr]
                launch=[int(label.split()[1]) for label,l,h in regions if label and label.startswith('launch ') and l<=a<=b<=h]
                assert len(launch)==1
                # Regroup assigns one local expert per padded token row. Two
                # projections up, one down; 4096 x 4096 weights for each.
                floor=launch[0]*6*4096**2/989e6
                basis='three BF16 GEMMs at dense H200 peak, including padding rows; omits side work'
            writer.writerow((arm,kind,name,stream,(start-left)/1000,(end-start)/1000,(start-prev)/1000,
                             ((nxt[0] if nxt else right)-end)/1000,gap_reason(op,prev),
                             gap_reason(nxt,end) if nxt else 'return to host range end',
                             api.get(corr,(0,0,''))[2],n,floor,(end-start)/1000/floor if floor else '',basis))
        summary.append(dict(arm=arm,wall_us=(right-left)/1000,host_plan_us=sum(plan)/1000,
                            before_first_WGS_us=(wgs[0][0]-left)/1000,
                            WGS_us=sum(e-s for s,e,*_ in wgs)/1000,
                            device_busy_us=sum(e-s for s,e,*_ in ops)/1000))
(out/'h200_ranges.json').write_text(json.dumps(summary,indent=2))
for group in sorted({r['arm'].rsplit(' ',1)[0] for r in summary}):
    samples=[r for r in summary if r['arm'].rsplit(' ',1)[0]==group]
    print(group, len(samples),{k:round(statistics.median(r[k] for r in samples),1) for k in samples[0] if k!='arm'})
