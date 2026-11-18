"""Add cold-bandwidth lower bounds from the known planner buffers and CUPTI byte counts."""
import csv
import json
from pathlib import Path
import sys

p = Path(__file__).resolve().parents[1]
ev = p/'evidence'
sys.path.insert(0, str(p.parent/'m0e_v2g_20261116/tests'))
from regroup_cpu import routing
from collections import Counter
m,k,e,tile,lo=16384,8,32,256,64
ids=routing("uniform",m,lo,712)
cnt=Counter((ids-lo).flatten().tolist())
routes=sum(cnt[x] for x in range(e))
rows=sum(64*(-(-cnt[x]//64)) for x in range(e))
n=m*k
hist=4*(n//tile)*e
# Count each logical array once. Reuse can put reads in L2; no bandwidth
# fraction is implied by this compulsory-byte model. Exclude launch overhead.
sizes={
    '_count_tiles': (4*n+hist,'read ids and write tile histograms'),
    '_prefix_tiles': (2*hist,'read and write every histogram entry'),
    '_init_rows': (rows*(8+4*k+4*k)+4*e,'write token ids, route ids and weights; read final counts'),
    '_scatter_tile': (8*n+8*routes+hist,'read ids, write positions and live row tokens; read histogram prefixes'),
}
for arm in ('r1','v2i'):
    inp=ev/f'local_{arm}_ops.csv'
    records=list(csv.DictReader(inp.open()))
    for r in records:
        size,basis=sizes.get(r['op'],(None,'unknown; launched library kernel has no operand sizes in this trace'))
        if r['bytes']:
            b=int(r['bytes'])
            if 'DtoD' in r['op']: size,basis=2*b,'device copy read and write'
            elif 'Memset' in r['op']: size,basis=b,'device fill'
            else: basis='host transfer; PCIe service and latency unknown'
        floor=size/896000 if size else None
        r.update(cold_bytes=size,cold_floor_us=round(floor,6) if floor else None,
                 execution_over_cold_floor=round(float(r['execution_us'])/floor,3) if floor else None,
                 floor_basis=basis)
    with (ev/f'{arm}_floors.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
(ev/'profile_shape.json').write_text(json.dumps(dict(tokens=m, local_routes=routes, padded_rows=rows)))
