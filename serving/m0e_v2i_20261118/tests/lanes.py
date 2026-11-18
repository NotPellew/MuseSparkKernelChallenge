"""Draw measured widths; all events fit on a single GPU stream per trace."""
import csv
from html import escape
from pathlib import Path
import sqlite3

out = Path(__file__).resolve().parents[1] / 'evidence'
repo = out.parents[2]
db = repo / 'h200/results/m0e_20261116T090449Z/raw_results/50_v2e/nsys/run/v2e.sqlite'
c = sqlite3.connect(f'file:{db}?mode=ro&immutable=1', uri=True)
def draw(name, title, lanes, duration):
    # Every x and width below comes from the trace timestamps.
    a = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="172" viewBox="0 0 940 172">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="sans-serif" fill="#122332"><text x="12" y="23" font-size="15">'+escape(title)+'</text>']
    x0,scale=115,805/duration
    for k in range(6):
        x=x0+805*k/5
        a += [f'<line x1="{x}" x2="{x}" y1="36" y2="122" stroke="#d7dee1"/>',
              f'<text x="{x}" y="141" font-size="11" text-anchor="middle">{duration*k/5:.0f}</text>']
    for i,(label,events) in enumerate(lanes):
        y=47+i*35
        a += [f'<text x="10" y="{y+14}" font-size="12">{escape(label)}</text>']
        for t,w,kind,color in events:
            a.append(f'<rect x="{x0+t*scale}" width="{w*scale}" y="{y}" height="20" fill="{color}"><title>{escape(kind)}, {t:.2f}–{t+w:.2f} µs</title></rect>')
    a += ['<text x="920" y="161" font-size="11" text-anchor="end">Elapsed microseconds</text></g></svg>']
    (out/name).write_text('\n'.join(a))
case='G 16384 U 2'
t0,t1=c.execute('select start,end from NVTX_EVENTS where text=?',(case,)).fetchone()
host=[((t-t0)/1000,(u-t)/1000,n,'#e29035' if n=='plan' else '#588498') for n,t,u in c.execute("select text,start,end from NVTX_EVENTS where start>=? and end<=? and text!=?",(t0,t1,case))]
gpu=[]
for r in csv.DictReader((out/'h200_ops.csv').open()):
    if r['arm']!=case: continue
    n=r['name']
    gpu.append((float(r['relative_start_us']),float(r['execution_us']),n,'#144c65' if 'muse_wgs::' in n else '#e29035'))
draw('h200_lane.svg','Retained H200 prefill MoE call · uniform routes · 16,384 tokens', [('Host ranges',host),('GPU stream',gpu)],(t1-t0)/1000)
local=[]
right=0
for name in ('r1','v2i'):
    events=[]
    for r in csv.DictReader((out/f'local_{name}_ops.csv').open()):
        t,w=map(float,(r['relative_start_us'],r['execution_us']))
        events.append((t,w,r['op'],'#144c65' if name=='r1' else '#ac5a18'))
        right=max(right,t+w+float(r['wait_after_us']))
    local.append((name+' GPU',events))
draw('local_lane.svg','Local planner · separate profiled calls · 16,384 tokens · host overhead included on time axis',local,right)
