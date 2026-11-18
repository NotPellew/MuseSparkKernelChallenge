"""Separate planner traces. Durations and gaps come directly from Kineto records."""
import csv
import json
from pathlib import Path
import sys
import tempfile

import torch
from plan_gpu import planners

tree, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "m0e_v2g_20261116/tests"))
from regroup_cpu import load_runner, routing
r, _ = load_runner(tree)
from sglang.srt.layers.moe.muse_spark_wgs import route_plan

ids = routing("uniform", 16384, 64, 712).cuda().contiguous()
memory = {}
for name, plan in zip(("r1","v2i"), planners(r,route_plan)):
    plan(ids, 64)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    plan(ids,64)
    torch.cuda.synchronize()
    memory[name] = torch.cuda.max_memory_allocated() - before
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function("plan"):
            plan(ids,64)
            torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/"trace.json"
        prof.export_chrome_trace(str(p))
        events=json.loads(p.read_text())['traceEvents']
    def correlation(e):
        return e.get('args',{}).get('correlation')
    api={correlation(e):e for e in events if e.get('cat') in ('cuda_runtime','cuda_driver') and correlation(e) is not None}
    ops=sorted([e for e in events if e.get('cat') in ['kernel','gpu_memcpy','gpu_memset']], key=lambda e:e['ts'])
    assert ops
    rec, = [e for e in events if e.get('cat') == 'user_annotation' and e['name']=='plan' and e.get('ph')=='X']
    start = rec['ts']
    end = rec['ts']+rec['dur']
    def cause(op, prev):
        call = api.get(correlation(op))
        if not call: return 'no correlated runtime API'
        if call['ts'] > prev: return 'host API started after preceding GPU activity'
        return 'already submitted; device dependency or scheduling unresolved'
    with (out/f'local_{name}_ops.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['op','stream','relative_start_us','execution_us','wait_before_us','wait_after_us','before_reason','after_reason','host_API','bytes'])
        for i,op in enumerate(ops):
            t=op['ts']; stop=t+op['dur']
            prev=ops[i-1]['ts']+ops[i-1]['dur'] if i else start
            nxt=ops[i+1] if i+1<len(ops) else None
            w.writerow([op['name'],op['args'].get('stream'),round(t-start,3),op['dur'],round(t-prev,3),
                        round((nxt['ts'] if nxt else end)-stop,3),cause(op,prev),
                        cause(nxt,stop) if nxt else 'host synchronize and return',api.get(correlation(op),{}).get('name'),op['args'].get('bytes')])
    print(name, len(ops), memory[name])
(out/'local_peak_bytes.json').write_text(json.dumps(memory,indent=2))
