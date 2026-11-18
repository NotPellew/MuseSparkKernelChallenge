"""Exercise the request parser, trace joins and sealed decision on synthetic sides."""
import collections
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler,HTTPServer

import arm
import hardware
import score
import trace
import weights
import window
from setup import box

rejects=[]
def reject(name,fn):
    try: fn()
    except (ValueError,KeyError,StopIteration):
        rejects.append(name);return
    raise AssertionError('accepted '+name)

ARGS={'tp_size':8,'ep_size':8,'chunked_prefill_size':16384,'context_length':131072,'speculative_algorithm':'DFLASH','moe_runner_backend':'marlin','speculative_num_draft_tokens':8,'quantization':'modelopt_fp4','kv_cache_dtype':'fp8_e4m3','mem_fraction_static':.85,'end':True}
def startup(side):
    lines=['server_args='+str(ARGS)]
    for i in range(8):
        rank=f'TP{i} EP{i}]'
        lines.append(rank+' Init parallel ends')
        if side=='B':
            lines.extend([rank+' [fast-moe] 60 experts layers: 60 fast, 0 stock Marlin',
                          rank+' [row-shard] on (62 layers, TP8)'])
    return '\n'.join(lines)+'\n'
def chunk_log(side):
    return ''.join(f'Prefill batch, #new-token: {n}, #cached-token: 0, cuda graph: {side=="B"}, end\n' for n in arm.CHUNKS)
def dump(p,v):p.write_text(json.dumps(v))

def sqlite_fixture(d,side):
    db=sqlite3.connect(d/'request.sqlite')
    for sql in ['StringIds(id,value)','NVTX_EVENTS(start,end,text,textId,globalTid)',
                'CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId)',
                'CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId,streamId,globalPid,correlationId,graphNodeId,demangledName)',
                'CUDA_GRAPH_NODE_EVENTS(start,globalTid,graphNodeId,originalGraphNodeId)']:
        db.execute('create table '+sql)
    def add(table,*vals):
        db.execute('insert into '+table+' values ('+','.join('?' for _ in vals)+')',vals)
    for i,n in enumerate(('cudaGraphLaunch','gemm','ncclKernel','muse_wgs::grouped_projection' if side=='B' else 'marlin_gemm')):add('StringIds',i,n)
    lo=10**8; wall=(6 if side=='B' else 7)*10**9
    add('NVTX_EVENTS',lo,lo+wall,'E/first-token',None,1)
    for gpu in range(8):
        pid=(gpu+1)<<24;tid=pid+4
        for c,rows in enumerate(arm.CHUNKS):
            at=lo+1+c*(wall//5)
            add('NVTX_EVENTS',at,at+10000,f'E/rank/{gpu}',None,tid)
            add('NVTX_EVENTS',at+1,at+9999,f'E/chunk/{16384*c}/{rows}',None,tid)
            phases=['attention/0','attention/1','qkv','out_proj','router','draft_fc','experts','tp_ar']
            if side=='B':phases+=['pool_gather','unpool_gather','expert_scatter']
            phases=[(1,ph) for ph in phases if ph not in ('attention/0','attention/1','qkv','out_proj')]
            for layer in range(62):phases.extend((layer,ph) for ph in (f'attention/{layer}','qkv','out_proj'))
            for k,(layer,ph) in enumerate(phases):
                node=1000*c+k+1
                creation=-200000+200*node
                name=3 if ph=='experts' else 2 if ph.endswith('gather') or ph in ('tp_ar','expert_scatter') else 1
                # Each logical phase has an original node, a clone, and a real
                # runtime launch with the live chunk. The labeled sizes are fake.
                add('NVTX_EVENTS',creation,creation+50,f'E/layer/{layer}',None,tid)
                add('NVTX_EVENTS',creation+1,creation+49,'E/src/'+ph,None,tid)
                add('CUDA_GRAPH_NODE_EVENTS',creation+2,tid,node,None)
                add('CUDA_GRAPH_NODE_EVENTS',creation+60,tid,node+10000,node)
                add('CUPTI_ACTIVITY_KIND_RUNTIME',at+2+k,at+3+k,tid,node,0)
                t=at+1000+k*100000+gpu
                add('CUPTI_ACTIVITY_KIND_KERNEL',t,t+80000,gpu,7,pid,node,node+10000,name)
    db.commit();db.close()
    return trace.analyze(d/'request.sqlite',d,side)

def hardware_files(out):
    (out/'gpus.csv').write_text(''.join(f'{i}, NVIDIA H200, 143771\n' for i in range(8)))
    (out/'topology.txt').write_text('\n'.join(f'GPU{i} '+' '.join('X' if j==i else 'NV18' for j in range(8)) for i in range(8)))
    for i in range(8):(out/f'steps-{i}.csv').write_text('3200, 1320\n3200, 1335\n')
    (out/'clock.txt').write_text('1320 3200\n')
    p4=''.join(f'{i}, 2026-11-18, 1320 MHz, 3200 MHz, 0x00000002, 90 %, 300 W\n' for _ in range(12) for i in range(8))
    return p4

def chain(out):
    p4=hardware_files(out)
    (out/'verified-weights.txt').write_text('VERIFIED_BYTES 542814740961')
    (out/'order.txt').write_text('\n'.join(score.ORDER)+'\n')
    installed=json.loads((box/'installed.json').read_bytes())
    for entry in score.ORDER:
        d=out/entry;d.mkdir()
        mode,side=entry.split('-')
        mode='clean' if mode.startswith('b') else mode
        key=('B' if side=='B' else 'A')+'-'+('trace' if mode=='trace' else 'clean')
        dump(d/'sources.json',installed[key])
        log=startup(side)
        records=[]
        for seed in [5300]+([] if mode=='warm' else [6201] if mode=='trace' else score.SEEDS):
            a=len(log);log+=chunk_log(side)
            r=dict(seed=seed,prompt=arm.N,completion=220,cached=0,prompt_sha256=hashlib.sha256(arm.payload_for(seed)).hexdigest(),
                   ttft_s=6 if side=='B' else 7,e2e_s=10,first_count=1,log_span=[a,len(log)],chunks=arm.shape_gate(log[a:],side))
            records.append(r)
            if seed!=5300:(d/f'p4-{seed}.csv').write_text(p4)
        dump(d/'arm.json',dict(mode=mode,arm=side,warm=records[0],trials=records[1:]))
        (d/'server.log').write_text(log)
        if mode=='trace':sqlite_fixture(d,side)
    verdict=score.evaluate(out)
    assert verdict['verdict']=='PROFILE_READY' and verdict['next_investigation']=='all GPUs idle'
    def altered(path,change):
        old=path.read_bytes();path.write_bytes(change(old))
        try:return score.evaluate(out)
        finally:path.write_bytes(old)
    reject('missing rank',lambda:altered(out/'trace-B/server.log',lambda b:b.replace(b'TP7 EP7]',b'unknown]')))
    reject('missing physical GPU',lambda:trace.analyze(out/'trace-B/request.sqlite',out,'B',devices=9))
    reject('clock drift',lambda:altered(out/'b0-B/p4-6201.csv',lambda b:b.replace(b'1320 MHz',b'1321 MHz',1)))
    reject('wrong path',lambda:altered(out/'b0-B/server.log',lambda b:b.replace(b'60 fast',b'59 fast')))
    reject('warm cache',lambda:altered(out/'b0-A/arm.json',lambda b:b.replace(b'"cached": 0',b'"cached": 16')))
    reject('wrong sources',lambda:altered(out/'trace-B/sources.json',lambda b:b.replace(b'python/sglang',b'bad',1)))
    reject('stale order',lambda:altered(out/'order.txt',lambda b:b.replace(b'b0-A2',b'b0-A')))
    reject('missing clock samples',lambda:altered(out/'b0-A/p4-6201.csv',lambda b:b''))
    assert altered(out/'b1-A2/arm.json',lambda b:b.replace(b'"ttft_s": 7',b'"ttft_s": 8'))['verdict']=='INCONCLUSIVE'
    # A much faster clean B makes the physical trace overhead exceed 35%.
    receipts=[out/'b0-B/arm.json',out/'b1-B/arm.json']
    clean=[p.read_bytes() for p in receipts]
    for p,data in zip(receipts,clean):p.write_bytes(data.replace(b'"ttft_s": 6',b'"ttft_s": 4'))
    assert score.evaluate(out)['verdict']=='INCONCLUSIVE'
    for p,data in zip(receipts,clean):p.write_bytes(data)
    p=out/'trace-B/phase.json';original=p.read_bytes()
    reject('raw trace mismatch',lambda:altered(p,lambda b:json.dumps({**json.loads(b),'ops':1}).encode()))
    ph=json.loads(original);ph['exclusive_ms']={'overlap':ph['ms']};dump(p,ph)
    assert score.evaluate(out)['verdict']=='INCONCLUSIVE'
    p.write_bytes(original)

def streamed(d):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert len(payload['input_ids'])==74160 and payload['stream']
            with (d/'server.log').open('a') as f:f.write(chunk_log('B'))
            self.send_response(200);self.end_headers()
            for n in (0,1,220):
                self.wfile.write(('data: '+json.dumps({'meta_info':{'completion_tokens':n,'prompt_tokens':74160,'cached_tokens':0}})+'\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
    (d/'server.log').touch();arm.OUT=d
    with HTTPServer(('127.0.0.1',0),Handler) as http:
        thread=threading.Thread(target=http.handle_request);thread.start()
        arm.URL='http://127.0.0.1:'+str(http.server_port)
        r=arm.request(6201,'B');thread.join()
    assert r['first_count']==1 and r['completion']==220 and r['prompt']==74160

if __name__=='__main__':
    arm.PROMPTS=Path(sys.argv[1])
    with tempfile.TemporaryDirectory(dir=os.environ['DEV_JOB_SCRATCH']) as scratch:
        root=Path(scratch);chain(root);streamed(root)
        rec=dict(start_request_epoch=100,deadline_epoch=7300,stop_fuse_epoch=7000,
                 quote_epoch=99,usd_per_gpu_hour=1.88,provider_max_usd_per_gpu_hour=2.99,
                 gpu_count=8,one_start_per_hour_checked=True,independent_fuse_read_back=True,bounded_idle_setting_verified=True)
        assert window.window(rec,200)==6500
        for field,bad in [('deadline_epoch',8000),('stop_fuse_epoch',7299),('usd_per_gpu_hour',3),('provider_max_usd_per_gpu_hour',3),('gpu_count',1),('independent_fuse_read_back',False)]:
            reject('release '+field,lambda:window.window({**rec,field:bad},200))
        reject('body expired',lambda:window.window(rec,7000))
        for side in ('target','draft'):
            (root/side).mkdir();(root/side/'blob').write_bytes(b'x')
        meta={'bytes':1,'sha256':hashlib.sha256(b'x').hexdigest(),'git':None}
        inv={k:{'blob':meta} for k in ('target','draft')}
        assert weights.check(root,inv)==2
        (root/'target/blob').write_bytes(b'y');reject('corrupt model',lambda:weights.check(root,inv))
    print('PASS: streamed HTTP request, 10 loads, two eight-device SQL fixtures, clean timing and A/A, trace overhead, attribution and sealed resource bounds')
    print('Rejected:',', '.join(rejects))
