"""One isolated launch. Profile only submission through first streamed token."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

from setup import require
from setup import box
OUT=Path('/out')
URL='http://127.0.0.1:30000'
N=74160
CHUNKS=[16384]*4+[8624]
FLAGS=json.loads((box/'launch.json').read_text())
def path_gate(log,arm):
    args_line=next(l for l in log.splitlines() if 'server_args={' in l)
    # Restrict the check to documented scalar fields. Some other printed values
    # are repr() of enums and cannot be parsed as a Python literal.
    for key,val in {'tp_size':8,'ep_size':8,'chunked_prefill_size':16384,'context_length':131072,
                    'speculative_algorithm':'DFLASH','moe_runner_backend':'marlin','speculative_num_draft_tokens':8,
                    'quantization':'modelopt_fp4','kv_cache_dtype':'fp8_e4m3','mem_fraction_static':0.85}.items():
        require(f"'{key}': {val!r}," in args_line,(key,val))
    for rank in range(8):
        lines=[l for l in log.splitlines() if f'TP{rank} EP{rank}]' in l]
        require(lines,('missing rank',rank))
        fast=any('[fast-moe] 60 experts layers: 60 fast, 0 stock Marlin' in l for l in lines)
        shard=any('[row-shard]' in l and '62 layers, TP8' in l for l in lines)
        require((fast,shard)==((arm=='B'),(arm=='B')),('wrong path',rank,arm))
def shape_gate(log,arm):
    chunks=[(int(a),b=='True') for a,b in re.findall(r'Prefill batch[^\n]*?#new-token: (\d+),[^\n]*?cuda graph: (True|False)',log)]
    require([a for a,b in chunks]==CHUNKS,('different prefill schedule',chunks))
    if arm=='B':
        require(all(v for _,v in chunks),'B prefill graph fallback')
    return chunks
PROMPTS=Path('/tmp/e-prompts')
def payload_for(seed):
    body=(PROMPTS/f'{seed}.json').read_bytes()
    expected=json.loads((box/'prompts.sha256.json').read_bytes())[str(seed)]
    require(hashlib.sha256(body).hexdigest()==expected,'prompt fingerprint')
    return body

def request(seed,arm,trace=False):
    payload=payload_for(seed)
    req=urllib.request.Request(URL+'/generate',data=payload,headers={'Content-Type':'application/json'})
    begin=(OUT/'server.log').stat().st_size
    if trace:
        from torch.cuda.nvtx import range as nv_range
    else:
        nv_range=lambda name: contextlib.nullcontext()
    meta=None
    with contextlib.ExitStack() as stack:
        outer=contextlib.ExitStack(); stack.enter_context(outer)
        outer.enter_context(nv_range('E_CAPTURE'))
        if trace: time.sleep(3)
        with nv_range('E/first-token'):
            start=time.monotonic_ns()
            response=stack.enter_context(urllib.request.urlopen(req,timeout=180))
            def chunks():
                for ln in response:
                    if not ln.startswith(b'data:'): continue
                    line=ln[5:].strip()
                    if line==b'[DONE]':return
                    event=json.loads(line)
                    yield event['meta_info']
                raise ValueError('stream ended before the completion marker')
            events=chunks()
            meta=next(x for x in events if x.get('completion_tokens',0)>0)
            first_ns=time.monotonic_ns()
            first_count=meta['completion_tokens']
        if trace: time.sleep(2)
        outer.close()
        for meta in events: pass
    end=time.monotonic_ns()
    require(meta['prompt_tokens']==N and meta['completion_tokens']==220 and meta['cached_tokens']==0,('request',meta['prompt_tokens'],meta['completion_tokens'],meta['cached_tokens']))
    with (OUT/'server.log').open('rb') as f:
        f.seek(begin); data=f.read(); lines=data.decode(errors='replace')
    return dict(seed=seed,prompt_sha256=hashlib.sha256(payload).hexdigest(),first_count=first_count,
                ttft_s=(first_ns-start)*1e-9,e2e_s=(end-start)*1e-9,completion=220,prompt=N,cached=0,
                chunks=shape_gate(lines,arm),log_span=[begin,begin+len(data)])
def main(arm,mode):
    env=os.environ.copy()
    env.update(FLAGS['env'],PYTHONPATH='/sgl-workspace/sglang/python',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    cmd=[sys.executable,'-B','-m','sglang.launch_server',*FLAGS['args'],'--host','127.0.0.1','--port','30000']
    with (OUT/'server.log').open('xb') as log:
        server=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(900):
                require(server.poll() is None,'server exited during startup')
                log_text=(OUT/'server.log').read_text(errors='replace')
                if 'The server is fired up and ready to roll!' in log_text:
                    break
                time.sleep(1)
            else: raise TimeoutError('server not ready')
            path_gate(log_text,arm)
            print(f'[path] {arm}: eight ranks and judge arguments verified',flush=True)
            warm=request(5300,arm)
            trials=[]
            if mode!='warm':
                for seed in ([6201] if mode=='trace' else [6201,6202,6203]):
                    with (OUT/f'p4-{seed}.csv').open('x') as clock:
                        proc=subprocess.Popen(['nvidia-smi','--query-gpu=index,timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu,power.draw','--format=csv,noheader','-lms','100'],stdout=clock)
                        try:
                            trials.append(request(seed,arm,mode=='trace'))
                            require(proc.poll() is None,'P4 logger exited')
                        finally:
                            proc.terminate();proc.wait(timeout=10)
            (OUT/'arm.json').write_text(json.dumps(dict(arm=arm,mode=mode,warm=warm,trials=trials),indent=2))
        finally:
            if server.poll() is None:
                os.killpg(server.pid,signal.SIGTERM)
                try: server.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid,signal.SIGKILL);server.wait()
if __name__=='__main__': main(*sys.argv[1:])
