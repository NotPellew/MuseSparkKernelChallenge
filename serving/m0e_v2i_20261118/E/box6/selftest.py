"""Exercise the checkpoint builder, release limits and full three-arm offline reader."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import tempfile

import arm
import layers
import score
import stage_weights as sw
from setup import box
from window import epochs,window

R=1795000000
PLAN=json.loads((box/"checkpoint.json").read_bytes())
PROMPTS=json.loads((box/"prompts.sha256.json").read_bytes())
ARGS=dict(tp_size=8,ep_size=8,chunked_prefill_size=16384,context_length=98304,speculative_algorithm=None,
          moe_runner_backend="marlin",language_only=True,attention_backend="fa3",quantization="modelopt_fp4",
          kv_cache_dtype="fp8_e4m3",mem_fraction_static=.85,done=True)


def reject(label,fn):
    try: fn()
    except (ValueError,KeyError,FileNotFoundError,StopIteration,AssertionError):
        print("REJECT",label)
    else: raise AssertionError("accepted: "+label)


def receipt():
    body,fuse,deadline=epochs(R,"2.14")
    return dict(start_request_epoch=R,body_end_epoch=body,stop_fuse_epoch=fuse,deadline_epoch=deadline,
                quote_epoch=R-15,usd_per_gpu_hour="1.88",provider_max_usd_per_gpu_hour="2.14",region="eu-north1",
                gpu_count=8,instance_id="fixture",stage_sha256="a"*64,one_start_per_hour_checked=True,
                independent_fuse_read_back=True,bounded_idle_setting_verified=True)


def stage_test(root):
    src=root/"source";src.mkdir()
    cfg=Path(__file__).resolve().parents[3]/"m0_20261104_realprobe/manifest/official/config.json"
    (src/"config.json").write_bytes(cfg.read_bytes())
    names=["model.language_model.layers.0.w","model.language_model.layers.6.w","lm_head.weight"]
    hdr={n:dict(dtype="U8",shape=[2],data_offsets=[i*2,i*2+2]) for i,n in enumerate(names)}
    header=json.dumps(hdr).encode();header+=b" "*(-len(header)%8)
    shard="weights.safetensors";(src/shard).write_bytes(struct.pack("<Q",len(header))+header+b"abXXcd")
    (src/sw.INDEX).write_bytes(sw.serialized({"weight_map":dict.fromkeys(names,shard)}))
    wanted={names[i]:dict(file=shard,dtype="U8",shape=[2],start=8+len(header)+2*i,end=10+len(header)+2*i) for i in (0,2)}
    plan=dict(tensors=wanted,files={f.name:dict(bytes=f.stat().st_size,sha256=sw.digest(f),git=None) for f in src.iterdir()})
    out=root/"model";sha=sw.build(out,plan,src)
    assert sw.verify(out,sha,plan)==sha
    result=(out/"target"/("six-"+shard)).read_bytes()
    size,=struct.unpack("<Q",result[:8]);selected=json.loads(result[8:8+size])
    assert set(selected)==set(wanted)|{"__metadata__"} and result[8+size:]==b"abcd"
    assert json.loads((out/"target/config.json").read_bytes())["text_config"]["num_hidden_layers"]==6
    reject("existing stage",lambda:sw.build(out,plan,src))
    reject("different CPU receipt",lambda:sw.verify(out,"0"*64,plan))
    (out/"target"/("six-"+shard)).write_bytes(result[:-1]+b"e")
    reject("modified staged payload",lambda:sw.verify(out,sha,plan))
    (src/shard).write_bytes((src/shard).read_bytes()[:-1]+b"e")
    reject("corrupt upstream shard",lambda:sw.build(root/"bad",plan,src))
    assert not (root/"bad").exists()
    assert len(PLAN["tensors"])==141 and sum(m["end"]-m["start"] for m in PLAN["tensors"].values())==72102825984


def sql(path,side):
    db=sqlite3.connect(path)
    for table in ("StringIds(id,value)","NVTX_EVENTS(start,end,text,textId,globalTid)",
                  "CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId)",
                  "CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId,streamId,globalPid,correlationId,graphNodeId,demangledName)",
                  "CUDA_GRAPH_NODE_EVENTS(start,globalTid,graphNodeId,originalGraphNodeId)"):
        db.execute("create table "+table)
    def add(table,*row):
        db.execute("insert into "+table+" values ("+",".join("?" for _ in row)+")",row)
    strings={}
    def idx(label):
        if label not in strings:
            strings[label]=len(strings)+1;add("StringIds",strings[label],label)
        return strings[label]
    lo=10**9;add("NVTX_EVENTS",lo,lo+10**9,"E/first-token",None,1)
    step=8000 if side=="E" else 10000
    for rank in range(8):
        pid=(rank+1)<<24;tid=pid+3
        for c,count in enumerate(arm.CHUNKS):
            cpu=lo+10+c*190000000
            def scope(a,b,label):add("NVTX_EVENTS",a,b,label,None,tid)
            scope(cpu,cpu+1000000,f"E/rank/{rank}");scope(cpu+1,cpu+999999,f"E/chunk/{c*16384}/{count}")
            for l in range(6):
                expert="marlin_gemm" if side=="stock" else "grouped_projection"
                operations=[(f"box6_begin_{l}","marker"),("gemm","qkv"),("fa",f"attention/{l}"),
                            ("gemm","out_proj"),("router","router"),(expert,"experts")]
                if side!="stock": operations += [("nccl","pool_gather"),("nccl","expert_scatter"),("nccl","attn_input_gather" if side=="E" else "unpool_gather")]
                operations.append((f"box6_end_{l}","marker"))
                for i,(name,phase) in enumerate(operations):
                    node=1+c*1000+l*100+i
                    cap=node*1000
                    scope(cap,cap+90,f"E/layer/{l}");scope(cap+1,cap+85,"E/src/"+phase)
                    add("CUDA_GRAPH_NODE_EVENTS",cap+5,tid,node,None)
                    add("CUDA_GRAPH_NODE_EVENTS",cap+100,tid,node+10000,node)
                    add("CUPTI_ACTIVITY_KIND_RUNTIME",cpu+5+l*100+i,cpu+6+l*100+i,tid,node,idx("cudaGraphLaunch"))
                    start=cpu+1000000+l*1000000+i*step+rank*3
                    add("CUPTI_ACTIVITY_KIND_KERNEL",start,start+1000,rank,7,pid,node,node+10000,idx(name))
    db.commit();db.close()


def fixture(root):
    from datetime import datetime,timezone
    raw=root/"raw";output=root/"analysis";raw.mkdir();output.mkdir()
    put=lambda path,obj:path.write_bytes(sw.serialized(obj))
    rec=receipt();put(raw/"release.json",rec)
    (raw/"verified-weights.txt").write_text("STAGE_SHA256 "+"a"*64)
    (raw/"order.txt").write_text("\n".join(score.ORDER))
    (raw/"clock.txt").write_text("1320 3200")
    (raw/"gpus.csv").write_text("".join(f"{i},NVIDIA H200,143771\n" for i in range(8)))
    (raw/"topology.txt").write_text("\n".join(f"GPU{i} "+" ".join("X" if i==j else "NV18" for j in range(8)) for i in range(8)))
    for i in range(8):(raw/f"steps-{i}.csv").write_text("3200,1320\n")
    installed=json.loads((box/"installed.json").read_bytes())
    for entry in score.ORDER:
        mode,side=entry.split("-");folder=raw/entry;folder.mkdir()
        put(folder/"sources.json",installed[side])
        log="server_args="+repr(ARGS)+"\n"
        for rank in range(8):
            tag=f"[TP{rank} EP{rank}] "
            log+=tag+"ready\n"
            if side!="stock":
                log+=tag+"[fast-moe] 5 experts layers: 5 fast, 0 stock Marlin\n"+tag+"[row-shard] on (6 layers, TP8, taken)\n"
            if side=="E":log+=tag+"[row-shard] residual boundaries enabled=True, taken at token counts [8704, 16384]\n"
        def trial(seed):
            nonlocal log
            start=len(log)
            log+="".join(f"Prefill batch, #new-token: {n}, cuda graph: True\n" for n in arm.CHUNKS)
            return dict(seed=seed,prompt_sha256=PROMPTS[str(seed)],prompt=74160,completion=1,cached=0,
                        first_count=1,utc_ns=[(R+10)*10**9,(R+11)*10**9],ttft_s=1,e2e_s=1.02,
                        chunks=arm.shape_gate(log[start:],side),log_span=[start,len(log)])
        warm=trial(5300); trials=[trial(6201)] if mode=="trace" else []
        replay=[trial(6202),trial(6203)] if entry=="trace-E" else []
        put(folder/"arm.json",dict(arm=side,mode=mode,warm=warm,trials=trials,replay=replay,replay_status="COMPLETE" if replay else "NOT_SCHEDULED"))
        (folder/"server.log").write_text(log)
        if mode=="trace":
            stamp=datetime.fromtimestamp(R+10.5,timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")
            (folder/"p4-6201.csv").write_text("".join(f"{i},{stamp},1320 MHz,3200 MHz,0x0,80 %,250 W\n" for i in range(8)))
            (folder/"request.nsys-rep").write_bytes(b"synthetic")
            (folder/"capture.sha256").write_text(sw.digest(folder/"request.nsys-rep")+"  request.nsys-rep\n")
            out=output/entry;out.mkdir();sql(out/"request.sqlite",side)
    assert score.evaluate(raw,output)["verdict"]=="E_FASTER_IN_PROFILE"
    control=root/"control";control.mkdir()
    put(control/"release.json",rec)
    stop=dict(instance_id="fixture",start_request_epoch=R,stopped_confirmed_epoch=R+250,
              deadline_epoch=rec["deadline_epoch"],seal="checked",state="STOPPED")
    put(control/"stop.json",stop)
    assert score.check_stop(raw,control,"checked")["node_seconds_upper_bound"]==250
    put(control/"stop.json",dict(stop,stopped_confirmed_epoch=R+2101))
    reject("late provider stop",lambda:score.check_stop(raw,control,"checked"))
    folder=raw/"trace-E"
    def mutate(file,old,new):
        p=folder/file;s=p.read_bytes()
        assert old in s
        p.write_bytes(s.replace(old,new))
        try:score.evaluate(raw,output)
        finally:p.write_bytes(s)
    for label,file,a,b in [
        ("wrong E arm","server.log",b"enabled=True",b"enabled=False"),
        ("missing rank","server.log",b"TP7 EP7]",b"unknown]"),
        ("missing cache gate","arm.json",b'"cached": 0',b'"cached": 42'),
        ("clock mismatch","p4-6201.csv",b"1320 MHz",b"1335 MHz"),
        ("wrong trace hash","request.nsys-rep",b"synthetic",b"different")]:
        reject(label,lambda:mutate(file,a,b))
    with sqlite3.connect(output/"trace-E/request.sqlite") as db:
        db.execute("delete from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=7 and demangledName=(select id from StringIds where value='box6_end_5')")
    reject("missing last layer marker on rank seven",lambda:score.evaluate(raw,output))
    b={(r,c,l):(100,1100,8) for r in range(8) for c in range(5) for l in range(6)}
    assert layers.compare(b,b)["verdict"]=="INCONCLUSIVE"
    assert layers.compare(b,{k:(100,1300,8) for k in b})["verdict"]=="B_FASTER_IN_PROFILE"


def main():
    r=receipt()
    assert window(r,R+20)==1480 and epochs(R,"2.20")==tuple(R+n for n in (1445,1745,2045))
    for k,v in (("quote_epoch",R-62),("provider_max_usd_per_gpu_hour",3),("gpu_count",1),
                ("deadline_epoch",R+2101),("stop_fuse_epoch",R+1801),("body_end_epoch",R+1501),
                ("independent_fuse_read_back",False)):
        reject(k,lambda:window(dict(r,**{k:v}),R))
    reject("expired body",lambda:window(r,R+1500))
    with tempfile.TemporaryDirectory(dir=os.environ["DEV_JOB_SCRATCH"]) as tmp:
        root=Path(tmp);stage_test(root);fixture(root)
    print("PASS six-layer repack, three-arm eight-rank scoring, controls and epoch budgets")


if __name__=="__main__":main()

