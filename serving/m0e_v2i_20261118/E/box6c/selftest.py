"""Exercise both stock budget paths and the full eight-rank capture reader."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import arm
import layers
import cold_evidence
import fetch
import stock_budget
import score
import stage_weights as sw
from setup import box
from window import epochs,window

R=1795000000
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
                gpu_count=8,instance_id="fixture",packet_md5="a"*32,one_start_per_hour_checked=True,pc_fuse_tested=True,
                independent_fuse_read_back=True,bounded_idle_setting_verified=True)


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
    put(raw/"weights.json", fetch.record())
    cold = dict(image=cold_evidence.IMAGE, image_id=cold_evidence.IMAGE_ID, packet_md5=rec["packet_md5"],
                fetched_bytes=cold_evidence.expected_bytes(), cache_sha256=cold_evidence.read("cache-inventory.json")["archive_sha256"],
                phases={name:[R+1,R+90] for name in ("cache","image","weights")})
    put(raw/"cold.json",cold)
    (raw/"order.txt").write_text("\n".join(score.ORDER))
    (raw/"clock.txt").write_text("1320 3200")
    (raw/"gpus.csv").write_text("".join(f"{i},NVIDIA H200,143771\n" for i in range(8)))
    (raw/"topology.txt").write_text("\n".join(f"GPU{i} "+" ".join("X" if i==j else "NV18" for j in range(8)) for i in range(8)))
    for i in range(8):(raw/f"steps-{i}.csv").write_text("3200,1320\n")
    installed=json.loads((box/"installed.json").read_bytes())
    binaries={name:512 for name in score.read(box/"cache-inventory.json")["binary_sha256"]}
    for entry in score.ORDER:
        mode,side=entry.split("-");folder=raw/entry;folder.mkdir()
        begin,ready={"E":(R+110,R+370),"B":(R+375,R+637),"stock":(R+641,R+800)}[side]
        (folder/"BEGIN").write_text(str(begin));(folder/"READY").write_text(str(ready))
        put(folder/"cache-before.json",binaries)
        binaries[f"triton/{side}.cubin"]=1024
        put(folder/"cache-after.json",binaries)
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
            sec = begin + {5300:10,6201:20,6202:30,6203:40}[seed]
            return dict(seed=seed,prompt_sha256=PROMPTS[str(seed)],prompt=74160,completion=1,cached=0,
                        first_count=1,utc_ns=[sec*10**9,(sec+1)*10**9],ttft_s=1,e2e_s=1.02,
                        chunks=arm.shape_gate(log[start:],side),log_span=[start,len(log)])
        warm=trial(5300); trials=[trial(6201)] if mode=="trace" else []
        replay=[trial(6202),trial(6203)] if entry=="trace-E" else []
        put(folder/"arm.json",dict(arm=side,mode=mode,warm=warm,trials=trials,replay=replay,replay_status="COMPLETE" if replay else "NOT_SCHEDULED"))
        (folder/"server.log").write_text(log)
        if mode=="trace":
            stamp=datetime.fromtimestamp(begin+20.5,timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")
            (folder/"p4-6201.csv").write_text("".join(f"{i},{stamp},1320 MHz,3200 MHz,0x0,80 %,250 W\n" for i in range(8)))
            (folder/"request.nsys-rep").write_bytes(b"synthetic")
            (folder/"capture.sha256").write_text(sw.digest(folder/"request.nsys-rep")+"  request.nsys-rep\n")
            out=output/entry;out.mkdir();sql(out/"request.sqlite",side)
    body=rec["body_end_epoch"]
    row=dict(status="COMPLETE",attempted=True,decision_epoch=R+640,end_epoch=R+800,cutoff_epoch=body-45,
             timeout_rc=0,required_arm_seconds=[260,262])
    put(raw/"stock.json",row); (raw/"BODY_COMPLETE").write_text(str(R+805))
    complete=score.evaluate(raw,output)
    assert complete["verdict"]=="E_FASTER_IN_PROFILE"
    for side in ("E","B","stock"):
        assert complete["cache_changes"][side]["new"]=={f"triton/{side}.cubin":1024}
    # A whole absent stock report is allowed only after the measured E/B pair exhausted the margin.
    stock=raw/"trace-stock"; held=root/"held-stock";stock.rename(held)
    (raw/"order.txt").write_text("trace-E\ntrace-B\n")
    (raw/"trace-B/READY").write_text(str(R+1200))
    skipped=dict(row,status="SKIPPED_BUDGET",attempted=False,decision_epoch=R+1201,end_epoch=R+1201,
                 timeout_rc=None,required_arm_seconds=[260,825])
    put(raw/"stock.json",skipped);(raw/"BODY_COMPLETE").write_text(str(R+1202))
    result=score.evaluate(raw,output)
    assert result["stock_status"]=="SKIPPED_BUDGET" and set(result["phase"])=={"E","B"}
    b_ready=raw/"trace-B/READY"
    b_ready.rename(raw/"trace-B/unfinished")
    reject("budget skip with missing B completion",lambda:score.trace_sides(raw))
    (raw/"trace-B/unfinished").rename(b_ready)
    put(raw/"stock.json",dict(skipped,required_arm_seconds=[260,826]))
    reject("invented mandatory duration",lambda:score.trace_sides(raw))
    (raw/"trace-B/READY").write_text(str(R+637))
    put(raw/"stock.json",dict(skipped,decision_epoch=R+640,end_epoch=R+640,required_arm_seconds=[260,262]))
    reject("omitted stock with ample budget",lambda:score.trace_sides(raw))
    put(raw/"stock.json",dict(skipped,decision_epoch=R+1220,end_epoch=R+1220,required_arm_seconds=[260,262]))
    reject("delayed decision",lambda:score.trace_sides(raw))
    # A stock workload still running at the actual cutoff is distinguishable from a crash.
    stock.mkdir()
    put(stock/"cache-before.json",score.read(held/"cache-before.json"));put(stock/"cache-after.json",binaries)
    (stock/"BEGIN").write_text(str(R+641));(raw/"order.txt").write_text("\n".join(score.ORDER))
    timed=dict(row,status="SKIPPED_BUDGET",end_epoch=body-44,timeout_rc=124)
    budget_stop=dict(observed_epoch=body-45,observed_running=True)
    put(stock/"budget-stop.json",budget_stop);put(raw/"stock.json",timed);(raw/"BODY_COMPLETE").write_text(str(body-42))
    assert score.evaluate(raw,output)["stock_status"]=="SKIPPED_BUDGET"
    (stock/"ARM_ERROR").write_text("ValueError")
    reject("stock request already failed before timeout",lambda:score.trace_sides(raw))
    (stock/"ARM_ERROR").unlink()
    put(stock/"budget-stop.json",dict(budget_stop,observed_epoch=body-46))
    reject("early stock timeout",lambda:score.trace_sides(raw))
    put(stock/"budget-stop.json",dict(budget_stop,observed_running=False))
    reject("exited stock reclassified as budget timeout",lambda:score.trace_sides(raw))
    (stock/"budget-stop.json").unlink();(stock/"BEGIN").unlink();(stock/"cache-before.json").unlink();(stock/"cache-after.json").unlink();stock.rmdir();held.rename(stock);put(raw/"stock.json",row);(raw/"BODY_COMPLETE").write_text(str(R+805))
    control=root/"control";control.mkdir()
    put(control/"release.json",rec)
    stop=dict(instance_id="fixture",start_request_epoch=R,stopped_confirmed_epoch=R+810,
              deadline_epoch=rec["deadline_epoch"],seal=rec["packet_md5"],state="STOPPED")
    ids=dict(instance="fixture",boot_disk="boot",data_disk="data",pricing_policy="price")
    unit="muse6b-0000000000000000-stop"
    put(control/"owned.json",dict(ids=ids,unit=unit))
    put(control/"stop-probe.json",dict(instance_id="fixture",state="STOPPED",epoch=R-3))
    (control/"fuse.intent").write_text(unit)
    (control/"fuse.txt").write_text(f"FUSE_VERIFIED unit={unit} fuse={rec['stop_fuse_epoch']}")
    (control/"start.claimed").write_text(str(R));(control/"start.dispatched").write_text(str(R+1))
    cleanup=dict(instance_id="fixture",seal=rec["packet_md5"],stopped_confirmed_epoch=R+810,
                 cleanup_deadline_epoch=R+1110,deleted_confirmed_epoch=R+840,absent=ids,
                 fuse_disarmed_before_delete=True)
    put(control/"cleanup.json",cleanup);put(control/"stop.json",stop)
    assert score.check_stop(raw,control,rec["packet_md5"])["node_seconds_upper_bound"]==810
    (control/"start.dispatched").write_text(str(R+3))
    reject("late provider dispatch",lambda:score.check_stop(raw,control,rec["packet_md5"]))
    (control/"start.dispatched").write_text(str(R+1))
    put(control/"stop.json",dict(stop,stopped_confirmed_epoch=R+600))
    reject("provider stop before required arms",lambda:score.check_stop(raw,control,rec["packet_md5"]))
    put(control/"stop.json",stop)
    put(control/"cleanup.json",dict(cleanup,absent=dict(ids,data_disk="someone-elses-disk")))
    reject("wrong cleanup resources",lambda:score.check_stop(raw,control,rec["packet_md5"]))
    put(control/"cleanup.json",dict(cleanup,deleted_confirmed_epoch=R+1111))
    reject("late deletion",lambda:score.check_stop(raw,control,rec["packet_md5"]))
    put(control/"cleanup.json",cleanup);put(control/"stop.json",dict(stop,stopped_confirmed_epoch=R+2101))
    reject("late provider stop",lambda:score.check_stop(raw,control,rec["packet_md5"]))
    b_cache=score.read(raw/"trace-B/cache-before.json")
    put(raw/"trace-B/cache-before.json",dict(b_cache,**{"unexplained/missed.cubin":1}))
    reject("unobserved cache change between E and B",lambda:score.evaluate(raw,output))
    put(raw/"trace-B/cache-before.json",b_cache)
    weights=score.read(raw/"weights.json")
    put(raw/"weights.json",dict(weights,tensor_count=140))
    reject("weight receipt missing one tensor",lambda:score.evaluate(raw,output))
    put(raw/"weights.json",weights)
    put(raw/"cold.json",dict(cold,phases=dict(cold["phases"],weights=[R+1,R+111])))
    reject("cold setup overlapped E",lambda:score.evaluate(raw,output))
    put(raw/"cold.json",cold)
    folder=raw/"trace-E"
    def mutate(file,old,new):
        p=folder/file;s=p.read_bytes()
        assert old in s
        p.write_bytes(s.replace(old,new))
        try:score.evaluate(raw,output)
        finally:p.write_bytes(s)
    for label,file,a,b in [
        ("mandatory E replay","arm.json",b'"replay_status": "COMPLETE"',b'"replay_status": "SKIPPED_BUDGET"'),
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
                ("pc_fuse_tested",False),("independent_fuse_read_back",False)):
        reject(k,lambda:window(dict(r,**{k:v}),R))
    reject("expired body",lambda:window(r,R+1500))
    with tempfile.TemporaryDirectory(dir=os.environ["DEV_JOB_SCRATCH"]) as tmp:
        root=Path(tmp)
        from unittest.mock import patch
        startup=root/"stock-startup";startup.mkdir()
        with patch.object(arm,"OUT",startup), patch.object(arm.subprocess,"Popen",side_effect=FileNotFoundError("fixture")):
            reject("failing stock launch",lambda:arm.main("stock","trace"))
            assert (startup/"ARM_ERROR").read_text().strip()=="FileNotFoundError"
        fixture(root)
    print("PASS eight-rank E/B comparison, mandatory replay, all three stock paths, cold/stop/disposal receipts and epochs")


if __name__=="__main__":main()

