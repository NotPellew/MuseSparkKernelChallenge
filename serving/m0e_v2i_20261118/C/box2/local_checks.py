"""Exercise the production scorer with complete fabricated sides and independently corrupted evidence."""
import argparse
import csv
import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

import score
import spec


def dump(root, name, data):
    (root / f"{name}.json").write_text(json.dumps(data))


def trace_db(root, arm, size):
    tag = f"trace-{arm}-{size}"
    con = sqlite3.connect(root / f"{tag}.sqlite")
    con.executescript("""
        CREATE TABLE NVTX_EVENTS (text TEXT,start INT,end INT);
        CREATE TABLE StringIds(id INT,value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(correlationId INT,start INT,end INT,nameId INT,globalTid INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INT,end INT,streamId INT,correlationId INT,bytes INT,copyKind INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INT,end INT,streamId INT,correlationId INT,demangledName INT);
    """)
    names = ["cudaLaunchKernel","muse_wgs::fused", "grouped_gather", "grouped_projection<false>", "grouped_projection<true>","_pass_norm_kernel"]
    suffix = "(muse_wgs::Params, const int *, const int *, float *, int)" if arm == "A" else "(muse_wgs::Params, const int *, const int *, int)"
    for index in (3, 4):
        names[index] += suffix
    con.executemany("INSERT INTO StringIds VALUES(?,?)", enumerate(names))
    now, corr = 0, 1
    for rs in spec.SETS:
        k = f"{size}-{rs}"
        for mode in ("eager","graph"):
            for rep in range(spec.PROFILE_REPS):
                n = size // 384 + (1 if size % 384 else 0)
                pattern = [2,3,4,5]*spec.leaf_count(size)
                begin = now
                now += 100
                for name in pattern:
                    con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,0,1)", (corr,now,now+1))
                    con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,1,?,?)",(now+2,now+10,corr,name))
                    now += 20
                    corr += 1
                con.execute("INSERT INTO NVTX_EVENTS VALUES(?,?,?)",(f"BTRACE {arm} {k} {mode} {rep}",begin,now+1))
                now+=10
    con.commit()
    con.close()


def make(root):
    (root / "supported.csv").write_text("2619, 1320\n2619, 1260\n")
    dump(root,"clock",[1320,2619])
    inputs = {}
    for k in spec.CELLS:
        t = int(k.split("-")[0])
        inputs[k] = {s:hashlib.md5(f"{s}-{k}".encode()).hexdigest() for s in ("x","ids","tw","stock","fp64","ref")}
        inputs[k].update(counts=[t//32]*32, sample=list(range(128)))
    stock = dict(tag="stock", arm="stock", mode="stock", device="NVIDIA H200",sm_count=132,item=spec.ITEM,cells=inputs)
    dump(root,"stock",stock)
    def report(arm, tag, mode, keys):
        p = spec.patch_for(arm)
        row=dict(tag=tag,arm=arm,mode=mode,device="NVIDIA H200",sm_count=132,item=spec.ITEM,cells={},
                 patch=hashlib.md5(p.read_bytes()).hexdigest(),
                 files={name:prefix.ljust(40,"0") for name,prefix in spec.patch_files(arm).items()})
        for k in keys:
            t = int(k.split("-")[0])
            d = dict(inputs[k])
            sizes=[min(384,t-a) for a in range(0,t,384)]
            canonical = [e for e,n in enumerate(d["counts"]) for _ in range((n+63)//64)]
            owners = [canonical]+[[] for _ in range(spec.leaf_count(t)-1)]
            d["path"] = dict(eligible=True,admitted=True,local_start=0,node=True,segments=2,breaks=1,regroup_failed=[],
                             grouped_rows= [t]*spec.leaf_count(t),
                             grouped_owners=owners,legacy_rows=[])
            d["num"]={}
            d["prepare_replay_peak_delta"]=1500
            d["fp64_row_den"]=[200./128]*128
            for path in ("eager","graph"):
                d["num"][path] = {ref: dict(rows=128 if ref=="fp64" else t,den=200.,num=.008,rowmax=.03,
                                            b_zero_rows=0,b_zero_rows_a_nonzero=0,nonfinite_a=0,nonfinite_b=0)
                                  for ref in ("stock","baseline","fp64")}
                d["num"][path]["fp64_row_num"] = [.008/128]*128
                d["num"][path]["zero"] = dict(rows_not_plus_zero=0,nonfinite=0,tokens_no_local=0)
            if mode in ("time","profile"):
                clk=root / f"{tag}-{k}.clk.csv"
                clk.write_text("1320 MHz, 2619 MHz, 0x0, 80 %, 200 W\n"*12)
                d.update(graph_us=[[7500. if arm=="B" else 10000., 7300.]]*spec.REPS,
                         eager_us=[[8000., 7800.]]*spec.EAGER_REPS,clock=score.clock_verdict(clk),
                         replay_peak_delta=1000, prepare_replay_peak_delta=1500)
            row["cells"][k]=d
        dump(root,tag,row)
    for arm in ("A","C","B"):
        report(arm,f"warm-{arm}","warm",spec.CELLS)
    import soak
    for arm in ("A","C","B"):
        tag=f"soak-{arm}"
        sr=score.read(root,f"warm-{arm}")
        sr.update(tag=tag,mode="soak",cells={})
        for t in spec.SIZES:
            key=f"{t}-R"
            cell=inputs[key]
            hs=[cell[x] for x in ("x","ids","tw")]
            parts=[hs]+[[hashlib.md5(f"{h}{i}".encode()).hexdigest() for h in hs] for i in (1,2)]
            files=lambda a:[hashlib.md5(f"{t},{i},{a}".encode()).hexdigest() for i in range(3)]
            q={"source":hs,"inputs":parts}
            group=[t]*spec.leaf_count(t)
            owners=[[e for e,n in enumerate(cell["counts"]) for _ in range((n+63)//64)]]+[[] for _ in group[1:]]
            legacy=[min(384,t-j) for j in range(0,t,384)]
            qpath=dict(legacy=[],grouped=group,counts=cell["counts"],
                       grouped_owners=owners)
            if arm!="B":
                q.update(files=files(arm),path=[qpath]*3)
            else:
                pair=dict(rows=t,num=0.,den=42.,rowmax=0.,nonfinite_a=0,nonfinite_b=0,b_zero_rows=0,b_zero_rows_a_nonzero=0)
                cal=dict(CA=pair,BB=pair,BA=pair)
                q.update(ref_files=[list(p) for p in zip(files("A"),files("C"))],paths=[qpath]*3,
                         capture_path=dict(legacy=[],grouped=group),n=soak.N,seen=[667,667,666],
                         worst=[[0.]*4]*3,calibration=[cal]*3,nonfinite_calls=[0]*3,
                         nonzero_on_zero_calls=[0]*3,out_of_band_calls=[0]*3)
            sr["cells"][str(t)]=q
        dump(root,tag,sr)
    order = []
    for block, seq in enumerate(spec.ORDERS):
        for arm in seq.split():
            tag=f"b{block}-{arm}"
            order.append(tag)
            report(arm,tag,"time",spec.CELLS)
    (root/"order.txt").write_text("\n".join(order)+"\n")
    for arm,size in (("A",8192),("B",8192),("B",16384),("A",16384)):
        report(arm,f"trace-{arm}-{size}","profile",[f"{size}-{rs}" for rs in spec.SETS])
        trace_db(root,arm,size)


def run_score(root, wanted):
    proc = subprocess.run([sys.executable,"-B",str(spec.BOX/"score.py"),str(root)],capture_output=True,text=True)
    observed = score.read(root,"decision")
    spec.require(observed["verdict"] == wanted and proc.returncode == (3 if wanted=="INVALID" else 0),
                 f"wanted {wanted}: {proc.returncode} {observed.get('reason', observed['verdict'])}")
    print(wanted,observed.get("reason",""),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal-only",action="store_true")
    a=parser.parse_args()
    for name in ("run.sh","host.sh"):
        subprocess.run(["bash","-n",str(spec.BOX/name)],check=True)
    for f in sorted(spec.BOX.glob("*.py")):
        compile(f.read_text(),str(f),"exec")
    spec.require(spec.md5(spec.A_PATCH.read_bytes()).hexdigest()==spec.BASELINE,"wrong fallback")
    spec.require(spec.md5(spec.B_PATCH.read_bytes()).hexdigest()!=spec.BASELINE,"B equals fallback")
    spec.require(all(spec.patch_files(a) for a in ("A","C","B")),"patch inventory")
    if a.seal_only:
        subprocess.run([sys.executable,"-I","-B",str(spec.BOX/"slice_plan.py"),"-"],check=True)
        return
    with tempfile.TemporaryDirectory(dir=os.environ.get("DEV_JOB_SCRATCH") or spec.BOX) as td:
        root=Path(td)
        out=root/"fetch-plan.json"
        subprocess.run([sys.executable,"-I","-B",str(spec.BOX/"slice_plan.py"),str(out)],check=True)
        print("SLICES",json.loads(out.read_text())["total_bytes"])
        make(root)
        run_score(root,"ADVANCE")
        with (root / "trace-A-16384-ops.csv").open() as f:
            projections = [r for r in csv.DictReader(f) if r["cell"] == "16384-R" and r["mode"] == "graph"
                           and r["rep"] == "0" and "grouped_projection" in r["name"]]
        spec.require(len(projections) == 2 * spec.leaf_count(16384), "missing projection floors")
        for index, op in enumerate(projections):
            rows = 16384 if index < 2 else 0
            expected = (4 if index % 2 == 0 else 2) * rows * 4096**2 / (132 * 4096 * 1320)
            spec.require(float(op["padded_floor_us"]) == expected and int(op["leaf"]) == index // 2,
                         "wrong clock or leaf in graph roofline")
        print("GRAPH_FLOORS_OK measured clock, padded work and inactive slots")
        tag="b0-B"
        path=root/f"{tag}.json"
        orig=path.read_bytes()
        def test(fn, status):
            r=score.read(root,tag)
            fn(r["cells"]["16384-R"])
            dump(root,tag,r)
            run_score(root,status)
            path.write_bytes(orig)
        test(lambda c:c.update(prepare_replay_peak_delta=1501),"KEEP_B")
        test(lambda c:c.update(graph_us=[[10001., 7300.]] * spec.REPS),"KEEP_B")
        test(lambda c:c["path"].update(grouped_rows=[]),"INVALID")
        def wrong_leaf(c):
            c["path"]["grouped_owners"][1] = [c["path"]["grouped_owners"][0].pop()]
        test(wrong_leaf,"INVALID")
        test(lambda c:c.update(ref="another oracle"),"INVALID")
        test(lambda c:c.update(graph_us=[]),"INVALID")
        def pooled(c):
            c["num"]["graph"]["fp64"].update(num=.1)
            c["num"]["graph"]["fp64_row_num"] = [.1/128]*128
        test(pooled,"KEEP_B")
        def damage_one(c):
            n = c["num"]["eager"]["fp64_row_num"]
            n[0] *= 3
            c["num"]["eager"]["fp64"]["num"] = sum(n)
        test(damage_one,"KEEP_B")
        test(lambda c:c.update(prepare_replay_peak_delta=-1),"INVALID")
        test(lambda c:c.update(graph_us=[[15000.,100.]]*spec.REPS),"KEEP_B")
        test(lambda c:c["num"]["graph"]["stock"].update(nonfinite_a=1),"INVALID")
        sp=root/"soak-B.json"
        original_soak=sp.read_bytes()
        q=score.read(root,"soak-B")
        q["cells"]["16384"]["worst"][1][0]=.01
        q["cells"]["16384"]["out_of_band_calls"][1]=1
        dump(root,"soak-B",q)
        run_score(root,"KEEP_B")
        spec.require(score.read(root,"decision")["numerical"] ==
                     ["soak 16384 input 1: nonfinite 0, zero 0, outside 1"],"soak plant isolation")
        print("SOAK_PLANTED_REPLAY_CAUGHT 16384 input 1, one bad call")
        q["cells"]["16384"]["seen"][1]-=1
        dump(root,"soak-B",q)
        run_score(root,"INVALID")
        sp.write_bytes(original_soak)
        clk=root/f"{tag}-16384-R.clk.csv"
        good=clk.read_text()
        clk.write_text(good.replace("0x0","0x4"))
        run_score(root,"INVALID")
        clk.write_text(good)
        db=sqlite3.connect(root/"trace-B-8192.sqlite")
        con=sqlite3.connect(root/"trace-A-16384.sqlite")
        con.execute("UPDATE StringIds SET value=replace(value,'float *, int)','int)') WHERE id IN (3,4)")
        con.commit()
        run_score(root,"INVALID")
        con.execute("UPDATE StringIds SET value=replace(value,', int)',', float *, int)') WHERE id IN (3,4)")
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY SELECT start,end,1,correlationId,128,2 FROM CUPTI_ACTIVITY_KIND_KERNEL LIMIT 1")
        con.commit()
        con.close()
        run_score(root,"INVALID")
        con=sqlite3.connect(root/"trace-A-16384.sqlite")
        con.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY")
        con.commit()
        con.close()
        run_score(root,"ADVANCE")
        # Run the kernel-inventory negative control on 8192 (scored earlier than the damaged 16384 trace).
        db.execute("UPDATE StringIds SET value='legacy-fallback' WHERE id=4")
        db.commit()
        db.close()
        run_score(root,"INVALID")
        print("FULL_FIXTURE_OK")

if __name__=="__main__":
    main()

