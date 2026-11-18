"""Measure the public A/B2 route planners on an RTX. Launch via dev/gpurun in a dev-job."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time


PACKET = Path(__file__).resolve().parents[1]
A_MD5 = "fcaab758fcb8a0f8a6a2bd56aabc2bee"
ROUTE_FILE = "python/sglang/srt/layers/moe/muse_spark_wgs/route_plan.py"
SIZES = (8192, 16384)
LO, EXPERTS, K, JOB, MAX_ROWS = 64, 32, 8, 64, 24576
SEEDS = (712, 713, 714, 715, 716, 717)
ORDERS = tuple(itertools.permutations(("A", "C", "B")))


def source(patch, expected):
    raw = patch.read_bytes()
    if hashlib.md5(raw).hexdigest() != expected:
        raise ValueError(f"patch digest changed: {patch}")
    blocks = re.split(r"^diff --git ", raw.decode(), flags=re.M)
    block, = [b for b in blocks if b.partition("\n")[0] == f"a/{ROUTE_FILE} b/{ROUTE_FILE}"]
    if "--- /dev/null\n" not in block:
        raise ValueError("expected route_plan.py as a new file")
    body = block.partition("@@ -0,0 ")[2].split("\n", 1)[1].splitlines(keepends=True)
    if any(not line.startswith("+") for line in body):
        raise ValueError("unexpected route planner diff")
    data = "".join(line[1:] for line in body).encode()
    idx = re.search(r"^index [0-9a-f]+\.\.([0-9a-f]+)", block, flags=re.M)[1]
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if not blob.startswith(idx):
        raise ValueError("route_plan.py postimage hash mismatch")
    return data, blob


def load_module(scratch, name, data):
    path = scratch / f"planner_{name}.py"
    path.write_bytes(data)
    spec = importlib.util.spec_from_file_location(f"planner_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_runner(arm, mod):
    if arm == "B":
        def run(ids):
            if mod.compatible_leaves(ids.shape[0], EXPERTS, K, JOB, MAX_ROWS) > 64:
                raise ValueError("unexpected split fallback")
            return mod.compatible_rows(ids, LO, EXPERTS, JOB, MAX_ROWS)
    else:
        def run(ids):
            prefix = mod.count_tiles(ids, LO, EXPERTS)
            host = prefix[-1].tolist()
            if not sum(host):
                raise ValueError("unexpected empty fixture")
            rows = sum(JOB * ((n + JOB - 1)//JOB) for n in host)
            if rows > MAX_ROWS:
                raise ValueError("fixture does not fit original root")
            return mod.make_rows(ids, prefix, LO, rows, JOB)
    return run


def inputs(size, seeds, torch):
    # Same uniform, distinct top-8 semantics and first seed as A's local profile.
    result = {}
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        cpu = torch.rand((size, 256), generator=gen).argsort(1)[:, :K].to(torch.int32).contiguous()
        local = cpu.flatten().long() - LO
        counts = torch.bincount(local[(local >= 0) & (local < EXPERTS)], minlength=EXPERTS).tolist()
        result[seed] = (cpu.cuda(), counts, hashlib.md5(cpu.numpy().tobytes()).hexdigest())
    return result


def validate(runs, ids, counts, torch):
    a, c = runs["A"](ids), runs["C"](ids)
    if any(not torch.equal(u, v) for u,v in zip(a,c,strict=True)):
        raise ValueError("A/C contrast produced different route maps")
    own, token, pos, bounds = runs["B"](ids)
    left = bounds.cpu().tolist()
    if left != [[0, ids.shape[0]]] + [[0,0]]*(len(left)-1):
        raise ValueError("B2 live root/empty leaf bounds")
    canonical = [e for e,n in enumerate(counts) for _ in range((n + JOB - 1)//JOB)]
    meta = own.cpu().tolist()
    if meta[0][-1] != len(canonical) or meta[0][:len(canonical)] != canonical or any(row[-1] for row in meta[1:]):
        raise ValueError("wrong B2 padded ownership")
    nrows = len(canonical)*JOB
    if not (a[0].numel()==nrows and torch.equal(a[0],token[0,:nrows].to(a[0].dtype))
            and torch.equal(a[3],pos) and torch.equal(a[1][:,0],own[0,:len(canonical)].repeat_interleave(JOB)+LO)):
        raise ValueError("actual B2 token/position/expert maps differ from A")
    return dict(routes=sum(counts), padded_rows=nrows, leaves=own.shape[0], capacity=own.shape[1]-1)


def benchmark(out, runs, torch):
    raw, summary, cases = [], [], {}
    for t in SIZES:
        pool = inputs(t,SEEDS,torch)
        for seed,(ids,counts,digest) in pool.items():
            cases[f"{t}/{seed}"] = dict(**validate(runs,ids,counts,torch), input_md5=digest)
        for _,(ids,_,_) in pool.items():
            for arm in ("A","C","B","B","C","A"):
                runs[arm](ids)
        torch.cuda.synchronize()
        for cycle in range(4):
            for j, seed in enumerate(SEEDS):
                ids = pool[seed][0]
                for slot in range(len(ORDERS)):
                    order = ORDERS[(cycle+j+slot) % len(ORDERS)]
                    for arm in order:
                        # Sync at the prior boundary is outside the sample. Hold
                        # all returned arrays alive until their device work completes.
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        result = runs[arm](ids)
                        returned = time.perf_counter_ns()
                        torch.cuda.synchronize()
                        complete = time.perf_counter_ns()
                        del result
                        raw.append(dict(tokens=t,seed=seed,cycle=cycle,triple=slot,order="".join(order),
                                        arm=arm,return_us=(returned-start)/1000,wall_us=(complete-start)/1000))
        for measure in ("return_us","wall_us"):
            group = [r for r in raw if r["tokens"] == t]
            medians = {arm:statistics.median(r[measure] for r in group if r["arm"]==arm) for arm in ("A","C","B")}
            pairs = [dict((r["arm"],r[measure]) for r in group[i:i+3]) for i in range(0,len(group),3)]
            savings = [statistics.mean((v["A"],v["C"]))-v["B"] for v in pairs]
            aa = [v["A"]-v["C"] for v in pairs]
            summary.append(dict(tokens=t,measure=measure,**medians,paired_saving_us=statistics.median(savings),
                                aa_signed_us=statistics.median(aa),aa_abs_us=statistics.median(map(abs,aa)),
                                pairs=len(pairs)))
    for name,rows in (("samples",raw),("summary",summary)):
        with (out/f"{name}.csv").open("x") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    (out/"cases.json").write_text(json.dumps(cases,indent=2))
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="fresh output directory")
    parser.add_argument("--b-md5",required=True,help="immutable B2 patch digest")
    parser.add_argument("--pass",dest="phase",choices=("all","timing","profile-A","profile-B"),default="all")
    a = parser.parse_args()
    out = a.out.resolve()
    sources = {}
    for arm,patch,digest in (("A",PACKET.parent/"patch.diff",A_MD5),("C",PACKET.parent/"patch.diff",A_MD5),
                             ("B",PACKET/"patch.diff",a.b_md5)):
        sources[arm] = source(patch,digest)
    if a.phase == "all":
        out.mkdir(exist_ok=False)
        timer = time.monotonic()
        for phase in ("timing","profile-A","profile-B"):
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--out",str(out),"--b-md5",a.b_md5,
                            "--pass",phase],check=True,timeout=max(.1,600-(time.monotonic()-timer)))
        from local_plan_trace import draw_lanes
        for size in SIZES:
            draw_lanes(out,size)
        print("LOCAL_PLAN_COMPLETE",out,flush=True)
        return
    import torch
    if "5070 Ti" not in torch.cuda.get_device_name():
        raise ValueError("requires the local RTX 5070 Ti")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(min(8_000_000_000/torch.cuda.get_device_properties(0).total_memory,1.0))
    scratch = Path(os.environ["DEV_JOB_SCRATCH"])
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        runs = {arm:make_runner(arm,load_module(Path(d),arm,src)) for arm,(src,_) in sources.items()}
        if a.phase == "timing":
            info=dict(A=A_MD5,B=a.b_md5,sources={k:v[1] for k,v in sources.items()},torch=torch.__version__,
                      gpu=torch.cuda.get_device_name(),seeds=SEEDS,orders=ORDERS,
                      note="Isolated eager planner. Host-return includes A device-count read. Both arms synchronize at completion.")
            (out/"run.json").write_text(json.dumps(info,indent=2))
            benchmark(out,runs,torch)
        else:
            from local_plan_trace import profile
            arm = a.phase[-1]
            for t in SIZES:
                ids,counts,_ = inputs(t,SEEDS[:1],torch)[SEEDS[0]]
                observed = validate(runs,ids,counts,torch)
                profile(out,arm,t,runs[arm],ids,observed,torch)

if __name__=="__main__":
    main()

