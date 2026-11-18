"""Pinned range downloads. Each byte is checked as it passes into the new model file."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time

import hfrange
from stage_weights import BOX, INDEX, REPO, REV, check_source, require, serialized, trim_config


def read(name):
    return json.loads((BOX/name).read_bytes())


def inventory(plan, objects):
    out={}
    for file,obj in objects.items():
        tensors=sorted(((n,m) for n,m in plan["tensors"].items() if m["file"]==file),key=lambda t:t[1]["start"])
        header={"__metadata__":{"format":"pt"}}
        cursor=0
        runs=[]
        for name,m in tensors:
            a,b=m["start"],m["end"]
            require(a>=obj["header_len"]+8 and a<b<=obj["size"] and (not runs or a>=runs[-1][1]),name)
            header[name]={"dtype":m["dtype"],"shape":m["shape"],"data_offsets":[cursor,cursor+b-a]}
            cursor+=b-a
            if runs and a==runs[-1][1]:runs[-1][1]=b
            else:runs.append([a,b])
        whole=len(tensors)==obj["all_tensors"] and runs==[[obj["header_len"]+8,obj["size"]]]
        raw=json.dumps(header,separators=(",",":")).encode()
        raw+=b" "*(-len(raw)%8)
        out[file]=(b"" if whole else struct.pack("<Q",len(raw))+raw, [[0,obj["size"]]] if whole else runs,whole)
    return out


def client(objects):
    pins={n:hfrange.Pin(n,o["size"],o["lfs_oid"],o["xet_hash"]) for n,o in objects.items()}
    return hfrange.Client(REPO,REV,pins,hfrange.Budget(75_000_000_000),rps=32,timeout=40)


def transfer(cl, name, start, end, dest=None, chunk_size=128 << 20):
    """Keep two HTTP ranges in flight per shard and checksum in logical file order."""
    sha = hashlib.sha256()
    offsets = iter(range(start, end, chunk_size))
    pending = deque()
    total = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        def enqueue():
            offset = next(offsets, None)
            if offset is not None:
                size = min(chunk_size, end - offset)
                pending.append(pool.submit(cl.read_bytes, name, offset, size, item=name))
        enqueue()
        enqueue()
        while pending:
            data = pending.popleft().result()
            enqueue()
            if dest is not None:
                dest.write(data)
            sha.update(data)
            total += len(data)
    require(total == end - start, "short range")
    return sha.hexdigest()


def keys(plan,objects):
    return [(f,a,b) for f,(_,runs,whole) in inventory(plan,objects).items() if not whole for a,b in runs]


def range_key(f,a,b):
    return f"{f}/{a}-{b}"


def references(plan,objects,partial):
    out={}
    for f,(_,runs,whole) in inventory(plan,objects).items():
        for a,b in runs:
            key=range_key(f,a,b)
            out[key]=objects[f]["lfs_oid"] if whole else partial[key]
    require(set(partial)=={range_key(*item) for item in keys(plan,objects)},"partial pin set")
    return out


def record():
    plan=read("checkpoint.json")
    refs=references(plan,read("objects.json"),read("ranges.json"))
    return {"revision":REV,"tensor_count":len(plan["tensors"]),"ranges":refs,
            "support":{n:(m["sha256"] or m["git"]) for n,m in plan["files"].items() if not n.endswith(".safetensors")}}


def stage(output, transport=None):
    require(not output.exists(),"fresh model directory required")
    plan=read("checkpoint.json");objects=read("objects.json")
    specs=inventory(plan,objects)
    expected=record()
    cl=client(objects) if transport is None else transport
    received_before = cl.budget.used
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root=Path(tmp)/"ready";dst=root/"target";dst.mkdir(parents=True)
        for name in expected["support"]:
            source=BOX/"support"/name
            check_source(source,plan["files"][name])
            if name=="config.json":(dst/name).write_bytes(trim_config(source.read_bytes()))
            elif name==INDEX:
                full=json.loads(source.read_bytes())["weight_map"]
                require(all(full[n]==m["file"] for n,m in plan["tensors"].items()),"source index")
                mapping={n:"six-"+m["file"] for n,m in plan["tensors"].items()}
                length=sum(m["end"]-m["start"] for m in plan["tensors"].values())
                (dst/name).write_bytes(serialized({"metadata":{"total_size":length},"weight_map":mapping}))
            else:shutil.copyfile(source,dst/name)
        def fetch(name):
            header,runs,_=specs[name]
            with (dst/("six-"+name)).open("xb") as out:
                out.write(header)
                for a,b in runs:
                    key=range_key(name,a,b)
                    require(transfer(cl,name,a,b,out)==expected["ranges"][key],"range digest "+key)
            print("verified",name,sum(b-a for a,b in runs),flush=True)
        shard_order = sorted(specs, key=lambda f: sum(b-a for a,b in specs[f][1]), reverse=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            pending = [pool.submit(fetch, name) for name in shard_order]
            try:
                for future in as_completed(pending):
                    future.result()
            except BaseException:
                cl.stop.set()
                for future in pending:
                    future.cancel()
                raise
        received = cl.budget.used - received_before
        required_bytes = sum(b-a for _, runs, _ in specs.values() for a,b in runs)
        require(received == required_bytes, "wire body length differs from selected ranges")
        network = dict(body_bytes=received, seconds=time.monotonic()-started, **cl.stats)
        (root/"network.json").write_bytes(serialized(network))
        (root/"stage.json").write_bytes(serialized(expected))
        root.rename(output)


if __name__=="__main__":
    if sys.argv[1]=="pin":
        require(not (BOX/"ranges.json").exists(), "range pins already exist")
        objects=read("objects.json");tasks=keys(read("checkpoint.json"),objects);cl=client(objects)
        def pin(t):
            f,a,b=t
            return range_key(*t),transfer(cl,f,a,b)
        with ThreadPoolExecutor(max_workers=4) as pool: result=dict(pool.map(pin,tasks))
        with (BOX/"ranges.json").open("xb") as output:
            output.write(serialized(result))
    else:
        stage(Path(sys.argv[1]))

