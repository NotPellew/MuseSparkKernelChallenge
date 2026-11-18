"""Queue the actual B grouped forward 2,000 times per shape; validate every replay on the device."""
import argparse
import hashlib
import math
import os
from pathlib import Path

import probe
import spec

N = 2000
INPUTS = 3
FLOOR = 2.0**-24


def fingerprint(t):
    import torch
    return hashlib.md5(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def variants(x, ids, tw):
    # Keep each token's x, full top-k ids and weights together. A cyclic
    # shift moves real-router input across the original token and per-expert row boundaries.
    return [(x.roll(offset,0),ids.roll(offset,0),tw.roll(offset,0)) for offset in (0,x.shape[0]//3,2*x.shape[0]//3)]


def make_cells(root, size):
    import torch
    inputs = []
    hashes = []
    for key, dtype, shape in [(f"x-{size}",torch.bfloat16,(size,4096)),
                              (f"ids-{size}-R",torch.int32,(size,8)), (f"tw-{size}-R",torch.float32,(size,8))]:
        t,h = probe.v28.load_t(root/"io"/key,dtype,shape,"cuda")
        inputs.append(t)
        hashes.append(h)
    items = variants(*inputs)
    return items, hashes, [[fingerprint(t) for t in v] for v in items]


def synchronized(fast, norm, inp, arm):
    import torch
    x,ids,tw = inp
    out = torch.empty_like(x)
    with probe.observe(fast,torch,owners=True) as trace:
        fast.forward_regrouped(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=norm, out=out)
    torch.cuda.synchronize()
    counts = probe.v28.local_counts(ids,0)
    padded = sum(64*((n+63)//64) for n in counts)
    want = [min(384,padded-a) for a in range(0,padded,384)]
    spec.require((trace.grouped,trace.legacy) == (([x.shape[0]]*spec.leaf_count(x.shape[0]),[]) if arm == "B" else ([],want)),
                 "synchronized soak forward fallback")
    spec.require(torch.isfinite(out).all().item(),"nonfinite synchronized output")
    owners = trace.read_owners()
    if arm == "B":
        spec.check_grouped_owners(x.shape[0],counts,owners)
    return out, dict(legacy=trace.legacy,grouped=trace.grouped,counts=counts,grouped_owners=owners)


def controls(root, size, inputs, fast, norm, arm):
    files, paths = [], []
    for i,inp in enumerate(inputs):
        out, path = synchronized(fast,norm,inp,arm)
        files.append(probe.v28.save(out,root/"io"/f"soak-{arm}-{size}-{i}"))
        paths.append(path)
    return {"files": files, "path": paths}


def distances(y, reference, denom):
    """Return relative norm, worst row norm, and exact-zero reference violations. Device operations only."""
    import torch
    num = (y.double()-reference).square().sum(1)
    rel = torch.sqrt(num.sum()/denom.sum())
    rowmax = torch.sqrt(torch.where(denom>0,num/torch.where(denom>0,denom,1.0),0.0).max())
    return rel,rowmax,((denom==0)&(num!=0)).any()


def limits(calibration):
    def pair(key):
        p = calibration[key]
        return math.sqrt(p["num"]/p["den"]), p["rowmax"]
    ca, bb, ba = (pair(k) for k in ("CA","BB","BA"))
    self_limit = [1.25*max(FLOOR,ca[j],bb[j]) for j in range(2)]
    baseline_limit = [1.25*max(FLOOR,ca[j],bb[j],ba[j]) for j in range(2)]
    return self_limit+baseline_limit


def queued(forward, inputs, baselines, synced, observe_capture, bounds, n=N, corrupt_at=None):
    """Single immutable production graph for all inputs. Three validation graphs reduce every output in-stream."""
    import torch
    live = tuple(t.clone() for t in inputs[0])
    out = torch.empty_like(live[0])
    forward(live,out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with observe_capture(), torch.cuda.graph(graph):
        forward(live,out)
    torch.cuda.synchronize()
    worst = torch.zeros((INPUTS,4),device=out.device,dtype=torch.float64)
    counts = torch.zeros((INPUTS,4),device=out.device,dtype=torch.int64)
    budget = torch.tensor(bounds,dtype=torch.float64,device=out.device)
    validators = []
    # Retain all captured external input tensors, including the FP64 references,
    # until the stream completes every queued validation.
    keep = []
    for i in range(INPUTS):
        b, a = synced[i].double(), baselines[i].double()
        bd, ad = b.square().sum(1), a.square().sum(1)
        keep.append((b,a,bd,ad))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            d,r,z = distances(out,b,bd)
            da,ra,za = distances(out,a,ad)
            vector = torch.stack((d,r,da,ra))
            bad = ~torch.isfinite(vector).all()
            worst[i].copy_(torch.maximum(worst[i],torch.nan_to_num(vector)))
            counts[i,0].add_(1)
            counts[i,1].add_(bad)
            counts[i,2].add_(z|za)
            counts[i,3].add_((vector>budget[i]).any())
        validators.append(g)
    # Capture writes are not observations. Reset the entire ledger before the first replay.
    worst.zero_()
    counts.zero_()
    torch.cuda.synchronize()
    for j in range(n):
        i = j % INPUTS
        for buf,new in zip(live,inputs[i]):
            buf.copy_(new)
        graph.replay()
        if j == corrupt_at:  # Only the local GPU negative-control fixture passes an index.
            out.fill_(17)
        validators[i].replay()
    torch.cuda.synchronize()
    return dict(n=n, seen=counts[:,0].tolist(), nonfinite_calls=counts[:,1].tolist(),
                nonzero_on_zero_calls=counts[:,2].tolist(), out_of_band_calls=counts[:,3].tolist(), worst=worst.tolist())


def b_cell(root, fast, norm, size, inputs):
    import torch
    a, synced, paths, series, hashes = [], [], [], [], []
    for i,inp in enumerate(inputs):
        sides = []
        digests = []
        for arm in ("A","C"):
            t, h = probe.v28.load_t(root/"io"/f"soak-{arm}-{size}-{i}",torch.bfloat16,(size,4096),"cuda")
            sides.append(t)
            digests.append(h)
        b,path = synchronized(fast,norm,inp,"B")
        b2,_ = synchronized(fast,norm,inp,"B")
        series.append({key:probe.v28.pair_stats(y,r) for key,y,r in
                       (("CA",sides[1],sides[0]),("BB",b2,b),("BA",b,sides[0]))})
        a.append(sides[0])
        synced.append(b)
        paths.append(path)
        hashes.append(digests)
    def forward(v,out):
        fast.forward_regrouped(hidden_states=v[0],topk_ids=v[1],topk_weights=v[2],post_expert_norm=norm,out=out)
    import contextlib
    capture_path={}
    @contextlib.contextmanager
    def witness():
        with probe.observe(fast,torch) as t:
            yield
        capture_path.update(grouped=t.grouped,legacy=t.legacy)
    result = queued(forward,inputs,a,synced,witness,[limits(q) for q in series])
    spec.require(capture_path==dict(grouped=[size]*spec.leaf_count(size),legacy=[]),"raw graph did not capture B")
    result.update(ref_files=hashes, paths=paths, calibration=series, capture_path=capture_path)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm",choices=("A","C","B"))
    arm = p.parse_args().arm
    root, result = Path(os.environ["B_WORK"]), Path(os.environ["B_OUT"])
    _, layer, norm, row = probe.model(root/"trees"/arm,arm)
    row.update(mode="soak",tag=f"soak-{arm}")
    for size in spec.SIZES:
        inputs, source, parts = make_cells(root,size)
        cell = b_cell(root,layer.fast_moe,norm,size,inputs) if arm=="B" else controls(root,size,inputs,layer.fast_moe,norm,arm)
        cell.update(inputs=parts, source=source)
        row["cells"][str(size)] = cell
        print("[path]",arm,size,cell.get("capture_path",cell.get("path")),flush=True)
    probe.v28.write_json(result/f"soak-{arm}.json",row)


if __name__=="__main__":
    main()

