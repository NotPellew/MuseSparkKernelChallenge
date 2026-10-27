"""Queued graph-replay soak of cand_o12b_frozen.py. Pattern: problems/moe_w4a16/r20/rev/soak_graph.py.

Per scored shape: POOL fresh inputs, each captured once as its own CUDA graph of kernel_fn on static
buffers. One synced replay is the bitwise reference. Then REPS replays are queued round-robin.
Each replay is followed by a stream-ordered copy of the three layer outputs and the new KV slots.
The host synchronizes only every SYNC replays and torch.equal's every slot to that graph's
reference. Inputs are not refilled. rdy is state["ms"]["rdy"]. Numerics against the fp32 reference
are the local gate's job; this soak looks for a replay that drifts.

usage (repo root, on the H200, exclusive lane):
  python3 problems/decode_layer/o15/h200_soak_o12b.py
env: SOAK_REPS (default 2000), SOAK_SYNC (20), SOAK_POOL (4), SOAK_SEED (31337)
"""
from __future__ import annotations

import gc
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)

import local_check as lc  # noqa: E402
import reference  # noqa: E402

REPS = int(os.environ.get("SOAK_REPS", "2000"))
SYNC = int(os.environ.get("SOAK_SYNC", "20"))
POOL = int(os.environ.get("SOAK_POOL", "4"))
SEED = int(os.environ.get("SOAK_SEED", "31337"))
CAND = os.environ.get("O12B_CAND") or os.path.join(LAYER, "cand_o12b_frozen.py")


def _slots(data):
    return reference.new_slots(data)


def _kv(data, slots):
    k = data["k_cache"].view(-1, reference.HKV, reference.HEAD_DIM)[slots]
    v = data["v_cache"].view(-1, reference.HKV, reference.HEAD_DIM)[slots]
    return k, v


def main():
    shapes = list(lc.SCORED)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    mod = lc.load_module(CAND)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    ws = (state.get("ms") or {}).get("ws") or {}
    wsk = state["plans"].get(256, {}).get("wsk")
    print(f"prepare {time.time() - t0:.1f}s ws={sorted(ws)} wsk256={wsk} "
          f"reps={REPS} sync={SYNC} pool={POOL} shapes={len(shapes)}", flush=True)
    if 256 not in ws or wsk != 1:
        print("SOAK FAILURES prepare did not install the T256 wsk bucket", flush=True)
        sys.exit(1)
    rdy = state["ms"]["rdy"]
    total_bad = 0
    for nshape, text in enumerate(shapes):
        case = lc.parse_case(text, SEED + 1000 * nshape)
        graphs, outs, refs, keep, krefs, vrefs = [], [], [], [], [], []
        ok_ref = True
        for p in range(POOL):
            data = lc.make_data({**case, "seed": case["seed"] + 17 * p + 1}, weights)
            dd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                mod.kernel_fn(dd, state)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = mod.kernel_fn(dd, state)
            graph.replay()
            torch.cuda.synchronize()
            slots = _slots(dd)
            k, v = _kv(dd, slots)
            if int(rdy.abs().sum()) != 0:
                ok_ref = False
                print(f"ref FAIL {text} pool {p}: rdy nonzero on the reference replay", flush=True)
            graphs.append(graph)
            keep.append((dd, slots))
            outs.append(out)
            refs.append(tuple(t.clone() for t in out))
            krefs.append(k.clone())
            vrefs.append(v.clone())
            torch.cuda.synchronize()
        hist = [tuple(torch.empty_like(t) for t in outs[0]) for _ in range(SYNC)]
        hk = [torch.empty_like(krefs[0]) for _ in range(SYNC)]
        hv = [torch.empty_like(vrefs[0]) for _ in range(SYNC)]
        bad, rdy_bad, first = 0, 0, None
        t1 = time.time()
        for i0 in range(0, REPS, SYNC):
            n = min(SYNC, REPS - i0)
            for j in range(n):
                p = (i0 + j) % POOL
                dd, slots = keep[p]
                graphs[p].replay()
                for dst, src in zip(hist[j], outs[p]):
                    dst.copy_(src)
                k, v = _kv(dd, slots)
                hk[j].copy_(k)
                hv[j].copy_(v)
            torch.cuda.synchronize()
            if int(rdy.abs().sum()) != 0:
                rdy_bad += 1
                rdy.zero_()
            for j in range(n):
                p = (i0 + j) % POOL
                same = all(torch.equal(hist[j][t], refs[p][t]) for t in range(3))
                same = same and torch.equal(hk[j], krefs[p]) and torch.equal(hv[j], vrefs[p])
                if not same:
                    bad += 1
                    if first is None:
                        first = (i0 + j, p)
        dt = time.time() - t1
        good = ok_ref and bad == 0 and rdy_bad == 0
        total_bad += not good
        print(f"shape {nshape + 1}/{len(shapes)} replays {REPS} ({dt:.1f}s) ref_ok={ok_ref} "
              f"mismatching {bad} rdy-nonzero syncs {rdy_bad} first {first} "
              f"{'OK' if good else 'BAD'} | {text}", flush=True)
        del graphs, outs, refs, keep, krefs, vrefs, hist, hk, hv
        gc.collect()
        torch.cuda.empty_cache()
    print("SOAK ALL OK" if total_bad == 0 else f"SOAK FAILURES {total_bad}", flush=True)
    sys.exit(0 if total_bad == 0 else 1)


if __name__ == "__main__":
    main()
