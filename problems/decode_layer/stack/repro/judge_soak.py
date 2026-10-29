"""LAB ONLY: judge-like soak of a decode candidate (stack8d two-state gate, after the 29d5090c35d64521 failure).
Per shape: K fresh inputs (activations, routing, caches; seeds unlike the gate's), ONE graph on static buffers, REPS reps in
a random input order; each rep = copy input k into the static buffers -> 256 MB L2-flush read -> graph replay -> copy the three
outputs into that rep's slot of an output ring.
  mode sync: host sync and check after every rep;
  mode b2b : the whole loop is queued with NO host sync (as a timing loop: replays back to back, the flush between them);
             every rep's outputs are checked afterwards from the ring.
Checks on EVERY rep: reference.check_routing(ids, fp64 biased scores of input k, local_start) (the judge's routing rule),
and outputs vs the eager result of input k (rel L2 <= 2e-2, else the full reference check).
usage: python3 judge_soak.py <cand.py> <reps> <sync|b2b> <all4|v1f>
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import local_check as lc  # noqa: E402
import reference  # noqa: E402

cand, REPS, MODE, SET = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
assert MODE in ("sync", "b2b") and SET in ("all4", "v1f")
K = 8
V1F = "batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft"
SHAPES = [V1F] if SET == "v1f" else [V1F, "batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft",
                                     "batch 1, ctx 80000, layer sliding, page 1, dist soft",
                                     "batch 1, ctx 80000, layer full, page 1, dist soft"]
mod = lc.load_module(cand)
W = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in W.items()})
torch.cuda.synchronize()
print(f"prepare {time.time() - t0:.1f}s mode {MODE} reps {REPS} K {K} o1_ok {state.get('o1_ok')} np_rr_ok "
      f"{state.get('np_rr_ok')}", flush=True)
# the judge's cold L2: it READS a buffer larger than L2 before every timed replay (TASK.md); same read as ab_block.py
flush = torch.ones(64 * 1024, 1024, device="cuda")   # 256 MB
sink = torch.empty(1024, device="cuda")


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


total_bad = 0
for n, text in enumerate(SHAPES):
    case = lc.parse_case(text, 31000 + 100 * n + (7 if MODE == "b2b" else 0))
    inputs, expect, biased, lstart = [], [], [], []
    for k in range(K):
        d = lc.make_data({**case, "seed": case["seed"] + 29 * k + 5}, W)
        keep = {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in d.items()}
        front = reference.ref_front(d, W)
        biased.append(front["biased"])
        lstart.append(front["local_start"])
        out = mod.kernel_fn(d, state)
        torch.cuda.synchronize()
        msg = reference.check_routing(out[2], front["biased"], front["local_start"])
        if msg:
            print(f"  eager input {k} routing FAILS: {msg}", flush=True)
        inputs.append(keep)
        expect.append(tuple(t.clone() for t in out))
    if not all(all((not torch.is_tensor(v)) or v.shape == inputs[0][kk].shape for kk, v in inp.items()) for inp in inputs):
        print(f"shape {n + 1}: inputs differ in tensor shapes, skipped | {text}", flush=True)
        continue
    static = {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in inputs[0].items()}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(static, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = mod.kernel_fn(static, state)
    cpath = state.get("np_last_path", "n/a")   # the epilogue the captured graph replays (recorded at capture)
    order = torch.randint(0, K, (REPS,), generator=torch.Generator().manual_seed(100 + n)).tolist()
    ring = [torch.empty((REPS,) + tuple(t.shape), dtype=t.dtype, device=t.device) for t in gout] if MODE == "b2b" else None
    rfail = ofail = idflip = 0
    first = None
    worst = 0.0
    t1 = time.time()

    def check(r, k, o):
        global rfail, ofail, idflip, first, worst
        msg = reference.check_routing(o[2], biased[k], lstart[k])
        e = expect[k]
        idflip += not torch.equal(o[2], e[2])
        rr = max(rel(o[0], e[0]), rel(o[1], e[1]))
        worst = max(worst, rr)
        if msg:
            rfail += 1
            first = first or f"rep {r} input {k}: {msg}"
        elif rr > 2e-2:
            for kk, v in inputs[k].items():
                if torch.is_tensor(v):
                    static[kk].copy_(v)
            okc, m2 = reference.check_implementation(static, reference.collect(static, o), W)
            if not okc:
                ofail += 1
                first = first or f"rep {r} input {k}: {m2[:120]}"

    for r, k in enumerate(order):
        for kk, v in inputs[k].items():
            if torch.is_tensor(v):
                static[kk].copy_(v, non_blocking=True)
        torch.sum(flush, dim=0, out=sink)   # stream-ordered read, no host sync
        g.replay()
        if MODE == "b2b":
            for i, t in enumerate(gout):
                ring[i][r].copy_(t, non_blocking=True)
        else:
            o = tuple(t.clone() for t in gout)
            torch.cuda.synchronize()
            check(r, k, o)
    if MODE == "b2b":
        torch.cuda.synchronize()
        tq = time.time() - t1
        for r, k in enumerate(order):
            check(r, k, tuple(ring[i][r] for i in range(len(gout))))
    else:
        tq = time.time() - t1
    bad = rfail + ofail
    total_bad += bad > 0
    print(f"shape {n + 1}/{len(SHAPES)} {MODE} (loop {tq:.1f}s) routing-fails {rfail} output-fails {ofail} id-flips "
          f"{idflip}/{REPS} worst rel {worst:.2e} path [{cpath}] {'OK' if bad == 0 else 'BAD first: ' + first} | {text}", flush=True)
    del g, static, inputs, expect, ring
    torch.cuda.empty_cache()
print(f"JUDGE SOAK {MODE} ALL OK" if total_bad == 0 else f"JUDGE SOAK {MODE} FAILURES {total_bad}", flush=True)
