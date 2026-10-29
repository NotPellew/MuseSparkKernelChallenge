"""LAB ONLY: repro of the stack8b submit failure (29d5090c35d64521: timing recheck, verify 1 full, repetition 17:
"routing: 6 of this GPU's experts touched where the reference touches 10", with O1 OFF after prepare's check).
Judge-like: per shape, K differently seeded inputs (activations, routing, caches); ONE graph captured on static buffers;
REPS replays, each copies a random input k in, flushes L2 (64 MB), replays, then checks EVERY replay:
  (1) routing: reference.check_routing(ids, biased_k, local_start) — the judge's rule — against fp64 reference scores
      precomputed once per input;
  (2) outputs: rel L2 vs the eager kernel_fn result of the same input (<= 2e-2, else a full reference check).
Shapes: the T <= 8 judge shapes at ctx 80000 (verify 1 full first). usage: python3 repro_soak.py <cand.py> [reps=2000]
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

cand = sys.argv[1]
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
K = 8
SHAPES = ["batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft",
          "batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft",
          "batch 1, ctx 80000, layer sliding, page 1, dist soft",
          "batch 1, ctx 80000, layer full, page 1, dist soft"]
mod = lc.load_module(cand)
W = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in W.items()})
torch.cuda.synchronize()
print(f"prepare {time.time() - t0:.1f}s reps {REPS} K {K} o1_ok {state.get('o1_ok')} np_rr_ok {state.get('np_rr_ok')}",
      flush=True)
flush = torch.ones(64 * 1024 * 1024 // 4, device="cuda")
sink = torch.empty(1, device="cuda")


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


total_bad = 0
for n, text in enumerate(SHAPES):
    case = lc.parse_case(text, 9100 + 100 * n)
    inputs, expect, biased, lstart = [], [], [], []
    for k in range(K):
        d = lc.make_data({**case, "seed": case["seed"] + 17 * k + 3}, W)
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
    order = torch.randint(0, K, (REPS,), generator=torch.Generator().manual_seed(n)).tolist()
    rfail = ofail = idflip = 0
    first = None
    worst = 0.0
    t1 = time.time()
    for r, k in enumerate(order):
        for kk, v in inputs[k].items():
            if torch.is_tensor(v):
                static[kk].copy_(v)
        torch.sum(flush, dim=0, out=sink)
        g.replay()
        o = tuple(t.clone() for t in gout)
        torch.cuda.synchronize()
        msg = reference.check_routing(o[2], biased[k], lstart[k])
        e = expect[k]
        idflip += not torch.equal(o[2], e[2])
        rr = max(rel(o[0], e[0]), rel(o[1], e[1]))
        worst = max(worst, rr)
        if msg:
            rfail += 1
            if first is None:
                first = f"rep {r} input {k}: {msg}"
        elif rr > 2e-2:
            okc, m2 = reference.check_implementation(static, reference.collect(static, o), W)
            if not okc:
                ofail += 1
                if first is None:
                    first = f"rep {r} input {k}: {m2[:120]}"
    bad = rfail + ofail
    total_bad += bad > 0
    print(f"shape {n + 1}/{len(SHAPES)} ({time.time() - t1:.1f}s) routing-fails {rfail} output-fails {ofail} id-flips "
          f"{idflip}/{REPS} worst rel {worst:.2e} {'OK' if bad == 0 else 'BAD first: ' + first} | {text}", flush=True)
    del g, static, inputs, expect
    torch.cuda.empty_cache()
print("REPRO ALL OK" if total_bad == 0 else f"REPRO FAILURES {total_bad}", flush=True)
