"""Soak with CHANGING inputs and routing across consecutive calls (Astra MoE review: "validate with changing
input/routing across consecutive calls, not only repeated identical graph inputs"). Lab, dev box.
Per shape: K differently seeded inputs (different activations, routing, sequence lengths); the expected output of each
is its own eager kernel_fn call. ONE graph is captured on static input buffers; every replay first copies a randomly
chosen input k into those buffers (stream-ordered), then replays, then compares with k's expected output: routing ids
equal and rel L2 <= TOL, else the replay must pass reference.check_implementation (float-atomic summation order, near
ties). Shapes: the 12 scored batch / q_len combinations at shorter contexts (the WGS / MoE path depends on T and the
routing, not on the context) plus T > 384 shapes that split into chunks.
usage: python3 problems/decode_layer/rebase/lab/soak_change.py <cand.py> [reps=300]"""
import os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "problems", "decode_layer"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
cand = sys.argv[1]
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
K, TOL = 4, 1e-3
SHAPES = [f"batch {b}, ctx {c}, layer {l}, page 1{', q_len 8' if q else ''}{', spread agentic' if b > 1 else ''}, dist soft"
          for q in (0, 1) for b, c in ((1, 9000), (16, 6000), (32, 4000)) for l in ("sliding", "full")]
SHAPES += ["batch 49, ctx 3000, layer full, page 1, q_len 8, spread agentic, dist soft",     # T = 392: chunks 384 + 8
           "batch 64, ctx 2500, layer sliding, page 1, q_len 8, spread agentic, dist soft"]  # T = 512: chunks 384 + 128
mod = lc.load_module(cand)
W = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in W.items()})
torch.cuda.synchronize()
print(f"prepare {time.time() - t0:.1f}s reps {REPS} K {K}", flush=True)

def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))

total_bad = 0
for n, text in enumerate(SHAPES):
    case = lc.parse_case(text, 7000 + 100 * n)
    inputs, expect = [], []
    base = lc.make_data({**case, "seed": case["seed"]}, W)
    for k in range(K):
        dk = lc.make_data({**case, "seed": case["seed"] + 13 * k + 1}, W)
        same = all((not torch.is_tensor(v)) or (torch.is_tensor(base.get(kk)) and v.shape == base[kk].shape) for kk, v in dk.items())
        if same:
            d = dk                                  # everything changes: activations, routing, caches, lengths
        else:                                       # (agentic lengths differ) base's context, k's activations
            d = {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in base.items()}
            for kk in ("attn_input", "stream"):
                d[kk] = dk[kk].clone()
        keep = {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in d.items()}
        out = mod.kernel_fn(d, state)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, reference.collect(d, out), W)
        if not ok:
            print(f"  eager input {k} FAILS reference: {msg}", flush=True)
        inputs.append(keep)
        expect.append(tuple(t.clone() for t in out))
    # all K inputs of a case share shapes only if their page tables / caches have the same sizes
    shapes_ok = all(all((not torch.is_tensor(v)) or v.shape == inputs[0][kk].shape for kk, v in inp.items()) for inp in inputs)
    if not shapes_ok:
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
    gen = torch.Generator().manual_seed(n)
    order = torch.randint(0, K, (REPS,), generator=gen).tolist()
    fails = idflip = bitdiff = nref = 0
    worst = 0.0
    t1 = time.time()
    for r, k in enumerate(order):
        for kk, v in inputs[k].items():
            if torch.is_tensor(v):
                static[kk].copy_(v)          # fresh activations, routing inputs, caches, lengths for this call
        g.replay()
        o = tuple(t.clone() for t in gout)
        torch.cuda.synchronize()
        e = expect[k]
        same = all(torch.equal(a, b) for a, b in zip(o, e))
        ids_ok = torch.equal(o[2], e[2])
        rr = max(rel(o[0], e[0]), rel(o[1], e[1]))
        worst = max(worst, rr)
        bitdiff += not same
        idflip += not ids_ok
        bad = False
        if not (ids_ok and rr <= TOL):
            if nref < 40:
                nref += 1
                okc, _ = reference.check_implementation(static, reference.collect(static, o), W)
                bad = not okc
            else:
                bad = rr > 2e-2
        fails += bad
    total_bad += fails > 0
    print(f"shape {n + 1}/{len(SHAPES)} ({time.time() - t1:.1f}s) fails {fails} bit-different {bitdiff}/{REPS} id-flips {idflip} "
          f"ref-checked {nref} worst rel {worst:.2e} {'OK' if fails == 0 else 'BAD'} | {text}", flush=True)
    del g, static, inputs, expect
    torch.cuda.empty_cache()
if hasattr(mod, "_check_guards"):
    mod._check_guards()
    print("guards OK", flush=True)
print("CHANGE SOAK ALL OK" if total_bad == 0 else f"CHANGE SOAK FAILURES {total_bad}", flush=True)
