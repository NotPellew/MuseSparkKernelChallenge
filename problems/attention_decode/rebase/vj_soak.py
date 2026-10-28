"""Graph-replay soak and a short paired timing for the attention rebase candidate.

Usage: python3 problems/attention_decode/rebase/vj_soak.py <cand.py> [base.py]
Env: SOAK_REPS (2000), SOAK_SYNC (25), SOAK_SET (scored), SOAK_TIME (1), SOAK_TIME_REPS (20).

Reference.check runs on the first replay and the last. Replays in between are compared
bitwise with the first output. A reference miss exits 1. Bitwise drift with a passing
reference is printed and does not by itself fail the process.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
import harness_ad as H  # noqa: E402
import reference  # noqa: E402

REPS = int(os.environ.get("SOAK_REPS", "2000"))
SYNC = int(os.environ.get("SOAK_SYNC", "25"))
TIME = int(os.environ.get("SOAK_TIME", "1"))
TIME_REPS = int(os.environ.get("SOAK_TIME_REPS", "20"))

TIME_SHAPES = [
    "batch 1, ctx 80000, heads tp8, layer sliding, page 1, dist soft",
    "batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent",
    "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
    "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
]


def _rel(a, b):
    d = (a.float() - b.float())
    denom = b.float().pow(2).mean().sqrt().clamp_min(1e-8)
    return float(d.pow(2).mean().sqrt() / denom)


def soak_one(mod, shape, seed):
    kw = H.parse(shape)
    data = reference.generate_input(seed=seed, **kw)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mod.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mod.kernel_fn(data)
    graph.replay()
    torch.cuda.synchronize()
    first = out.clone()
    ok0, msg0 = reference.check_implementation(data, reference.collect(data, out))
    bad = 0
    peak = 0.0
    for i in range(REPS):
        graph.replay()
        if (i + 1) % SYNC == 0 or i + 1 == REPS:
            torch.cuda.synchronize()
            if not torch.equal(out, first):
                bad += 1
                peak = max(peak, _rel(out, first))
    ok1, msg1 = reference.check_implementation(data, reference.collect(data, out))
    print(
        f"SOAK {shape} reps={REPS} ref0={ok0} refN={ok1} bitwise_miss_batches={bad} "
        f"peak_rel={peak:.3e} :: {msg0.split(' [')[0]}",
        flush=True,
    )
    return ok0 and ok1


def time_pair(cand, base):
    for shape in TIME_SHAPES:
        kw = H.parse(shape)
        data = reference.generate_input(seed=4242, **kw)
        tc, _ = H.time_graph(cand.kernel_fn, data, reps=TIME_REPS)
        tb, _ = H.time_graph(base.kernel_fn, data, reps=TIME_REPS)
        ratio = tc / tb if tb else float("nan")
        print(f"TIME_RATIO {ratio:.4f} cand={tc:.2f}us base={tb:.2f}us {shape}", flush=True)


def main():
    cand = H.load_module(sys.argv[1])
    which = os.environ.get("SOAK_SET", "scored")
    shapes = {"scored": H.SCORED, "tests": H.TESTS, "flat": TIME_SHAPES[-2:]}[which]
    print(f"SOAK_START reps={REPS} shapes={len(shapes)}", flush=True)
    ok = True
    for i, shape in enumerate(shapes):
        ok = soak_one(cand, shape, 7000 + 17 * i) and ok
    if TIME and len(sys.argv) > 2:
        base = H.load_module(sys.argv[2])
        time_pair(cand, base)
    print("SOAK_ALL_OK" if ok else "SOAK_REF_FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
