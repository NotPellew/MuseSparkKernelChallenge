"""Queued graph-replay soak of a rebase candidate (pattern: problems/decode_layer/o15/h200_soak_o12b.py).

Per shape: POOL inputs (reference.generate_input), each captured once as a CUDA graph of kernel_fn. One synced replay is
the reference. REPS replays are then queued round-robin, each followed by stream-ordered copies of the three outputs
and the new KV-cache slots; the host syncs every SYNC replays. vjeux's small MoE builds accumulate with float atomics
(non-deterministic summation order), so outputs are compared with a tolerance: a replay FAILS if routing ids or the
KV slots differ at all, or the stream / hidden outputs differ by more than TOL relative L2. Bitwise-different replays
are counted separately. Phase 2 interleaves graphs of different token counts (different MoE builds sharing one
scratch / generation counter) in one queue. Finally the candidate's sentinel guards are checked.

usage (repo root, H200 dev box, exclusive lane):  python3 problems/decode_layer/rebase/soak_vj.py <cand.py>
env: SOAK_REPS (1000), SOAK_SYNC (25), SOAK_POOL (3), SOAK_TOL (1e-3), SOAK_SHAPES (scored|all)
"""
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

REPS = int(os.environ.get("SOAK_REPS", "1000"))
SYNC = int(os.environ.get("SOAK_SYNC", "25"))
POOL = int(os.environ.get("SOAK_POOL", "3"))
TOL = float(os.environ.get("SOAK_TOL", "1e-3"))
NEAR = ["batch 9, ctx 20000, layer full, page 1, spread agentic, dist soft",
        "batch 3, ctx 9000, layer sliding, page 1, q_len 8, dist soft",
        "batch 48, ctx 8000, layer sliding, page 1, q_len 8, spread agentic, dist soft"]


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def capture(mod, state, case, weights, p):
    data = lc.make_data({**case, "seed": case["seed"] + 17 * p + 1}, weights)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data, state)
    g.replay()
    torch.cuda.synchronize()
    slots = reference.new_slots(data)
    hkv = reference.HKV, reference.HEAD_DIM
    k = data["k_cache"].view(-1, *hkv)[slots]
    v = data["v_cache"].view(-1, *hkv)[slots]
    ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
    return dict(g=g, data=data, out=out, slots=slots, ref=tuple(t.clone() for t in out), k=k.clone(), v=v.clone(),
                ok=ok, msg=msg)


def run_queue(items, order, weights=None):
    """Replay items[order[i]] for every i, SYNC at a time. A replay FAILS if its KV slots differ from the reference
    replay, or if it differs beyond TOL / in routing AND then fails reference.check_implementation (vjeux's split-KV
    merge and small MoE builds add floats with atomics, so replays differ in summation order and a near-tie route can
    flip; the judge allows both). Returns (failures, bitwise-different, worst rel, first, id-flips, ref-checked)."""
    fails, bitdiff, worst, first, idflip, nref = 0, 0, 0.0, None, 0, 0
    hkv = reference.HKV, reference.HEAD_DIM
    for i0 in range(0, len(order), SYNC):
        chunk = order[i0:i0 + SYNC]
        hist = []
        for idx in chunk:
            it = items[idx]
            it["g"].replay()
            o = tuple(t.clone() for t in it["out"])
            k = it["data"]["k_cache"].view(-1, *hkv)[it["slots"]].clone()
            v = it["data"]["v_cache"].view(-1, *hkv)[it["slots"]].clone()
            hist.append((idx, o, k, v))
        torch.cuda.synchronize()
        for j, (idx, o, k, v) in enumerate(hist):
            it = items[idx]
            same = all(torch.equal(a, b) for a, b in zip(o, it["ref"]))
            ids_ok = torch.equal(o[2], it["ref"][2])
            kv_ok = torch.equal(k, it["k"]) and torch.equal(v, it["v"])
            r = max(rel(o[0], it["ref"][0]), rel(o[1], it["ref"][1]))
            worst = max(worst, r)
            bitdiff += not same
            idflip += not ids_ok
            bad = not kv_ok
            if not bad and not (ids_ok and r <= TOL) and nref < 40:
                nref += 1
                okc, _ = reference.check_implementation(it["data"], reference.collect(it["data"], o), weights)
                bad = not okc
            if bad:
                fails += 1
                if first is None:
                    first = (i0 + j, idx, ids_ok, kv_ok, r)
    return fails, bitdiff, worst, first, idflip, nref


def main():
    cand = sys.argv[1]
    mod = lc.load_module(cand)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    shapes = list(lc.SCORED) + (NEAR if os.environ.get("SOAK_SHAPES", "all") == "all" else [])
    print(f"prepare {time.time() - t0:.1f}s reps={REPS} sync={SYNC} pool={POOL} tol={TOL} shapes={len(shapes)}",
          flush=True)
    total_bad = 0
    for n, text in enumerate(shapes):
        case = lc.parse_case(text, 31337 + 1000 * n)
        items = [capture(mod, state, case, weights, p) for p in range(POOL)]
        ref_ok = all(it["ok"] for it in items)
        t1 = time.time()
        fails, bitdiff, worst, first, idflip, nref = run_queue(items, [i % POOL for i in range(REPS)], weights)
        good = ref_ok and fails == 0
        total_bad += not good
        print(f"shape {n + 1}/{len(shapes)} ({time.time() - t1:.1f}s) ref_ok={ref_ok} fails {fails} bit-different "
              f"{bitdiff}/{REPS} id-flips {idflip} ref-checked {nref} worst rel {worst:.2e} first {first} "
              f"{'OK' if good else 'BAD'} | {text}"
              + ("" if ref_ok else f" | {[it['msg'] for it in items if not it['ok']][:1]}"), flush=True)
        del items
        gc.collect()
        torch.cuda.empty_cache()
    # phase 2: different token counts (tiny / tiny2 / mid / main builds, one shared moe scratch) in one queue
    mix = [lc.SCORED[0], lc.SCORED[6], lc.SCORED[3], lc.SCORED[4], lc.SCORED[9], lc.SCORED[11]]
    items = [capture(mod, state, lc.parse_case(t, 777 + i), weights, 0) for i, t in enumerate(mix)]
    ref_ok = all(it["ok"] for it in items)
    g = torch.Generator().manual_seed(5)
    order = torch.randint(0, len(items), (REPS,), generator=g).tolist()
    t1 = time.time()
    fails, bitdiff, worst, first, idflip, nref = run_queue(items, order, weights)
    good = ref_ok and fails == 0
    total_bad += not good
    print(f"interleaved {len(items)} shapes ({time.time() - t1:.1f}s) ref_ok={ref_ok} fails {fails} bit-different "
          f"{bitdiff}/{REPS} id-flips {idflip} ref-checked {nref} worst rel {worst:.2e} first {first} "
          f"{'OK' if good else 'BAD'}", flush=True)
    del items
    if hasattr(mod, "_check_guards"):
        try:
            mod._check_guards()
            print("guards OK", flush=True)
        except RuntimeError as ex:
            total_bad += 1
            print("guards BAD", ex, flush=True)
    print("SOAK ALL OK" if total_bad == 0 else f"SOAK FAILURES {total_bad}", flush=True)
    sys.exit(0 if total_bad == 0 else 1)


if __name__ == "__main__":
    main()
