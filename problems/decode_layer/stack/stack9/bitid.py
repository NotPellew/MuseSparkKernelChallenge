#!/usr/bin/env python3
"""stack9 vs stack8d bit-identity, BOTH O1 states, one process (H200 job; judge-like inputs).

  python3 bitid.py

Pairs (A = stack8d, B = stack9, same forced O1 state):
- O1 ON:  repro/s8d_o1on.py  vs repro/s9_o1on.py;
- O1 OFF: repro/s8d_o1off.py vs repro/s9_o1off.py.
Shapes: T 1 2 3 4 5 8 (verify 1) 9 12 16 sliding, plus T 8 full. They run in sequence in ONE process, so stack9's A2
epoch counter sees launches of every T and both O1 states interleaved (the judge pattern).
Per shape and pair: 3 eager kernel_fn calls of A and 3 of B on fresh copies of the same input.
- routing ids (integer outputs) of every B call must equal one of A's id variants, bit for bit (A's own flips are counted);
- float outputs: rel(B, A) <= max(10 x A's own call-to-call noise, 1e-6);
- B passes the judge's check_implementation.
Exit 1 on any failure (prints BITID FAILED), else BITID OK.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "h200"))
S = REPO / "problems/decode_layer/stack"

PAIRS = [("on", S / "repro/s8d_o1on.py", S / "repro/s9_o1on.py"),
         ("off", S / "repro/s8d_o1off.py", S / "repro/s9_o1off.py")]
SHAPES = [("T1", "batch 1, ctx 80000, layer sliding, page 1, dist soft"),
          ("T2", "batch 2, ctx 80000, layer sliding, page 1, dist soft"),
          ("T3", "batch 3, ctx 70000, layer sliding, page 1, spread agentic, dist soft"),
          ("T4", "batch 4, ctx 80000, layer sliding, page 1, dist soft"),
          ("T5", "batch 5, ctx 60000, layer sliding, page 1, spread agentic, dist soft"),
          ("T8", "batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft"),
          ("T8f", "batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft"),
          ("T9", "batch 9, ctx 50000, layer sliding, page 1, spread agentic, dist soft"),
          ("T12", "batch 12, ctx 40000, layer sliding, page 1, spread agentic, dist soft"),
          ("T16", "batch 16, ctx 80000, layer sliding, page 1, spread agentic, dist soft")]


def flat(out):
    import torch
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, dict):
        return [t for v in out.values() for t in flat(v)]
    if isinstance(out, (list, tuple)):
        return [t for v in out for t in flat(v)]
    return []


def main():
    import torch
    import replica_core as rc
    env = rc.gpu_env()
    prob = rc.Problem("muse_decode_layer", small_weights=env["mem_gb"] < 40)
    weights = prob.make_weights(prob.scored())
    sides = {}
    for key, a, b in PAIRS:
        for role, path in (("A", a), ("B", b)):
            name = f"bitid_{key}_{role}"
            sides[(key, role)] = rc.Side(name, path, name, prob, weights, rc.sandbox_dir("okc_bitid_"), clone_weights=False)
            print(f"[bitid] loaded {path.name} prepare {sides[(key, role)].prepare_s:.1f} s", flush=True)
    fail = 0
    for tag, text in SHAPES:
        case = rc.parse_shape(text)
        case.setdefault("load", "adhoc")
        data = prob.make_input(case, rc.stable_seed(rc.case_label(case)), weights)
        for key, _, _ in PAIRS:
            runs = {}
            for role in ("A", "B"):
                runs[role] = []
                for _ in range(3):
                    static = rc.clone_data(data)
                    out = sides[(key, role)].call(static)
                    torch.cuda.synchronize()
                    runs[role].append(([t.detach().clone() for t in flat(out)], static, out))
            ints = [i for i, t in enumerate(runs["A"][0][0]) if not t.is_floating_point()]
            flts = [i for i, t in enumerate(runs["A"][0][0]) if t.is_floating_point()]

            def rel(x, y):
                return max(((x[i].float() - y[i].float()).abs().max() / (y[i].float().abs().max() + 1e-30)).item()
                           for i in flts) if flts else 0.0
            a0 = runs["A"][0][0]
            noise = max(rel(r[0], a0) for r in runs["A"][1:])
            a_ids = []
            for r in runs["A"]:
                v = [r[0][i] for i in ints]
                if not any(all(torch.equal(x, y) for x, y in zip(v, w)) for w in a_ids):
                    a_ids.append(v)
            ids_ok = all(any(all(torch.equal(r[0][i], w[k]) for k, i in enumerate(ints)) for w in a_ids) for r in runs["B"])
            rb = max(rel(r[0], a0) for r in runs["B"])
            fl_ok = rb <= max(10 * noise, 1e-6)
            ok, msg = prob.check(data, runs["B"][0][2], runs["B"][0][1], weights)
            good = ids_ok and fl_ok and ok
            fail |= not good
            print(f"{'OK  ' if good else 'FAIL'} {tag:4s} O1 {key:3s}: ids {'identical' if ids_ok else 'DIFFER'} "
                  f"({len(a_ids)} stack8d id variant(s) in 3 calls); float rel {rb:.1e} vs stack8d noise {noise:.1e}; "
                  f"reference {'OK' if ok else 'FAIL ' + msg[:120]} | {text}", flush=True)
    print("BITID OK" if not fail else "BITID FAILED", flush=True)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
