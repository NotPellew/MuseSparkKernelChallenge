#!/usr/bin/env python3
"""stack10 vs stack9 bit-identity, BOTH O1 states, one process (H200 job; judge-like inputs), plus a CPU post-step:
tokens per local expert at T8 / T16 (is decode's MoE job size > 3 tokens per expert, where V1z pays?).

  python3 bitid10.py

Pairs (A = stack9, B = stack10 = stack9 + V1z, same forced O1 state):
- O1 ON:  repro/s9_o1on.py  vs repro/s10_o1on.py;
- O1 OFF: repro/s9_o1off.py vs repro/s10_o1off.py.
V1z changes only the MoE dynamic-smem request (device code identical, preflight), so B must match A.
Shapes: T 1 2 3 4 5 8 (verify 1) 9 12 16 sliding, plus T 8 full, in sequence in ONE process (the judge pattern).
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

PAIRS = [("on", S / "repro/s9_o1on.py", S / "repro/s10_o1on.py"),
         ("off", S / "repro/s9_o1off.py", S / "repro/s10_o1off.py")]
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


HIST = []


def hist(tag, outs, ints, data):
    """Tokens per LOCAL expert (this rank's 32) from the returned expert ids: V1z's L1 headroom pays only when the
    MoE jobs carry more than ~3 tokens (Rethinking session)."""
    import torch
    ls = int(data["local_start"].reshape(-1)[0]) if "local_start" in data else 0
    ids = outs[ints[-1]].reshape(-1).long() if ints else None
    if ids is None:
        return f"HIST {tag}: no integer output"
    loc = ids[(ids >= 0) & (ids < 32)] if int(ids.max()) < 32 else ((ids - ls) % 256)[((ids - ls) % 256) < 32]
    cnt = torch.bincount(loc, minlength=32).cpu()
    touched = cnt[cnt > 0]
    if touched.numel() == 0:
        return f"HIST {tag}: no local (token, expert) pairs (local_start {ls})"
    dist = {int(k): int((touched == k).sum()) for k in sorted(set(touched.tolist()))}
    big = int(touched[touched >= 4].sum())
    return (f"HIST {tag}: local pairs {int(touched.sum())}, experts touched {touched.numel()}/32, tokens per touched expert "
            f"max {int(touched.max())} median {float(touched.float().median()):.1f} mean {float(touched.float().mean()):.2f}; "
            f"experts by token count {dist}; pairs in experts with >= 4 tokens {big} ({100 * big / int(touched.sum()):.0f} %) "
            f"(local_start {ls})")


def main():
    import torch
    import replica_core as rc
    env = rc.gpu_env()
    prob = rc.Problem("muse_decode_layer", small_weights=env["mem_gb"] < 40)
    weights = prob.make_weights(prob.scored())
    sides = {}
    for key, a, b in PAIRS:
        for role, path in (("A", a), ("B", b)):
            name = f"bitid10_{key}_{role}"
            sides[(key, role)] = rc.Side(name, path, name, prob, weights, rc.sandbox_dir("okc_bitid10_"), clone_weights=False)
            print(f"[bitid10] loaded {path.name} prepare {sides[(key, role)].prepare_s:.1f} s", flush=True)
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
            if key == "on" and tag in ("T8", "T8f", "T16"):
                HIST.append(hist(tag, runs["B"][0][0], ints, data))
            print(f"{'OK  ' if good else 'FAIL'} {tag:4s} O1 {key:3s}: ids {'identical' if ids_ok else 'DIFFER'} "
                  f"({len(a_ids)} stack9 id variant(s) in 3 calls); float rel {rb:.1e} vs stack9 noise {noise:.1e}; "
                  f"reference {'OK' if ok else 'FAIL ' + msg[:120]} | {text}", flush=True)
    print("BITID OK" if not fail else "BITID FAILED", flush=True)
    for line in HIST:
        print(line, flush=True)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
