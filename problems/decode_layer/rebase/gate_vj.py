"""H200 gate for a rebase candidate: ONE prepare, then the 13 judge tests, the 12 scored shapes and the nearby set,
each checked eagerly against reference.check_implementation and again as a CUDA-graph replay on a fresh input.

usage (repo root, on the H200 dev box, exclusive lane):
  python3 problems/decode_layer/rebase/gate_vj.py <cand.py> [tests,scored,nearby,extra]
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

# more nearby token counts / contexts than local_check.NEARBY (untuned T, MoE build edges, > 384 tokens, page sizes)
EXTRA = """batch 3, ctx 7000, layer full, page 1, dist soft
batch 5, ctx 30000, layer sliding, page 1, spread agentic, dist soft
batch 12, ctx 20000, layer full, page 1, spread agentic, dist soft
batch 17, ctx 60000, layer sliding, page 1, spread agentic, dist soft
batch 31, ctx 90000, layer full, page 1, spread agentic, dist soft
batch 48, ctx 8000, layer sliding, page 1, spread agentic, dist soft
batch 64, ctx 5000, layer full, page 1, spread agentic, dist soft
batch 3, ctx 9000, layer sliding, page 1, q_len 8, dist soft
batch 9, ctx 12000, layer full, page 1, q_len 8, spread agentic, dist soft
batch 24, ctx 30000, layer sliding, page 1, q_len 8, spread agentic, dist soft
batch 33, ctx 70000, layer full, page 1, q_len 8, spread agentic, dist soft
batch 49, ctx 6000, layer full, page 1, q_len 8, spread agentic, dist soft
batch 64, ctx 4000, layer sliding, page 1, q_len 8, spread agentic, dist soft
batch 1, ctx 80000, layer full, page 16, dist soft
batch 6, ctx 10000, layer sliding, page 64, q_len 8, spread mixed, dist outliers""".splitlines()


def main():
    cand = sys.argv[1]
    sets = (sys.argv[2] if len(sys.argv) > 2 else "tests,scored,nearby,extra").split(",")
    named = {"tests": lc.TESTS, "scored": lc.SCORED, "nearby": lc.NEARBY, "extra": EXTRA}
    mod = lc.load_module(cand)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s", flush=True)
    nfail = 0
    for sname in sets:
        for i, text in enumerate(named[sname]):
            case = lc.parse_case(text, 900 + 37 * i + {"tests": 0, "scored": 5000, "nearby": 7000, "extra": 9000}[sname])
            t1 = time.time()
            try:
                ok, msg = lc.check(mod, state, case, weights)
                line = f"{'PASS' if ok else 'FAIL'} [{sname} {time.time() - t1:5.1f}s] {text}: {msg}"
                if ok:
                    gok, gmsg, _ = lc.graph_check(mod, state, case, weights, False)
                    ok = ok and gok
                    line += f" | graph {'PASS' if gok else 'FAIL ' + gmsg}"
            except Exception as e:  # noqa: BLE001
                ok, line = False, f"ERROR [{sname}] {text}: {type(e).__name__}: {str(e)[:300]}"
            nfail += not ok
            print(line, flush=True)
            torch.cuda.empty_cache()
    if hasattr(mod, "_check_guards"):
        mod._check_guards()
        print("guards OK", flush=True)
    print("GATE ALL OK" if nfail == 0 else f"GATE FAILURES {nfail}", flush=True)
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
