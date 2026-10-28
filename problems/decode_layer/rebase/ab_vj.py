"""Paired in-process A/B of two decode_layer candidates on the H200 dev box, the judge's way: both prepared in ONE
process, every scored shape captured as a CUDA graph per candidate on identical inputs, then REPS rounds of
(cold-L2 read flush, replay A) / (flush, replay B) with the order swapped every round; per-shape ratio = median of the
per-round tB / tA (> 1: B slower); load ratio = weight-summed times (sliding 46, full 16) per load; geomean over the
six loads. Each replay is event-timed and the median empty-graph replay cost is subtracted from both sides.

usage (repo root, exclusive lane):  python3 problems/decode_layer/rebase/ab_vj.py <A.py> <B.py> [reps]
env: AB_SHAPES = scored (default) | nearby | a ';'-separated list of local_check case texts
"""
import math
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402


def graph_of(mod, state, data):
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
    return g, out


def main():
    pa, pb = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    sel = os.environ.get("AB_SHAPES", "scored")
    texts = {"scored": lc.SCORED, "nearby": lc.NEARBY}.get(sel) or [t for t in sel.split(";") if t.strip()]
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    mods, states = [], []
    for p in (pa, pb):
        m = lc.load_module(p)
        t0 = time.time()
        st = m.prepare({k: v.clone() for k, v in weights.items()})
        torch.cuda.synchronize()
        print(f"prepare {os.path.basename(p)} {time.time() - t0:.1f}s", flush=True)
        mods.append(m)
        states.append(st)
    flush = torch.ones(64 * 1024, 1024, device="cuda")       # 256 MB, read-swept (cold L2) before every replay
    sink = torch.empty(1024, device="cuda")
    eg = torch.cuda.CUDAGraph()
    tmp = torch.zeros(1, device="cuda")
    with torch.cuda.graph(eg):
        tmp.add_(1)

    def timed(g):
        torch.sum(flush, dim=0, out=sink)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        return a, b
    ov = []
    for _ in range(50):
        a, b = timed(eg)
        torch.cuda.synchronize()
        ov.append(a.elapsed_time(b) * 1e3)
    over = statistics.median(ov)
    print(f"empty-graph replay cost {over:.2f} us (subtracted)", flush=True)
    rows = []
    for i, text in enumerate(texts):
        case = lc.parse_case(text, 4242 + i)
        base = lc.make_data(case, weights)
        gs, ok = [], True
        for m, st in zip(mods, states):
            d = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base.items()}
            g, out = graph_of(m, st, d)
            okc, msg = reference.check_implementation(d, reference.collect(d, out), weights)
            ok = ok and okc
            gs.append((g, d))
        ta, tb, rat = [], [], []
        for r in range(reps):
            order = (0, 1) if r % 2 == 0 else (1, 0)
            ev = {}
            for k in order:
                ev[k] = timed(gs[k][0])
            torch.cuda.synchronize()
            x = ev[0][0].elapsed_time(ev[0][1]) * 1e3 - over
            y = ev[1][0].elapsed_time(ev[1][1]) * 1e3 - over
            ta.append(x)
            tb.append(y)
            rat.append(y / x)
        ma, mb, mr = statistics.median(ta), statistics.median(tb), statistics.median(rat)
        rows.append((text, ma, mb, mr))
        print(f"{'ok ' if ok else 'BAD'} {text:85s} A {ma:8.2f}  B {mb:8.2f}  B/A {mr:.4f}", flush=True)
        del gs
        torch.cuda.empty_cache()
    if sel == "scored" and len(rows) == 12:
        loads = []
        for v in (0, 1):
            for bi in range(3):
                s_ = rows[v * 6 + bi * 2]
                f_ = rows[v * 6 + bi * 2 + 1]
                la = 46 * s_[1] + 16 * f_[1]
                lb = 46 * s_[2] + 16 * f_[2]
                loads.append(lb / la)
        gm = math.exp(sum(math.log(x) for x in loads) / len(loads))
        print("load B/A:", " ".join(f"{x:.4f}" for x in loads), f"| geomean B/A {gm:.4f} (< 1: B faster)", flush=True)
    print("AB DONE", flush=True)


if __name__ == "__main__":
    main()
