"""ONE independent block of a paired decode A/B for dev/tools/abstat.py (team A/B protocol, dev/kb/infra.md).

Both candidates are loaded and prepared in this process, in the order given (AB or BA, alternate it between blocks).
Every scored shape is captured as a CUDA graph per candidate on identical inputs; then REPS rounds of cold-L2 flush +
replay, the two candidates alternating which goes first. Event-timed, the median empty-graph replay cost subtracted.
Writes {"<shape>": {"A": [us...], "B": [us...]}} plus prepare times to OUT.

usage (repo root, H200 dev box, exclusive lane):
  python3 problems/decode_layer/rebase/lab/ab_block.py <A.py> <B.py> <out.json> [AB|BA] [reps]
"""
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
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
    pa, pb, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    order = sys.argv[4] if len(sys.argv) > 4 else "AB"
    reps = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    paths = {"A": pa, "B": pb}
    mods, states, prep = {}, {}, {}
    for side in order:
        m = lc.load_module(paths[side])
        t0 = time.time()
        st = m.prepare({k: v.clone() for k, v in weights.items()})
        torch.cuda.synchronize()
        prep[side] = time.time() - t0
        print(f"prepare {side} {os.path.basename(paths[side])} {prep[side]:.1f}s", flush=True)
        mods[side], states[side] = m, st
    flush = torch.ones(64 * 1024, 1024, device="cuda")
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
    res = {"_meta": {"A": pa, "B": pb, "order": order, "reps": reps, "replay_cost_us": over, "prepare_s": prep}}
    for i, text in enumerate(lc.SCORED):
        case = lc.parse_case(text, 4242 + i)
        base = lc.make_data(case, weights)
        gs, ok = {}, True
        for side in order:   # 2026-10-28 harness diag 0469: clone + capture follow the block order (was always A then B; the side captured second is ~1 % slower at b1)
            d = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base.items()}
            g, out = graph_of(mods[side], states[side], d)
            okc, _ = reference.check_implementation(d, reference.collect(d, out), weights)
            ok = ok and okc
            gs[side] = (g, d, out)   # the graph replays into d's buffers (KV cache, inputs): keep them alive
        ta, tb = [], []
        first = order[0]
        for r in range(reps):
            seq = (first, "B" if first == "A" else "A") if r % 2 == 0 else (("B" if first == "A" else "A"), first)
            ev = {s: timed(gs[s][0]) for s in seq}
            torch.cuda.synchronize()
            ta.append(ev["A"][0].elapsed_time(ev["A"][1]) * 1e3 - over)
            tb.append(ev["B"][0].elapsed_time(ev["B"][1]) * 1e3 - over)
        res[text] = {"A": ta, "B": tb, "ok": ok}
        r_ = statistics.median(b / a for a, b in zip(ta, tb))
        print(f"{'ok ' if ok else 'BAD'} {text:85s} A {statistics.median(ta):8.2f} B {statistics.median(tb):8.2f} "
              f"B/A {r_:.4f}", flush=True)
        del gs
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(res, open(out_path, "w"))
    print("BLOCK DONE", out_path, flush=True)


if __name__ == "__main__":
    main()
