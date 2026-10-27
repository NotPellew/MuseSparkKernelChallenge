"""Queued graph-replay soak (r20 submit gate; recipe from jakozaur's forum report on cp.async.bulk ring WAR races):
per shape, POOL fresh inputs, each captured once as its own CUDA graph of kernel_fn on static buffers; one synced replay
per graph gives its reference output (checked once against the fp32 reference). Then REPS replays are QUEUED round-robin
over the pool, each followed by a stream-ordered copy of its output into a history slot; the host synchronizes only every
SYNC replays and compares every slot BITWISE with its graph's reference, and checks the DF counters (rdy) are 0.
A ring race shows up as a wrong 16-row block in a few percent of the launches; the report lists the bad replays, the
first differing output row and its 16-row block.
usage: dev/gpurun .venv-judge/bin/python r20/rev/soak_graph.py <cand.py> [shapes]   (shapes "bs:dist,...", default the
       6 scored shapes)
env: SOAK_REPS (default 4000 per shape), SOAK_SYNC (20), SOAK_POOL (4), SOAK_FLUSH (0; n > 0 = queue a 256 MB L2-evicting
     memset after every n-th replay), SOAK_SEED (31337)"""
import os
import sys
import time

import torch

PROB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROB)
import harness_local as H  # noqa: E402
import reference  # noqa: E402

REPS = int(os.environ.get("SOAK_REPS", "4000"))
SYNC = int(os.environ.get("SOAK_SYNC", "20"))
POOL = int(os.environ.get("SOAK_POOL", "4"))
FLUSH = int(os.environ.get("SOAK_FLUSH", "0"))
SEED = int(os.environ.get("SOAK_SEED", "31337"))


def main():
    cand = sys.argv[1]
    shapes = ([(int(b), d) for b, d in (s.split(":") for s in sys.argv[2].split(","))] if len(sys.argv) > 2
              else list(H.SCORED))
    W = H.local_weights()
    mod = H.load_module(cand)
    t0 = time.time()
    st = mod.prepare({k: v.clone() for k, v in W.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s ws={st.get('ws')} minbs={getattr(mod, 'WS_MINBS', None)} "
          f"coop={getattr(mod, 'WSK_COOP', None)} reps={REPS} sync={SYNC} pool={POOL} flush={FLUSH}", flush=True)
    fl = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda") if FLUSH > 0 else None
    total_bad = 0
    for bs, dist in shapes:
        graphs, outs, refs, keep = [], [], [], []   # keep: each graph's static inputs must stay alive
        ok_ref = True
        for p in range(POOL):
            d = reference.generate_input(bs, "ep8", SEED + 1000 * p + bs, dist=dist)
            dd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                mod.kernel_fn(dd, st)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                o = mod.kernel_fn(dd, st)
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, o, W)
            ok_ref = ok_ref and ok and int(st["rdy"].abs().sum()) == 0
            graphs.append(g)
            keep.append(dd)
            outs.append(o)
            refs.append(o.clone())
        hist = [torch.empty_like(outs[0]) for _ in range(SYNC)]
        bad, rdy_bad, blocks, first = 0, 0, {}, None
        t1 = time.time()
        for i0 in range(0, REPS, SYNC):
            n = min(SYNC, REPS - i0)
            for j in range(n):
                p = (i0 + j) % POOL
                graphs[p].replay()
                hist[j].copy_(outs[p])
                if fl is not None and (i0 + j) % FLUSH == FLUSH - 1:
                    fl.zero_()
            torch.cuda.synchronize()
            if int(st["rdy"].abs().sum()) != 0:
                rdy_bad += 1
                st["rdy"].zero_()
            for j in range(n):
                p = (i0 + j) % POOL
                if not torch.equal(hist[j], refs[p]):
                    bad += 1
                    rows = (hist[j] != refs[p]).any(dim=1).nonzero().flatten().tolist()
                    for r in rows:
                        blocks[r // 16] = blocks.get(r // 16, 0) + 1
                    if first is None:
                        first = (i0 + j, p, rows[:8])
        dt = time.time() - t1
        good = ok_ref and bad == 0 and rdy_bad == 0
        total_bad += not good
        print(f"bs{bs:5d} {dist:6s} replays {REPS} ({dt:.1f}s) ref_ok={ok_ref} mismatching replays {bad} "
              f"({100.0 * bad / max(REPS, 1):.3f}%) rdy-nonzero syncs {rdy_bad} first {first} "
              f"bad 16-row blocks {dict(sorted(blocks.items())[:12])} {'OK' if good else 'BAD'}", flush=True)
        del graphs, outs, refs, hist, keep
        torch.cuda.synchronize()
    print("SOAK ALL OK" if total_bad == 0 else f"SOAK FAILURES {total_bad}")


if __name__ == "__main__":
    main()
