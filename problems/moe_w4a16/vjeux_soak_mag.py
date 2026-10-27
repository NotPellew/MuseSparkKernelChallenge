# Magnitude variant of problems/moe_w4a16/vjeux_soak.py (orchestrator, 2026-10-27): for every bitwise-mismatching
# queued replay, also report max relative error, relative L2 error, and run reference.check_implementation on a few.
"""Queued fresh-input graph soak for the read-only vjeux MoE candidate.

The generic r20 soak checks rdy, which vjeux does not have. This version checks vjeux's
own dynamic-pool, doneA, xready, and doneAs counters, and compares every queued replay
bitwise with its graph's synced output.

Usage: python3 problems/moe_w4a16/vjeux_soak.py <candidate.py> [bs:dist,...]
Env: SOAK_REPS (4000), SOAK_SYNC (20), SOAK_POOL (4), SOAK_FLUSH (0), SOAK_SEED (31337).
"""
import os
import sys
import time

import torch

PROB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROB)
import harness_local as H  # noqa: E402
import reference  # noqa: E402

REPS = int(os.environ.get("SOAK_REPS", "4000"))
SYNC = int(os.environ.get("SOAK_SYNC", "20"))
POOL = int(os.environ.get("SOAK_POOL", "4"))
FLUSH = int(os.environ.get("SOAK_FLUSH", "0"))
SEED = int(os.environ.get("SOAK_SEED", "31337"))


def counter_ok(st):
    sc = st["scratch"][0]
    if int(sc[:2].abs().sum()) or int(sc[8:8 + 128].abs().sum()) or int(sc[520:520 + 128].abs().sum()):
        return False
    # vjeux v216x: MMAX=384, EMAX=3072, WGS_SLOTS=160, WGS_FIXW=4096.
    done_as = st["scratch"][1].view(torch.int32)[3072 * 4096 + 2 * 160 * 4 * 4096 + 2 * 160 * 4:]
    return int(done_as.abs().sum()) == 0


MAG, CHK = [], []


def main():
    cand = sys.argv[1]
    shapes = ([(int(b), d) for b, d in (s.split(":") for s in sys.argv[2].split(","))] if len(sys.argv) > 2
              else list(H.SCORED))
    weights = H.local_weights()
    mod = H.load_module(cand)
    t0 = time.time()
    st = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s DIAG={getattr(mod, 'DIAG', None)} DIAG_BW={getattr(mod, 'DIAG_BW', None)} "
          f"reps={REPS} sync={SYNC} pool={POOL} flush={FLUSH}", flush=True)
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda") if FLUSH > 0 else None
    total_bad = 0
    for bs, dist in shapes:
        graphs, outs, refs, keep = [], [], [], []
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
                out = mod.kernel_fn(dd, st)
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, out, weights)
            ok_ref = ok_ref and ok and counter_ok(st)
            graphs.append(g)
            keep.append(dd)
            outs.append(out)
            refs.append(out.clone())
        hist = [torch.empty_like(outs[0]) for _ in range(SYNC)]
        bad, counter_bad, blocks, first = 0, 0, {}, None
        t1 = time.time()
        for i0 in range(0, REPS, SYNC):
            n = min(SYNC, REPS - i0)
            for j in range(n):
                p = (i0 + j) % POOL
                graphs[p].replay()
                hist[j].copy_(outs[p])
                if flush is not None and (i0 + j) % FLUSH == FLUSH - 1:
                    flush.zero_()
            torch.cuda.synchronize()
            if not counter_ok(st):
                counter_bad += 1
            for j in range(n):
                p = (i0 + j) % POOL
                if not torch.equal(hist[j], refs[p]):
                    bad += 1
                    dif = (hist[j].float() - refs[p].float()).abs()
                    rel = float(dif.max() / refs[p].float().abs().max().clamp_min(1e-30))
                    l2 = float(dif.norm() / refs[p].float().norm().clamp_min(1e-30))
                    MAG.append((rel, l2))
                    if len(CHK) < 5:
                        okc, msgc = reference.check_implementation(keep[p], hist[j].clone(), weights)
                        CHK.append((okc, msgc[:140]))
                    rows = (hist[j] != refs[p]).any(dim=1).nonzero().flatten().tolist()
                    for row in rows:
                        blocks[row // 16] = blocks.get(row // 16, 0) + 1
                    if first is None:
                        first = (i0 + j, p, rows[:8])
        dt = time.time() - t1
        if MAG:
            mx = max(m[0] for m in MAG); ml2 = max(m[1] for m in MAG); med = sorted(m[1] for m in MAG)[len(MAG)//2]
            print(f'MAG bs{bs}: mismatches {len(MAG)} max rel(abs max) {mx:.3e} max rel L2 {ml2:.3e} median rel L2 {med:.3e}', flush=True)
            for c in CHK: print(f'   reference.check on a mismatching replay: ok={c[0]} {c[1]}', flush=True)
        MAG.clear(); CHK.clear()
        good = ok_ref and bad == 0 and counter_bad == 0
        total_bad += not good
        print(f"bs{bs:5d} {dist:6s} replays {REPS} ({dt:.1f}s) ref_ok={ok_ref} mismatching replays {bad} "
              f"({100.0 * bad / max(REPS, 1):.3f}%) counter-nonzero syncs {counter_bad} first {first} "
              f"bad 16-row blocks {dict(sorted(blocks.items())[:12])} {'OK' if good else 'BAD'}", flush=True)
        del graphs, outs, refs, hist, keep
        torch.cuda.synchronize()
    print("SOAK ALL OK" if total_bad == 0 else f"SOAK FAILURES {total_bad}")


if __name__ == "__main__":
    main()
