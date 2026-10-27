"""r21k local gate: eager/graph correctness and deterministic queued-replay stress.

Usage: OKC_MEM=8G dev/gpurun timeout 900 .venv-judge/bin/python \
  problems/moe_w4a16/r21k/gate_zgc.py problems/moe_w4a16/r21k/cand_r21k_zgc.py [reps]
"""
import os
import sys
import time

import torch

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import harness_local as H  # noqa: E402
import reference  # noqa: E402


def reset_ok(st):
    return (int(st["rdy"].abs().sum()) == 0 and int(st.get("zc_cnt", st["rdy"]).abs().sum()) == 0
            and int(st.get("zc_bar", st["rdy"]).abs().sum()) == 0)


def main():
    cand = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    weights = H.local_weights()
    mod = H.load_module(cand)
    t0 = time.time()
    st = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s zc={st.get('zc')} reps={reps}", flush=True)
    shapes = [(1, "normal"), (4, "normal"), (8, "normal"), (12, "normal"), (16, "normal"),
              (24, "normal"), (32, "normal"), (33, "normal"), (48, "normal"), (64, "normal"),
              (1, "skewed"), (16, "skewed"), (32, "skewed"), (64, "skewed")]
    failures = 0
    for bs, dist in shapes:
        for seed in (717 + bs, 1717 + bs):
            d = reference.generate_input(bs, "ep8", seed, dist=dist)
            out = mod.kernel_fn(d, st)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, out, weights)
            if not ok or not reset_ok(st):
                failures += 1
                print(f"EAGER bs{bs} {dist} seed{seed} FAIL {msg} reset={reset_ok(st)}", flush=True)
        d = reference.generate_input(bs, "ep8", 2717 + bs, dist=dist)
        dd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
        eager = mod.kernel_fn(dd, st).clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(dd, st)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            got = mod.kernel_fn(dd, st)
        g.replay()
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, got, weights)
        good = ok and torch.equal(got, eager) and reset_ok(st)
        failures += not good
        print(f"GRAPH bs{bs} {dist} {'OK' if good else 'FAIL'} {msg} bitwise={torch.equal(got, eager)}", flush=True)
        del g

    for bs, kind in ((8, "all8"), (33, "dup"), (8, "hot1"), (4, "nolocal")):
        d = reference.generate_input(bs, "ep8", 3737 + bs)
        ids = d["topk_ids"]
        if kind == "all8":
            ids.fill_(0)
        elif kind == "dup":
            ids[:, 1:] = ids[:, :1]
        elif kind == "hot1":
            ids.fill_(1)
        else:
            ids.fill_(200)
        out = mod.kernel_fn(d, st)
        torch.cuda.synchronize()
        if kind == "nolocal":
            good = bool((out == 0).all()) and reset_ok(st)
            msg = "zero output"
        else:
            good, msg = reference.check_implementation(d, out, weights)
            good = good and reset_ok(st)
        failures += not good
        print(f"ADVERSARIAL {kind} bs{bs} {'OK' if good else 'FAIL'} {msg}", flush=True)

    stress_shapes = [(1, "normal"), (4, "normal"), (8, "normal"), (16, "normal"), (32, "normal"),
                     (64, "normal"), (16, "skewed"), (32, "skewed"), (64, "skewed")]
    for bs, dist in stress_shapes:
        graphs, outs, refs, keep = [], [], [], []
        for p in range(2):
            d = reference.generate_input(bs, "ep8", 31337 + 1000 * p + bs, dist=dist)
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
            if not ok:
                failures += 1
                print(f"STRESS REF bs{bs} {dist} pool{p} FAIL {msg}", flush=True)
            graphs.append(g)
            keep.append(dd)
            outs.append(out)
            refs.append(out.clone())
        sync = 20
        hist = [torch.empty_like(outs[0]) for _ in range(sync)]
        bad = 0
        for i0 in range(0, reps, sync):
            n = min(sync, reps - i0)
            for j in range(n):
                p = (i0 + j) % 2
                graphs[p].replay()
                hist[j].copy_(outs[p])
            torch.cuda.synchronize()
            if not reset_ok(st):
                bad += 1
                mod._zc_reset(st)
            for j in range(n):
                p = (i0 + j) % 2
                bad += not torch.equal(hist[j], refs[p])
        failures += bad != 0
        print(f"STRESS bs{bs} {dist} replays={reps} mismatches/reset_failures={bad} "
              f"{'OK' if bad == 0 else 'FAIL'}", flush=True)
        del graphs, outs, refs, hist, keep
    print(f"ZGC GATE {'ALL OK' if failures == 0 else f'FAILURES {failures}'}", flush=True)
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
