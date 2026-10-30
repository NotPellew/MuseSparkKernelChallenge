#!/usr/bin/env python3
"""M1 driver: c1b (board pin, md5 832a2eae) on the MoE judge case of one batch size.

  python3 m1_drv.py --bs 32 --mode time            graph-timed (cold L2, read-only flush), reference check, prints M1_TIME
  python3 m1_drv.py --bs 32 --mode prof --launches 3
        warm calls, then cudaProfilerStart; N x { flush read (torch.sum over FLUSH_MB), kernel_fn }; cudaProfilerStop.
        Run it under `ncu --profile-from-start off --kernel-name regex:moe_fused --launch-count N`.
Case: reference.generate_input(bs, "ep8", seed=judge seed, dist="normal") = the six-scored-shape seeds of dev/tools/vj_ab.py.
One module serves every M > 16 (MAIN_DEFINES, OKC_WGS=1): moe_fused<false> for M < OKC_BIGM, moe_fused<true> above.
"""
import argparse
import hashlib
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PROB = os.path.join(ROOT, "problems", "moe_w4a16")
C1B = os.path.join(ROOT, "h200", "candidates", "moe_w4a16", "board1030_c1b", "cand_push_c1b.py")
C1B_MD5 = "832a2eaefea0f102a92c17009a3010a7"
JUDGE_SEEDS = {1: 8498658049937637325, 8: 8498727295477810651, 16: 8498681131784361766, 32: 8498704213631086208,
               128: 8498750377324535095, 256: 8498773459171259540}
FLUSH_MB = int(os.environ.get("M1_FLUSH_MB", "512"))   # read-only: torch.sum over this many MB (H200 L2 = 50 MB)
sys.path.insert(0, PROB)
import importlib.util  # noqa: E402

import torch  # noqa: E402
import reference  # noqa: E402


def load_c1b():
    md5 = hashlib.md5(open(C1B, "rb").read()).hexdigest()
    assert md5 == C1B_MD5, f"c1b md5 {md5} != {C1B_MD5}"
    spec = importlib.util.spec_from_file_location("m1_c1b", C1B)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, required=True)
    ap.add_argument("--mode", choices=("time", "prof"), required=True)
    ap.add_argument("--launches", type=int, default=3)
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    print(f"M1_START bs={a.bs} mode={a.mode} gpu={torch.cuda.get_device_name(0)} c1b_md5={C1B_MD5[:8]} flush={FLUSH_MB}MB", flush=True)
    c1b = load_c1b()
    # M > 16 only: the tiny / mid builds are never launched, so do not compile them (MAIN_DEFINES, the WGS module, is untouched)
    assert a.bs > c1b.MID_MAX_M, "this driver profiles the M > 16 module only"
    c1b.TINY_DEFINES = c1b.TINY2_DEFINES = c1b.MID_DEFINES = ()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = c1b.prepare(weights)
    data = reference.generate_input(a.bs, "ep8", seed=JUDGE_SEEDS[a.bs], dist="normal", device="cuda")
    print(f"M1_READY {time.time() - t0:.1f}s sfx={state.get('sfx')} grid={state['grid']}", flush=True)
    flush = torch.empty(FLUSH_MB * 1024 * 1024 // 4, dtype=torch.int32, device=dev)
    flush.fill_(1)
    sink = torch.zeros((), dtype=torch.int64, device=dev)

    def run():
        return c1b.kernel_fn(data, state)

    out = None
    for _ in range(3):
        out = run()
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, out, weights)
    print(f"M1_REF bs={a.bs} ok={ok} {msg}", flush=True)
    if not ok:
        sys.exit(2)
    if a.mode == "time":
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        torch.cuda.synchronize()
        ts = []
        for _ in range(a.reps):
            sink += flush.sum()          # read-only flush (judge style)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            g.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        ts.sort()
        print(f"M1_TIME bs={a.bs} reps={a.reps} median_us={statistics.median(ts):.2f} p10={ts[len(ts) // 10]:.2f} "
              f"p90={ts[(9 * len(ts)) // 10]:.2f} min={ts[0]:.2f}", flush=True)
        return
    torch.cuda.synchronize()
    cu = torch.cuda.cudart()
    cu.cudaProfilerStart()
    for _ in range(a.launches):
        sink += flush.sum()
        run()
    torch.cuda.synchronize()
    cu.cudaProfilerStop()
    print(f"M1_PROF_DONE bs={a.bs} launches={a.launches} sink={int(sink)}", flush=True)


if __name__ == "__main__":
    main()
