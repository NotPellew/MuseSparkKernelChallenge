#!/usr/bin/env python3
"""Offline test of analyze_trace.py + summarize.py on synthetic inputs (no GPU, no SGLang).

  python3 serving/rehearsal_2026-10-30/test_offline.py     # prints OFFLINE_TEST OK
Builds a fake torch trace (graph launches for target and drafter, eager selector/accept kernels, idle gaps) with
known bucket times, and fake arm results with known agreement, then checks the numbers come back.
"""
import gzip
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_trace  # noqa: E402


def fake_trace(path, steps=6):
    ev, corr, t = [], 1, 1000.0

    def py(name, ts, dur, tid=1):
        ev.append({"ph": "X", "cat": "python_function", "name": name, "ts": ts, "dur": dur, "pid": 1, "tid": tid})

    def launch(ts, name="cudaGraphLaunch"):
        nonlocal corr
        corr += 1
        ev.append({"ph": "X", "cat": "cuda_runtime", "name": name, "ts": ts, "dur": 5, "pid": 1, "tid": 1,
                   "args": {"correlation": corr}})
        return corr

    def k(name, ts, dur, c):
        ev.append({"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": 7, "args": {"correlation": c}})

    for s in range(steps):
        # target verify graph: attn 100, gemm 50, moe 300, other 20, post gemm 10, lm_head 80
        py("sglang/srt/model_executor/cuda_graph_runner.py(500): replay", t, 10)
        c = launch(t + 1)
        g = t + 20
        for name, d in (("flash::FlashAttnFwdSm90", 100), ("nvjet_tst_128x64", 50), ("okc::moe_fused<false>", 300),
                        ("rmsnorm_kernel", 20), ("nvjet_tst_64x8", 10), ("nvjet_tst_256x128_lmhead", 80)):
            k(name, g, d, c)
            g += d
        # drafter graph: 200
        py("sglang/srt/speculative/dflash_worker_v2.py(900): _draft_forward", g, 10)
        c = launch(g + 1)
        k("nvjet_draft", g + 5, 200, c)
        g += 205
        # selector eager 30, accept eager 15
        py("sglang/srt/speculative/dflash_worker_v2.py(1457): _propose_selector_block", g, 10)
        c = launch(g + 1, "cudaLaunchKernel")
        k("triton_poi_fused_0", g + 2, 30, c)
        g += 32
        py("sglang/srt/speculative/dflash_worker_v2.py(2171): _accept_block", g, 10)
        c = launch(g + 1, "cudaLaunchKernel")
        k("triton_red_fused_1", g + 2, 15, c)
        g += 17
        t = g + 100  # idle gap 100 (+ the 20 before the first target kernel)
    with gzip.open(path, "wt") as fh:
        json.dump({"traceEvents": ev}, fh)


def fake_arm(d, arm, ids_shift=False, step=0.05):
    os.makedirs(os.path.join(d, arm), exist_ok=True)
    rungs = []
    for c in (1, 16):
        turns = []
        for t in range(3):
            outs = []
            for i in range(c):
                ids = list(range(220))
                if ids_shift and i == 0 and t == 1:
                    ids[37] = 9999
                outs.append({"ids": ids, "ttft": 0.1, "wall": 0.1 + 110 * step, "n": 220, "verify_ct": 110,
                             "accept_len": 2.0})
            turns.append({"turn": t, "wall": 0.1 + 110 * step, "profiled": t == 1, "outs": outs})
        rungs.append({"c": c, "tag": arm, "turns": turns})
    r = {"arm": arm, "ok": True, "startup_s": 100.0, "n_fast": 62 if arm == "ours" else 0, "n_fallback": 0,
         "rungs": rungs, "repeat": [], "args": {"passes": 1}, "traces": []}
    with open(os.path.join(d, arm, "result.json"), "w") as fh:
        json.dump(r, fh)
    with open(os.path.join(d, arm, "smi.csv"), "w") as fh:
        fh.write("2026/10/30 00:00:00.000, 1830, 3201, 500, 50, 99, 1000, 0x0\n" * 10)


def main():
    tmp = tempfile.mkdtemp(prefix="rh_offline_")
    try:
        tr = os.path.join(tmp, "ours_p0_c16-ours_p0_c16-TP-0.trace.json.gz")
        fake_trace(tr)
        s = analyze_trace.analyze(tr)
        b = s["bucket_us_median"]
        want = {"attention": 100, "target_gemm": 60, "moe": 300, "target_other": 20, "lm_head": 80, "drafter": 200,
                "select": 30, "accept": 15}
        for key, v in want.items():
            assert abs(b[key] - v) < 1e-6, (key, b[key], v)
        step = 20 + 560 + 205 + 32 + 17 + 100
        assert abs(s["step_us_median"] - step) < 1e-6, s["step_us_median"]
        assert abs(b["idle"] - (step - 805)) < 1e-6, b["idle"]
        fake_arm(tmp, "stock", step=0.05)
        fake_arm(tmp, "ours", ids_shift=True, step=0.04)
        r = json.load(open(os.path.join(tmp, "ours", "result.json")))
        r["traces"] = [tr]
        json.dump(r, open(os.path.join(tmp, "ours", "result.json"), "w"))
        import subprocess
        out = subprocess.run([sys.executable, os.path.join(HERE, "summarize.py"), tmp], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        S = json.load(open(os.path.join(tmp, "summary.json")))
        ratio = S["ratios"]["ours.c16"]["step"]
        assert abs(ratio - 0.8) < 1e-3, ratio
        g = S["agreement"]["ours|stock|c16"]
        assert g["turns_identical"] == 16 * 3 - 2 and g["first_divergence_min"] == 37, g  # conv 0: turn 0 same, turn 1 differs
        p = S["profiles"]["ours.c16"]
        assert abs(p["non_forward_overhead_ms"] - (40.0 - 0.805)) < 1e-6, p["non_forward_overhead_ms"]
        print(out.stdout[-1200:])
        print("OFFLINE_TEST OK")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
