#!/usr/bin/env python3
"""Offline test of analyze_trace.py on a synthetic torch trace (no GPU, no SGLang); summarize.py: test_summarize.py.

  python3 serving/rehearsal_2026-10-30/test_offline.py     # prints OFFLINE_TEST OK
Builds a fake torch trace (graph launches for target and drafter, eager selector/accept kernels, idle gaps) with
known bucket times and checks they come back. fake_trace() is reused by test_summarize.py.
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


def fake_trace(path, steps=6, moe_us=300, scale=1.0):
    ev, corr, t = [], 1, 1000.0

    def py(name, ts, dur, tid=1):
        ev.append({"ph": "X", "cat": "python_function", "name": name, "ts": ts * scale, "dur": dur * scale, "pid": 1, "tid": tid})

    def launch(ts, name="cudaGraphLaunch"):
        nonlocal corr
        corr += 1
        ev.append({"ph": "X", "cat": "cuda_runtime", "name": name, "ts": ts * scale, "dur": 5 * scale, "pid": 1, "tid": 1,
                   "args": {"correlation": corr}})
        return corr

    def k(name, ts, dur, c):  # every time in the timeline below is in base units; `scale` stretches all of them
        ev.append({"ph": "X", "cat": "kernel", "name": name, "ts": ts * scale, "dur": dur * scale, "pid": 0, "tid": 7,
                   "args": {"correlation": c}})

    for s in range(steps):
        # target verify graph: attn 100, gemm 50, moe 300, other 20, post gemm 10, lm_head 80
        py("sglang/srt/model_executor/cuda_graph_runner.py(500): replay", t, 10)
        c = launch(t + 1)
        g = t + 20
        for name, d in (("flash::FlashAttnFwdSm90", 100), ("nvjet_tst_128x64", 50), ("okc::moe_fused<false>", moe_us),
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
        print("OFFLINE_TEST OK")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
