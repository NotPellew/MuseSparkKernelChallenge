#!/usr/bin/env python3
"""Warm build (judge image, sm_90a) of the V3p modules: the new stream kernel + the two stream kernels it is compared with +
the stamp probe's trace builds at bs 8 / 16 (already warm if the round-2 stp job ran). PC only:
  bash dev/tools/localwarm.sh dev/probes/v3p_2026-10-30/warm_v3p.py all        (LOCALWARM_NOPUSH=0 pushes when the box is RUNNING)"""
import concurrent.futures
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [a for a in sys.argv if a != "all"]
sys.path.insert(0, HERE)
import v3p_run as V  # noqa: E402

SFX = ("-DOKC_PRMTSC=1",)


def main():
    mod = V.C.load(V.S.STP, "r2s")
    jobs = [mod._ext]
    ds = []
    for M in V.SHAPES:
        d = V.S.probe_defines(mod, M, SFX)["T"]
        if d not in ds:
            ds.append(d)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(mod._ext, d) for d in ds] + [ex.submit(V.v3p_stream.ext), ex.submit(V.S.stp_stream.ext),
                                                       ex.submit(V.v3p_stream.fp_stream.ext)]
        for f in futs:
            f.result()
    print("V3P_WARM_OK", flush=True)


if __name__ == "__main__":
    main()
