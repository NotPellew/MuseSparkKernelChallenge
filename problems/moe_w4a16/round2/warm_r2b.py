#!/usr/bin/env python3
"""PC ONLY (judge image via dev/tools/localbuild_shim.py): warm build of the round 2b modules, PRMT suffix as on the box:
hl_c1b.py's 15 builds (bs 1 / 8 / 16 x V1n, V1h, V1s, V1hs, V1hh) + the WGS rider's fp_c1b.py builds (trace, V2, V2f of the
main WGS build) + fp_stream.py's kernel.   bash dev/tools/localwarm.sh problems/moe_w4a16/round2/warm_r2b.py all"""
import concurrent.futures
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]
sys.path.insert(0, HERE)
import stp_run as S  # noqa: E402
C = S.C
import fp_stream  # noqa: E402
SFX = ("-DOKC_PRMTSC=1",)


def main():
    hl = C.load(os.path.join(HERE, "hl_c1b.py"), "r2h")
    jobs = []
    for M in (1, 8, 16):
        b = C.base_defines(hl, M, SFX)
        for extra in ((), ("-DOKC_HLITE=1",), ("-DOKC_STP=1",), ("-DOKC_HLITE=1", "-DOKC_STP=1"), ("-DOKC_HHEAVY=12",)):
            jobs.append(("hl_c1b.py", hl, b + extra + SFX))
    _, fp = C.load_mods()
    for d in (C.trace_defines(fp, 32, SFX), C.v2_defines(fp, 32, SFX), C.v2f_defines(fp, 32, SFX)):
        jobs.append(("fp_c1b.py", fp, d))
    print(f"R2B_WARM {len(jobs)} modules + fp stream", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(m._ext, d): (n, d) for n, m, d in jobs}
        futs[ex.submit(fp_stream.ext)] = ("fp_stream.py", ())
        for f in concurrent.futures.as_completed(futs):
            f.result()
            print("R2B_WARM built", futs[f][0], " ".join(futs[f][1]), flush=True)
    print("R2B_WARM_OK", flush=True)


if __name__ == "__main__":
    main()
