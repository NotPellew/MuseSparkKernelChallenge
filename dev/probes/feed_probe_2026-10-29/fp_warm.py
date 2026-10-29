#!/usr/bin/env python3
"""Build the probe's sm_90a extensions without an H200 (judge image + dev/tools/localbuild_shim.py, which reports sm_90 /
132 SMs), so the box run finds them in its torch extension cache. Builds: V2 + trace for the 4 c1b builds, the stream
kernel, and (with 'ident') fp_c1b.py's default builds for the SASS identity check against c1b's cached builds.

  bash dev/probes/feed_probe_2026-10-29/fp_jobs.sh build      (PC: wraps this in the judge image)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_common as C  # noqa: E402
import fp_stream  # noqa: E402

SFX = ("-DOKC_PRMTSC=1",)  # the box weights are PRMT-exact (c1b's cached sm90a builds all carry it)


def main():
    c1b, fp = C.load_mods()
    builds = C.all_builds(fp, SFX, (1, 8, 16, 32, 128, 256))
    if "ident" in sys.argv:
        for M in (1, 8, 16, 32):
            builds.append(C.base_defines(fp, M, SFX) + SFX)
    print("FP_WARM", len(builds), "builds", flush=True)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get("FP_WARM_PAR", "3"))) as ex:
        futs = {ex.submit(fp._ext, d): d for d in builds}
        futs[ex.submit(fp_stream.ext)] = ("stream",)
        for f in concurrent.futures.as_completed(futs):
            f.result()
            print("FP_WARM built", " ".join(futs[f]), flush=True)
    print("FP_WARM_DONE", flush=True)


if __name__ == "__main__":
    main()
