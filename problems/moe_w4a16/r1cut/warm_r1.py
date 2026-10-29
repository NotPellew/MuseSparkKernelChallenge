#!/usr/bin/env python3
"""PC ONLY (judge image via dev/tools/localbuild_shim.py): warm build of every R1-lite module, PRMT suffix as on the box:
r1_c1b.py's prepare build (WGS main) and every arm of r1_run.py at bs 8 / 16 (V1n, V1s, V1r, V1rs).
Then cuobjdump
-res-usage of every module (REG / STACK / LOCAL), printed as R1_WARM_RES lines.
  bash dev/tools/localwarm.sh problems/moe_w4a16/r1cut/warm_r1.py all     (build; localwarm prints only its last 3 lines)
  mode res: no build, only the R1_WARM_RES lines of already-built modules (run the shim in the judge image directly)"""
import concurrent.futures
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = "res" if "res" in sys.argv[1:] else "all"
sys.argv = sys.argv[:1]
sys.path.insert(0, HERE)
import r1_run as R  # noqa: E402
C = R.C
SFX = ("-DOKC_PRMTSC=1",)


def main():
    mod = C.load(R.PROBE, "r1p")
    jobs = [tuple(mod._main_defines(SFX)) + SFX]
    names = {jobs[0]: "main_wgs"}
    for M in (8, 16):
        for a, d in R.arm_defs(mod, M, SFX).items():
            if d not in jobs:
                jobs.append(d)
                names[d] = f"bs{M}_{a}"
    print(f"R1_WARM {len(jobs)} modules mode={MODE}", flush=True)
    if MODE == "all":
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(mod._ext, d): d for d in jobs}
            for f in concurrent.futures.as_completed(futs):
                f.result()
                print("R1_WARM built", names[futs[f]], flush=True)
    for d in jobs:
        print("R1_WARM_RES", names[d], json.dumps(R.B.res_usage(mod._ext(d))), flush=True)
    print("R1_WARM_OK", flush=True)


if __name__ == "__main__":
    main()
