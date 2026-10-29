#!/usr/bin/env python3
"""PC ONLY (judge image via dev/tools/localbuild_shim.py): warm build of every round 3 module, PRMT suffix as on the box:
r3_c1b.py's prepare builds (WGS main + TINY / TINY2 / MID) and every arm of r3_run.py at bs 1 / 8 / 16 (V1n, V1s, V1w,
V1ws, V1z; V1t, V1ts at 8 / 16). r3_nw16.py's kernel_fn builds are the V1w tuples (same modules). Then cuobjdump
-res-usage of every module (REG / STACK / LOCAL), printed as R3_WARM_RES lines.
  bash dev/tools/localwarm.sh problems/moe_w4a16/round3/warm_r3.py all     (build; localwarm prints only its last 3 lines)
  mode res: no build, only the R3_WARM_RES lines of already-built modules (run the shim in the judge image directly)"""
import concurrent.futures
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = "res" if "res" in sys.argv[1:] else "all"
sys.argv = sys.argv[:1]
sys.path.insert(0, HERE)
import r3_run as R  # noqa: E402
C = R.C
SFX = ("-DOKC_PRMTSC=1",)


def main():
    mod = C.load(R.PROBE, "r3p")
    jobs = [tuple(mod._main_defines(SFX)) + SFX]
    names = {jobs[0]: "main_wgs"}
    for M in (1, 8, 16):
        for a, d in R.arm_defs(mod, M, SFX).items():
            if d not in jobs:
                jobs.append(d)
                names[d] = f"bs{M}_{a}"
    print(f"R3_WARM {len(jobs)} modules mode={MODE}", flush=True)
    if MODE == "all":
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(mod._ext, d): d for d in jobs}
            for f in concurrent.futures.as_completed(futs):
                f.result()
                print("R3_WARM built", names[futs[f]], flush=True)
    for d in jobs:
        print("R3_WARM_RES", names[d], json.dumps(R.B.res_usage(mod._ext(d))), flush=True)
    print("R3_WARM_OK", flush=True)


if __name__ == "__main__":
    main()
