#!/usr/bin/env python3
"""PC ONLY (judge image via dev/tools/localbuild_shim.py): warm build of round 2c's 12 mio_c1b.py modules (bs 1 / 8 / 16
x V1n, V1m = HMIO 16, V1f = HFMA 48, V1h = HLITE), PRMT suffix as on the box.
  bash dev/tools/localwarm.sh problems/moe_w4a16/round2/warm_r2c.py all"""
import concurrent.futures
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]
sys.path.insert(0, HERE)
import stp_run as S  # noqa: E402
C = S.C
SFX = ("-DOKC_PRMTSC=1",)


def main():
    mod = C.load(os.path.join(HERE, "mio_c1b.py"), "r2m")
    jobs = []
    for M in (1, 8, 16):
        b = C.base_defines(mod, M, SFX)
        for extra in ((), ("-DOKC_HMIO=16",), ("-DOKC_HFMA=48",), ("-DOKC_HLITE=1",)):
            jobs.append(b + extra + SFX)
    print(f"R2C_WARM {len(jobs)} modules", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(mod._ext, d): d for d in jobs}
        for f in concurrent.futures.as_completed(futs):
            f.result()
            print("R2C_WARM built", " ".join(futs[f]), flush=True)
    print("R2C_WARM_OK", flush=True)


if __name__ == "__main__":
    main()
