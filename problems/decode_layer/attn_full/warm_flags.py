#!/usr/bin/env python3
"""PC ONLY (judge image via dev/tools/localbuild_shim.py): warm build of probe_flags.py's 5 attention modules
(base, base2, pk2, now0, both), with the probe's own build() so the names match the box run (T3, 2026-10-29).
  LOCALWARM_NOPUSH=0 bash dev/tools/localwarm.sh problems/decode_layer/attn_full/warm_flags.py all"""
import concurrent.futures
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]
sys.path.insert(0, HERE)
import probe_flags as P  # noqa: E402


def main():
    mod = P.load_candidate()
    print(f"AF_WARM {len(P.ARMS)} modules", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(P.build, mod, name, flags): name for name, flags in P.ARMS.items()}
        for f in concurrent.futures.as_completed(futs):
            f.result()
            print("AF_WARM built", futs[f], flush=True)
    print("AF_WARM_OK", flush=True)


if __name__ == "__main__":
    main()
