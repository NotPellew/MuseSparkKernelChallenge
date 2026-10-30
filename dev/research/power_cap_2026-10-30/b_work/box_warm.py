#!/usr/bin/env python3
"""Box CPU-lane warm-up for box_energy.py (PREPARED, NOT RUN): compiles c1b_bw1.py / c1b_bw2.py's four dispatch builds
(TINY, TINY2, MID, WGS main) with the PRMT-scale suffix into the box's torch_ext cache. Launches no kernel (load_inline
only; torch.cuda.get_device_capability is the only device call)."""
import concurrent.futures
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SFX = ("-DOKC_PRMTSC=1",)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    jobs = []
    for k in sys.argv[1:] or ("bw1", "bw2"):
        m = load(f"warm_{k}", os.path.join(HERE, f"c1b_{k}.py"))
        for d in (m.TINY_DEFINES, m.TINY2_DEFINES, m.MID_DEFINES, m._main_defines(SFX)):
            jobs.append((m, tuple(d) + SFX))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(lambda md: md[0]._ext(md[1]), jobs))
    print(f"BOX_WARM_OK {len(jobs)} builds")


if __name__ == "__main__":
    main()
