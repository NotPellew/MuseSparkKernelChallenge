#!/usr/bin/env python3
"""Warm build of every module of the MoE round 2 batch (Opus #1), PRMT suffix as on the box:
  stp     the stamp probe: stp_c1b.py's 15 builds (bs 1 / 8 / 16 x T, V1n, V1s, V2f, V2fs) + the stamp stream kernel
  rel     the release modules (WGS main + TINY / TINY2 / MID) of cand_c1pf.py, cand_c1pf_off.py, cand_k2.py, c1b and
          vj_ab's A/A copy of c1b (prefix okc_moe_w4a16_c1bxa_, written to /tmp as vj_ab does)
  all     both
PC ONLY (judge image, sm_90a via dev/tools/localbuild_shim.py): bash dev/tools/localwarm.sh problems/moe_w4a16/round2/warm_r2.py all
On the box, the jobs build on their own run path (KB infra 0636: a PC localwarm list is not a box warm-up)."""
import concurrent.futures
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
C1B = os.path.join(ROOT, "problems", "moe_w4a16", "unitready", "cand_push_c1b.py")
SFX = ("-DOKC_PRMTSC=1",)
PAR = int(os.environ.get("R2_WARM_PAR", "3"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rel_jobs():
    aa = "/tmp/vj_ab_aa_r2warm.py"
    text = open(C1B, encoding="utf-8").read()
    assert text.count("okc_moe_w4a16_c1b_") == 1
    open(aa, "w", encoding="utf-8").write(text.replace("okc_moe_w4a16_c1b_", "okc_moe_w4a16_c1bxa_", 1))
    jobs = []
    for i, path in enumerate((os.path.join(HERE, "cand_c1pf.py"), os.path.join(HERE, "cand_c1pf_off.py"),
                              os.path.join(HERE, "cand_k2.py"), C1B, aa)):
        mod = load(path, f"r2rel{i}")
        mods = [tuple(mod._main_defines(SFX)) + SFX] + [tuple(d) + SFX for d in (mod.TINY_DEFINES, mod.TINY2_DEFINES, mod.MID_DEFINES) if d]
        jobs += [(os.path.basename(path), mod, m) for m in mods]
    return jobs


def stp_jobs():
    sys.argv = [a for a in sys.argv if a not in ("stp", "rel", "all")]
    sys.path.insert(0, HERE)
    import stp_run  # noqa: E402  (fp_common: box / judge-image mode)
    mod = stp_run.C.load(stp_run.STP, "r2s")
    return [("stp_c1b.py", mod, d) for d in stp_run.all_probe_builds(mod, SFX, (1, 8, 16))], stp_run.stp_stream


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs, stream = [], None
    if what in ("rel", "all"):
        jobs += rel_jobs()
    if what in ("stp", "all"):
        j, stream = stp_jobs()
        jobs += j
    print(f"R2_WARM {what}: {len(jobs)} modules" + (" + stamp stream" if stream else ""), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=PAR) as ex:
        futs = {ex.submit(m._ext, d): (n, d) for n, m, d in jobs}
        if stream:
            futs[ex.submit(stream.ext)] = ("stp_stream.py", ("ST",))
        for f in concurrent.futures.as_completed(futs):
            f.result()
            n, d = futs[f]
            print("R2_WARM built", n, " ".join(d), flush=True)
    print("R2_WARM_OK", flush=True)


if __name__ == "__main__":
    main()
