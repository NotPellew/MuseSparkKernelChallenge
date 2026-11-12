#!/usr/bin/env python3
"""Negative control of tools/seal_ev1.py --check, in the private copy it runs from (never the packet itself): the clean copy
must check; every mutant below, one change each made on a fresh copy of the packet, must be refused, naming the claim it
breaks. Mutants: a pinned launcher byte; an undeclared file; tests/out in the sync list; a session.py change beyond its two
paths; a stop-plan value other than LAUNCH_WINDOW; a companion assertion; the parser's patch md5; a second nc_tree.md5
line; (ev4) a memory file back in the sync set; the GO's cap removed from PREREG; a v23 file; one NC inventory id dropped; the diff record;
(ev2) a file kept as ev1's edited (P11), a file made 0600 (P12), the GO's carry-over removed (P10).
  python3 -I -B <mirror>/serving/m0e_20261112_ev4/tests/seal_nc_ev1.py      (refuses to run inside the real repo)"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
REPO = EV1.parents[1]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def seal_check() -> tuple:
    r = subprocess.run([sys.executable, "-I", "-B", str(EV1 / "tools/seal_ev1.py"), "--check"], capture_output=True, text=True, cwd=REPO)
    last = (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode, last


def edit(rel: str, old: str, new: str, base: Path = EV1):
    def f():
        p = base / rel
        s = p.read_text()
        assert s.count(old) >= 1, (rel, old[:60])
        p.write_text(s.replace(old, new, 1))
    return base / rel, f


def perm(rel: str, mode: int):
    def f():
        (EV1 / rel).chmod(mode)
    return EV1 / rel, f


def memory_back():
    """ev4: the memory probe returned to box/ (and so to the sync set through its box/ line)."""
    def f():
        (EV1 / "box/ev1_mem.py").write_text("# the memory probe\n")
    return EV1 / "box/ev1_mem.py", f


def add(rel: str):
    def f():
        (EV1 / rel).write_text("x = 1\n")
    return EV1 / rel, f


def main() -> int:
    if (REPO / ".git").exists():
        print("refusing: run this from a private copy (tools/make_mirror.sh), never the repo itself")
        return 2
    v23 = REPO / "serving/m0e_20261111_v23"
    rc, last = seal_check()
    check("N0 control: the clean copy checks (exit 0, CHECKED)", rc == 0 and last.startswith("CHECKED"), last)
    mutants = [
        ("N1 one byte of box/run_ev1.sh (a pinned launcher file)", edit("box/run_ev1.sh", "COMP_SECTION=960", "COMP_SECTION=961"), ("S1", "S2")),
        ("N2 an undeclared file under box/", add("box/extra.py"), ("S1", "S2")),
        ("N3 tests/out/ added to the sync list", edit("box/operator/SYNC_FILES.txt", "serving/m0e_20261112_ev4/tests/fixtures/\n",
                                                      "serving/m0e_20261112_ev4/tests/fixtures/\nserving/m0e_20261112_ev4/tests/out/\n"), ("P9",)),
        ("N4 session.py changed beyond its two paths", edit("box/operator/session.py", "time.sleep(10)", "time.sleep(11)"), ("P4a",)),
        ("N5 a stop-plan value other than LAUNCH_WINDOW (STOP2_GAP)", edit("box/operator/stop_plan.py", "STOP2_GAP = 130", "STOP2_GAP = 131"), ("P4c",)),
        ("N6 a companion assertion changed", edit("companion/test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py",
                                                  "assert not hasattr(layer, \"_derived_weight_cache_error\")", "assert True"), ("P5b",)),
        ("N7 the parser's patch md5", edit("box/ev1_companion.py", 'PATCH_MD5 = "75f5bab8', 'PATCH_MD5 = "79ee7d9d'), ("P8",)),
        ("N8 a second line of nc_tree.md5 changed", edit("manifest/nc_tree.md5", "bab14aab", "00000000"), ("P6",)),
        ("N9 (ev4) a memory file put back into the packet and the sync list", memory_back(), ("P13",)),
        ("N10 the GO's cap removed from PREREG", edit("PREREG_ev1.md", "Cap 45 GPU-min", "Cap 90 GPU-min"), ("P10",)),
        ("N11 a v23 file edited", edit("box/flow.sh", "# shellcheck shell=bash", "# shellcheck shell=bash ", base=v23), ("P2",)),
        ("N12 one NC inventory id dropped", edit("manifest/companion_nc_cases.txt",
                                                 "registered/kernels/ops/moe/test_muse_spark_wgs.py::test_kernel_matches_the_reference[sc6-1]\n", ""), ("P5e",)),
        ("N13 the stored v23 diff edited", edit("tools/ev1_vs_v23.diff", "+++ ev1/box/run_ev1.sh", "+++ ev1/box/run_ev1.sh "), ("P4f",)),
        ("N14 (ev2) a file kept as the base packet's edited (the companion parser)", edit("box/ev1_companion.py", "MAX_BYTES = 16_000_000",
                                                                                  "MAX_BYTES = 16_000_001"), ("P11",)),
        ("N15 (ev2) a file made unreadable to others (0600)", perm("box/ev1_companion.py", 0o600), ("P12",)),
        ("N16 (ev2) the GO's carry-over removed from PREREG", edit("PREREG_ev1.md", "then carried over to ev4 under the",
                                                                   "then carried over to ev4 without the"), ("P10",)),
    ]
    for name, (path, f), want in mutants:
        saved = path.read_bytes() if path.exists() else None
        mode = path.stat().st_mode if path.exists() else None
        try:
            f()
            rc, last = seal_check()
        finally:   # restore exactly the one file this mutant touched
            if saved is None:
                path.unlink()
            else:
                path.write_bytes(saved)
                path.chmod(mode)
        refused = last.startswith("SEAL REFUSED:")
        ids = set(last.split(":", 1)[1].strip().split(",")) if refused else set()
        check(f"{name}: refused, naming {'/'.join(want)}", rc != 0 and refused and any(w in ids for w in want), last)
    rc, last = seal_check()
    check("N17 the copy restored: it checks again", rc == 0 and last.startswith("CHECKED"), last)
    n = sum(RESULTS)
    print(f"EV1_SEAL_NC {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
