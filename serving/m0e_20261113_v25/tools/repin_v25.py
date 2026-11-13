#!/usr/bin/env python3
"""The mechanical part of v25 (stdlib only), from the repo root:

  python3 -I -B serving/m0e_20261113_v25/tools/repin_v25.py [--write]

v25 = v24 (serving/m0e_20261113_v24, sealed e51fe962 / 8f56bd5b / 9220fa05; Sol's QA FIX FIRST, B1: the memory report
accepted inconsistent raw counters) plus that fix only. The patch is v24's (the v2d patch 11cb23e8, unchanged). Every file
this script writes is computed from v24's sealed files (MD5SUMS_m0e must verify) and tools/prereg_v25_section0.md:
- PREREG_m0e.md: section 0 (the template, md5 filled in) ahead of v24's text, kept as written;
- tools/run_tests_v25.sh: v24's runner, its packet path and names v25's, plus two fail-first controls (Sol's B1 cases
  and the counter mutants, run on v24's report).
The fix itself (box/mem_report.py) and its tests (tests/fixtures_mem_report.py, tests/mutation_mem_report.py,
tests/mem_dryrun_local.py) are written by hand and recorded in tools/v24_to_v25.diff, which tools/seal_v25.py checks.
Without --write it prints what would change and exits 1 if anything differs from the files on disk.
"""
import hashlib
import re
import sys
from pathlib import Path

V25 = Path(__file__).resolve().parents[1]
REPO = V25.parents[1]
V24 = REPO / "serving/m0e_20261113_v24"
P24, P25 = "m0e_20261113_v24", "m0e_20261113_v25"
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def v24_text(rel: str) -> str:
    sums = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (V24 / "MD5SUMS_m0e").read_text().splitlines())}
    b = (V24 / rel).read_bytes()
    if sums.get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: v24's {rel} is not its sealed bytes")
    t = b.decode()
    return t if rel in RAW else t.replace(P24, P25)


def sub1(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"REPIN REFUSED: {what}: the anchor occurs {text.count(old)} times, not once: {old[:80]!r}")
    return text.replace(old, new)


def runner() -> str:
    t = v24_text("tools/run_tests_v24.sh")
    t = sub1(t, "# Every offline proof of the v24 box job (v23 re-pinned to the v2d patch 11cb23e8, plus the memory part) in one command",
             "# Every offline proof of the v25 box job (v24 plus raw-snapshot consistency in the memory report, Sol's v24 QA B1) in one command",
             "runner header")
    t = sub1(t, f"serving/{P25}/tools/run_tests_v24.sh", f"serving/{P25}/tools/run_tests_v25.sh", "runner usage")
    t = sub1(t, 'V23="serving/m0e_20261111_v23"; ', 'V23="serving/m0e_20261111_v23"; V24="serving/m0e_20261113_v24"; ', "runner V24")
    t = sub1(t, 'echo "V24_SUITES FAIL"', 'echo "V25_SUITES FAIL"', "runner FAIL line")
    t = sub1(t, 'echo "V24_SUITES PASS ($N of $want)"', 'echo "V25_SUITES PASS ($N of $want)"', "runner PASS line")
    anchor = next(ln for ln in t.splitlines() if ln.startswith("control ff_v24_tree_md5_refuses_v2c_tree "))
    t = sub1(t, anchor + "\n", anchor + "\n" + (
        "# v25 (Sol's v24 QA, B1): v24's memory report accepts inconsistent raw counters. On v24's report, Sol's three cases\n"
        "# (M23 zeroed P2e reserved on a line-2b FAIL record, M24 free above the total on a line-2a FAIL record, M25 P1 zeroed\n"
        "# in every arm) read PASS (each fixture fails), and the counter mutants find false PASSes; on v25's, neither (suites above)\n"
        "control ff_v24_mem_report_sol_b1 '^SOL_B1_ON_V24 3/3 PASS, not INCOMPLETE$' bash -c \"env M0E_MEM_REPORT_PATH='$REPO/$V24/box/mem_report.py' "
        "python3 -I -B '$P/tests/fixtures_mem_report.py' > '$WORK/ff_sol_b1.log' 2>&1; cat '$WORK/ff_sol_b1.log'; "
        "n=\\$(grep -cE \\\"^FAIL M2[345] Sol's B1.*'status': 'PASS'\\\" '$WORK/ff_sol_b1.log'); "
        "[ \\\"\\$n\\\" = 3 ] && { echo 'SOL_B1_ON_V24 3/3 PASS, not INCOMPLETE'; exit 1; }; echo \\\"SOL_B1_ON_V24 \\$n/3\\\"; exit 0\"\n"
        "control ff_v24_mem_report_counter_mutants '^counter mutants [0-9]+ on 4 non-PASS baselines and the PASS records: false PASS [1-9][0-9]*, ' "
        "env M0E_MEM_REPORT_PATH=\"$REPO/$V24/box/mem_report.py\" python3 -I -B \"$P/tests/mutation_mem_report.py\"\n"), "runner v25 controls")
    t = re.sub(r"^want=53$", "want=__WANT__", t, count=1, flags=re.M)
    if "want=__WANT__" not in t:
        raise SystemExit("REPIN REFUSED: runner: no want=53 line")
    n = sum(1 for ln in t.splitlines() if ln.startswith(("suite ", "control ")))
    return t.replace("want=__WANT__", f"want={n}")


def expected() -> dict:
    """{packet-relative path: bytes} of every file the re-pin writes."""
    patch = (V24 / "patch.diff").read_bytes()
    v24_text("patch.diff")   # v24's sealed bytes
    new = md5(patch)
    sec0 = (V25 / "tools/prereg_v25_section0.md").read_text()
    for k, v in (("{{NEW}}", new), ("{{NEW8}}", new[:8])):
        sec0 = sec0.replace(k, v)
    if "{{" in sec0:
        raise SystemExit("REPIN REFUSED: an unknown placeholder is left in tools/prereg_v25_section0.md")
    return {"PREREG_m0e.md": (sec0 + "\n---\n\n## v24's pre-registration (kept as written; section 0 above supersedes it where they differ)\n\n"
                              + v24_text("PREREG_m0e.md")).encode(),
            "tools/run_tests_v25.sh": runner().encode()}


def main() -> int:
    write = "--write" in sys.argv[1:]
    diffs = []
    for rel, b in expected().items():
        p = V25 / rel
        if not p.exists() or p.read_bytes() != b:
            diffs.append(rel)
            if write:
                p.write_bytes(b)
                if rel.endswith(".sh"):
                    p.chmod(0o755)
    print(("wrote " if write else "differ: ") + (", ".join(diffs) if diffs else "nothing"))
    return 0 if write or not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
