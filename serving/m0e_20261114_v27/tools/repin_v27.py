#!/usr/bin/env python3
"""The mechanical part of v27 (stdlib only), from the repo root:

  python3 -I -B serving/m0e_20261114_v27/tools/repin_v27.py [--write]

v27 = v26 (serving/m0e_20261114_v26, sealed fa6d7eb6 / 917dba17 / e4dbc3c3; Sol's QA FIX FIRST, B1-B4:
serving/m0e_20261114_v26/REVIEW_v26_sol.md) plus those fixes only. The patch is v26's (v2e eaeb7407, unchanged). Every file
this script writes is computed from v26's sealed files (MD5SUMS_m0e must verify) and tools/prereg_v27_section0.md:
- PREREG_m0e.md: section 0 (the template, md5 filled in) ahead of v26's text, kept as written;
- tools/run_tests_v27.sh: v26's runner, its packet path and names v27's, plus two fail-first controls (Sol's v26 controls
  on v26's sealed scorer and report).
The fixes (box/v2e_score.py, box/v2e_probe.py, box/mem_report.py, box/mem_probe.py) and their tests are written by hand and
recorded in tools/v26_to_v27.diff, which tools/seal_v27.py checks.
Without --write it prints what would change and exits 1 if anything differs from the files on disk.
"""
import hashlib
import re
import sys
from pathlib import Path

V27 = Path(__file__).resolve().parents[1]
REPO = V27.parents[1]
V26 = REPO / "serving/m0e_20261114_v26"
P26, P27 = "m0e_20261114_v26", "m0e_20261114_v27"
PATCH = "eaeb74070b41fcbaa84061d684799290"
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def v26_text(rel: str) -> str:
    sums = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (V26 / "MD5SUMS_m0e").read_text().splitlines())}
    b = (V26 / rel).read_bytes()
    if sums.get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: v26's {rel} is not its sealed bytes")
    t = b.decode()
    return t if rel in RAW else t.replace(P26, P27)


def sub1(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"REPIN REFUSED: {what}: the anchor occurs {text.count(old)} times, not once: {old[:80]!r}")
    return text.replace(old, new)


CONTROLS = r'''# v27 (Sol's v26 QA, B1-B4): on v26's sealed scorer Sol's seven extension controls (SOL1-SOL7) read PASS or GO, and on
# v26's sealed report Sol's four memory controls (SOLM1-SOLM4) read PASS (each fixture fails); on v27's, INCOMPLETE or
# INVALID (the suites fixtures_v2e_score and fixtures_mem_report)
control ff_v26_v2e_score_sol_controls '^SOL_ON_V26 7/7 PASS or GO$' bash -c "env M0E_V2E_SCORE_PATH='$REPO/$V26/box/v2e_score.py' python3 -I -B '$P/tests/fixtures_v2e_score.py' > '$WORK/ff_sol_v26.log' 2>&1; cat '$WORK/ff_sol_v26.log'; n=\$(grep -cE '^FAIL SOL[1-7] ' '$WORK/ff_sol_v26.log'); [ \"\$n\" = 7 ] && { echo 'SOL_ON_V26 7/7 PASS or GO'; exit 1; }; echo \"SOL_ON_V26 \$n/7\"; exit 0"
control ff_v26_mem_report_sol_controls '^SOLM_ON_V26 4/4 PASS$' bash -c "env M0E_MEM_REPORT_PATH='$REPO/$V26/box/mem_report.py' python3 -I -B '$P/tests/fixtures_mem_report.py' > '$WORK/ff_solm_v26.log' 2>&1; cat '$WORK/ff_solm_v26.log'; n=\$(grep -cE '^FAIL SOLM[1-4] ' '$WORK/ff_solm_v26.log'); [ \"\$n\" = 4 ] && { echo 'SOLM_ON_V26 4/4 PASS'; exit 1; }; echo \"SOLM_ON_V26 \$n/4\"; exit 0"
'''


def runner() -> str:
    t = v26_text("tools/run_tests_v26.sh")
    t = sub1(t, "# Every offline proof of the v26 box job (v25 re-pinned to the v2e patch eaeb7407, plus the stage 3 extension) in one command",
             "# Every offline proof of the v27 box job (v26 plus the fixes of Sol's v26 QA, B1-B4, on the v2e patch eaeb7407) in one command",
             "runner header")
    t = sub1(t, f"serving/{P27}/tools/run_tests_v26.sh", f"serving/{P27}/tools/run_tests_v27.sh", "runner usage")
    t = sub1(t, 'V25="serving/m0e_20261113_v25"; ', 'V25="serving/m0e_20261113_v25"; V26="serving/m0e_20261114_v26"; ', "runner V26")
    t = sub1(t, 'echo "V26_SUITES FAIL"', 'echo "V27_SUITES FAIL"', "runner FAIL line")
    t = sub1(t, 'echo "V26_SUITES PASS ($N of $want)"', 'echo "V27_SUITES PASS ($N of $want)"', "runner PASS line")
    anchor = next(ln for ln in t.splitlines() if ln.startswith("control ff_v26_tree_md5_refuses_v2d_tree "))
    t = sub1(t, anchor + "\n", anchor + "\n" + CONTROLS, "runner v27 controls")
    t = re.sub(r"^want=64$", "want=__WANT__", t, count=1, flags=re.M)
    if "want=__WANT__" not in t:
        raise SystemExit("REPIN REFUSED: runner: no want=64 line")
    n = sum(1 for ln in t.splitlines() if ln.startswith(("suite ", "control ")))
    return t.replace("want=__WANT__", f"want={n}")


def expected() -> dict:
    """{packet-relative path: bytes} of every file the re-pin writes."""
    patch = v26_text("patch.diff").encode()   # v26's sealed bytes
    if md5(patch) != PATCH or (V27 / "patch.diff").read_bytes() != patch:
        raise SystemExit("REPIN REFUSED: patch.diff is not v26's (the v2e patch eaeb7407)")
    sec0 = (V27 / "tools/prereg_v27_section0.md").read_text()
    for k, v in (("{{NEW}}", PATCH), ("{{NEW8}}", PATCH[:8])):
        sec0 = sec0.replace(k, v)
    if "{{" in sec0:
        raise SystemExit("REPIN REFUSED: an unknown placeholder is left in tools/prereg_v27_section0.md")
    return {"PREREG_m0e.md": (sec0 + "\n---\n\n## v26's pre-registration (kept as written; section 0 above supersedes it where they differ)\n\n"
                              + v26_text("PREREG_m0e.md")).encode(),
            "tools/run_tests_v27.sh": runner().encode()}


def main() -> int:
    write = "--write" in sys.argv[1:]
    diffs = []
    for rel, b in expected().items():
        p = V27 / rel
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
