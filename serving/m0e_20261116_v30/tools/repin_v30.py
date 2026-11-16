#!/usr/bin/env python3
"""The mechanical part of v30 (stdlib only), from the repo root:

  python3 -I -B serving/m0e_20261116_v30/tools/repin_v30.py [--write]

v30 = v29 (serving/m0e_20261116_v29, sealed 8b207d72 / 7f8fe58a / 138c89d6; Sol's light QA round 1 FIX FIRST, B1: a decode
call of H on U at a report-only shape, 4,096 or 12,288, read SPEED STOP through Q-S1) plus that fix, on the same patch
(v2f, 8c6df265). Every file this script writes is computed from v29's sealed files (MD5SUMS_m0e must verify) and
tools/prereg_v30_section0.md:
- PREREG_m0e.md: section 0 (the template, md5 filled in) ahead of v29's text, kept as written;
- tools/run_tests_v30.sh: v29's runner, its packet path and names v30's, plus one fail-first control (Sol's report-shape
  cases RS1 / RS2 on v29's sealed scorer).
The fix itself is written by hand and recorded in tools/v29_to_v30.diff, which tools/seal_v30.py checks.
Without --write it prints what would change and exits 1 if anything differs from the files on disk.
"""
import hashlib
import re
import sys
from pathlib import Path

V30 = Path(__file__).resolve().parents[1]
REPO = V30.parents[1]
V29 = REPO / "serving/m0e_20261116_v29"
P29, P30 = "m0e_20261116_v29", "m0e_20261116_v30"
PATCH = "8c6df265b37694a37d33a1cb352248d0"
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def v29_text(rel: str) -> str:
    sums = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (V29 / "MD5SUMS_m0e").read_text().splitlines() if "  " in ln)}
    b = (V29 / rel).read_bytes()
    if sums.get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: v29's {rel} is not its sealed bytes")
    t = b.decode()
    return t if rel in RAW else t.replace(P29, P30)


def sub1(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"REPIN REFUSED: {what}: the anchor occurs {text.count(old)} times, not once: {old[:80]!r}")
    return text.replace(old, new)


CONTROLS = r'''# v30 (Sol's v29 light QA, B1): on v29's sealed scorer one U cell's H decoding at a report-only shape (RS1 at 4,096, RS2 at
# 12,288) reads SPEED STOP through Q-S1 (each fixture fails); on v30's, INVALID, and the rule-shape STOP stays (RS3, QS1c;
# the suite fixtures_v2e_score)
control ff_v29_report_shape_stop '^RS_ON_V29 2/2 SPEED STOP$' bash -c "env M0E_V2E_SCORE_PATH='$REPO/$V29/box/v2e_score.py' python3 -I -B '$P/tests/fixtures_v2e_score.py' > '$WORK/ff_rs_v29.log' 2>&1; cat '$WORK/ff_rs_v29.log'; n=\$(grep -cE \"^FAIL RS[12] .*'speed': 'STOP'\" '$WORK/ff_rs_v29.log'); m=\$(grep -c '^FAIL ' '$WORK/ff_rs_v29.log'); [ \"\$n\" = 2 ] && [ \"\$m\" = 2 ] && { echo 'RS_ON_V29 2/2 SPEED STOP'; exit 1; }; echo \"RS_ON_V29 \$n/2 (\$m failures)\"; exit 0"
'''


def runner() -> str:
    t = v29_text("tools/run_tests_v29.sh")
    t = sub1(t, "# Every offline proof of the v29 box job (v28 re-pinned to the v2f patch 8c6df265, plus the stop-rule repairs H1-H8 and v2f's rules) in one command",
             "# Every offline proof of the v30 box job (v29 plus the fix of Sol's v29 B1, Q-S1 on the rule shapes only, on the v2f patch 8c6df265) in one command",
             "runner header")
    t = sub1(t, f"serving/{P30}/tools/run_tests_v29.sh", f"serving/{P30}/tools/run_tests_v30.sh", "runner usage")
    t = sub1(t, 'V28="serving/m0e_20261116_v28"; ', 'V28="serving/m0e_20261116_v28"; V29="serving/m0e_20261116_v29"; ', "runner V29")
    t = sub1(t, 'echo "V29_SUITES FAIL"', 'echo "V30_SUITES FAIL"', "runner FAIL line")
    t = sub1(t, 'echo "V29_SUITES PASS ($N of $want)"', 'echo "V30_SUITES PASS ($N of $want)"', "runner PASS line")
    anchor = next(ln for ln in t.splitlines() if ln.startswith("control ff_v28_noop_plant "))
    t = sub1(t, anchor + "\n", anchor + "\n" + CONTROLS, "runner v30 control")
    t = re.sub(r"^want=70$", "want=__WANT__", t, count=1, flags=re.M)
    if "want=__WANT__" not in t:
        raise SystemExit("REPIN REFUSED: runner: no want=70 line")
    n = sum(1 for ln in t.splitlines() if ln.startswith(("suite ", "control ")))
    return t.replace("want=__WANT__", f"want={n}")


def expected() -> dict:
    """{packet-relative path: bytes} of every file the re-pin writes."""
    patch = v29_text("patch.diff").encode()   # v29's sealed bytes
    if md5(patch) != PATCH or (V30 / "patch.diff").read_bytes() != patch:
        raise SystemExit("REPIN REFUSED: patch.diff is not v29's (the v2f patch 8c6df265)")
    sec0 = (V30 / "tools/prereg_v30_section0.md").read_text()
    for k, v in (("{{NEW}}", PATCH), ("{{NEW8}}", PATCH[:8])):
        sec0 = sec0.replace(k, v)
    if "{{" in sec0:
        raise SystemExit("REPIN REFUSED: an unknown placeholder is left in tools/prereg_v30_section0.md")
    return {"PREREG_m0e.md": (sec0 + "\n---\n\n## v29's pre-registration (kept as written; section 0 above supersedes it where they differ)\n\n"
                              + v29_text("PREREG_m0e.md")).encode(),
            "tools/run_tests_v30.sh": runner().encode()}


def main() -> int:
    write = "--write" in sys.argv[1:]
    diffs = []
    for rel, b in expected().items():
        p = V30 / rel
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
