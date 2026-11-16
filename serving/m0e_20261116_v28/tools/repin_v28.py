#!/usr/bin/env python3
"""The mechanical part of v28 (stdlib only), from the repo root:

  python3 -I -B serving/m0e_20261116_v28/tools/repin_v28.py [--write]

v28 = v27 (serving/m0e_20261114_v27, sealed e0b2cd08 / 7647a186 / 65db7d58; its H200 run on 2026-11-14 ended INCOMPLETE:
the extension's stock stage spent its 240-s cap in the stock path's one-time JIT build) plus the minimal repair (a jit
warm-up stage before the stock stage, one JIT cache for every extension stage) and the E-D fix of Fable's v27 design
call (section 8). The patch is v27's (v2e eaeb7407, unchanged). Every file this script writes is computed from v27's
sealed files (MD5SUMS_m0e must verify) and tools/prereg_v28_section0.md:
- PREREG_m0e.md: section 0 (the template, md5 filled in) ahead of v27's text, kept as written;
- tools/run_tests_v28.sh: v27's runner, its packet path and names v28's, plus one fail-first control (Sol's v27 rows on
  v27's sealed scorer).
The changes themselves are written by hand and recorded in tools/v27_to_v28.diff, which tools/seal_v28.py checks.
Without --write it prints what would change and exits 1 if anything differs from the files on disk.
"""
import hashlib
import re
import sys
from pathlib import Path

V28 = Path(__file__).resolve().parents[1]
REPO = V28.parents[1]
V27 = REPO / "serving/m0e_20261114_v27"
P27, P28 = "m0e_20261114_v27", "m0e_20261116_v28"
PATCH = "eaeb74070b41fcbaa84061d684799290"
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def v27_text(rel: str) -> str:
    sums = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (V27 / "MD5SUMS_m0e").read_text().splitlines() if "  " in ln)}
    b = (V27 / rel).read_bytes()
    if sums.get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: v27's {rel} is not its sealed bytes")
    t = b.decode()
    return t if rel in RAW else t.replace(P27, P28)


def sub1(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"REPIN REFUSED: {what}: the anchor occurs {text.count(old)} times, not once: {old[:80]!r}")
    return text.replace(old, new)


CONTROLS = r'''# v28 (Fable's v27 design call, section 8; erratum E-D): on v27's sealed scorer Sol's v27 rows 4 and 5 (SOLD4, SOLD5: an
# item's num layer flag false or its layer record absent, together with its digests) read SPEED GO (each fixture fails); on
# v28's, INCOMPLETE (the suite fixtures_v2e_score)
control ff_v27_v2e_score_sold_controls '^SOLD_ON_V27 2/2 SPEED GO$' bash -c "env M0E_V2E_SCORE_PATH='$REPO/$V27/box/v2e_score.py' python3 -I -B '$P/tests/fixtures_v2e_score.py' > '$WORK/ff_sold_v27.log' 2>&1; cat '$WORK/ff_sold_v27.log'; n=\$(grep -cE '^FAIL SOLD[45] ' '$WORK/ff_sold_v27.log'); [ \"\$n\" = 2 ] && { echo 'SOLD_ON_V27 2/2 SPEED GO'; exit 1; }; echo \"SOLD_ON_V27 \$n/2\"; exit 0"
'''


def runner() -> str:
    t = v27_text("tools/run_tests_v27.sh")
    t = sub1(t, "# Every offline proof of the v27 box job (v26 plus the fixes of Sol's v26 QA, B1-B4, on the v2e patch eaeb7407) in one command",
             "# Every offline proof of the v28 box job (v27 plus the stock-path JIT warm-up and the E-D fix, on the v2e patch eaeb7407) in one command",
             "runner header")
    t = sub1(t, f"serving/{P28}/tools/run_tests_v27.sh", f"serving/{P28}/tools/run_tests_v28.sh", "runner usage")
    t = sub1(t, 'V26="serving/m0e_20261114_v26"; ', 'V26="serving/m0e_20261114_v26"; V27="serving/m0e_20261114_v27"; ', "runner V27")
    t = sub1(t, 'echo "V27_SUITES FAIL"', 'echo "V28_SUITES FAIL"', "runner FAIL line")
    t = sub1(t, 'echo "V27_SUITES PASS ($N of $want)"', 'echo "V28_SUITES PASS ($N of $want)"', "runner PASS line")
    anchor = next(ln for ln in t.splitlines() if ln.startswith("control ff_v26_mem_report_sol_controls "))
    t = sub1(t, anchor + "\n", anchor + "\n" + CONTROLS, "runner v28 controls")
    t = re.sub(r"^want=66$", "want=__WANT__", t, count=1, flags=re.M)
    if "want=__WANT__" not in t:
        raise SystemExit("REPIN REFUSED: runner: no want=66 line")
    n = sum(1 for ln in t.splitlines() if ln.startswith(("suite ", "control ")))
    return t.replace("want=__WANT__", f"want={n}")


def expected() -> dict:
    """{packet-relative path: bytes} of every file the re-pin writes."""
    patch = v27_text("patch.diff").encode()   # v27's sealed bytes
    if md5(patch) != PATCH or (V28 / "patch.diff").read_bytes() != patch:
        raise SystemExit("REPIN REFUSED: patch.diff is not v27's (the v2e patch eaeb7407)")
    sec0 = (V28 / "tools/prereg_v28_section0.md").read_text()
    for k, v in (("{{NEW}}", PATCH), ("{{NEW8}}", PATCH[:8])):
        sec0 = sec0.replace(k, v)
    if "{{" in sec0:
        raise SystemExit("REPIN REFUSED: an unknown placeholder is left in tools/prereg_v28_section0.md")
    return {"PREREG_m0e.md": (sec0 + "\n---\n\n## v27's pre-registration (kept as written; section 0 above supersedes it where they differ)\n\n"
                              + v27_text("PREREG_m0e.md")).encode(),
            "tools/run_tests_v28.sh": runner().encode()}


def main() -> int:
    write = "--write" in sys.argv[1:]
    diffs = []
    for rel, b in expected().items():
        p = V28 / rel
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
