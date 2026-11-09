"""v15 fail-first for the report-only enforcement: a broken copy of box/m0e_score.py, built in a scratch dir (never in the
packet), as a packet-shaped dir for M0E_SCORER_PACKET:
  F15a_decode_in_verdict  final() also requires the decode step's exit code to be 0 (a report-only receipt reaching the
                          verdict: INCOMPLETE otherwise).
The v15 fixtures (Z8, Z15) and the mutation test's report-only check must fail on it.
  python3 -I -B make_mutants.py OUTDIR   -> OUTDIR/F15a_decode_in_verdict"""
import sys
from pathlib import Path
P = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v15")
out = Path(sys.argv[1])
src = (P / "box/m0e_score.py").read_text()
hook = """    v += score_part_b(results)
    verdict = next(x for x in ORDER if x in {k for k, _ in v} | {"PASS"})"""
assert src.count(hook) == 1
bad = src.replace(hook, """    v += score_part_b(results)
    if _read(results / "25_decode" / "exitcode") != "0":   # MUTANT: a report-only receipt in the verdict
        v.append(("INCOMPLETE", "decode step did not exit 0"))
    verdict = next(x for x in ORDER if x in {k for k, _ in v} | {"PASS"})""")
d = out / "F15a_decode_in_verdict"
(d / "box").mkdir(parents=True)
(d / "box/m0e_score.py").write_text(bad)
for f in ("strict_schema.py", "stage2b_score.py"):
    (d / "box" / f).write_text((P / "box" / f).read_text())
(d / "manifest").symlink_to(P / "manifest")
print("F15a_decode_in_verdict written")
