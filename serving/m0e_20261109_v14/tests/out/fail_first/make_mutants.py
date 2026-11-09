"""v14 fail-first for the report-only enforcement: two broken copies of box/m0e_score.py, built in a scratch dir (never
in the packet), each a packet-shaped dir for M0E_SCORER_PACKET:
  F14a_no_strip           load_items no longer removes `decode_rows` (the item schema then rejects it: verdicts move);
  F14b_reads_decode_rows  no strip, and the item schema validates `decode_rows` with its report schema, so a malformed
                          decode row reaches the verdict (INCOMPLETE).
The v14 fixtures (Z cases) and the mutation test's report-only check must fail on both.
  python3 -I -B make_mutants.py OUTDIR   -> OUTDIR/F14a_no_strip, OUTDIR/F14b_reads_decode_rows"""
import sys
from pathlib import Path
P = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v14")
out = Path(sys.argv[1])
src = (P / "box/m0e_score.py").read_text()
strip = """sink,
                   strip=REPORT_ONLY_ITEM_KEYS)   # v14: the decode rows are report only"""
assert src.count(strip) == 1
a = src.replace(strip, "sink)")
opt = 'opt={"hook": hook_schema()}, missing={"defects": INC, "mixed": INC})'
assert a.count(opt) == 1
b = a.replace(opt, 'opt={"hook": hook_schema(), "decode_rows": decode_rows_schema()}, missing={"defects": INC, "mixed": INC})')
for name, text in (("F14a_no_strip", a), ("F14b_reads_decode_rows", b)):
    d = out / name
    (d / "box").mkdir(parents=True)
    (d / "box/m0e_score.py").write_text(text)
    for f in ("strict_schema.py", "stage2b_score.py"):
        (d / "box" / f).write_text((P / "box" / f).read_text())
    (d / "manifest").symlink_to(P / "manifest")
    print(name, "written")
