#!/usr/bin/env python3
"""Regenerates tests/fixtures/ft_phase_synth/phase_bf16_c0.csv with the REAL end-to-end path of the phase pass
(`h200/spec/ft_phase/phase_report.py`) on SYNTHETIC SASS (the helper kernels of h200/spec/ft_phase/test_phase_attr.py):

  ncu counters are blocked on this PC, so no real phase CSV exists.  The kernel names and the clean times come from the REAL local
  FT-2 bf16 node trace (tests/fixtures/ft2_bf16_local/kernels_n.csv); the SASS (hence every share) is SYNTHETIC.  The fixture
  tests the CSV format, the kernel alignment and the reader, never a phase number.

  python3 tests/make_phase_fixture.py          (rewrites the fixture; needs only the stdlib)
"""
import csv
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SPEC = REPO / "h200" / "spec" / "ft_phase"
sys.path.insert(0, str(SPEC))
import phase_report  # noqa: E402
import test_phase_attr as tpa  # noqa: E402

FT2 = HERE / "fixtures" / "ft2_bf16_local"
OUT = HERE / "fixtures" / "ft_phase_synth"
SHAPES = [0, 14, 20]       # one kernel; zero-fill + GEMM; memset node + GEMM


def main():
    krows = list(csv.DictReader(open(FT2 / "kernels_n.csv")))
    labels = {int(r["shape_idx"]): (r["shape"], int(r["weight"])) for r in krows}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        blocks, sched = [], []
        for i in SHAPES:
            blocks.append(("void at::native::spin_kernel(long)", tpa.gemv_kernel()))
            for r in sorted((r for r in krows if int(r["shape_idx"]) == i), key=lambda r: int(r["ordinal"])):
                if r["kernel"].startswith("[CUDA"):
                    continue
                blocks.append((r["kernel"], tpa.mma_kernel() if "cutlass" in r["kernel"] else tpa.gemv_kernel()))
            sched.append({"index": i, "label": labels[i][0], "weight": labels[i][1], "task_floor_us": None})
        tpa.write_csv(d / "ncu_c0.sass.csv", blocks)
        (d / "ncu_c0.schedule.json").write_text(json.dumps({"shapes": sched}))
        rc = phase_report.main(["--dir", str(d), "--tag", "c0", "--problem", "bf16", "--times", str(FT2 / "kernels_n.csv"),
                                "--gaps", str(FT2 / "gaps_n.csv"), "--shapes-csv", str(FT2 / "shapes_n.csv")])
        assert rc == 0
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "phase_bf16_c0.csv").write_text((d / "phase_bf16_c0.csv").read_text())
        (OUT / "phase_bf16_c0.md").write_text((d / "phase_bf16_c0.md").read_text())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
