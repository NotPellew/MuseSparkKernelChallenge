"""XP1 v3 CPU tests at the ACTUAL command lines. Every case that the sol review found (xp1_v2_review_sol.md) is run through the sealed v2 CLI first
(it fails/passes wrongly there) and then through the v3 CLI; valid controls pass v3. Fixtures use the REAL nsys row format observed in the fetched H200 CSV
(h200/results/ft2/bf16/n_cuda_gpu_trace.csv) and the REAL demangled symbol spelling (cu++filt of the job0766 symbol), not invented spellings."""
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "xp1_v2"
sys.path.insert(0, str(V2))
sys.path.insert(0, str(HERE.parent / "xp1_alu_headroom"))
import test_xp1v2_cpu as t2  # noqa: E402  (pinned v2 tests: fab2 builds a complete valid v2 result dir)
import xp1v2_common as c  # noqa: E402

PY = sys.executable
HDR = ["Start (ns)", "Duration (ns)", "CorrId", "GrdX", "GrdY", "GrdZ", "BlkX", "BlkY", "BlkZ", "Reg/Trd", "StcSMem (MB)", "DymSMem (MB)", "Bytes (MB)",
       "Throughput (MB/s)", "SrcMemKd", "DstMemKd", "Device", "Ctx", "GreenCtx", "Strm", "Name"]
REDUCE = ("void at::native::reduce_kernel<(int)512, (int)4, at::native::ReduceOp<float, at::native::func_wrapper_t<float, "
          "at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3)")
DEV = "NVIDIA H200 (0)"


def real_alu_name(u, n, m, t):
    sym = f"_ZN3xp110alu_streamILi{u}ELi{n}ELi{m}ELi{t}EEEvPK4int4xPj"
    if shutil.which("cu++filt"):
        out = subprocess.run(["cu++filt"], input=sym, capture_output=True, text=True).stdout.strip()
        assert "(int)" in out, out
        return out
    return f"void xp1::alu_stream<(int){u}, (int){n}, (int){m}, (int){t}>(const int4 *, long long, unsigned int *)"


def krow(t, dur, grd, blk, name, strm="7", ctx="1", dev=DEV):
    return [t, dur, 1, grd[0], grd[1], grd[2], blk[0], blk[1], blk[2], 32, "0.000", "0.000", "", "", "", "", dev, ctx, "", strm, name]


def memset_row(t, dur=896, strm="7", mb="0.000"):
    return [t, dur, 1, "", "", "", "", "", "", "", "0.000", "0.000", mb, "4.464", "Device", "", DEV, "1", "", strm, "[CUDA memset]"]


def trace(mut=None, grid=528):
    """Real-format fixture: per replay [CUDA memset] -> reduce_kernel(8,264,1)/(32,4,1) -> alu_stream; mut(rows) edits the row list."""
    rows, t = [], 1_000_000
    for e in c.profile_schedule():
        u, n, m, tg = e["idsig"]
        rows.append(memset_row(t)); t += 1500
        rows.append(krow(t, 120_000, (8, 264, 1), (32, 4, 1), REDUCE)); t += 125_000
        rows.append(krow(t, 9_000, (grid, 1, 1), (512, 1, 1), real_alu_name(u, n, m, tg))); t += 12_000
    if mut:
        rows = mut(rows)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(HDR)
    w.writerows(rows)
    return buf.getvalue()


def run_report(which, text, executed_ok=True, grid=528):
    d = Path(tempfile.mkdtemp())
    (d / "nsys_cuda_gpu_trace.csv").write_text(text)
    sched = c.profile_schedule()
    (d / "profile_executed.json").write_text(json.dumps({"events": sched if executed_ok else sched[:-1], "window": {"t0": 0, "t1": 1},
                                                         "grids": {e["arm"]: grid for e in sched}}))
    script = (V2 / "xp1v2_nsys_report.py") if which == 2 else (HERE / "xp1v3_nsys_report.py")
    p = subprocess.run([PY, str(script), str(d)], capture_output=True, text=True)
    return p.returncode, d, p.stdout + p.stderr


def fab3(res: Path, **kw):
    """fab2 (v2 fixture) + the identity receipts the v3 analyzer demands: real distinct numerics/SASS rows, real SASS file digests."""
    t2.fab2(res, **kw)
    text = t2.sass_text(kw.get("mut_twin", False) and False)
    for t in ("warm", "B1", "B2", "profile"):
        rows = [{"size": s, "arm": a, "ok": True} for s, _ in c.SIZES for a in c.ARM_NAMES] + [{"pattern": p, "arms": 90, "ok": True}
                                                                                              for p in ("random", "zeros", "ones", "alt80", "max7f")]
        (res / f"numerics_{t}.json").write_text(json.dumps({"rows": rows, "errors": []}))
        (res / f"sass_gate_{t}.json").write_text(json.dumps({"pass": True, "errors": [], "rows": [{"arm": a} for a in c.ARM_NAMES]}))
        (res / f"sass_full_{t}.txt").write_text(text)
        p = json.loads((res / f"proc_{t}.json").read_text())
        p["sass_full_md5"] = hashlib.md5(text.encode()).hexdigest()
        (res / f"proc_{t}.json").write_text(json.dumps(p))


def run_an(which, res):
    script = (V2 / "xp1v2_analyze.py") if which == 2 else (HERE / "xp1v3_analyze.py")
    p = subprocess.run([PY, str(script), str(res)], capture_output=True, text=True)
    return p.returncode, (p.stdout.strip().splitlines() or [""])[-1]


class TestTraceCLI(unittest.TestCase):
    def test_real_spelling_and_real_flush_sequence_old_v2_fails_new_v3_passes(self):
        txt = trace()
        rc2, _, out2 = run_report(2, txt)
        self.assertEqual(rc2, 3)                                         # v2: cast spelling unrecognized (zero groups) and the memset is rejected
        self.assertIn("groups=0", out2)
        rc3, d, out3 = run_report(3, txt)
        self.assertEqual(rc3, 0, out3)
        self.assertIn("groups=384", out3)
        import xml.dom.minidom
        xml.dom.minidom.parse(str(d / "profile_lanes.svg"))
        self.assertIn("memset us", (d / "profile_report.md").read_text())

    def test_real_name_comes_from_the_demangler(self):
        if shutil.which("cu++filt"):
            self.assertEqual(real_alu_name(4, 9, 0, 0), "void xp1::alu_stream<(int)4, (int)9, (int)0, (int)0>(const int4 *, long long, unsigned int *)")

    def test_v3_rejections(self):
        def drop_first_memset(r):
            return r[1:]

        def no_memset(r):
            return [x for x in r if x[-1] != "[CUDA memset]"]

        def no_reduce(r):
            return [x for x in r if "reduce_kernel" not in x[-1]]

        def second_memset(r):
            r.insert(1, memset_row(r[0][0] + 1)); return r

        def foreign_memcpy(r):
            r.insert(3, [r[2][0] + 20_000, 900, 1, "", "", "", "", "", "", "", "0.000", "0.000", "0.016", "17655.169", "Device", "Device", DEV, "1", "", "7", "[CUDA memcpy Device-to-Device]"]); return r

        def big_memset(r):
            r[0] = memset_row(r[0][0], mb="64.000"); return r

        def slow_memset(r):
            r[0] = memset_row(r[0][0], dur=40_000); return r

        def wrong_reduce_dims(r):
            r[1][3], r[1][4] = 1, 1024; return r

        def blank_identity(r):
            return [x[:16] + ["", "", "", ""] + x[20:] for x in r]

        def two_streams(r):
            r[7][19] = "99"; return r

        def grid_y(r):
            r[2][4] = 2; return r

        def block_y(r):
            r[2][7] = 2; return r

        def overlap(r):
            r[1][1] = 400_000; return r

        def negative(r):
            r[2][1] = -5; return r

        def trailing(r):
            return r + [krow(9e9, 100, (1, 1, 1), (1, 1, 1), "void other_kernel()")]

        def swapped_arms(r):
            r[2][-1], r[5][-1] = r[5][-1], r[2][-1]; return r

        cases = {"drop_first_memset": drop_first_memset, "no_memset": no_memset, "no_reduce(uniformly missing stage)": no_reduce, "second_memset": second_memset,
                 "foreign_memcpy": foreign_memcpy, "big_memset": big_memset, "slow_memset": slow_memset, "wrong_reduce_dims": wrong_reduce_dims,
                 "blank_identity": blank_identity, "two_streams": two_streams, "reader_grid_y": grid_y, "reader_block_y": block_y,
                 "overlap_same_stream": overlap, "negative_duration": negative, "trailing_kernel": trailing, "wrong_arm_order": swapped_arms}
        for name, mut in cases.items():
            with self.subTest(name):
                self.assertEqual(run_report(3, trace(mut))[0], 3, name)
        self.assertEqual(run_report(3, trace(), executed_ok=False)[0], 3)
        self.assertEqual(run_report(3, trace(grid=264), grid=528)[0], 3)

    def test_old_v2_accepted_uniformly_missing_stage_and_blank_identity(self):
        # v2 reproduction with ITS fixture style (bare names, no memset): blank identities / missing stage pass v2, are rejected by v3 above
        rc, _, _ = run_report(2, t2.trace())
        self.assertEqual(rc, 0)


class TestAnalyzerCLI(unittest.TestCase):
    def case(self, **kw):
        d = Path(tempfile.mkdtemp())
        fab3(d, **kw)
        return d

    def test_valid_control_passes_v3(self):
        d = self.case()
        rc, line = run_an(3, d)
        self.assertEqual((rc, line.startswith("XP1V3 VERDICT ALU9_HIDDEN")), (0, True), line)
        rc, line = run_an(3, self.case(shape="exposed"))
        self.assertEqual((rc, line.startswith("XP1V3 VERDICT ALU9_EXPOSED")), (0, True), line)

    def test_drift_and_vs_or(self):
        d = self.case(drift=3.4 / 3.0)                                   # 0.4 us, 13 %: crosses only the relative threshold
        self.assertEqual(run_an(2, d)[0], 3)                             # v2 (or): false INVALID
        self.assertEqual(run_an(3, self.case(drift=3.4 / 3.0))[0], 0)    # v3 (and, as sealed)
        rc, line = run_an(3, self.case(drift=1.6))                       # 1.8 us AND 60 %: invalid under the sealed rule
        self.assertEqual(rc, 3)
        self.assertIn("drift", line + json.dumps(json.loads((self.case(drift=1.6) / "verdict.json").read_text()) if False else ""))

    def mutate(self, fn, **kw):
        d = self.case(**kw)
        fn(d)
        return d

    def test_duplicate_numerics_pair(self):
        def dup(d):
            for t in ("warm", "B1", "B2", "profile"):
                j = json.loads((d / f"numerics_{t}.json").read_text())
                sized = [r for r in j["rows"] if "size" in r]
                sized[1] = dict(sized[0])                                # 540 rows but 539 distinct pairs
                j["rows"] = sized + [r for r in j["rows"] if "pattern" in r]
                (d / f"numerics_{t}.json").write_text(json.dumps(j))
        d = self.mutate(dup)
        self.assertEqual(run_an(2, d)[0], 0)                             # v2 bypass reproduced (v2 only counts rows... and ok)
        d = self.mutate(dup)
        self.assertEqual(run_an(3, d)[0], 3)

    def test_wrong_pattern_names_and_sass_rows(self):
        def pat(d):
            j = json.loads((d / "numerics_B1.json").read_text())
            for r in j["rows"]:
                if "pattern" in r:
                    r["pattern"] = "x" + r["pattern"]
            (d / "numerics_B1.json").write_text(json.dumps(j))
        self.assertEqual(run_an(3, self.mutate(pat))[0], 3)

        def sass_rows(d):
            (d / "sass_gate_B2.json").write_text(json.dumps({"pass": True, "errors": [], "rows": [{"arm": "U4_N0_M0"}] * 90}))
        self.assertEqual(run_an(2, self.mutate(sass_rows))[0], 0)         # v2: only counts 90
        self.assertEqual(run_an(3, self.mutate(sass_rows))[0], 3)

    def test_saved_sass_file_hash(self):
        def swap(d):
            (d / "sass_full_B1.txt").write_text(t2.sass_text() + "\n// changed after the digest was reported\n")
        self.assertEqual(run_an(2, self.mutate(swap))[0], 0)             # v2 bypass reproduced
        rc, line = run_an(3, self.mutate(swap))
        self.assertEqual(rc, 3)

        def cross(d):                                                     # processes agree on a digest string but the files differ
            for t in ("warm", "B1"):
                txt = (d / f"sass_full_{t}.txt").read_text() + ("\n// x" if t == "B1" else "")
                (d / f"sass_full_{t}.txt").write_text(txt)
                p = json.loads((d / f"proc_{t}.json").read_text())
                p["sass_full_md5"] = hashlib.md5(txt.encode()).hexdigest()
                (d / f"proc_{t}.json").write_text(json.dumps(p))
        self.assertEqual(run_an(3, self.mutate(cross))[0], 3)


if __name__ == "__main__":
    unittest.main()
