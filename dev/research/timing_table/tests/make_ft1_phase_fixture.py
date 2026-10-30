#!/usr/bin/env python3
"""Regenerates tests/fixtures/ft1_phase/ for tools/ft1_phase_split.py (needs the LOCAL ncu for `ncu -i`, no GPU).

What is REAL and what is SYNTHETIC (no FT-1 P3 report exists yet; FT-1's local run had its counters blocked):
  REAL       the SASS blocks + SourceCounters of results 0-7 of h200/results/s8d_ncu/sec.ncu-rep (H200, ncu --set full
             --import-source yes; sk2_kernel instances), columns trimmed to what phase_attr.py reads;
             the nsys kernel trace h200/results/c7_ncu_clock/c7_nsys.sqlite (H200, stack8d T1 sliding, 10 replays, real names
             and durations), reduced to the two tables ft1_trace.read_sqlite reads.
  SYNTHETIC  the `_ft1_marker` results around the kernels (grid x = FT-1 begin / end codes), the P3 plan, the P2 plans, pick.json:
             written the way ft1_drv.py `prof --range per` / ft1_pick.py write them (formats read from source).
The pairing "SASS of the sec report <-> kernels of the C7 trace" is therefore a TEST PAIRING of two real artefacts of the same
stack8d T1 kernel family, not one FT-1 run.

  python3 dev/research/timing_table/tests/make_ft1_phase_fixture.py
"""
import csv
import gzip
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OUT = HERE / "fixtures" / "ft1_phase"
NCU = "/usr/local/cuda-13.4/bin/ncu"
REP = REPO / "h200" / "results" / "s8d_ncu" / "sec.ncu-rep"
C7DB = REPO / "h200" / "results" / "c7_ncu_clock" / "c7_nsys.sqlite"
KEEP = ["Address", "Source", "Warp Stall Sampling (All Samples)", "Instructions Executed"]


def ncu(*args):
    return subprocess.run([NCU, "-i", str(REP), *args], capture_output=True, text=True, check=True).stdout


def sass_blocks(text):
    """-> [(name, header, rows)] of the source-page export"""
    blocks, cur = [], None
    for r in csv.reader(io.StringIO(text)):
        if not r:
            continue
        if r[0] == "Kernel Name":
            cur = [r[1], None, []]
            blocks.append(cur)
        elif r[0] == "Address":
            cur[1] = r
        else:
            cur[2].append(r)
    return blocks


def trim(block):
    name, hdr, rows = block
    cols = [i for i, h in enumerate(hdr) if h in KEEP or (h.startswith("stall_") and "(Not Issued)" not in h)]
    return name, [hdr[i] for i in cols], [[r[i] if i < len(r) else "" for i in cols] for r in rows]


def marker_block():
    hdr = KEEP + ["stall_barrier", "stall_wait"]
    rows = [[f"0x{0x7f0000000000 + 16 * i:x}", s, "0", "1", "0", "0"] for i, s in
            enumerate(["LDC R1, c[0x0][0x28]", "S2R R0, SR_TID.X", "ISETP.NE.AND P0, PT, R0, RZ, PT", "@P0 EXIT", "EXIT"])]
    return "_ft1_marker", hdr, rows


def write_sass(path, blocks):
    with gzip.GzipFile(path, "wb", mtime=0) as gz, io.TextIOWrapper(gz, newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        for name, hdr, rows in blocks:
            w.writerow(["Kernel Name", name])
            w.writerow(hdr)
            w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = sass_blocks(ncu("--page", "source", "--print-source", "sass", "--csv"))
    raw = list(csv.reader(io.StringIO(ncu("--csv", "--page", "raw", "--print-units", "base"))))
    h = raw[0]
    ci, cn, cg = h.index("ID"), h.index("Kernel Name"), h.index("Grid Size")
    res = [r for r in raw[2:] if len(r) == len(h)]
    assert len(res) == len(blocks) == 12, (len(res), len(blocks))
    # results of the composite: [marker begin 1][sec 0..3][marker end 4097][marker begin 2][sec 4..7][marker end 4098]
    order = [("M", 1), *[("R", i) for i in range(4)], ("M", 4097), ("M", 2), *[("R", i) for i in range(4, 8)], ("M", 4098)]
    raw_out, sass_out = [["ID", "Kernel Name", "Grid Size"], ["", "", ""]], []
    for n, (kind, v) in enumerate(order):
        if kind == "M":
            raw_out.append([str(n), "_ft1_marker", f"({v}, 1, 1)"])
            sass_out.append(marker_block())
        else:
            raw_out.append([str(n), res[v][cn], res[v][cg]])
            sass_out.append(trim(blocks[v]))
    with open(OUT / "sec_composite.raw.csv", "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_ALL).writerows(raw_out)
    write_sass(OUT / "sec_composite.sass.csv.gz", sass_out)
    # P3 plan (ft1_drv.py prof --range per): board d1s (seg 0), cand d1s (seg 1)
    seg = lambda s, side, tag, idx: dict(seg=s, begin=1 + s, end=4097 + s, side=side, label=side, idx=idx, tag=tag, T=1, iters=1)  # noqa: E731
    p3 = OUT / "decode" / "p3"
    p3.mkdir(parents=True, exist_ok=True)
    (p3 / "plan_ncu_node.json").write_text(json.dumps({"problem": "decode", "range": "per", "segments": [seg(0, "board", "d1s", 0), seg(1, "cand", "d1s", 0)],
                                                       "sides": {}}, indent=1))
    pick = {"source": "P2 top-N (SYNTHETIC fixture)", "stems": ["sk2_kernel", "_ft1_marker"],
            "ranked": [{"side": s, "idx": 0, "kernel": k, "role": "x", "excess_us": 1.0}
                       for s in ("board", "cand") for k in ("sk2<1,8,3,1,4,2,6>", "sk2<1,8,4,1,4,1,4>", "sk2<1,16,4,1,8,1,5>", "sk2<1,8,1,1,8,2,4>")],
            "outside_top_n": [{"side": s, "idx": 0, "kernel": k, "role": "x", "excess_us": e, "stem_profiled": False}
                              for s in ("board", "cand") for k, e in (("attn_kernel", 0.4), ("okc::moe_fused", 0.3))]}
    (p3 / "pick.json").write_text(json.dumps(pick, indent=1))   # `_boundary2` is deliberately in neither list ("unlisted")
    # P2: the real C7 kernel trace, reduced; markerless (ft1_trace.split_segments: one segment of all replays)
    p2 = OUT / "decode" / "p2"
    p2.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(C7DB)
    rows = src.execute("SELECT k.start, k.end, s.value, k.gridX FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName ORDER BY k.start").fetchall()
    src.close()
    for side in ("board", "cand"):
        db = p2 / f"nsys_{side}.sqlite"
        db.unlink(missing_ok=True)
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, gridX INTEGER)")
        ids = {}
        for a, b, name, gx in rows:
            i = ids.setdefault(name, len(ids) + 1)
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?)", (a, b, i, gx))
        con.executemany("INSERT INTO StringIds VALUES (?,?)", [(i, n) for n, i in ids.items()])
        con.commit()
        con.execute("VACUUM")
        con.close()
        (p2 / f"plan_{side}.json").write_text(json.dumps({"segments": [dict(seg=0, begin=1, end=4097, side=side, idx=0, tag="d1s", T=1, iters=10)]}))
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
