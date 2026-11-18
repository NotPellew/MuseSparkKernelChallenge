"""Fail-closed evidence gate for the report-only one-rank measurement."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

import spec

sys.path.insert(0, str(spec.REPO / "dev/research/timing_table/tools"))
from p4_validity import verdict as clock_verdict


def read(root, name):
    return json.loads((root / f"{name}.json").read_text(),
                      parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def verify_pair(p, size):
    spec.require(p["rows"] == size and finite(p["den"]) and p["den"] > 0, "invalid reference")
    spec.require(finite(p["num"]) and p["num"] >= 0 and finite(p["rowmax"]) and p["rowmax"] >= 0,
                 "invalid numerical statistic")
    spec.require(p["nonfinite_a"] == p["nonfinite_b"] == p["b_zero_rows_a_nonzero"] == 0,
                 "nonfinite or nonzero where reference is zero")
    return (math.sqrt(p["num"] / p["den"]), p["rowmax"])


def check_report(root, tag, arm, mode, inputs, reference, cells=spec.CELLS):
    r = read(root, tag)
    spec.require(r["tag"] == tag and r["arm"] == arm and r["mode"] == mode and r["item"] == spec.ITEM
                 and "H200" in r["device"], f"{tag} provenance")
    spec.check_identity(r, arm)
    spec.require(set(r["cells"]) == set(cells), f"{tag} incomplete cells")
    for key, cell in r["cells"].items():
        size = int(key.split("-")[0])
        spec.check_path(arm, key, cell)
        for field in ("x", "ids", "tw", "stock", "counts", "sample", "fp64"):
            spec.require(cell[field] == inputs[key][field], f"{tag} input {field}")
        spec.require(cell["ref"] == reference[key]["ref"], f"{tag} wrong shared A ref")
        stripes = cell["stripe_counts"]
        spec.require(len(stripes) == size // 4096 and all(len(c) == 32 and
                     all(type(n) is int and 0 <= n <= 4096 for n in c) for c in stripes)
                     and list(map(sum, zip(*stripes))) == cell["counts"], "stripe counts")
        ds = cell["fp64_row_den"]
        spec.require(len(ds) == 128 and all(finite(x) and x >= 0 for x in ds) and ds == reference[key]["fp64_row_den"],
                     "FP64 per-row denominator")
        spec.require(type(cell["prepare_replay_peak_delta"]) is int and cell["prepare_replay_peak_delta"] >= 0,
                     "invalid prepare peak")
        for path in ("graph", "eager"):
            ns = cell["num"][path]["fp64_row_num"]
            spec.require(len(ns) == 128 and all(finite(x) and x >= 0 for x in ns)
                         and all(d != 0 or n == 0 for d,n in zip(ds,ns)), "FP64 per-row numerator")
            oracle = cell["num"][path]["fp64"]
            spec.require(math.isclose(math.fsum(ns),oracle["num"],rel_tol=1e-12)
                         and math.isclose(math.fsum(ds),oracle["den"],rel_tol=1e-12), "FP64 row totals")
            pick = cell["sample"]
            spec.require(len(pick) == len(set(pick)) == 128 and pick == sorted(pick) and
                         all(type(i) is int and 0 <= i < size for i in pick), "FP64 sample")
            for ref in ("stock", "baseline", "fp64"):
                p = cell["num"][path][ref]
                verify_pair(p, 128 if ref == "fp64" else size)
                anchor = reference[key]["num"]["eager"][ref]
                spec.require(p["den"] == anchor["den"] and p["b_zero_rows"] == anchor["b_zero_rows"],
                             "inconsistent common reference")
            z = cell["num"][path]["zero"]
            spec.require(z["rows_not_plus_zero"] == z["nonfinite"] == 0 and
                         0 <= z["tokens_no_local"] <= size, "bad zero-route output")
    return r["cells"]


def check_clock(root, tag, key, cell, locked):
    path = root / f"{tag}-{key}.clk.csv"
    raw = clock_verdict(path)
    seen = cell["clock"]
    spec.require(all(seen.get(k) == raw.get(k) for k in ("verdict", "n", "n_busy", "sm_min",
                     "sm_max", "mem_min", "mem_max", "slowdown_samples"))
                 and raw["verdict"] == "VALID" and [raw["sm_min"], raw["mem_min"]] == locked,
                 f"clock {tag}/{key}: {raw['reason']}")


def check_timing(root, tag, key, cell, locked):
    check_clock(root, tag, key, cell, locked)
    for kind, n in (("graph_us", spec.REPS), ("eager_us", spec.EAGER_REPS)):
        a = cell[kind]
        spec.require(len(a) == n and all(len(pair) == 2 and all(finite(v) and v > 0 for v in pair)
                                         for pair in a), "invalid elapsed times")
    spec.require(type(cell["replay_peak_delta"]) is int and cell["replay_peak_delta"] >= 0, "invalid memory")
    return median(x[0] for x in cell["graph_us"])


def soak_verdict(root, inputs):
    from soak import limits, N, INPUTS
    rows = {}
    misses = []
    for arm in ("A","C","B"):
        rec = read(root,f"soak-{arm}")
        spec.require(rec["mode"] == "soak" and rec["tag"]==f"soak-{arm}" and rec["arm"]==arm and
                     rec["item"]==spec.ITEM and "H200" in rec["device"] and
                     set(rec["cells"])==set(map(str,spec.SIZES)),"soak identity")
        spec.check_identity(rec,arm)
        rows[arm] = rec["cells"]
    for size in spec.SIZES:
        k = str(size)
        a, c, b = (rows[arm][k] for arm in ("A","C","B"))
        inputs0 = inputs[f"{size}-R"]
        expected = [inputs0[f] for f in ("x","ids","tw")]
        parts = a["inputs"]
        spec.require(len(parts)==3 and all(len(x)==3 for x in parts) and
                     all(len(set(hs))==3 for hs in zip(*parts)) and
                     all(isinstance(h,str) and len(h)==32 for item in parts for h in item),"soak distinct inputs")
        spec.require(all(q["source"] == expected and q["inputs"] == parts for q in (a,c,b)) and parts[0]==expected,
                     "soak input identity")
        spec.require(all(len(q["files"]) == len(set(q["files"])) == INPUTS for q in (a,c)) and
                     b["ref_files"] == [list(pair) for pair in zip(a["files"],c["files"])],"soak reference files")
        spec.require(all(len(q["path"])==INPUTS for q in (a,c)) and len(b["paths"])==INPUTS,"soak path inventory")
        spec.require(b["capture_path"]==dict(grouped=[4096]*(size//4096),legacy=[]),"soak capture fallback")
        spec.require(b["n"] == N and b["seen"]==[(N+2-i)//3 for i in range(INPUTS)],"incomplete queued soak")
        for what in ("worst","calibration","nonfinite_calls","nonzero_on_zero_calls","out_of_band_calls"):
            spec.require(len(b[what])==INPUTS,"incomplete soak counter")
        for i, cal in enumerate(b["calibration"]):
            for arm, op in (("A",a["path"][i]),("C",c["path"][i]),("B",b["paths"][i])):
                spec.require(op["counts"] == inputs0["counts"],"soak route count changed")
                padded=sum(64*((v+63)//64) for v in op["counts"])
                legacy=[min(384,padded-j) for j in range(0,padded,384)]
                spec.require(op["legacy"]==([] if arm=="B" else legacy) and
                             op["grouped"]==([4096]*(size//4096) if arm=="B" else []),"soak synchronized path")
            for kind in ("CA","BB","BA"):
                verify_pair(cal[kind],size)
            spec.require(cal["CA"]["den"]==cal["BA"]["den"] and cal["CA"]["b_zero_rows"]==cal["BA"]["b_zero_rows"],
                         "soak baseline norm mismatch")
            worst = b["worst"][i]
            budget = limits(cal)
            spec.require(len(worst)==4 and all(finite(v) and v>=0 for v in worst),"soak extrema")
            nf,zeros,outside = (b[what][i] for what in ("nonfinite_calls","nonzero_on_zero_calls","out_of_band_calls"))
            spec.require(all(type(z) is int and 0<=z<=b["seen"][i] for z in (nf,zeros,outside)),"soak outcome counts")
            exceeded = any(x>lim for x,lim in zip(worst,budget))
            spec.require(nf or (exceeded == bool(outside)), "soak raw maxima disagree with exceedance counts")
            if nf or zeros or exceeded or outside:
                misses.append(f"soak {size} input {i}: nonfinite {nf}, zero {zeros}, outside {outside}")
    return misses


def analyze(root):
    locked = read(root, "clock")
    supports = [tuple(map(int, line.split(","))) for line in (root / "supported.csv").read_text().splitlines()]
    spec.require(len(locked) == 2 and tuple(reversed(locked)) in supports, "unsupported clock")
    mem = max(m for m, _ in supports)
    spec.require(locked == [max(sm for m, sm in supports if m == mem and sm <= 1320), mem], "readback target")
    stock = read(root, "stock")
    spec.require(stock["arm"] == stock["mode"] == stock["tag"] == "stock" and stock["item"] == spec.ITEM
                 and set(stock["cells"]) == set(spec.CELLS) and "H200" in stock["device"], "stock reference")
    inputs, reference = stock["cells"], read(root, "warm-A")["cells"]
    for arm in ("A", "C", "B"):
        check_report(root, f"warm-{arm}", arm, "warm", inputs, reference)
    order = (root / "order.txt").read_text().splitlines()
    spec.require(order == [f"b{idx}-{arm}" for idx, block in enumerate(spec.ORDERS) for arm in block.split()],
                 "incomplete or unbalanced order")
    for arm, t in (("A", 8192), ("B", 8192), ("B", 16384), ("A", 16384)):
        tag = f"trace-{arm}-{t}"
        keys = [f"{t}-{s}" for s in spec.SETS]
        trace_cells = check_report(root, tag, arm, "profile", inputs, reference, keys)
        for key, cell in trace_cells.items():
            check_clock(root, tag, key, cell, locked)
        # Re-derive from recorded sqlite, never accept a pre-computed pass flag.
        from timeline import profile
        profile(root, tag, arm, t)
    gains, aa, memory = {k: [] for k in spec.CELLS}, {k: [] for k in spec.CELLS}, {k: [] for k in spec.CELLS}
    numerical = soak_verdict(root,inputs)
    summaries = []
    for idx, order in enumerate(spec.ORDERS):
        data = {}
        for arm in order.split():
            tag = f"b{idx}-{arm}"
            data[arm] = check_report(root, tag, arm, "time", inputs, reference)
            for k, cell in data[arm].items():
                cell["median"] = check_timing(root, tag, k, cell, locked)
        for k in spec.CELLS:
            a, c, b = (data[s][k] for s in ("A", "C", "B"))
            ratio = math.sqrt(a["median"] * c["median"]) / b["median"]
            gains[k].append(ratio)
            aa[k].append(a["median"] / c["median"])
            memory[k].append(max(b["prepare_replay_peak_delta"] - q["prepare_replay_peak_delta"]
                                 for q in (a, c)))
            for path in ("graph", "eager"):
                v = [verify_pair(q["num"][path]["stock"], int(k.split("-")[0])) for q in (a, c, b)]
                # Same stock reference in A, C and B. Decision includes the observed A/A floor.
                aa_base = max(verify_pair(q["num"][path]["baseline"], int(k.split("-")[0]))[0] for q in (a, c))
                d_ba = verify_pair(b["num"][path]["baseline"], int(k.split("-")[0]))[0]
                errors = [verify_pair(q["num"][path]["fp64"], 128)[0] for q in (a, c, b)]
                row_num = [q["num"][path]["fp64_row_num"] for q in (a,c,b)]
                # Same FP64 denominator for each row. A zero denominator must have zero error above.
                if any(nb > (1.25**2) * max(na,nc) for na,nc,nb in zip(*row_num)):
                    numerical.append(f"FP64 rows b{idx} {k}/{path}")
                if errors[2] > 1.25 * errors[0]:
                    numerical.append(f"FP64 b{idx} {k}/{path}")
                if any(v[2][j] > f * max(v[0][j], v[1][j]) for j, f in enumerate((1.25, 1.5))) or (
                    d_ba > 2.5 * max(v[0][0], v[1][0], aa_base)):
                    numerical.append(f"b{idx} {k}/{path}")
            summaries.append(dict(block=idx, cell=k, gain=ratio,
                                  graph_wall_us={s: data[s][k]["median"] for s in data},
                                  graph_event_us={s: median(x[1] for x in data[s][k]["graph_us"]) for s in data},
                                  eager_wall_us={s: median(x[0] for x in data[s][k]["eager_us"]) for s in data}))
    noise = {k: median(abs(math.log(v)) for v in aa[k]) for k in aa}
    spec.require(all(v <= math.log(1.03) for v in noise.values()), f"A/A exceeds prefill noise: {noise}")
    mid = {k: median(v) for k, v in gains.items()}
    peak_delta = max(max(v) for v in memory.values())
    promote = (not numerical and peak_delta <= 2_000_000_000 and mid["16384-R"] >= 1.20
               and mid["8192-R"] >= 1.10 and all(min(gains[k]) > 1.03 for k in ("8192-R", "16384-R"))
               and min(mid.values()) >= 0.97)
    return dict(verdict="ADVANCE" if promote else "KEEP_A", numerical=numerical,
                median_gain=mid, block_gains=gains, aa_ratios=aa, transient_delta_bytes=peak_delta, details=summaries)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    results = p.parse_args().results
    try:
        report = analyze(results)
    except Exception as exc:
        report = dict(verdict="INVALID", reason=f"{type(exc).__name__}: {exc}")
    (results / "decision.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("MOEB VERDICT", report["verdict"], report.get("reason", ""))
    return 3 if report["verdict"] == "INVALID" else 0


if __name__ == "__main__":
    raise SystemExit(main())

