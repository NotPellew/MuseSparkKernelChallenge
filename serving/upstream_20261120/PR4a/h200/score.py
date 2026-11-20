"""Score the sealed timing run and extract the Nsight Systems lane ledger."""

from __future__ import annotations

import csv
import html
import importlib.util
import json
import math
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

SHAPES = (1, 8, 32, 128, 256, 1024, 8192, 16384)
CASES = {str(t): t for t in SHAPES} | {"128-random": 128}
SOAK_WIDTHS = (1, 8, 384, 385, 1024)
EXPERT_BYTES = 3 * 4096**2 * 9 // 16
INPUT_FIELDS = ("digest", "calls_per_graph", "unique_experts", "local_routes")
PATHS = {
    "wgs": "wgs_prmt",
    "wgs-aa": "wgs_prmt",
    "marlin": "marlin",
    "humming": "humming_indexed",
}
KERNELS = {
    "wgs": "muse_spark_wgs_kernel",
    "wgs-aa": "muse_spark_wgs_kernel",
    "marlin": "marlin",
    "humming": "humming",
}
BLOCKS = 4
MIXED_BOUND = 2**-4


def calls_per_graph(case):
    if case == "1":
        return 10
    return 2 if case == "8" else 1


def require(cond, message):
    if not cond:
        raise ValueError(message)


def read_arm(root, stem, arm):
    log = (root / f"{stem}.log").read_text()
    wanted = f"[path] {arm} {PATHS[arm]}"
    require(
        [line for line in log.splitlines() if line.startswith("[path]")] == [wanted],
        stem,
    )
    record = json.loads((root / f"{stem}.json").read_text())
    require(record["arm"] == arm and record["path"] == PATHS[arm], stem)
    require(tuple(record["shapes"]) == tuple(CASES), f"{stem}: widths")
    return record["shapes"]


def floors(t, *, unique_experts=None, local_routes=None):
    # One local route per token with a 32-expert cycle. For the logical HBM
    # model count each unique expert once, its packed codes and block scales,
    # and the BF16 input/output. The WGS repeated-bank traffic model counts
    # once per chunk; its actual L2/HBM split is not known from this trace.
    width = 4096
    chunks, tail = divmod(t, 384)
    if unique_experts is None:
        unique_experts = min(t, 32)
        chunk_experts = chunks * 32 + min(tail, 32)
        local_routes = t
    else:
        require(chunks == 0, "random-route floor requires one chunk")
        chunk_experts = unique_experts
    return {
        "unique_bank_io_us": (unique_experts * EXPERT_BYTES + 4 * t * width) / 4.8e6,
        "wgs_chunk_bank_io_us": (chunk_experts * EXPERT_BYTES + 4 * t * width) / 4.8e6,
        "dense_gemm_us": (6 * local_routes * width * width) / 989.5e6,
    }


def validate_warm(root):
    data = {arm: read_arm(root, f"warm-{arm}", arm) for arm in PATHS}
    for t, tokens in CASES.items():
        wgs = data["wgs"][t]
        calls = calls_per_graph(t)
        require(wgs["calls_per_graph"] == calls, f"{t}: graph call count")
        if t == "128-random":
            require(
                8 <= wgs["unique_experts"] <= 32
                and wgs["unique_experts"] <= wgs["local_routes"] <= 8 * tokens,
                f"{t}: invalid routing counts",
            )
        else:
            require(
                wgs["unique_experts"] == min(tokens * calls, 32)
                and wgs["local_routes"] == tokens * calls,
                f"{t}: wrong rotation or routing counts",
            )
        for arm, records in data.items():
            got = records[t]
            require(
                all(wgs[key] == got[key] for key in INPUT_FIELDS)
                and wgs["weight"] == got["weight"],
                f"{arm}/{t}: different input",
            )
            require(
                len(got["rows"]) == len(wgs["weight"]) == min(tokens * calls, 8),
                f"{arm}/{t}: sample count",
            )
            require(
                all(len(row) == 4096 for row in got["rows"]), f"{arm}/{t}: dimensions"
            )
            if arm == "wgs-aa":
                require(
                    wgs["rows"] == got["rows"],
                    f"{arm}/{t}: WGS A/A sampled output differs",
                )
            for a, b, weight in zip(
                got["rows"], wgs["rows"], wgs["weight"], strict=True
            ):
                require(0 <= weight <= 1.000001, f"{arm}/{t}: invalid route weight")
                if weight == 0:
                    require(
                        not any(a) and not any(b), f"{arm}/{t}: nonzero no-local row"
                    )
                    continue
                err = math.sqrt(
                    sum((v - w) ** 2 for v, w in zip(a, b, strict=True))
                ) / (weight * 64)
                require(
                    math.isfinite(err) and err < MIXED_BOUND,
                    f"{arm}/{t}: sampled numerical error {err:g}",
                )
    return data


def clean_results(root, warm, p4):
    blocks = []
    windows = {case: {} for case in CASES}
    for i in range(BLOCKS):
        block = {}
        for arm in PATHS:
            items = read_arm(root, f"time-{i}-{arm}", arm)
            block[arm] = []
            for t, item in items.items():
                matches = all(item[key] == warm[arm][t][key] for key in INPUT_FIELDS)
                samples = item["us"]
                windows[t][f"{i}/{arm}"] = item["clock_ns"]
                require(
                    matches
                    and len(samples) == 9
                    and all(math.isfinite(x) and x > 0 for x in samples),
                    f"{i}/{arm}/{t}: wrong samples",
                )
                block[arm].append(median(samples))
        blocks.append(block)

    clocks = shape_clocks(root, "clean", windows, p4)
    table = []
    for idx, (case, t) in enumerate(CASES.items()):
        band = 0.02 if t <= 256 else 0.03
        values = {arm: [block[arm][idx] for block in blocks] for arm in PATHS}
        aa = max(
            abs(a / b - 1) for a, b in zip(values["wgs"], values["wgs-aa"], strict=True)
        )
        route = warm["wgs"][case]
        roof = (
            floors(
                t,
                unique_experts=route["unique_experts"],
                local_routes=route["local_routes"],
            )
            if case == "128-random"
            else floors(t)
        )
        row = {
            "case": case,
            "tokens": t,
            "calls_per_graph": calls_per_graph(case),
            "band": band,
            "max_paired_aa": aa,
            "clean_clock": clocks[case],
            "blocks_us": values,
            "median_us": {arm: median(v) for arm, v in values.items()},
            "predicted_floors_us": roof,
        }
        for arm in ("marlin", "humming"):
            deltas = [
                a / b - 1 for a, b in zip(values[arm], values["wgs"], strict=True)
            ]
            row[f"{arm}_relative_to_wgs"] = {
                "paired_deltas": deltas,
                "median_delta": median(deltas),
                "verdict": "PROFILE_PATH_GATE_PENDING",
            }
        table.append(row)
    write_json(root / "timing-clean.json", table)
    return table


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def shape_clocks(root, phase, windows, p4):
    clock_log = root / f"p4-{phase}.csv"
    samples = []
    for line in clock_log.read_text().splitlines():
        stamp, *fields = line.split(",")
        try:
            dt = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=timezone.utc
            )
            util = float(fields[-1].split()[0])
        except (IndexError, ValueError):
            continue
        samples.append((round(dt.timestamp() * 1e9), line, util))

    report = {}
    all_windows = []
    for case, groups in windows.items():
        selected = []
        busy_by_run = {}
        for name, (start, end) in groups.items():
            require(0 < start < end, f"{phase}/{case}/{name}: invalid clock window")
            sample_end = end + 100_000_000
            all_windows.append((start, sample_end, f"{case}/{name}"))
            rows = [
                (line, util) for ts, line, util in samples if start <= ts <= sample_end
            ]
            selected.extend(line for line, _ in rows)
            busy_by_run[name] = sum(util > p4.MIN_UTIL for _, util in rows)
        raw = root / f"p4-{phase}-{case}.csv"
        raw.write_text("\n".join(selected) + "\n")
        result = p4.verdict(raw)
        busy = [row for row in p4.parse(raw) if row[3] > p4.MIN_UTIL]
        result["slowdown_samples"] = {
            flag: sum(bool(row[2] & bit) for row in busy)
            for bit, flag in p4.SLOW.items()
            if any(row[2] & bit for row in busy)
        }
        if busy:
            result.update(
                sm_min=min(row[0] for row in busy),
                sm_max=max(row[0] for row in busy),
                mem_min=min(row[1] for row in busy),
                mem_max=max(row[1] for row in busy),
            )
            if (
                result["slowdown_samples"]
                or result["sm_min"] != result["sm_max"]
                or result["mem_min"] != result["mem_max"]
            ):
                result["verdict"] = "FLAGGED"
        if not any(busy_by_run.values()) or (
            phase == "clean" and not all(busy_by_run.values())
        ):
            if result["verdict"] != "FLAGGED":
                result["verdict"] = "INSUFFICIENT"
        result["busy_samples_by_run"] = busy_by_run
        report[case] = result
    all_windows.sort()
    for (_, end, prior), (start, _, current) in zip(all_windows, all_windows[1:]):
        require(
            end < start, f"{phase}: overlapping clock windows {prior} and {current}"
        )
    write_json(root / f"p4-{phase}-by-shape.json", report)
    return report


def finish_results(root, table, profile_clocks):
    good = 0
    for row in table:
        profile = profile_clocks[row["case"]]
        row["profile_clock"] = profile
        if row["clean_clock"]["verdict"] != "VALID" or profile["verdict"] == "FLAGGED":
            state = "EXCLUDED_CLOCKS"
        elif row["max_paired_aa"] > row["band"]:
            state = "EXCLUDED_AA"
        else:
            state = "CLEAN"
            good += 1
        row["eligibility"] = state
        for arm in ("marlin", "humming"):
            comparison = row[f"{arm}_relative_to_wgs"]
            deltas, band = comparison["paired_deltas"], row["band"]
            if state != "CLEAN":
                verdict = state
            elif min(deltas) > band:
                verdict = "WGS_FASTER"
            elif max(deltas) < -band:
                verdict = "WGS_SLOWER"
            else:
                verdict = "UNRESOLVED"
            comparison["verdict"] = verdict
    write_json(root / "timing.json", table)
    require(good > 0, "no clean comparable shape")


def classification(name, arm):
    lowered = name.lower()
    if re.search(rf"\b{KERNELS[arm]}\s*(?:<|\()", lowered):
        return "fused op" if arm.startswith("wgs") else "expert GEMM"
    if re.search("norm|finaliz", lowered):
        return "normalize/sum"
    if "silu" in lowered:
        return "SwiGLU"
    if re.search("align|map_top", lowered):
        return "route prep"
    return "other"


def trace_rows(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        ranges = conn.execute("""
            SELECT ev.start, ev.end, COALESCE(ev.text, sid.value)
            FROM NVTX_EVENTS ev LEFT JOIN StringIds sid ON sid.id=ev.textId
            WHERE ev.end IS NOT NULL ORDER BY ev.start
        """).fetchall()
        kernels = conn.execute("""
            SELECT k.start, k.end, k.streamId, sid.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds sid ON sid.id=k.demangledName
            ORDER BY k.start
        """).fetchall()
    return {
        name.partition(":")[2]: (
            start,
            end,
            [row for row in kernels if start <= row[0] < row[1] <= end],
        )
        for start, end, name in ranges
        if name and name.startswith("shape:")
    }


def lane_svg(path, arm, case, kernels):
    start = min(k[0] for k in kernels)
    end = max(k[1] for k in kernels)
    lanes = {stream: i for i, stream in enumerate(sorted({k[2] for k in kernels}))}
    colors = {
        "fused op": "#2673a8",
        "expert GEMM": "#2673a8",
        "normalize/sum": "#008a65",
        "SwiGLU": "#a05b00",
        "route prep": "#6e4f8e",
        "other": "#888888",
    }
    body = [
        f'<text x="12" y="23">{arm}, {case}, {(end - start) / 1000:.1f} us across three graph replays</text>'
    ]
    for stream, i in lanes.items():
        body.append(f'<text x="12" y="{54 + 30 * i}">stream {stream}</text>')
    for begin, finish, stream, name in kernels:
        phase = classification(name, arm)
        x, width = (
            (begin - start) * 844 / (end - start),
            (finish - begin) * 844 / (end - start),
        )
        body.append(
            f'<rect x="{104 + x:.3f}" y="{38 + 30 * lanes[stream]}" width="{width:.3f}" height="20" fill="{colors[phase]}"><title>{html.escape(phase)}: {(finish - begin) / 1000:.3f} us</title></rect>'
        )
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{65 + 30 * len(lanes)}">'
        '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="13">'
        + "".join(body)
        + "</g></svg>\n"
    )


def profiles(root, warm, p4):
    summary = {}
    windows = {case: {} for case in CASES}
    with (root / "operations.csv").open("w", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(
            (
                "arm",
                "case",
                "tokens",
                "stream",
                "sequence",
                "kernel",
                "phase",
                "start_us",
                "duration_us",
                "wait_before_us",
                "wait_after_us",
                "wait_before_context",
                "wait_after_context",
                "reference_floor_us",
            )
        )
        for arm in PATHS:
            summary[arm] = {}
            profile = read_arm(root, f"profile-{arm}", arm)
            for case, item in profile.items():
                windows[case][arm] = item["clock_ns"]
            traced = trace_rows(root / f"profile-{arm}.sqlite")
            require(
                tuple(traced) == tuple(CASES),
                f"{arm}: missing or unordered NVTX ranges",
            )
            for case, (start, end, kernels) in traced.items():
                t = CASES[case]
                launches = 3 * calls_per_graph(case)
                phases = [classification(k[3], arm) for k in kernels]
                per_phase = {}
                for (begin, finish, _, _), phase in zip(kernels, phases, strict=True):
                    per_phase[phase] = per_phase.get(phase, 0) + (finish - begin) / (
                        1000 * launches
                    )
                summary[arm][case] = per_phase
                if arm.startswith("wgs"):
                    require(
                        phases.count("fused op") == launches * ((t + 383) // 384),
                        f"{arm}/{case}: WGS launch count",
                    )
                else:
                    require(
                        phases.count("expert GEMM") == 2 * launches,
                        f"{arm}/{case}: {arm} launch count",
                    )
                lane_svg(root / f"lanes-{arm}-{case}.svg", arm, case, kernels)
                fused_index = 0
                for stream in sorted({k[2] for k in kernels}):
                    lane = [k for k in kernels if k[2] == stream]
                    for i, (begin, finish, _, name) in enumerate(lane):
                        before = lane[i - 1][1] if i else start
                        after = lane[i + 1][0] if i + 1 < len(lane) else end
                        phase = classification(name, arm)
                        bound = ""
                        if phase == "fused op":
                            n_chunks = (t + 383) // 384
                            chunk_t = min(384, t - (fused_index % n_chunks) * 384)
                            fused_index += 1
                            route = warm["wgs"][case]
                            roof = (
                                floors(
                                    t,
                                    unique_experts=route["unique_experts"],
                                    local_routes=route["local_routes"],
                                )
                                if case == "128-random"
                                else floors(chunk_t)
                            )
                            bound = max(
                                roof["unique_bank_io_us"], roof["dense_gemm_us"]
                            )
                        rows.writerow(
                            (
                                arm,
                                case,
                                t,
                                stream,
                                i,
                                name,
                                phase,
                                (begin - start) / 1000,
                                (finish - begin) / 1000,
                                (begin - before) / 1000,
                                (after - finish) / 1000,
                                "prior launch gap" if i else "from NVTX start",
                                "next launch gap"
                                if i + 1 < len(lane)
                                else "to NVTX end",
                                bound,
                            )
                        )

    write_json(root / "profile_phase_us.json", summary)
    return shape_clocks(root, "profile", windows, p4)


def validate_parity(root):
    lines = (root / "parity.log").read_text().splitlines()
    require(lines.count("G_CHUNK_PARITY PASS") == 1, "no unique G parity verdict")
    expected = {}
    for fmt in ("lut", "prmt", "sc6"):
        for t in sorted({*SHAPES, 384, 385}):
            prefix = f"{fmt}/{t}"
            for mode in ("G-repeat", "eager"):
                case = f"{prefix}/{mode}"
                expected[case] = {"case": case, "differing_bf16_values": 0}
            case = f"{prefix}/replay"
            expected[case] = {
                "case": case,
                "differing_bf16_values": 0,
                "replays_checked": 2000 if t in SOAK_WIDTHS else 5,
            }
    checks = [json.loads(line) for line in lines if line.startswith('{"case":')]
    require(checks == list(expected.values()), "missing or invalid G parity comparison")


def load_p4(path):
    spec = importlib.util.spec_from_file_location("p4_validity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    if sys.argv[1] == "--check-warm":
        validate_warm(Path(sys.argv[2]))
        return
    clean_only = sys.argv[1] == "--clean"
    root, p4_path = map(Path, sys.argv[2:] if clean_only else sys.argv[1:])
    p4 = load_p4(p4_path)
    warm = validate_warm(root)
    if clean_only:
        validate_parity(root)
        clean_results(root, warm, p4)
        return
    table = json.loads((root / "timing-clean.json").read_text())
    profile_clocks = profiles(root, warm, p4)
    finish_results(root, table, profile_clocks)


if __name__ == "__main__":
    main()
