"""Score the sealed timing run and extract the Nsight Systems lane ledger."""

from __future__ import annotations

import csv
import html
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from statistics import median

SHAPES = (1, 8, 32, 128, 256, 1024, 8192, 16384)
PATHS = {
    "wgs": "wgs_prmt",
    "wgs-aa": "wgs_prmt",
    "marlin": "marlin",
    "humming": "humming_indexed",
}
KERNELS = {
    "wgs": "fused_moe_kernel",
    "wgs-aa": "fused_moe_kernel",
    "marlin": "marlin",
    "humming": "humming",
}
BLOCKS = 4
MIXED_BOUND = 2**-4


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
    require(tuple(map(int, record["shapes"])) == SHAPES, f"{stem}: widths")
    return record["shapes"]


def floors(t):
    # One local route per token with a 32-expert cycle. For the logical HBM
    # model count each unique expert once, its packed codes and block scales,
    # and the BF16 input/output. The WGS repeated-bank traffic model counts
    # once per chunk; its actual L2/HBM split is not known from this trace.
    width = 4096
    expert_bytes = 3 * width * width * 9 // 16
    chunks, tail = divmod(t, 384)
    return {
        "unique_bank_io_us": (min(t, 32) * expert_bytes + 4 * t * width) / 4.8e6,
        "wgs_chunk_bank_io_us": (
            (chunks * 32 + min(tail, 32)) * expert_bytes + 4 * t * width
        )
        / 4.8e6,
        "dense_gemm_us": (6 * t * width * width) / 989.5e6,
    }


def validate_warm(root):
    data = {arm: read_arm(root, f"warm-{arm}", arm) for arm in PATHS}
    for t in map(str, SHAPES):
        wgs = data["wgs"][t]
        for arm, records in data.items():
            got = records[t]
            require(
                wgs["digest"] == got["digest"] and wgs["weight"] == got["weight"],
                f"{arm}/{t}: different input",
            )
            require(
                len(got["rows"]) == len(wgs["weight"]) == min(int(t), 8),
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
                err = math.sqrt(
                    sum((v - w) ** 2 for v, w in zip(a, b, strict=True))
                ) / (weight * 64)
                require(
                    math.isfinite(err) and err < MIXED_BOUND,
                    f"{arm}/{t}: sampled numerical error {err:g}",
                )
    return data


def clean_results(root, warm):
    blocks = []
    for i in range(BLOCKS):
        block = {}
        for arm in PATHS:
            items = read_arm(root, f"time-{i}-{arm}", arm)
            block[arm] = []
            for t, item in items.items():
                matches = item["digest"] == warm[arm][t]["digest"]
                samples = item["us"]
                require(
                    matches
                    and len(samples) == 9
                    and all(math.isfinite(x) and x > 0 for x in samples),
                    f"{i}/{arm}/{t}: wrong samples",
                )
                block[arm].append(median(samples))
        blocks.append(block)

    table = []
    for idx, t in enumerate(SHAPES):
        band = 0.02 if t <= 256 else 0.03
        values = {arm: [block[arm][idx] for block in blocks] for arm in PATHS}
        aa = max(
            abs(a / b - 1) for a, b in zip(values["wgs"], values["wgs-aa"], strict=True)
        )
        require(aa <= band, f"T={t}: A/A spread {aa:.2%} exceeds {band:.0%}")
        row = {
            "tokens": t,
            "band": band,
            "max_paired_aa": aa,
            "blocks_us": values,
            "median_us": {arm: median(v) for arm, v in values.items()},
            "predicted_floors_us": floors(t),
        }
        for arm in ("marlin", "humming"):
            deltas = [
                a / b - 1 for a, b in zip(values[arm], values["wgs"], strict=True)
            ]
            row[f"{arm}_relative_to_wgs"] = {
                "paired_deltas": deltas,
                "median_delta": median(deltas),
                "verdict": "WGS_FASTER"
                if min(deltas) > band
                else "WGS_SLOWER"
                if max(deltas) < -band
                else "UNRESOLVED",
            }
        table.append(row)
    (root / "timing.json").write_text(json.dumps(table, indent=2) + "\n")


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
        int(name.partition(":")[2]): (
            start,
            end,
            [row for row in kernels if start <= row[0] < row[1] <= end],
        )
        for start, end, name in ranges
        if name and name.startswith("shape:")
    }


def lane_svg(path, arm, t, kernels):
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
        f'<text x="12" y="23">{arm}, T={t}, {(end - start) / 1000:.1f} us across three graph replays</text>'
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


def profiles(root):
    summary = {}
    with (root / "operations.csv").open("w", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(
            (
                "arm",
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
            log = (root / f"profile-{arm}.log").read_text()
            require(
                log.splitlines().count(f"[path] {arm} {PATHS[arm]}") == 1,
                f"{arm}: profile marker",
            )
            traced = trace_rows(root / f"profile-{arm}.sqlite")
            require(tuple(traced) == SHAPES, f"{arm}: missing or unordered NVTX ranges")
            for t, (start, end, kernels) in traced.items():
                phases = [classification(k[3], arm) for k in kernels]
                per_phase = {}
                for (begin, finish, _, _), phase in zip(kernels, phases, strict=True):
                    per_phase[phase] = per_phase.get(phase, 0) + (finish - begin) / 3000
                summary[arm][t] = per_phase
                if arm.startswith("wgs"):
                    require(
                        phases.count("fused op") == 3 * ((t + 383) // 384),
                        f"{arm}/{t}: WGS launch count",
                    )
                else:
                    require(
                        phases.count("expert GEMM") == 6,
                        f"{arm}/{t}: {arm} launch count",
                    )
                lane_svg(root / f"lanes-{arm}-{t}.svg", arm, t, kernels)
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
                            roof = floors(chunk_t)
                            bound = max(
                                roof["unique_bank_io_us"], roof["dense_gemm_us"]
                            )
                        rows.writerow(
                            (
                                arm,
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

    (root / "profile_phase_us.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    if sys.argv[1] == "--check-warm":
        validate_warm(Path(sys.argv[2]))
        return
    root = Path(sys.argv[1])
    for phase in ("clean", "profile"):
        entries = json.loads((root / f"p4-{phase}.json").read_text())["logs"]
        require(
            len(entries) == 1 and entries[0]["verdict"] == "VALID",
            f"{phase}: invalid clocks",
        )
    require(
        "G_CHUNK_PARITY PASS" in (root / "parity.log").read_text().splitlines(),
        "no G parity verdict",
    )
    warm = validate_warm(root)
    clean_results(root, warm)
    profiles(root)


if __name__ == "__main__":
    main()
