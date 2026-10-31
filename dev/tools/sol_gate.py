"""Speed-of-light gate (four-items item 4; spec: dev/research/plans/four_items_merged_plan_2026-10-31.md).

A timed number is only trusted when it is physically possible and not absurdly fast against the baseline:

  floor_ns = max(bytes / BW, FLOPs / peak)   (each problem's own reference.speed_of_light_ns(..., hw))

  SUSPECT_FLOOR    t_ns < floor_ns                (strictly below the floor; no 0.95x slack, sealed spec)
  SUSPECT_SPEEDUP  speedup vs SGLang / baseline > 10x
  NO_FLOOR         no floor could be computed (never skipped silently: it is a flag like the others)

Any flag is a HARD FAIL unless the caller passes --allow-suspect "<reason>": the override writes
sol_gate_override.json (reason, user, time, the flagged rows) into the result dir, and an overridden
number is marked d1_eligible = False (it never feeds the D1 auto-submit rule).

Hardware:
  HW_H200  = h200/replica_core.JUDGE_HW (the judge's own constants: 4.8 TB/s, 989 TFLOPS BF16 dense).
             For a TASK.md scored shape the TASK.md floor column is used (it is the judge's bound and
             includes the hidden router_load fields); otherwise the formula with HW_H200.
  HW_LOCAL = RTX 5070 Ti (sm_120) datasheet values, NVIDIA "RTX Blackwell GPU Architecture" whitepaper,
             table "GeForce RTX 5070 Ti vs 4070 Ti vs 3070 Ti"
             (https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf):
               Memory bandwidth 896 GB/s (256-bit, 28 Gbps GDDR7);
               Peak BF16 Tensor TFLOPS with FP32 accumulate 87.9 dense (175.8 with sparsity), at 2452 MHz boost.
             The peak is scaled by (max SM clock / 2452 MHz) when the card's max clock is higher
             (local_hw(max_sm_mhz)); step 0 records the measured max clock.
NOTE (attention): the sliding-window floors are ~0.1 us (TASK.md), far below any real launch, so for
attention sliding shapes SUSPECT_FLOOR can never trip and the 10x speedup flag is the real gate there.

The reference may be imported here (tooling), never by a submission.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import getpass
import glob
import json
import math
import os
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "h200"))
import replica_core as rc  # noqa: E402

HW_H200 = dict(rc.JUDGE_HW)
WHITEPAPER = "https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf"
LOCAL_BOOST_MHZ = 2452.0
HW_LOCAL = {"hbm_bytes_per_s": 896e9, "bf16_dense_flops_per_s": 87.9e12, "name": "RTX 5070 Ti (datasheet)",
            "source": WHITEPAPER + " (5070 Ti table: 896 GB/s; BF16 tensor FP32-acc 87.9 dense TFLOPS @ 2452 MHz)"}

SPEEDUP_MAX = 10.0
FLAGS = ("SUSPECT_FLOOR", "SUSPECT_SPEEDUP", "NO_FLOOR")
OVERRIDE_FILE = "sol_gate_override.json"


def local_hw(max_sm_mhz: float | None = None) -> dict:
    """HW_LOCAL, with the FLOP peak scaled up if the card boosts above the datasheet clock (never down)."""
    hw = dict(HW_LOCAL)
    if max_sm_mhz and max_sm_mhz > LOCAL_BOOST_MHZ:
        hw["bf16_dense_flops_per_s"] *= max_sm_mhz / LOCAL_BOOST_MHZ
        hw["name"] += f", peak scaled to {max_sm_mhz:.0f} MHz"
    return hw


# ------------------------------------------------------------------------------------------------ floors
_PROBLEMS: dict[str, rc.Problem] = {}


def problem(track: str) -> rc.Problem:
    if track not in _PROBLEMS:
        _PROBLEMS[track] = rc.Problem(track)
    return _PROBLEMS[track]


def _norm(case: dict) -> dict:
    return {k: v for k, v in case.items() if k not in rc.META_KEYS and not str(k).startswith("_")}


def as_case(shape) -> dict:
    """Shape text ('m 2, layer qkv_gate'), okc case label ('layer=qkv_gate load=decode 1 m=1') or a dict."""
    if not isinstance(shape, str):
        return dict(shape)
    if "=" in shape and "," not in shape:
        out, key = {}, None
        for tok in shape.split():
            if "=" in tok:
                key, _, v = tok.partition("=")
                out[key] = v
            elif key == "load":
                out[key] += " " + tok  # 'load=decode 1'
            elif tok.startswith(("ep", "tp")) and tok[2:].isdigit():
                out["sharding"] = tok  # build_table writes the moe sharding as a bare 'ep8'
            elif key is not None:
                out[key] += " " + tok
        return {k: (v if k == "load" else rc._value(v)) for k, v in out.items()}
    return rc.parse_shape(shape)


def shape_text(shape) -> str:
    if isinstance(shape, str) and "," in shape:
        return shape
    return ", ".join(f"{k} {v}" for k, v in _norm(as_case(shape)).items())


def floor_ns(track: str, shape, hw: dict) -> tuple[float | None, str]:
    """(floor in ns, source). hw is HW_H200 -> the TASK.md floor for a scored shape, else the formula."""
    p = problem(track)
    case = _norm(as_case(shape))
    load = as_case(shape).get("load")
    if load is not None:
        # lossy labels (window-B build_table drops heads/page/dist): resolve via TASK.md's load name when every
        # key that IS given agrees with that scored case
        for sc in p.scored():
            if sc.get("load") == load and all(sc.get(k) == v for k, v in case.items()):
                case = _norm(sc)
    task = None
    if hw.get("hbm_bytes_per_s") == HW_H200["hbm_bytes_per_s"] and \
            hw.get("bf16_dense_flops_per_s") == HW_H200["bf16_dense_flops_per_s"]:
        for sc in p.scored():
            if _norm(sc) == case and sc.get("_floor_us"):
                task = float(sc["_floor_us"]) * 1e3
    v, why = None, None
    f = getattr(p.ref, "speed_of_light_ns", None)
    if f is None:
        why = "reference has no speed_of_light_ns"
    else:
        try:
            v = float(f(**case, hw={"hbm_bytes_per_s": hw["hbm_bytes_per_s"],
                                    "bf16_dense_flops_per_s": hw["bf16_dense_flops_per_s"]}))
            if not math.isfinite(v) or v <= 0:
                v, why = None, f"speed_of_light_ns returned {v}"
        except Exception as e:  # noqa: BLE001
            v, why = None, f"speed_of_light_ns failed: {type(e).__name__}: {e}"
    formula_src = f"{p.pdir.relative_to(REPO)}/reference.py speed_of_light_ns"
    # Both are lower bounds: TASK.md's column includes the hidden router_load fields but is printed rounded
    # (bf16 unpooler m=1: 1.7 us vs the exact 1.74976 us), so take the larger of the two.
    if task is not None and (v is None or task >= v):
        return task, "TASK.md floor column (judge bound)"
    if task is not None:
        return v, formula_src + " (> rounded TASK.md floor)"
    return (v, formula_src) if v is not None else (None, why)


# ------------------------------------------------------------------------------------------------ the gate
def flags_for(t_ns: float | None, floor: float | None, speedup: float | None = None) -> list[str]:
    out = []
    if floor is None or not math.isfinite(floor) or floor <= 0:
        out.append("NO_FLOOR")
    elif t_ns is not None and t_ns < floor:
        out.append("SUSPECT_FLOOR")
    if speedup is not None and math.isfinite(speedup) and speedup > SPEEDUP_MAX:
        out.append("SUSPECT_SPEEDUP")
    return out


def gate_row(track: str, shape, t_ns: float | None, hw: dict, speedup: float | None = None, **extra) -> dict:
    floor, src = floor_ns(track, shape, hw)
    fl = flags_for(t_ns, floor, speedup)
    return {"track": track, "shape": shape_text(shape), "t_ns": t_ns,
            "floor_ns": floor, "floor_source": src, "t_over_floor": (t_ns / floor) if (t_ns and floor) else None,
            "speedup": speedup, "flags": fl, "hw": hw.get("name", "H200 (JUDGE_HW)"), **extra}


class SuspectNumber(SystemExit):
    pass


def enforce(rows: list[dict], allow_suspect: str | None, out_dir: str | Path | None, tool: str = "") -> list[dict]:
    """Hard fail on any flag unless allow_suspect (a reason) is given; then log the override and mark the rows
    d1_eligible False. Returns the rows (with 'd1_eligible' / 'overridden' set)."""
    flagged = [r for r in rows if r["flags"]]
    for r in rows:
        r["overridden"] = False
        r["d1_eligible"] = not r["flags"]
    if not flagged:
        return rows
    if not allow_suspect or not allow_suspect.strip():
        lines = "\n".join(f"  {r['track']} {r['shape']}: {','.join(r['flags'])} t={r['t_ns']} floor={r['floor_ns']}"
                          f" speedup={r['speedup']}" for r in flagged)
        raise SuspectNumber(f"SOL GATE FAIL ({len(flagged)} flagged row(s); pass --allow-suspect \"<reason>\" to"
                            f" override, logged):\n{lines}")
    for r in flagged:
        r["overridden"] = True
        r["d1_eligible"] = False
    rec = {"reason": allow_suspect.strip(), "user": getpass.getuser(),
           "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
           "time_local": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "tool": tool,
           "argv": sys.argv, "rule": "overridden numbers never feed the D1 auto-submit rule (d1_eligible=false)",
           "rows": flagged}
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        path = d / OVERRIDE_FILE
        old = []
        if path.exists():
            old = json.loads(path.read_text())
            old = old if isinstance(old, list) else [old]
        path.write_text(json.dumps(old + [rec], indent=1, default=str))
    print(f"SOL GATE OVERRIDDEN ({len(flagged)} row(s)): {allow_suspect.strip()}", file=sys.stderr)
    return rows


def add_cli_args(ap: argparse.ArgumentParser):
    ap.add_argument("--allow-suspect", default=None, metavar="REASON",
                    help="override a speed-of-light flag (logged, never D1-eligible)")
    ap.add_argument("--sol-out", default=None, help="dir for sol_gate results / override log")


# ------------------------------------------------------------------------------------------------ replay readers
TRACK_OF_DIR = {"decode_layer": "decode", "attention_decode": "attention", "moe_w4a16": "moe",
                "prefill_layer": "prefill", "bf16_proj": "bf16"}
FT1_TRACK = {"attn": "attention", "decode": "decode", "moe": "moe", "bf16": "bf16", "prefill": "prefill"}


def _track_of_path(p: str) -> str | None:
    for k, v in TRACK_OF_DIR.items():
        if f"/{k}/" in f"/{p}" or p.startswith(f"problems/{k}"):
            return v
    return "bf16" if p in ("submission.py",) or p.startswith("dev/") else None


def read_ft1(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    track = FT1_TRACK.get(d.get("problem"), d.get("problem"))
    rows = []
    for s in d["shapes"].values():
        sides = s["sides"]
        base = next((v for k, v in sides.items() if k.startswith("sglang")), None)
        for side, v in sides.items():
            if side.startswith("sglang"):
                continue
            t = v.get("median_minus_ov_us")
            sp = (base["median_minus_ov_us"] / t) if (base and t) else None
            rows.append(dict(track=track, shape=s["text"], t_ns=t * 1e3 if t else None, speedup=sp,
                             side=f"{side}:{d['sides'][side]['label']}", src=str(path)))
    return rows


def read_block(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    meta = d["_meta"]
    ov = float(meta.get("replay_cost_us") or 0.0)
    rows = []
    for shape, sides in d.items():
        if shape.startswith("_"):
            continue
        for side in ("A", "B"):
            runs = sides.get(side)
            if not runs:
                continue
            track = _track_of_path(meta[side])
            t = statistics.median(runs) - ov
            rows.append(dict(track=track, shape=shape, t_ns=t * 1e3, speedup=None,
                             side=f"{side}:{meta[side]}", src=str(path)))
    return rows


def read_replica(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    track = _track_of_path(str(d.get("candidate", "")).replace(str(REPO) + "/", ""))
    rows = []
    for s in d.get("per_shape") or d.get("shapes_detail") or []:
        if not isinstance(s, dict) or "label" not in s:
            continue
        t = s.get("ours_net_ns")
        rows.append(dict(track=track, shape=s.get("text") or s["label"], t_ns=t, speedup=s.get("speedup"),
                         side=d.get("label"), src=str(path)))
    return rows


PROBLEM_COL = {"bf16": "bf16", "bf16_proj": "bf16", "attention_decode": "attention", "attention": "attention",
               "moe_w4a16": "moe", "moe": "moe", "decode_layer": "decode", "decode": "decode",
               "prefill_layer": "prefill", "prefill": "prefill"}


def read_table_csv(path: Path) -> list[dict]:
    """FT-2 *_table.csv (TOTAL graph replay rows, clean_us) and window-B *_shape_totals.csv (clean_us per shape)."""
    import csv
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if "item" in r and r["item"] != "TOTAL graph replay":
                continue
            try:
                t = float(r["clean_us"])
            except (KeyError, TypeError, ValueError):
                continue
            try:
                sp = float(r.get("sglang_us") or "x") / t
            except ValueError:
                sp = None
            rows.append(dict(track=PROBLEM_COL.get(r.get("problem")), shape=r["shape"], t_ns=t * 1e3, speedup=sp,
                             side=r.get("file") or r.get("candidate"), src=str(path)))
    return rows


def replay(dirs: list[str], hw: dict) -> tuple[list[dict], list[str]]:
    rows, skipped = [], []
    for d in dirs:
        files = sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True))
        csvs = sorted(set(glob.glob(os.path.join(d, "**", "*_table.csv"), recursive=True)
                          + glob.glob(os.path.join(d, "**", "*_shape_totals.csv"), recursive=True)))
        if not files and not csvs:
            skipped.append(f"{d}: no json / table csv")
        for f in files + csvs:
            p = Path(f)
            if f.endswith(".csv"):
                for r in read_table_csv(p):
                    if r["track"] is None:
                        skipped.append(f"{f}: unknown problem")
                        continue
                    rows.append(gate_row(r["track"], r["shape"], r["t_ns"], hw, r["speedup"], side=r["side"],
                                         src=r["src"]))
                continue
            try:
                head = json.loads(p.read_text())
            except Exception as e:  # noqa: BLE001
                skipped.append(f"{f}: unreadable ({type(e).__name__})")
                continue
            if isinstance(head, dict) and head.get("mode") == "time" and "shapes" in head:
                got = read_ft1(p)
            elif isinstance(head, dict) and isinstance(head.get("_meta"), dict) and "A" in head["_meta"]:
                got = read_block(p)
            elif isinstance(head, dict) and ("per_shape" in head or "shapes_detail" in head) and "candidate" in head:
                got = read_replica(p)
            else:
                skipped.append(f"{f}: not a timing format")
                continue
            for r in got:
                if r["track"] is None:
                    skipped.append(f"{f}: {r['side']}: unknown track")
                    continue
                rows.append(gate_row(r["track"], r["shape"], r["t_ns"], hw, r["speedup"], side=r["side"],
                                     src=r["src"]))
    return rows, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="gate every timing json under the given dirs (report only)")
    r.add_argument("dirs", nargs="+")
    r.add_argument("--hw", choices=("h200", "local"), default="h200")
    r.add_argument("--json", default=None)
    f = sub.add_parser("floor", help="print the floor of one shape")
    f.add_argument("track")
    f.add_argument("shape")
    f.add_argument("--hw", choices=("h200", "local"), default="h200")
    args = ap.parse_args(argv)
    hw = HW_H200 if args.hw == "h200" else local_hw()
    if args.cmd == "floor":
        v, src = floor_ns(args.track, args.shape, hw)
        print(f"{args.track} | {args.shape} | floor {v / 1e3 if v else None} us | {src}")
        return 0
    rows, skipped = replay(args.dirs, hw)
    flagged = [x for x in rows if x["flags"]]
    for x in flagged:
        print(f"FLAG {','.join(x['flags']):<28} {x['track']:<9} t={x['t_ns'] / 1e3 if x['t_ns'] else None!s:.8} us"
              f" floor={x['floor_ns'] / 1e3 if x['floor_ns'] else None!s:.8} us sp={x['speedup']} | {x['shape']} |"
              f" {x['side']} | {x['src']}")
    print(f"rows {len(rows)} flagged {len(flagged)} skipped_files {len(skipped)}")
    if args.json:
        Path(args.json).write_text(json.dumps({"hw": hw, "rows": rows, "skipped": skipped}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
