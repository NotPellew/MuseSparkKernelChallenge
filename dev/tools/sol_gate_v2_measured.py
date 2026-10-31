"""Speed-of-light gate v2-measured (KernelLab executor; NOT dev/tools/sol_gate_v2.py) (four-items item 4 follow-up). v1 = dev/tools/sol_gate.py, pinned md5 0fd19572, unchanged.

Why v2 exists (logged reason, full text in sol_gate_v2_bytes.json "why"):
  8 bf16_proj small-batch window-B rows (pooler m1/m8/m16, unpooler m16; 13.44-13.60 us) sat below the v1 floor
  (14.0-14.1 us, t/floor 0.958). The v1 floor charges every weight 2 bytes (reference.py:102-107). The candidate
  (board1030_r13hybrid) streams those weights LOSSLESSLY compressed at 12 bits/weight, so the kernel really moves
  ~0.75x the bytes: ncu measured 50.9 MB read for a 67.1 MB raw weight. Not L2 reuse, not the BW figure, not the
  timed region (see the json).

What v2 changes, and nothing else:
  A row that v1 flags SUSPECT_FLOOR, and that matches an entry in sol_gate_v2_bytes.json (same track, same case,
  side contains side_match, H200 hw), is re-floored with the MEASURED HBM bytes:
      floor_v2 = max((dram_read + dram_write) / BW, FLOPs / peak)
  and its flags are recomputed with the same strict rule (t < floor -> SUSPECT_FLOOR, >10x -> SUSPECT_SPEEDUP).
  A sub-floor row WITHOUT measured bytes keeps its v1 flag and is marked report_only (never D1-eligible).
  The floor is never lowered on a declaration alone; entries need ncu dram bytes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sol_gate as v1  # noqa: E402

VERSION = 2
V1_MD5 = "0fd195724df96ee0239632fad70013c2"
BYTES_FILE = Path(__file__).resolve().parent / "sol_gate_v2_bytes.json"
HW_H200, local_hw, enforce, add_cli_args, SuspectNumber = v1.HW_H200, v1.local_hw, v1.enforce, v1.add_cli_args, \
    v1.SuspectNumber


def _entries(path: Path = BYTES_FILE) -> list[dict]:
    return json.loads(path.read_text())["entries"]


def _is_h200(hw: dict) -> bool:
    return hw.get("hbm_bytes_per_s") == HW_H200["hbm_bytes_per_s"] and \
        hw.get("bf16_dense_flops_per_s") == HW_H200["bf16_dense_flops_per_s"]


def _same_case(track: str, a, b) -> bool:
    def full(s):
        c = v1.as_case(s)
        load = c.get("load")
        n = v1._norm(c)
        if load is not None:
            for sc in v1.problem(track).scored():
                if sc.get("load") == load and all(sc.get(k) == v for k, v in n.items()):
                    return v1._norm(sc)
        return n
    return full(a) == full(b)


def flop_floor_ns(track: str, shape, hw: dict) -> float:
    """The FLOP half of the reference formula (bytes term made 0 with an infinite BW)."""
    p = v1.problem(track)
    case = v1._norm(v1.as_case(shape))
    for sc in p.scored():
        if sc.get("load") == v1.as_case(shape).get("load") and all(sc.get(k) == v for k, v in case.items()):
            case = v1._norm(sc)
    return float(p.ref.speed_of_light_ns(**case, hw={"hbm_bytes_per_s": math.inf,
                                                     "bf16_dense_flops_per_s": hw["bf16_dense_flops_per_s"]}))


def match(track: str, shape, side: str | None, hw: dict, entries: list[dict] | None = None) -> dict | None:
    if not _is_h200(hw):
        return None
    for e in entries if entries is not None else _entries():
        if e["track"] == track and e["side_match"] in str(side or "") and _same_case(track, shape, e["shape"]):
            return e
    return None


def gate_row(track: str, shape, t_ns, hw: dict, speedup=None, entries: list[dict] | None = None, **extra) -> dict:
    row = v1.gate_row(track, shape, t_ns, hw, speedup, **extra)
    row["sol_gate_version"] = VERSION
    row["report_only"] = False
    if "SUSPECT_FLOOR" not in row["flags"]:
        return row
    e = match(track, shape, extra.get("side"), hw, entries)
    if e is None:
        row["report_only"] = True
        row["v2_note"] = "sub-floor with no measured-bytes evidence: v1 flag kept, report-only, never D1-eligible"
        return row
    moved = float(e["dram_read_bytes"]) + float(e["dram_write_bytes"])
    floor2 = max(1e9 * moved / hw["hbm_bytes_per_s"], flop_floor_ns(track, shape, hw))
    row.update(floor_v1_ns=row["floor_ns"], floor_v1_source=row["floor_source"], floor_ns=floor2,
               floor_source=f"v2 measured HBM bytes {moved / 1e6:.3f} MB ({e['evidence']})",
               t_over_floor=(t_ns / floor2) if t_ns else None, flags=v1.flags_for(t_ns, floor2, speedup),
               v2_note=f"lossless-encoded weights, cand md5 {e['cand_md5']}, kernel {e['kernel']}")
    return row


def replay(dirs: list[str], hw: dict, entries: list[dict] | None = None):
    rows, skipped = v1.replay(dirs, hw)
    keep = {"track", "shape", "t_ns", "floor_ns", "floor_source", "t_over_floor", "speedup", "flags", "hw"}
    out = []
    for r in rows:
        extra = {k: v for k, v in r.items() if k not in keep}
        out.append(gate_row(r["track"], r["shape"], r["t_ns"], hw, r["speedup"], entries=entries, **extra))
    return out, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--hw", choices=("h200", "local"), default="h200")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    hw = HW_H200 if a.hw == "h200" else local_hw()
    rows, skipped = replay(a.dirs, hw)
    for x in rows:
        if x["flags"] or "floor_v1_ns" in x:
            tag = ",".join(x["flags"]) or "PASS(v2 re-floored)"
            print(f"{tag:<28} {x['track']:<9} t={(x['t_ns'] or 0) / 1e3:.4f} us floor={(x['floor_ns'] or 0) / 1e3:.4f} us"
                  f"{' (v1 %.4f)' % (x['floor_v1_ns'] / 1e3) if 'floor_v1_ns' in x else ''}"
                  f"{' REPORT-ONLY' if x['report_only'] else ''} | {x['shape']} | {x['side']} | {x['src']}")
    print(f"v2 rows {len(rows)} flagged {sum(bool(x['flags']) for x in rows)}"
          f" re-floored {sum('floor_v1_ns' in x for x in rows)} report_only {sum(x['report_only'] for x in rows)}"
          f" skipped_files {len(skipped)}")
    if a.json:
        Path(a.json).write_text(json.dumps({"version": VERSION, "hw": hw, "rows": rows, "skipped": skipped},
                                           indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
