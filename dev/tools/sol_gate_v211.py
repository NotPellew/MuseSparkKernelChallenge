"""Speed-of-light gate v2.1.1 (four-items item 4 follow-up; supersedes sol_gate_v21.py, whose replay re-derived
nominal floors from the lossy shape text and so lost the load-name resolution: 8 false NO_FLOOR attention rows). v1 = dev/tools/sol_gate.py (md5 0fd19572, unchanged).

Logged reason (2026-10-31): 8 bf16_proj small-batch window-B rows of board1030_r13hybrid (pooler m1/m8/m16,
unpooler m16; 13.44-13.60 us) sat below the v1 floor (14.0-14.1 us, t/floor 0.958). The v1 floor charges each
BF16 weight 2 bytes (reference.py:102-107); that candidate streams them LOSSLESSLY at 12 bits/weight
(cand_r13_hybrid_frozen.py:31-34, 2621-2627). ncu (caches flushed) measured 50.9 MB read for the 67.1 MB raw
pooler weight. Not L2 reuse (flush_mb 512 in the nsys pass, ncu L2 hit 2.1% / 7.5%), not the BW figure
(achievable 4.11 TB/s < the 4.8 TB/s used), not the timed region (nsys span = whole kernel).

v2.1 floors (strict rule unchanged: t < floor -> SUSPECT_FLOOR, speedup > 10x -> SUSPECT_SPEEDUP, NO_FLOOR a flag):
  nominal     v1 floor_ns (TASK.md / reference formula). Used for every row without a verified declaration.
  compressed  declared lossless weights: the bf16 formula with the weight term x min_weight_bits/16 (FP32 layers
              stay nominal). A LOWER bound on bytes for that file (exception lists only add bytes).
  measured    ncu dram read+write bytes for (file md5, shape), H200 only; used when larger than compressed.
  floor = max(compressed, measured) for a verified row. Never a declaration on a label alone:
    * the declared candidate file must exist and hash to the declared md5 (checked on the real file), and
    * the timing row's clean_source directory must carry a stamp.txt naming that md5 (provenance);
    otherwise the row keeps its nominal floor (and its v1 flag, hard).
Registry: dev/tools/sol_gate_v21_registry.json (merges sol_compression.json from the parked alt draft
dev/research/kernellab_solgate_alt_2026-10-31/ and sol_gate_v2_bytes.json).
CLI:  python dev/tools/sol_gate_v211.py replay DIR... [--hw h200|local] [--json OUT]
      python dev/tools/sol_gate_v211.py floor TRACK SHAPE [--file CANDIDATE]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sol_gate as v1  # noqa: E402

VERSION = "2.1.1"
V1_MD5 = "0fd195724df96ee0239632fad70013c2"
REGISTRY = Path(__file__).resolve().parent / "sol_gate_v21_registry.json"

REPO, rc, HW_H200, HW_LOCAL, local_hw = v1.REPO, v1.rc, v1.HW_H200, v1.HW_LOCAL, v1.local_hw
flags_for, enforce, add_cli_args, SuspectNumber, OVERRIDE_FILE = (v1.flags_for, v1.enforce, v1.add_cli_args,
                                                                 v1.SuspectNumber, v1.OVERRIDE_FILE)
problem, floor_ns, _norm, as_case, shape_text = v1.problem, v1.floor_ns, v1._norm, v1.as_case, v1.shape_text


def md5_file(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def registry(path=None) -> dict:
    return _load(str(path or REGISTRY))


@lru_cache(maxsize=None)
def _verified_cached(path: str, md5: str, mtime: float, size: int) -> bool:
    return md5_file(path) == md5


def verified(entry: dict) -> bool:
    """The declared candidate file exists and hashes to the declared md5 (the real file, not its label)."""
    p = REPO / entry["path"]
    if not p.is_file():
        return False
    st = p.stat()
    return _verified_cached(str(p), entry["md5"], st.st_mtime, st.st_size)


def compression_for_file(path, reg: dict | None = None) -> dict | None:
    md5 = md5_file(path)
    for e in (reg or registry())["compression"]:
        if md5 is not None and e["md5"] == md5:
            return e
    return None


def compression_for_label(label: str | None, reg: dict | None = None) -> dict | None:
    for e in (reg or registry())["compression"]:
        if any(lab in str(label or "") for lab in e["labels"]) and verified(e):
            return e
    return None


def provenance_ok(entry: dict, clean_source: str | None) -> bool:
    """The timing file's directory has a stamp.txt naming the declared md5."""
    if not clean_source:
        return False
    p = Path(clean_source)
    p = p if p.is_absolute() else REPO / p
    stamp = p.parent / "stamp.txt"
    return stamp.is_file() and entry["md5"] in stamp.read_text()


def _case(track: str, shape) -> dict:
    c = as_case(shape)
    load, n = c.get("load"), _norm(c)
    if load is not None:
        for sc in problem(track).scored():
            if sc.get("load") == load and all(sc.get(k) == v for k, v in n.items()):
                return _norm(sc)
    return n


def _is_h200(hw: dict) -> bool:
    return hw.get("hbm_bytes_per_s") == HW_H200["hbm_bytes_per_s"] and \
        hw.get("bf16_dense_flops_per_s") == HW_H200["bf16_dense_flops_per_s"]


def compressed_floor_ns(track: str, shape, hw: dict, bits) -> tuple[float | None, str]:
    if track != "bf16":
        return None, f"no compressed-bytes floor formula for track {track}"
    if isinstance(bits, bool) or not isinstance(bits, (int, float)) or not (0 < bits <= 16):
        return None, f"bad min_weight_bits {bits!r} (need 0 < bits <= 16)"
    ref = problem("bf16").ref
    try:
        case = _case(track, shape)
        m, layer = int(case["m"]), case["layer"]
        n, k = ref.out_features(layer, m), ref.LAYERS[layer][1]
    except Exception as e:  # noqa: BLE001
        return None, f"compressed floor failed: {type(e).__name__}: {e}"
    fp32 = layer in ref.FP32_LAYERS
    w_bytes, f = (4, 1.0) if fp32 else (2, bits / 16.0)
    moved = n * k * w_bytes * f + m * k * 2 + m * n * w_bytes
    v = 1e9 * max(moved / hw["hbm_bytes_per_s"], 2.0 * m * n * k / hw["bf16_dense_flops_per_s"])
    return v, (f"reference.py:102 formula, weight term x {f:g} ({'FP32 layer: nominal' if fp32 else f'{bits:g}-bit'}),"
               f" {moved / 1e6:.3f} MB")


def measured_for(track: str, shape, side: str | None, comp: dict, reg: dict | None = None) -> dict | None:
    for e in (reg or registry()).get("measured", []):
        if e["track"] == track and e["cand_md5"] == comp["md5"] and e["side_match"] in str(side or "") \
                and _case(track, shape) == _case(track, e["shape"]) and provenance_ok(comp, e["evidence_file"]):
            return e
    return None


def gate_row(track: str, shape, t_ns, hw: dict, speedup=None, compression: dict | None = None,
             measured: dict | None = None, **extra) -> dict:
    nominal, nsrc = floor_ns(track, shape, hw)
    floor, src, basis = nominal, nsrc, "nominal"
    row = {"track": track, "shape": shape_text(shape), "t_ns": t_ns, "floor_nominal_ns": nominal,
           "floor_nominal_source": nsrc, "sol_gate_version": VERSION}
    if compression is not None:
        bits = compression.get("min_weight_bits")
        if compression.get("track") not in (None, track):
            c, csrc = None, f"declaration is for track {compression.get('track')}, not {track}"
        else:
            c, csrc = compressed_floor_ns(track, shape, hw, bits)
        row["floor_compressed_ns"] = c
        if c is None:
            floor, src, basis = None, csrc, "compressed"
        else:
            floor, basis = c, "compressed"
            src = f"v2.1 declared lossless weights md5 {compression.get('md5')} ({compression.get('citation')}): {csrc}"
            if measured is not None and _is_h200(hw):
                mv = float(measured["dram_read_bytes"]) + float(measured["dram_write_bytes"])
                mfl = max(1e9 * mv / hw["hbm_bytes_per_s"], _flop_ns(track, shape, hw))
                row["floor_measured_ns"] = mfl
                if mfl > floor:
                    floor, basis = mfl, "measured"
                    src = f"v2.1 measured HBM bytes {mv / 1e6:.3f} MB ({measured['evidence']})"
    row.update(floor_ns=floor, floor_source=src, floor_basis=basis,
               t_over_floor=(t_ns / floor) if (t_ns and floor) else None, speedup=speedup,
               flags=flags_for(t_ns, floor, speedup), hw=hw.get("name", "H200 (JUDGE_HW)"), **extra)
    return row


def _flop_ns(track: str, shape, hw: dict) -> float:
    case = _case(track, shape)
    return float(problem(track).ref.speed_of_light_ns(
        **case, hw={"hbm_bytes_per_s": math.inf, "bf16_dense_flops_per_s": hw["bf16_dense_flops_per_s"]}))


def _clean_sources(src: str) -> dict:
    out = {}
    if src.endswith(".csv"):
        with open(src, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("clean_source") and r.get("shape"):
                    out[shape_text(r["shape"])] = r["clean_source"]
    return out


def replay(dirs: list[str], hw: dict, reg: dict | None = None):
    rows, skipped = v1.replay(dirs, hw)
    keep = {"track", "shape", "t_ns", "floor_ns", "floor_source", "t_over_floor", "speedup", "flags", "hw"}
    cs_cache: dict[str, dict] = {}
    out = []
    for r in rows:
        extra = {k: v for k, v in r.items() if k not in keep}
        comp = compression_for_label(r.get("side"), reg)
        meas = None
        if comp is not None and comp.get("track") != r["track"]:
            comp = None
        if comp is None:  # no declaration: the v1 row verbatim (v1 resolved lossy labels on the original text)
            out.append(dict(r, floor_nominal_ns=r["floor_ns"], floor_nominal_source=r["floor_source"],
                            floor_basis="nominal", sol_gate_version=VERSION))
            continue
        if comp is not None:
            if r["src"] not in cs_cache:
                cs_cache[r["src"]] = _clean_sources(r["src"])
            cs = cs_cache[r["src"]].get(r["shape"])
            if provenance_ok(comp, cs):
                extra["clean_source"] = cs
                meas = measured_for(r["track"], r["shape"], r.get("side"), comp, reg)
            else:
                out.append(dict(r, floor_nominal_ns=r["floor_ns"], floor_nominal_source=r["floor_source"],
                                floor_basis="nominal", sol_gate_version=VERSION,
                                v21_note=f"label matches declaration md5 {comp['md5']} but provenance unverified"
                                         f" (clean_source={cs}): nominal floor"))
                continue
        out.append(gate_row(r["track"], r["shape"], r["t_ns"], hw, r["speedup"], compression=comp, measured=meas,
                            **extra))
    return out, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("dirs", nargs="+")
    r.add_argument("--hw", choices=("h200", "local"), default="h200")
    r.add_argument("--json", default=None)
    f = sub.add_parser("floor")
    f.add_argument("track")
    f.add_argument("shape")
    f.add_argument("--file", default=None, help="candidate file; its md5 selects a compression declaration")
    f.add_argument("--hw", choices=("h200", "local"), default="h200")
    a = ap.parse_args(argv)
    hw = HW_H200 if a.hw == "h200" else local_hw()
    if a.cmd == "floor":
        comp = compression_for_file(a.file) if a.file else None
        row = gate_row(a.track, a.shape, None, hw, compression=comp)
        print(f"{a.track} | {a.shape} | floor {row['floor_ns'] / 1e3 if row['floor_ns'] else None} us"
              f" ({row['floor_basis']}) | {row['floor_source']}")
        return 0
    rows, skipped = replay(a.dirs, hw)
    fl = [x for x in rows if x["flags"]]
    for x in fl:
        print(f"FLAG {','.join(x['flags']):<28} {x['track']:<9} t={(x['t_ns'] or 0) / 1e3:.4f} us"
              f" floor={(x['floor_ns'] or 0) / 1e3:.4f} us ({x['floor_basis']}) | {x['shape']} | {x.get('side')} |"
              f" {x.get('src')}")
    basis = {}
    for x in rows:
        basis[x["floor_basis"]] = basis.get(x["floor_basis"], 0) + 1
    print(f"v{VERSION} rows {len(rows)} flagged {len(fl)} basis {basis} skipped_files {len(skipped)}")
    if a.json:
        p = Path(a.json)
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
        p.write_text(json.dumps({"version": VERSION, "hw": hw, "rows": rows, "skipped": skipped}, indent=1,
                                default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
