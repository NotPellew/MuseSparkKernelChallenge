#!/usr/bin/env python3
"""ev1 Part 2 score: patched minus stock device memory per phase, against the +2 GB per GPU rule (stdlib only; on the
box after the cleanup, and on the PC).

  python3 -I ev1_mem_score.py --results DIR (--write | --out NEW_DIR)

Reads 50_memory/<arm>/{cap, exitcode, run/mem_<arm>.json} for arm = stock, patched (box/ev1_mem.py's records).
COMPLETE needs, for both arms: the record present and parseable, exitcode 0, "complete": true, no error; the same rank,
layers (1..60, all loaded and prepared), prefill and decode sizes (the pre-registered ones), every output finite; the
stock arm imported sglang from the stock tree and the patched arm from the patched tree with the switch on (its
default); the same device. Otherwise INCOMPLETE with reasons (whatever numbers exist are still tabled, marked).
For each phase P0, P1, P2, P2e, P3, P4 and each measure (torch allocated, reserved, their peaks over the phase; NVML
device used now, its peak over the phase), delta = patched - stock, judged against LIMIT = 2,000,000,000 B (2 GB,
decimal: the smaller reading of the rule's "2 GB"): WITHIN when delta < LIMIT, OVER otherwise. Also derived:
  persistent  layer bytes after P2 (exact storages) + the shared scratch
  transient   P2 peak allocated - P1 allocated (the hooks' extra over the loaded natives)
  graphs      P3 reserved - P2e reserved (the graph pool and capture caches)
Report only: no stage gates on it. Exit: 0 COMPLETE (whatever it found), 3 INCOMPLETE, 2 usage. The headline names
every OVER measure; the KV-sizing argument and the bounds for what one GPU cannot show are in PREREG_ev1.md section 3.
"""
import argparse
import json
import sys
from pathlib import Path

LIMIT = 2_000_000_000
ARMS = ("stock", "patched")
PHASES = ("P0", "P1", "P2", "P2e", "P3", "P4")
MEASURES = ("allocated", "reserved", "max_allocated", "max_reserved", "nvml_used_now", "nvml_max")
LAYERS = list(range(1, 61))
PREFILL = sorted((4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320,
                  352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304,
                  2560, 2816, 3072, 3328, 3584, 3840, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192, 8704, 9216,
                  9728, 10240, 10752, 11264, 11776, 12288, 12800, 13312, 13824, 14336, 14848, 15360, 15872, 16384), reverse=True)
DECODE = sorted((8 * b for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32)), reverse=True)
TREE_TAIL = {"stock": "/stock/python/sglang/__init__.py", "patched": "/patched/python/sglang/__init__.py"}


def load(results: Path, arm: str, reasons: list):
    d = results / "50_memory" / arm
    if (results / "50_memory" / "not_run").exists():
        reasons.append("the memory part did not run (50_memory/not_run)")
        return None
    if (d / "skipped").exists():
        reasons.append(f"{arm}: skipped (no time left)")
    try:
        rc = (d / "exitcode").read_text()
        if rc != "0\n":
            reasons.append(f"{arm}: exit code {rc.strip()!r}, not 0")
    except OSError:
        reasons.append(f"{arm}: no exit code")
    try:
        rec = json.loads((d / "run" / f"mem_{arm}.json").read_text())
        if not isinstance(rec, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as exc:
        reasons.append(f"{arm}: no readable record ({type(exc).__name__})")
        return None
    if rec.get("error"):
        reasons.append(f"{arm}: crashed: {str(rec['error'])[:200]}")
    if rec.get("complete") is not True:
        reasons.append(f"{arm}: not complete (stopped: {rec.get('stopped')})")
    if rec.get("arm") != arm:
        reasons.append(f"{arm}: the record says arm {rec.get('arm')!r}")
    return rec


def num(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def score(results: Path) -> dict:
    reasons = []
    recs = {a: load(results, a, reasons) for a in ARMS}
    s, p = recs["stock"], recs["patched"]
    if s and p:
        for k, want in (("rank", 0), ("layers_planned", LAYERS), ("layers_loaded", LAYERS), ("prefill_tokens", PREFILL),
                        ("decode_tokens", DECODE)):
            for a in ARMS:
                if recs[a].get(k) != want:
                    reasons.append(f"{a}: {k} is not the pre-registered value")
        for a in ARMS:
            pl = recs[a].get("per_layer") or []
            if [x.get("layer") if isinstance(x, dict) else None for x in pl] != LAYERS:
                reasons.append(f"{a}: {len(pl)} layers prepared, not layers 1..60 in order")
            if not (recs[a].get("finite") or {}).get("all"):
                reasons.append(f"{a}: not every output finite ({(recs[a].get('finite') or {}).get('nonfinite')})")
            if not str(recs[a].get("sglang_file", "")).endswith(TREE_TAIL[a]):
                reasons.append(f"{a}: sglang imported from {recs[a].get('sglang_file')!r}, not the {a} tree")
            for ph in PHASES:
                if not isinstance((recs[a].get("phases") or {}).get(ph), dict):
                    reasons.append(f"{a}: phase {ph} missing")
        if p.get("switch_on") is not True:
            reasons.append("patched: SGLANG_ENABLE_MUSE_SPARK_FAST_MOE was not on")
        if (s.get("device") or {}).get("name") != (p.get("device") or {}).get("name"):
            reasons.append("the arms ran on different devices")
    table = []
    over = []
    for ph in PHASES:
        for m in MEASURES:
            vs = [num(((recs[a] or {}).get("phases") or {}).get(ph, {}).get(m)) if recs[a] else None for a in ARMS]
            d = None if None in vs else vs[1] - vs[0]
            j = None if d is None else ("WITHIN" if d < LIMIT else "OVER")
            if j == "OVER":
                over.append(f"{ph}.{m}")
            table.append({"phase": ph, "measure": m, "stock": vs[0], "patched": vs[1], "delta": d, "judged": j})
            if s and p and d is None:
                reasons.append(f"{ph}.{m}: missing or not an integer in an arm's record")
    derived = {}
    if s and p:
        def g(r, *ks):
            v = r
            for k in ks:
                v = v.get(k) if isinstance(v, dict) else None
            return num(v)

        for name, f in (("persistent", lambda r: None if None in (num(r.get("layers_bytes_after_P2")), num(r.get("shared_scratch_bytes")))
                         else r["layers_bytes_after_P2"] + r["shared_scratch_bytes"]),
                        ("transient", lambda r: None if None in (g(r, "phases", "P2", "max_allocated"), g(r, "phases", "P1", "allocated"))
                         else g(r, "phases", "P2", "max_allocated") - g(r, "phases", "P1", "allocated")),
                        ("graphs", lambda r: None if None in (g(r, "phases", "P3", "reserved"), g(r, "phases", "P2e", "reserved"))
                         else g(r, "phases", "P3", "reserved") - g(r, "phases", "P2e", "reserved"))):
            a, b = f(s), f(p)
            d = None if None in (a, b) else b - a
            derived[name] = {"stock": a, "patched": b, "delta": d, "judged": None if d is None else ("WITHIN" if d < LIMIT else "OVER")}
            if derived[name]["judged"] == "OVER":
                over.append(name)
        derived["fast_layers"] = {"patched": p.get("fast_layers"), "ledger": p.get("ledger"), "builds": p.get("builds_loaded")}
        derived["natives_bytes"] = {"stock": s.get("natives_bytes"), "patched": p.get("natives_bytes")}
    status = "INCOMPLETE" if reasons else "COMPLETE"
    head = (f"memory: {status}; " + (f"OVER +2 GB at {', '.join(over)}" if over else "every measured delta under +2 GB")
            + (f"; reasons: {len(reasons)}" if reasons else ""))
    return {"part": "memory", "results": str(results), "status": status, "limit_bytes": LIMIT, "reasons": reasons,
            "over": over, "table": table, "derived": derived, "headline": head, "exit": 0 if status == "COMPLETE" else 3}


def gb(v):
    return "" if v is None else f"{v / 1e9:.3f}"


def report_md(rep: dict) -> str:
    out = ["# ev1 Part 2: matched memory accounting (box/ev1_mem_score.py)", "", f"Results: `{rep['results']}`", "",
           f"**{rep['headline']}**", ""] + [f"- {r}" for r in rep["reasons"]]
    out += ["", "| phase | measure | stock GB | patched GB | delta GB | vs +2 GB |", "|---|---|---|---|---|---|"]
    out += [f"| {r['phase']} | {r['measure']} | {gb(r['stock'])} | {gb(r['patched'])} | {gb(r['delta'])} | {r['judged'] or ''} |"
            for r in rep["table"]]
    out += ["", "| derived | stock GB | patched GB | delta GB | vs +2 GB |", "|---|---|---|---|---|"]
    out += [f"| {k} | {gb(v.get('stock'))} | {gb(v.get('patched'))} | {gb(v.get('delta'))} | {v.get('judged') or ''} |"
            for k, v in rep["derived"].items() if k in ("persistent", "transient", "graphs")]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = a.results.resolve()
    if not res.is_dir():
        print("usage: --results must be a directory", file=sys.stderr)
        return 2
    out = res
    if a.out is not None:
        out = a.out.resolve()
        if out == res or res in out.parents or (out.exists() and any(out.iterdir())):
            print("usage: --out must be a new or empty directory outside the results", file=sys.stderr)
            return 2
    rep = score(res)
    out.mkdir(parents=True, exist_ok=True)
    (out / "memory_score.json").write_text(json.dumps(rep, indent=1) + "\n")
    (out / "MEMORY.md").write_text(report_md(rep))
    print("EV1 PART 2 (" + rep["headline"] + ")")
    for r in rep["reasons"]:
        print("  " + r)
    return rep["exit"]


if __name__ == "__main__":
    sys.exit(main())
