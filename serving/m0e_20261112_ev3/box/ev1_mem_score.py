#!/usr/bin/env python3
"""ev2 Part 2 score: patched minus stock device memory per phase, against the +2 GB per GPU rule (stdlib only; on the
box after the cleanup, and on the PC). REPORT ONLY: no stage gates on it, and it asserts no compliance.

  python3 -I ev1_mem_score.py --results DIR (--write | --out NEW_DIR)

Reads 50_memory/<arm>/{exitcode, run/mem_<arm>.json} for arm = stock, patched (box/ev1_mem.py's records).

RECORDS: COMPLETE only when every required record is present and consistent (ev2, Sol's ev1 QA B1); anything else is
INCOMPLETE with its reasons, never an exception:
  run       no 50_memory/not_run, no <arm>/skipped, exitcode "0", a JSON object, no error, complete true, the right arm
  identity  rank 0; the device present (name with H200, capability [9, 0], total) and the same in both arms; sglang
            imported from the arm's own tree; the 14 files the patch touches, as the process imported them: the patched
            arm's = manifest/tree_m0e.md5, the stock arm's = 297e54fd's (manifest/base_297e54fd.md5; the 11 added files
            absent); the switch on in the patched arm
  layers    layers planned and loaded 1..60; per_layer one entry per layer in order, each with integer bytes >= 0, the
            hook's peak >= its allocated-after, reserved peak >= allocated peak, held bytes > 0, a boolean outcome; no
            fast layer in the stock arm; fast_layers = the count of fast entries
  bytes     natives_per_layer 60 entries, each >= 905,969,664 B (codes + block scales), summing to natives_bytes, and the
            same in both arms (the same checkpoint slices); layers_bytes_after_P2 = the per-layer held bytes' sum; the
            shared scratch an integer >= 0, 0 in the stock arm, > 0 when a layer is fast
  captures  exactly the pre-registered (phase, T) captures in order (74 prefill sizes, then 20 decode sizes, largest
            first), each with integer allocated <= reserved
  finite    finite.all true, no nonfinite entry, and checked = 2 x 94 + 1 (every eager warm-up, every graph, the eager pass)
  phases    P0 P1 P2 P2e P3 P4, each an object with exactly the recorded keys (a legacy "nvml_max" / "nvml_min" is
            refused), every measure an integer >= 0, allocated <= reserved, allocated <= max_allocated, reserved <=
            max_reserved, max_allocated <= max_reserved, nvml_sampled_min <= nvml_used_now <= nvml_sampled_max, CUDA's
            free <= total <= NVML's device total, CUDA's total the same in every phase
  sampler   source "nvml", interval 0.05 s, no failed sample in any phase, at least one sample in every phase that lasts
            (P1 P2 P3 P4; P0 and P2e are instantaneous); a phase where NVML listed no process is a finding
            (process visibility only matters for seeing a build child, which is NOT COVERED anyway)
  reconciled (ev3, Sol's ev2 re-check B1) every phase's aggregate against the per-item records it summarises, by the
            relations box/ev1_mem.py's order of operations guarantees (nothing is allocated or freed between the reads
            each relation joins); the same rules for both arms:
            P1   allocated >= natives_bytes (live storages are allocations)
            P2   max_allocated = the maximum of the per-layer peak_allocated, max_reserved = the maximum of the per-layer
                 peak_reserved (the producer takes exactly that maximum); allocated = the last layer's allocated_after;
                 the first layer's peak >= P1's allocated and every layer's peak >= the previous layer's allocated_after
                 (each per-layer reset starts at the current allocation); allocated >= layers_bytes_after_P2 + the
                 shared scratch
            P2e  allocated = P2's allocated (empty_cache frees no live tensor); reserved <= P2's reserved; max_allocated
                 = allocated and max_reserved = reserved (reset, then read at once)
            P3   max_allocated / max_reserved >= every capture's allocated / reserved and >= P2e's allocated / reserved;
                 allocated / reserved = the last capture's; the first capture's allocated >= P2e's allocated
            P4   max_allocated >= P3's allocated, max_reserved >= P3's reserved, allocated >= P3's allocated (no live
                 tensor of P3 is freed in P4)
MEASURES (judged ONLY from reconciled records: when RECORDS is INCOMPLETE nothing is WITHIN or OVER, every row and
derived value reads "not judged"; the score reads nothing but the two records, no option or other input can set them):
  torch true peaks  max_allocated / max_reserved per phase (the caching allocator's high-water marks, reset per phase)
                    and allocated / reserved now: delta = patched - stock, WITHIN below LIMIT = 2,000,000,000 B, OVER at
                    or above. They cover torch-managed memory only.
  NVML              used now and the SAMPLED maximum per phase (ev2, B2): reported, never judged; a sampled maximum is no
                    peak and the difference of two bounds nothing
  derived           persistent (layer bytes after P2 + the shared scratch), transient (P2 torch peak - P1 allocated),
                    graphs (P3 reserved - P2e reserved), judged as the torch measures
NOT COVERED (fixed statements, ev2 B2 / B3): non-torch true peaks INCOMPLETE (no conservative bound); the other 7 EP
ranks UNKNOWN; memory outside the MoE experts layers UNKNOWN.
Exit: 0 RECORDS COMPLETE (whatever it found), 3 INCOMPLETE, 2 usage.
"""
import argparse
import json
import sys
from pathlib import Path

PKT = Path(__file__).resolve().parents[1]
LIMIT = 2_000_000_000
ARMS = ("stock", "patched")
PHASES = ("P0", "P1", "P2", "P2e", "P3", "P4")
LASTING = ("P1", "P2", "P3", "P4")
TORCH = ("allocated", "reserved", "max_allocated", "max_reserved")
NVML = ("nvml_used_now", "nvml_sampled_max")
INTS = TORCH + ("nvml_used_now", "nvml_sampled_max", "nvml_sampled_min", "nvml_samples", "nvml_sample_errors",
                "mem_get_info_free", "mem_get_info_total", "alloc_retries", "ooms")
PHASE_KEYS = set(INTS) | {"phase", "utc", "nvml_procs_max"}
LAYERS = list(range(1, 61))
NATIVE_MIN = 905_969_664
PREFILL = sorted((4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320,
                  352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304,
                  2560, 2816, 3072, 3328, 3584, 3840, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192, 8704, 9216,
                  9728, 10240, 10752, 11264, 11776, 12288, 12800, 13312, 13824, 14336, 14848, 15360, 15872, 16384), reverse=True)
DECODE = sorted((8 * b for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32)), reverse=True)
CAPTURES = [["prefill", t] for t in PREFILL] + [["decode", t] for t in DECODE]
FINITE_CHECKS = 2 * len(CAPTURES) + 1
TREE_TAIL = {"stock": "/stock/python/sglang/__init__.py", "patched": "/patched/python/sglang/__init__.py"}
NOT_COVERED = [
    "non-torch true peaks (CUDA contexts, including any build child's; cuBLAS / NCCL workspaces; driver allocations): "
    "INCOMPLETE, no conservative bound; the NVML values are sampled maxima, which an allocation between samples escapes",
    "the other 7 EP ranks: UNKNOWN (not measured; only rank 0's experts were built)",
    "memory outside the MoE experts layers (attention, dense layers, embeddings, the DFlash draft model, communication "
    "buffers, whole-model graphs, the KV pool): UNKNOWN (not measured)"]


def md5_map(path: Path) -> dict:
    return {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in path.read_text().splitlines() if "  " in ln}


def expected_tree(arm: str) -> dict:
    patched = md5_map(PKT / "manifest/tree_m0e.md5")
    if arm == "patched":
        return patched
    base = md5_map(PKT / "manifest/base_297e54fd.md5")
    return {k: base.get(k) for k in patched}


def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def nn(v) -> bool:
    return is_int(v) and v >= 0


def load(results: Path, arm: str, reasons: list):
    d = results / "50_memory" / arm
    if (d / "skipped").exists():
        reasons.append(f"{arm}: skipped (no time left)")
    try:
        if (d / "exitcode").read_text() != "0\n":
            reasons.append(f"{arm}: exit code {(d / 'exitcode').read_text().strip()!r}, not 0")
    except OSError:
        reasons.append(f"{arm}: no exit code")
    try:
        rec = json.loads((d / "run" / f"mem_{arm}.json").read_text())
    except (OSError, ValueError) as exc:
        reasons.append(f"{arm}: no readable record ({type(exc).__name__})")
        return None
    if not isinstance(rec, dict):
        reasons.append(f"{arm}: the record is not an object")
        return None
    return rec


def check_arm(arm: str, r: dict, reasons: list, findings: list = None) -> None:
    R = lambda m: reasons.append(f"{arm}: {m}")  # noqa: E731
    if r.get("error"):
        R(f"crashed: {str(r['error'])[:200]}")
    if r.get("complete") is not True or r.get("stopped") is not None:
        R(f"not complete (stopped: {r.get('stopped')})")
    if r.get("arm") != arm:
        R(f"the record says arm {r.get('arm')!r}")
    if r.get("rank") != 0:
        R("rank is not the pre-registered 0")
    dev = r.get("device")
    if not (isinstance(dev, dict) and "H200" in str(dev.get("name")) and dev.get("capability") == [9, 0] and nn(dev.get("total"))
            and dev.get("total", 0) > 0):
        R(f"device record missing or not an H200 ([9, 0], total): {dev!r}"[:200])
    if not str(r.get("sglang_file", "")).endswith(TREE_TAIL[arm]):
        R(f"sglang imported from {r.get('sglang_file')!r}, not the {arm} tree")
    if r.get("tree_files") != expected_tree(arm):
        R("the 14 patch-touched files as imported are not the expected " + ("v2c" if arm == "patched" else "297e54fd") + " bytes")
    if arm == "patched" and r.get("switch_on") is not True:
        R("SGLANG_ENABLE_MUSE_SPARK_FAST_MOE was not on")
    for k, want in (("layers_planned", LAYERS), ("layers_loaded", LAYERS), ("prefill_tokens", PREFILL), ("decode_tokens", DECODE)):
        if r.get(k) != want:
            R(f"{k} is not the pre-registered value")
    pl = r.get("per_layer")
    pl = pl if isinstance(pl, list) else []
    if [x.get("layer") if isinstance(x, dict) else None for x in pl] != LAYERS:
        R(f"{len(pl)} layers prepared, not layers 1..60 in order")
    held_sum, fast = 0, 0
    for x in pl:
        if not isinstance(x, dict):
            continue
        ok = all(nn(x.get(k)) for k in ("allocated_after", "peak_allocated", "peak_reserved", "held_bytes")) \
            and isinstance(x.get("fast"), bool) and isinstance(x.get("seconds"), (int, float)) and not isinstance(x.get("seconds"), bool) \
            and x.get("seconds") >= 0
        if not ok or x["peak_allocated"] < x["allocated_after"] or x["peak_reserved"] < x["peak_allocated"] or x["held_bytes"] <= 0:
            R(f"per_layer entry for layer {x.get('layer')} is malformed or inconsistent")
            continue
        held_sum += x["held_bytes"]
        fast += x["fast"]
    if arm == "stock" and fast:
        R(f"{fast} fast layers in the stock arm")
    if r.get("fast_layers") != fast:
        R(f"fast_layers {r.get('fast_layers')!r} is not the count of fast entries ({fast})")
    nat = r.get("natives_per_layer")
    if not (isinstance(nat, list) and len(nat) == len(LAYERS) and all(nn(v) and v >= NATIVE_MIN for v in nat)
            and r.get("natives_bytes") == sum(nat)):
        R("natives_per_layer / natives_bytes missing or inconsistent (60 entries, each >= 905,969,664 B, summing to the total)")
    if r.get("layers_bytes_after_P2") != held_sum or not nn(r.get("layers_bytes_after_P2")):
        R(f"layers_bytes_after_P2 {r.get('layers_bytes_after_P2')!r} is not the per-layer held bytes' sum {held_sum}")
    sc = r.get("shared_scratch_bytes")
    if not nn(sc) or (arm == "stock" and sc != 0) or (fast and sc == 0):
        R(f"shared_scratch_bytes {sc!r} inconsistent")
    cap = r.get("captured")
    cap = cap if isinstance(cap, list) else []
    if [[c.get("phase"), c.get("T")] if isinstance(c, dict) else None for c in cap] != CAPTURES:
        R(f"captures are not the pre-registered {len(CAPTURES)} (phase, T) in order ({len(cap)} recorded)")
    elif not all(nn(c.get("allocated")) and nn(c.get("reserved")) and c["allocated"] <= c["reserved"] for c in cap):
        R("a capture entry's bytes are malformed or inconsistent")
    fin = r.get("finite")
    if not (isinstance(fin, dict) and fin.get("all") is True and fin.get("nonfinite") == [] and fin.get("checked") == FINITE_CHECKS):
        R(f"finite record missing or contradictory (want all true, no nonfinite entry, {FINITE_CHECKS} checks): {fin!r}"[:200])
    if r.get("meter_source") != "nvml" or r.get("sampler_interval_s") != 0.05:
        R(f"sampler source {r.get('meter_source')!r} / interval {r.get('sampler_interval_s')!r}: want nvml at 0.05 s")
    phases = r.get("phases")
    phases = phases if isinstance(phases, dict) else {}
    totals = set()
    for ph in PHASES:
        v = phases.get(ph)
        if not isinstance(v, dict):
            R(f"phase {ph} missing or not an object")
            continue
        if set(v) != PHASE_KEYS or v.get("phase") != ph:
            R(f"phase {ph}: keys {sorted(set(v) ^ PHASE_KEYS)[:4]} differ from the recorded set")
            continue
        if not all(nn(v[k]) for k in INTS) or not is_int(v["nvml_procs_max"]):
            R(f"phase {ph}: a measure is not an integer >= 0")
            continue
        if not (v["allocated"] <= v["reserved"] and v["allocated"] <= v["max_allocated"] and v["reserved"] <= v["max_reserved"]
                and v["max_allocated"] <= v["max_reserved"]):
            R(f"phase {ph}: torch measures contradict each other (now > peak or allocated > reserved)")
        if not v["nvml_sampled_min"] <= v["nvml_used_now"] <= v["nvml_sampled_max"]:
            R(f"phase {ph}: NVML now outside its sampled range")
        if not v["mem_get_info_free"] <= v["mem_get_info_total"] or (isinstance(dev, dict) and is_int(dev.get("total"))
                                                                     and v["mem_get_info_total"] > dev["total"]):
            R(f"phase {ph}: CUDA free / total inconsistent (free > total, or total > NVML's device total)")
        totals.add(v["mem_get_info_total"])
        if v["nvml_sample_errors"] or (ph in LASTING and v["nvml_samples"] < 1):
            R(f"phase {ph}: sampler health (failed samples {v['nvml_sample_errors']}, samples {v['nvml_samples']})")
        if v["nvml_procs_max"] < 1 and findings is not None:
            findings.append(f"{arm} {ph}: NVML listed no process ({v['nvml_procs_max']}): a build child's context could not be seen")
    if len(totals) > 1:
        R(f"CUDA's device total changed between phases ({sorted(totals)})")


def reconcile(arm: str, r: dict, reasons: list) -> None:
    """Cross-record relations (ev3). Runs only on records whose single-record checks hold; each failure is a reason."""
    R = lambda m: reasons.append(f"{arm}: reconcile: {m}")  # noqa: E731
    ph, pl, cap = r["phases"], r["per_layer"], r["captured"]
    P1, P2, P2e, P3, P4 = (ph[k] for k in ("P1", "P2", "P2e", "P3", "P4"))
    if P1["allocated"] < r["natives_bytes"]:
        R(f"P1 allocated {P1['allocated']} < the native storages {r['natives_bytes']}")
    if P2["max_allocated"] != max(x["peak_allocated"] for x in pl) or P2["max_reserved"] != max(x["peak_reserved"] for x in pl):
        R(f"P2 peaks {P2['max_allocated']} / {P2['max_reserved']} are not the maximum of the per-layer peaks "
          f"{max(x['peak_allocated'] for x in pl)} / {max(x['peak_reserved'] for x in pl)}")
    if P2["allocated"] != pl[-1]["allocated_after"]:
        R(f"P2 allocated {P2['allocated']} is not the last layer's allocated_after {pl[-1]['allocated_after']}")
    prev = [P1["allocated"]] + [x["allocated_after"] for x in pl[:-1]]
    low = [x["layer"] for x, a in zip(pl, prev) if x["peak_allocated"] < a]
    if low:
        R(f"per-layer peaks below the allocation at that layer's start (layers {low[:5]})")
    if P2["allocated"] < r["layers_bytes_after_P2"] + r["shared_scratch_bytes"]:
        R(f"P2 allocated {P2['allocated']} < the layers' live bytes + the scratch "
          f"{r['layers_bytes_after_P2'] + r['shared_scratch_bytes']}")
    if P2e["allocated"] != P2["allocated"] or P2e["reserved"] > P2["reserved"]:
        R("P2e allocated is not P2's, or P2e reserved exceeds P2's (empty_cache frees no live tensor and grows nothing)")
    if P2e["max_allocated"] != P2e["allocated"] or P2e["max_reserved"] != P2e["reserved"]:
        R("P2e peaks differ from its readings (reset, then read at once)")
    if P3["max_allocated"] < max(c["allocated"] for c in cap) or P3["max_reserved"] < max(c["reserved"] for c in cap):
        R(f"P3 peaks {P3['max_allocated']} / {P3['max_reserved']} below a capture's reading "
          f"{max(c['allocated'] for c in cap)} / {max(c['reserved'] for c in cap)}")
    if P3["max_allocated"] < P2e["allocated"] or P3["max_reserved"] < P2e["reserved"]:
        R("P3 peaks below the allocation at its start (P2e's)")
    if P3["allocated"] != cap[-1]["allocated"] or P3["reserved"] != cap[-1]["reserved"]:
        R("P3 allocated / reserved are not the last capture's readings")
    if cap[0]["allocated"] < P2e["allocated"]:
        R("the first capture's allocation is below P2e's (nothing of P2e's is freed in P3)")
    if P4["max_allocated"] < P3["allocated"] or P4["max_reserved"] < P3["reserved"] or P4["allocated"] < P3["allocated"]:
        R("P4 below P3's allocation or reservation (its peaks start there; no live tensor of P3 is freed in P4)")


def num(rec, ph, m):
    try:
        v = rec["phases"][ph][m]
    except (KeyError, TypeError):
        return None
    return v if is_int(v) else None


def score(results: Path) -> dict:
    reasons, findings = [], []
    if (results / "50_memory" / "not_run").exists():
        reasons.append("the memory part did not run (50_memory/not_run)")
    recs = {a: load(results, a, reasons) for a in ARMS}
    for a in ARMS:
        if recs[a] is not None:
            try:
                n0 = len(reasons)
                check_arm(a, recs[a], reasons, findings)
                if len(reasons) == n0:   # ev3: the cross-record relations, on records whose single-record checks hold
                    reconcile(a, recs[a], reasons)
                else:
                    reasons.append(f"{a}: not reconciled (its records failed the checks above)")
            except Exception as exc:  # noqa: BLE001 - a malformed record is INCOMPLETE, never a crash
                reasons.append(f"{a}: unreadable structure ({type(exc).__name__}: {exc})"[:200])
    s, p = recs["stock"], recs["patched"]
    if s and p:
        if s.get("device") != p.get("device"):
            reasons.append("the arms' device records differ")
        if s.get("natives_per_layer") != p.get("natives_per_layer"):
            reasons.append("the arms' native bytes per layer differ (they load the same slices)")
    table, over = [], []
    for ph in PHASES:
        for m in TORCH + NVML:
            vs = [num(recs[a], ph, m) if recs[a] else None for a in ARMS]
            d = None if None in vs else vs[1] - vs[0]
            table.append({"phase": ph, "measure": m, "kind": "torch true" if m in TORCH else "NVML sampled",
                          "stock": vs[0], "patched": vs[1], "delta": d, "judged": None})
            if s and p and d is None:
                reasons.append(f"{ph}.{m}: missing or not an integer in an arm's record")
    judged = not reasons   # ev3: a verdict only from reconciled, complete records
    for row in table:
        if row["delta"] is None or not judged:
            row["judged"] = "not judged (records INCOMPLETE)" if not judged else None
        elif row["kind"] == "torch true":
            row["judged"] = "WITHIN" if row["delta"] < LIMIT else "OVER"
            if row["judged"] == "OVER":
                over.append(f"{row['phase']}.{row['measure']}")
        else:
            row["judged"] = "SAMPLED (not judged)"
    derived = {}
    if s and p:
        def f_pers(r):
            a, b = r.get("layers_bytes_after_P2"), r.get("shared_scratch_bytes")
            return a + b if is_int(a) and is_int(b) else None

        def f_tr(r):
            a, b = num(r, "P2", "max_allocated"), num(r, "P1", "allocated")
            return None if None in (a, b) else a - b

        def f_gr(r):
            a, b = num(r, "P3", "reserved"), num(r, "P2e", "reserved")
            return None if None in (a, b) else a - b

        for name, f in (("persistent", f_pers), ("transient", f_tr), ("graphs", f_gr)):
            a, b = f(s), f(p)
            d = None if None in (a, b) else b - a
            derived[name] = {"stock": a, "patched": b, "delta": d,
                             "judged": "not judged (records INCOMPLETE)" if (reasons or d is None) else ("WITHIN" if d < LIMIT else "OVER")}
            if derived[name]["judged"] == "OVER":
                over.append(name)
        derived["fast_layers"] = {"patched": p.get("fast_layers"), "ledger": p.get("ledger"), "builds": p.get("builds_loaded")}
    status = "INCOMPLETE" if reasons else "COMPLETE"
    verdict = ("not judged (records INCOMPLETE)" if reasons else (f"OVER +2 GB at {', '.join(over)}" if over else "none OVER +2 GB"))
    head = (f"memory records: {status}; torch true-peak deltas: {verdict}" + "; NVML: sampled maxima only, not judged; non-torch true peaks INCOMPLETE; other ranks "
            "and memory outside the MoE layers UNKNOWN; no compliance claim" + (f"; reasons: {len(reasons)}" if reasons else ""))
    return {"part": "memory", "results": str(results), "status": status, "records": status, "limit_bytes": LIMIT,
            "reasons": reasons, "findings": findings, "over": over, "table": table, "derived": derived, "not_covered": NOT_COVERED,
            "peak_coverage": {"torch": "TRUE PEAKS (reset per phase)" if status == "COMPLETE" else "INCOMPLETE",
                              "non_torch": "INCOMPLETE (no conservative bound)", "nvml": "SAMPLED MAXIMA (not peaks)"},
            "headline": head, "exit": 0 if status == "COMPLETE" else 3}


def gb(v):
    return "" if v is None else f"{v / 1e9:.3f}"


def report_md(rep: dict) -> str:
    out = ["# ev2 Part 2: matched memory accounting (box/ev1_mem_score.py)", "", f"Results: `{rep['results']}`", "",
           f"**{rep['headline']}**", ""] + [f"- {r}" for r in rep["reasons"]]
    out += ["", "| phase | measure | kind | stock GB | patched GB | delta GB | vs +2 GB |", "|---|---|---|---|---|---|---|"]
    out += [f"| {r['phase']} | {r['measure']} | {r['kind']} | {gb(r['stock'])} | {gb(r['patched'])} | {gb(r['delta'])} | {r['judged'] or ''} |"
            for r in rep["table"]]
    out += ["", "| derived (torch) | stock GB | patched GB | delta GB | vs +2 GB |", "|---|---|---|---|---|"]
    out += [f"| {k} | {gb(v.get('stock'))} | {gb(v.get('patched'))} | {gb(v.get('delta'))} | {v.get('judged') or ''} |"
            for k, v in rep["derived"].items() if k in ("persistent", "transient", "graphs")]
    out += ["", "Not covered:"] + [f"- {x}" for x in rep["not_covered"]]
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
    print("EV2 PART 2 (" + rep["headline"] + ")")
    for r in rep["reasons"]:
        print("  " + r)
    for x in rep["not_covered"]:
        print("  NOT COVERED: " + x)
    return rep["exit"]


if __name__ == "__main__":
    sys.exit(main())
