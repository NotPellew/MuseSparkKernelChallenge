#!/usr/bin/env python3
# RESHAPE-V2/V3 CPU-TEST COPY (V3: the restored 32-row self-test calls): adapted to the one-build patch only in what tests/dryrun_probe_cpu.py and
# tests/schema_vs_dryrun.py execute (marked RESHAPE-V2). The box stages (warm, Part A, Part B, final) are NOT
# adapted; a box job must follow ../BOXJOB_HANDOFF.md instead of running this file.
"""Mechanical, fail-closed scorer for the M0e v2 box plan (PREREG_m0e.md section 4). Standard library only.

  python3 -I m0e_score.py warm   --results DIR   the warm-up gate (0 clean, 3 otherwise); run before Part A
  python3 -I m0e_score.py part-a --results DIR   derive and freeze the small-build bounds -> 10_part_a/small_bounds.json
  python3 -I m0e_score.py final  --results DIR   the verdict -> SUMMARY.md, summary.json

Every expectation is recomputed here from sealed constants; no producer conclusion (such as a path "ok") is trusted.
v7 (Yannic 2026-11-08, decision B): every record the verdict reads is checked ONCE at load against its producer's strict
schema (box/strict_schema.py; the schemas below); a violation takes the category the rule text gives it, and the rejected
unit is withheld from every decision.
Exit codes: 0 PASS (smoke), 1 FAIL, 3 INCOMPLETE, 4 FETCH FAILED CLOSED, 5 NOT SEPARABLE (small build), 7 INVALID.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAN = HERE.parent / "manifest"
EXPECTED_PATCH_MD5 = "8c6df265b37694a37d33a1cb352248d0"  # V2F: CUDA text unchanged, new Triton decoder and GEMMs (was 79ee7d9d, v2 b581a51e, v2b 5714677b, v2c 75f5bab8, v2d 11cb23e8, v2e eaeb7407; CUDA text unchanged)
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"  # RESHAPE-V3: v2 plus two comment lines
CUDA_SHA1_TAG = "738f2613"  # RESHAPE-V3  # sha1(CUDA text)[:8], part of every extension name (tests/out/device_code_proof.json)
R = 4.0
MAIN_BOUNDS = (0.130, 2.70e-3)
MIXED_BOUND = 2.0**-4
REQUIRED = {"Q-expert": "bias", "K-expert": "bias", "K-expert-neg": "bias", "K-scale16": "excess", "O-group16": "excess"}
MUTANTS = ("drop_second_route", "weight_pairing", "expert_swap")
NATIVES = {"gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale"}
BUFFERS = sorted(f"_fast_moe_{n}" for n in ("w13_bank", "w2_bank", "w13_global_scale", "w2_global_scale", "norm_weight"))
HOOK_WIDTHS = [1, 8, 33, 400]
SEQUENCE = [["main", 32]] * 32 + [["main", 384], ["main", 384], ["main", 256]]  # RESHAPE-V3: 32-row calls, then one call
MAIN_DEFINES = []  # RESHAPE: the constant defines are fixed in the source now
FAMILIES = {"LUT": [], "PRMT": ["-DWGS_PRMT_SCALES=1"], "SC6": ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"]}
CODES = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "FETCH FAILED CLOSED": 4, "NOT SEPARABLE": 5, "INVALID": 7}
ORDER = ("FETCH FAILED CLOSED", "INCOMPLETE", "INVALID", "NOT SEPARABLE", "FAIL", "PASS")
# v4: the only rejections selftest.mixed_statistic can raise (patch.diff), as m0e_probe.py records them (prefix + message)
WITNESSES = frozenset("AdmissionRejected: mixed routes: " + m for m in (
    "nonfinite kernel output or reference", "a row without a local route is not exactly zero", "nonfinite statistic"))
_spec = importlib.util.spec_from_file_location("m0e_strict_schema", HERE / "strict_schema.py")  # pinned beside this file
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)
REJ = SC.REJ
INC, INV, FAILC = SC.INCOMPLETE, SC.INVALID, SC.FAIL


def finite(*v) -> bool:
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)


# --------------------------------------------------------------------------------- v7 schemas (from the producers)
# v7 (Yannic, 2026-11-08, decision B): every record the verdict reads is checked ONCE at load (box/strict_schema.py) against
# its producer's schema: box/m0e_probe.py (stage and item records), the pinned hfrange.py (fetch_state.json) and rp_lib.sh
# (cleanup_receipt.json). A violation carries the category the rule text gives (v2 PREREG section 4, v4-v6 section 5):
# INCOMPLETE by default (a missing or malformed record, memory, phases, clean inventory, admission, stage record);
# INVALID for path records, defect records, mixed-mutant records, impossible (negative) norms, the warm-up thresholds and
# Part B's bounds and hash; FAIL for the hook record (the hook check). The rejected unit is withheld: decisions skip REJ.
def _f(**kw):
    return SC.Float(**kw)


def memory_schema():
    """item_meter (m0e_probe.py:175-177): three torch byte counts, ints >= 0."""
    return SC.Obj(req={k: SC.Int(lo=0) for k in ("max_allocated", "max_reserved", "allocated_end")}, cat=INC, unit=True)


def phases_schema(inverse: int, reference: int):
    """item_meter: the timed verify_banks (inverse_s) and selftest._reference (reference_s) calls, round(seconds, 4) >= 0.
    A minimum of 1 only where the producer certainly made the call: admission (fast) runs verify_banks and the self-test's
    _reference; Part A runs no admission but calls _reference itself (m0e_probe.py:465); a refused admission may stop first."""
    return SC.Obj(req={"inverse_s": SC.List(_f(lo=0.0), min_n=inverse), "reference_s": SC.List(_f(lo=0.0), min_n=reference)},
                  cat=INC, unit=True)


def path_schema():
    """path_record (m0e_probe.py:227-228): defines (lists of str), the two loaded library names, the exact launch sequence
    [build, tokens], the assembled CUDA's sha256. Any malformed path record is a failed path check: INVALID."""
    # RESHAPE-V2: one build: one define list (it may be empty: the LUT build has no -D flag) and one name
    return SC.Obj(req={"defines": SC.List(SC.List(SC.Str(nonempty=True)), n=1), "names": SC.List(SC.Str(nonempty=True), n=1),
                       "sequence": SC.List(SC.Tuple(SC.Str(choices={"main"}), SC.Int(lo=1)), min_n=1),
                       "cuda_sha256": SC.Str(pattern=SC.SHA256_RE, desc="a 64-hex sha256")}, cat=INV, unit=True)


def clean_schema():
    """block_rec (m0e_probe.py:232-234) per build: 32 float bias and 32 float excess. A missing build or a wrong count is an
    incomplete inventory; a non-float statistic or a negative excess (a norm: selftest.block_stats) is INVALID. NaN parses
    and is left to the nonfinite rule (INVALID)."""
    blk = SC.Obj(req={"bias": SC.List(_f(finite=False, cat=INV), n=32), "excess": SC.List(_f(finite=False, lo=0.0, cat=INV), n=32)})
    return SC.Obj(req={"t32": blk, "main": blk}, cat=INC, unit=True)  # RESHAPE-V3: both iso1024 runs, one build


def defects_schema(builds: tuple):
    """plant (m0e_probe.py:252-275): one record per required defect and build, each with both statistics, its achieved
    dose (gate_lib.dose: steps, rel, moved) and its defect's own fields. Malformed records, unplanned or duplicate ones and
    a wrong statistic assignment are INVALID; a required (defect, build) without a record is INCOMPLETE."""
    # gate_lib.dose: steps = mean |grid move|, rel = a norm ratio, moved = a share: finite and >= 0 for finite outputs (a
    # nonfinite output already makes the defect's statistics nonfinite, INVALID too). Positions: m0e_probe.py:39 (EXPERT_P 5,
    # ROW_P 7), :262 (16 k-blocks of one channel, each doubled or halved: gate_lib.scale_bytes_defect), :271-272.
    dose = SC.Obj(req={k: _f(lo=0.0) for k in ("steps", "rel", "moved")})
    sc16 = SC.Check(SC.Obj(req={"expert": SC.Const(5), "channel": SC.Int(lo=0, hi=4095), "kblocks": SC.Const(16),
                                "doubled": SC.Int(lo=0), "halved": SC.Int(lo=0)}),
                    lambda v: None if v["doubled"] + v["halved"] == 16 else "doubled + halved != 16")
    extra = {"Q-expert": {"share": SC.Const(0.465)}, "K-expert": {"factor": SC.Const(1.0 + 3.8e-3)},
             "K-expert-neg": {"factor": SC.Const(1.0 - 3.8e-3)}, "K-scale16": {"scale_change": sc16, "same_build": SC.Bool()},
             "O-group16": {"group_start": SC.Check(SC.Int(lo=0, hi=4080), lambda v: None if v % 16 == 0 else "not a multiple of 16"),
                           "row": SC.Const(32 * 5 + 7)}}

    def one(name):
        return SC.Obj(req={"defect": SC.Const(name), "build": SC.Str(choices=set(builds)), "stat": SC.Str(choices={"bias", "excess"}),
                           "bias": _f(finite=False), "excess": _f(finite=False, lo=0.0), "dose": dose, **extra[name]})

    rec = SC.Switch(lambda v: one(v["defect"]) if type(v.get("defect")) is str and v["defect"] in REQUIRED else
                    SC.Obj(req={"defect": SC.Str(choices=set(REQUIRED), name="planned defect")}))

    def inventory(v, _viol):
        if type(v) is not list:
            return None
        keys = [(x["defect"], x["build"]) for x in v
                if type(x) is dict and type(x.get("defect")) is str and type(x.get("build")) is str]
        out = [(INV, f"duplicate defect record {k}") for k in sorted(set(k for k in keys if keys.count(k) > 1), key=str)]
        out += [(INV, f"{name} records statistic {x.get('stat')}, the plan assigns {stat}") for x in v if type(x) is dict
                for name, stat in REQUIRED.items() if x.get("defect") == name and x.get("stat") != stat]
        out += [(INC, f"required defect {name} on the {b} build missing") for name in REQUIRED for b in builds
                if (name, b) not in keys]
        return out
    inventory.sees_violations = True
    return SC.Check(SC.List(rec), inventory, cat=INV, unit=True, name="defects")


def mixed_schema():
    """mixed_rec (m0e_probe.py:302-309): the clean statistic (finite: a nonfinite one raises before the record exists),
    the module's bound, each mutant's value (a float, or null with a witness string). A missing clean statistic is
    INCOMPLETE; a missing or malformed mutant value or witness is INVALID ('a mutant without value or witness')."""
    return SC.Obj(req={"clean": _f(cat=INC), "bound": _f(gt=0.0, cat=INC),
                       **{m: SC.OneOf(_f(finite=False), SC.Null(), cat=INV) for m in MUTANTS}},
                  opt={m + "_witness": SC.Str(cat=INV) for m in MUTANTS}, cat=INV, unit=True)


def hook_schema():
    """hook_rec (m0e_probe.py:332-343). Any malformed hook record fails the hook check: FAIL (v6 rule text)."""
    return SC.Obj(req={"fast": SC.Bool(), "natives_freed": SC.List(SC.Str()), "buffers": SC.List(SC.Str()),
                       "update_refusal": SC.OneOf(SC.Str(), SC.Null()),
                       "forwards": SC.List(SC.Obj(req={"T": SC.Int(lo=1), "finite": SC.Bool(), "equal_to_runner": SC.Bool()}))},
                  cat=FAILC, unit=True)


def admission_schema():
    """admit (m0e_probe.py:348-356): {outcome: 'fast' | 'stock' | 'integrity: ...', seconds, the last four log lines}."""
    return SC.Obj(req={"outcome": SC.Str(nonempty=True), "seconds": _f(lo=0.0), "log": SC.List(SC.Str(), max_n=4)},
                  cat=INC, unit=True)


def item_schema(part: str):
    """run_items (m0e_probe.py:441-447) around part_a_item / part_b_item. A Part B item whose admission did not take the
    fast path carries only its admission, meter and envelope (part_b_item returns early)."""
    env = {"item": SC.Str(nonempty=True), "part": SC.Const(part), "seconds": _f(lo=0.0), "utc": SC.Utc(), "memory": memory_schema()}
    builds = ("small",) if part == "A" else ("main", "small")
    full = {"build": SC.Str(choices={"SC6", "PRMT", "LUT"}), "path": path_schema(), "clean": clean_schema(),
            "defects": defects_schema(builds)}
    if part == "A":
        return SC.Obj(req={**env, **full, "phases": phases_schema(0, 1)}, missing={"defects": INC})
    fast = SC.Obj(req={**env, **full, "phases": phases_schema(1, 1), "admission": admission_schema(), "mixed": mixed_schema()},
                  opt={"hook": hook_schema()}, missing={"defects": INC, "mixed": INC})
    stock = SC.Obj(req={**env, "phases": phases_schema(0, 0), "admission": admission_schema()})
    return SC.Switch(lambda v: fast if type(v.get("admission")) is dict and v["admission"].get("outcome") == "fast" else stock)


def stage_schema(stage: str):
    """main / stage_* / run_items (m0e_probe.py:371-417, 420-456, 494-536). DONE records carry every key; a CRASH record
    carries error and traceback beside whatever the stage had set (any value: a crashed stage is INCOMPLETE anyway). A
    record without a verdict (the process was killed between items) is rejected whole."""
    env = {"stage": SC.Const(stage), "started_utc": SC.Utc(), "ended_utc": SC.Utc(),
           "server": SC.Obj(req={"enable_two_batch_overlap": SC.Any(), "enable_single_batch_overlap": SC.Any(),
                                 "enable_pdmux": SC.Any(), "published": SC.Str(nonempty=True),
                                 "moe_runner_backend": SC.Str(nonempty=True)})}   # rp.publish_judge() (realprobe.py:166-167)
    if stage == "warm":
        bnd = SC.Obj(req={"small": SC.OneOf(SC.Null(), SC.List(_f(finite=False), n=2)), "main": SC.List(_f(finite=False), n=2),
                          "mixed": _f(finite=False)}, cat=INV, unit=True)
        thr_fast = SC.Obj(req={"bounds_used": SC.Str(nonempty=True), "memory": memory_schema(), "phases": phases_schema(1, 1),
                               "admission": admission_schema(), "path": path_schema(), "clean": clean_schema(),
                               "hook": hook_schema()}, unit=True)
        thr_stock = SC.Obj(req={"bounds_used": SC.Str(nonempty=True), "memory": memory_schema(), "phases": phases_schema(0, 0),
                                "admission": admission_schema()}, unit=True)
        body = {"built": SC.List(_f(lo=0.0), n=2, unit=True), "bounds_before": bnd, "bounds_after": bnd,
                "bounds_restored": SC.Bool(cat=INV, unit=True), "seconds": _f(lo=0.0),
                "throwaway": SC.Switch(lambda v: thr_fast if type(v.get("admission")) is dict
                                       and v["admission"].get("outcome") == "fast" else thr_stock, unit=True)}
    else:
        failed = SC.Obj(req={"item": SC.Str(nonempty=True), "why": SC.Str()}, opt={"traceback": SC.Str()})
        body = {"items_planned": SC.List(SC.Str(nonempty=True), unit=True), "items_done": SC.List(SC.Str(nonempty=True), unit=True),
                "items_failed": SC.List(failed, unit=True), "started_epoch": _f(lo=0.0)}
        if stage == "part_b":
            body.update(small_bounds=SC.List(_f(finite=False), n=2, cat=INV, unit=True),
                        bounds_sha256=SC.Str(pattern=SC.SHA256_RE, desc="a 64-hex sha256", cat=INV, unit=True))
    done = SC.Obj(req={**env, **body, "verdict": SC.Const("DONE")})
    crash = SC.Obj(req={"stage": SC.Const(stage), "started_utc": SC.Utc(), "ended_utc": SC.Utc(), "verdict": SC.Const("CRASH"),
                        "error": SC.Str(), "traceback": SC.Str()}, opt={k: SC.Any() for k in list(env) + list(body)})
    return SC.Switch(lambda v: done if v.get("verdict") == "DONE" else crash)


def fetch_state_schema():
    """The pinned fetcher's state (serving/m0_20261104_realprobe/box/hfrange.py:425-441, md5 d6706adb), as its real records
    of 2026-11-04 have it (h200/results/gate_20261104T190317Z/raw_results/fetch/fetch_state.json). The plan-derived values
    (items_total, cap_bytes, mirror, the per-group items and bytes) are recomputed from this packet's sealed fetch plan and
    run_m0e.sh's --cap-bytes 25000000000."""
    plan = json.loads((MAN / "fetch_plan.json").read_text())
    n = SC.Int(lo=0)
    groups = {}
    for it in plan["items"]:
        g = groups.setdefault(it["group"], [0, 0])
        g[0] += 1
        g[1] += it["end"] - it["start"]
    grp = {g: SC.Obj(req={"items": SC.Const(c), "done": SC.Int(lo=0, hi=c), "bytes_planned": SC.Const(b),
                          "bytes_done": SC.Int(lo=0, hi=b)}) for g, (c, b) in groups.items()}
    kinds = {"missing_content_address", "pin_mismatch", "budget", "fatal_http", "retries"}   # hfrange.py:561-562

    def consistent(v):
        # hfrange.py:560-569: "complete" only when every planned item is done and no abort is set; "aborted" only with one
        if v["status"] == "complete" and not (v["items_done"] == len(plan["items"]) and v["abort"] is None and all(
                g["done"] == g["items"] and g["bytes_done"] == g["bytes_planned"] for g in v["groups"].values())):
            return "status complete, but not every planned item and byte is done (or an abort is set)"
        if v["status"] == "aborted" and v["abort"] is None:
            return "status aborted without its abort record"
        return None
    return SC.Check(SC.Obj(req={"status": SC.Str(choices={"running", "complete", "refused", "aborted", "stopped"}),
                                "started_utc": SC.Utc(), "updated_utc": SC.Utc(), "elapsed_s": _f(lo=0.0),
                                "cap_bytes": SC.Const(25000000000), "bytes_used": n, "bytes_reserved": n, "mb_per_s": _f(lo=0.0),
                                "items_total": SC.Const(len(plan["items"])), "items_done": SC.Int(lo=0, hi=len(plan["items"])),
                                "items_failed": SC.List(SC.Str(nonempty=True)), "groups": SC.Obj(req=grp),
                                "client": SC.Obj(req={k: n for k in ("resolves", "gets", "resets", "http_errors")}),
                                "abort": SC.OneOf(SC.Null(), SC.Obj(req={"kind": SC.Str(choices=kinds), "error": SC.Str(),
                                                                         "utc": SC.Utc()})),
                                "mirror": SC.Const(plan["mirror"]), "deadline_epoch": _f(lo=0.0)}), consistent)


def cleanup_schema():
    """rp_verify_cleanup (serving/m0_20261104_realprobe/box/rp_lib.sh:99-119, md5 229f9acb)."""
    return SC.Obj(req={"verified": SC.Bool(), "by": SC.Str(choices={"launcher", "watchdog"}),
                       "container": SC.Str(pattern=r"m0e(2b)?_\d+_\d+", desc="the launcher's container name (run_m0e.sh)"),
                       "container_absent": SC.OneOf(SC.Bool(), SC.Null()),
                       "scratch": SC.Str(pattern=r"/var/tmp/m0e_weights_[A-Za-z0-9]+", desc="the launcher's weight scratch"),
                       "scratch_absent": SC.OneOf(SC.Bool(), SC.Const("kept (--keep-scratch)")), "checked_utc": SC.Utc()})


def load(p: Path, schema, label: str, sink):
    """ONE strict load. None if absent; REJ if unreadable / not strict JSON / rejected at its root; else the record with
    every rejected unit replaced by REJ. sink(category, message) receives every violation."""
    status, v, why = SC.load_json(p)
    if status == "missing":
        return None
    if status != "ok":
        sink(INC, f"{label}: unreadable or not strict JSON ({why})")
        return REJ
    bad = schema.validate(v)
    for c, path, msg, _ in bad:
        sink(c, f"{label}: {path}: {msg}" if path else f"{label}: {msg}")
    return SC.apply_units(v, bad)


def sinks(inc: list, inv: list, fail: list):
    return lambda c, m: {INC: inc, INV: inv, FAILC: fail}[c].append(m)


# ------------------------------------------------------------------------------------- expectations
def expected_builds(family: str) -> tuple:
    main = MAIN_DEFINES + FAMILIES[family]  # RESHAPE-V2: one build
    return (main,)


def expected_name(defines: list) -> str:
    d = list(defines)  # RESHAPE: no DQ7 define
    tag = "_".join(x.replace("=", "").replace("-D", "").lower() for x in d) or "main"
    if len(tag) > 100:
        tag = "h" + hashlib.sha1(tag.encode()).hexdigest()[:16]
    return f"sgl_muse_wgs_moe_{CUDA_SHA1_TAG}_{tag}_sm90a"


def path_problems(path) -> list:
    """Recompute the path expectation from the recorded defines alone; [] if the record matches exactly. A rejected
    record (REJ) was already reported by its schema."""
    if path is REJ:
        return []
    if not isinstance(path, dict):
        return ["no path record"]
    fam = next((f for f in FAMILIES if [list(x) for x in expected_builds(f)] == path["defines"]), None)
    out = []
    if fam is None:
        out.append(f"defines {path['defines']} are none of the expected scale families")
    elif path["names"] != [expected_name(d) for d in expected_builds(fam)]:
        out.append(f"library names {path['names']} differ from the expected {fam} builds")
    if path["sequence"] != SEQUENCE:
        out.append(f"launch sequence {str(path['sequence'])[:120]} != production order (32 x main 32, then main 384/384/256)")  # RESHAPE-V3
    if path["cuda_sha256"] != CUDA_SHA256:
        out.append(f"assembled CUDA {path['cuda_sha256']} is not M0d's")
    return out


def clean_problems(clean, bounds: dict) -> tuple:
    """(incomplete, invalid, fail) lists for a validated clean inventory (clean_schema: both builds, 32 floats each, no
    negative excess): nonfinite statistics and, where a bound is given, blocks outside it."""
    inc, inv, fail = [], [], []
    if clean is REJ:
        return inc, inv, fail
    if not isinstance(clean, dict):
        return ["clean inventory missing"], inv, fail
    for b in ("small", "main"):
        blk = clean[b]
        if not finite(*blk["bias"], *blk["excess"]):
            inv.append(f"clean {b} statistic not finite")
            continue
        if min(blk["excess"]) < 0:  # v4: excess is a norm (selftest.block_stats); a negative one is an impossible record
            inv.append(f"clean {b} excess {min(blk['excess'])} is negative (impossible: excess is a norm)")
            continue
        if bounds.get(b) is not None:
            bb, be = bounds[b]
            out = [i for i in range(32) if not (abs(blk["bias"][i]) < bb and blk["excess"][i] < be)]
            if out:
                fail.append(f"clean {b} blocks {out[:4]} outside the bounds on an admitted item")
    return inc, inv, fail


def hook_problems(h) -> list:
    if h is REJ:
        return []
    if not isinstance(h, dict):
        return ["no hook record"]
    out = []
    if h["fast"] is not True:
        out.append("the real hook did not take the fast path")
    nf = h["natives_freed"]
    if set(nf) != NATIVES or len(nf) != 4:
        out.append(f"natives freed {nf} != the four checkpoint tensors")
    if h["buffers"] != BUFFERS:
        out.append(f"buffers {h['buffers']} != {BUFFERS}")
    ur = h["update_refusal"]
    if ur is None or "Online weight updates are not supported" not in ur:
        out.append("no rank-uniform update refusal on the hooked layer")
    fw = h["forwards"]
    if [f["T"] for f in fw] != HOOK_WIDTHS or not all(f["finite"] is True and f["equal_to_runner"] is True for f in fw):
        out.append(f"forwards {fw} != finite, runner-equal at T = {HOOK_WIDTHS}")
    return out


def memory_problems(rec) -> list:
    """The schema validated both records' types and domains; here only their presence (missing = INCOMPLETE)."""
    out = []
    if rec.get("memory") is None:
        out.append("no torch memory record")
    if rec.get("phases") is None:
        out.append("no phase-time record")
    return out


def defect_problems(defects, builds: tuple) -> tuple:
    """(incomplete, invalid, rows) for a validated defects list (defects_schema already checked the inventory: every
    required (defect, build) exactly once, none unplanned, each with its planned statistic)."""
    inc, inv, rows = [], [], []
    if defects is REJ:
        return inc, inv, rows
    if not isinstance(defects, list):
        return [f"required defect {n} on the {b} build missing" for n in REQUIRED for b in builds], inv, rows
    seen = {(d["defect"], d["build"]): d for d in defects}
    for name, stat in REQUIRED.items():
        for b in builds:
            d = seen[(name, b)]
            if not dose_ok(d):
                inv.append(f"{name} ({b}) dose invalid: {d['dose']} same_build={d.get('same_build')}")
            if not finite(d[stat]):
                inv.append(f"{name} ({b}) statistic {stat} is not finite")
            other = "excess" if stat == "bias" else "bias"
            if not finite(d[other]):  # v4: the probe records both statistics of every defect (m0e_probe.py:254)
                inv.append(f"{name} ({b}) unselected statistic {other} = {d[other]} is missing or not finite")
            if finite(d["excess"]) and d["excess"] < 0:  # v4: a norm (selftest.block_stats)
                inv.append(f"{name} ({b}) excess {d['excess']} is negative (impossible: excess is a norm)")
            rows.append({"defect": name, "build": b, "stat": stat, "value": d[stat]})
    return inc, inv, rows


def dose_ok(d: dict) -> bool:
    dose = d["dose"]
    if d["defect"] == "Q-expert":
        return finite(dose["steps"]) and 0.8 * 0.465 <= dose["steps"] <= 1.25 * 0.465
    if d["defect"] == "K-scale16" and d["same_build"] is not True:
        return False
    return finite(dose["rel"]) and dose["rel"] > 0


# ------------------------------------------------------------------------------------------- stages
def load_stage(results: Path, d: str, stage: str, inc: list, inv: list, fail: list):
    """The validated DONE stage record, or None (a skip, a missing / rejected record or a CRASH: all INCOMPLETE)."""
    if (results / d / "skipped").exists():
        inc.append(f"{d}: skipped ({(results / d / 'skipped').read_text().strip()[:120]})")
        return None
    rc = (results / d / "exitcode").read_text().strip() if (results / d / "exitcode").exists() else "missing"
    if rc != "0":
        inc.append(f"{d}: stage exit code {rc}")
    st = load(results / d / "run" / f"stage_{stage}.json", stage_schema(stage), f"{d}/stage_{stage}.json", sinks(inc, inv, fail))
    if st is None:
        inc.append(f"{d}: no stage record")
        return None
    if st is REJ:
        return None
    if st["verdict"] != "DONE":
        inc.append(f"{d}: stage verdict {st['verdict']} ({str(st['error'])[:160]})")
        return None
    return st


def warm(results: Path) -> tuple:
    """(incomplete, invalid, fail) for the warm-up; any finding means no clean warm-up."""
    inc, inv, fail = [], [], []
    st = load_stage(results, "01_warm", "warm", inc, inv, fail)
    if st is None:
        return inc, inv, fail
    # v6 sweep, v7 schema: `built` is the list of the two builds' seconds (m0e_probe.py:385), validated at load
    sealed = {"small": None, "main": list(MAIN_BOUNDS), "mixed": MIXED_BOUND}
    if st["bounds_before"] is not REJ and st["bounds_after"] is not REJ and st["bounds_restored"] is not REJ:
        if not (SC.same(st["bounds_before"], sealed) and SC.same(st["bounds_after"], sealed) and st["bounds_restored"] is True):
            inv.append(f"warm-up gate thresholds before {st['bounds_before']} / after {st['bounds_after']} are not the sealed "
                       f"{sealed} (small None, i.e. uncalibrated)")
    t = st["throwaway"]
    if t is REJ:
        return inc, inv, fail
    adm = t["admission"]
    if adm is REJ:
        return inc, inv, fail
    if adm["outcome"] != "fast":
        inc.append(f"warm-up admission {adm['outcome']} (want fast with warm-up-only bounds)")
        return inc, inv, fail
    inv += [f"warm-up: {p}" for p in path_problems(t["path"])]
    i, v, _ = clean_problems(t["clean"], {})
    inc += [f"warm-up: {p}" for p in i]
    inv += [f"warm-up: {p}" for p in v]
    fail += [f"warm-up hook: {p}" for p in hook_problems(t["hook"])]
    return inc, inv, fail


def load_items(results: Path, part: str, inc: list, inv: list, fail: list):
    """(planned, {tag: validated record}, stage record). A rejected item record is reported (its violations) and kept
    out of every decision, but it is not 'missing'."""
    planned = [it["tag"] for it in json.loads((MAN / "items.json").read_text())["items"] if it["part"] == part]
    d = "10_part_a" if part == "A" else "20_part_b"
    st = load_stage(results, d, "part_a" if part == "A" else "part_b", inc, inv, fail)
    if st is None:
        return planned, {}, None
    done = st["items_done"]
    if done is REJ or st["items_failed"] is REJ or st["items_planned"] is REJ:
        return planned, {}, st
    if st["items_planned"] != planned:
        inc.append(f"part {part}: the probe planned {st['items_planned']}, the sealed plan is {planned}")
    if len(done) != len(set(done)):
        inc.append(f"part {part}: duplicate items {sorted({t for t in done if done.count(t) > 1})}")
    if set(done) - set(planned):  # v4: the completed inventory must equal the planned one, not merely contain it
        inc.append(f"part {part}: unplanned items {sorted(set(done) - set(planned))} in items_done")
    for f in st["items_failed"]:
        inc.append(f"part {part}: {f['item']} failed: {f['why']}")
    recs = {}
    sink = sinks(inc, inv, fail)
    for tag in planned:
        rec = load(results / d / "run" / "items" / f"{tag}.json", item_schema(part), f"part {part} {tag}", sink)
        if tag not in done or rec is None:
            inc.append(f"part {part}: {tag} missing")
        elif rec is REJ:
            continue
        elif rec["item"] != tag:
            inc.append(f"part {part}: {tag}.json holds item {rec['item']}")
        else:
            recs[tag] = rec
    items_dir = results / d / "run" / "items"
    extra = sorted(set(p.stem for p in items_dir.glob("*.json")) - set(planned)) if items_dir.exists() else []
    if extra:
        inc.append(f"part {part}: unplanned items {extra}")
    return planned, recs, st


def part_a(results: Path, write: bool = True) -> tuple:
    inc, inv, fail = [], [], []
    _, recs, _ = load_items(results, "A", inc, inv, fail)
    inc += [f"part A (a malformed hook-check field): {p}" for p in fail]   # Part A records hold no hook: not reachable
    noise = {"bias": 0.0, "excess": 0.0}
    rows = []
    for tag, rec in recs.items():
        inv += [f"{tag}: {p}" for p in path_problems(rec["path"])]
        i, v, _ = clean_problems(rec["clean"], {})
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        inc += [f"{tag}: {p}" for p in memory_problems(rec)]
        if rec["clean"] is not REJ:
            small = rec["clean"]["small"]
            if finite(*small["bias"], *small["excess"]):
                noise["bias"] = max(noise["bias"], max(abs(x) for x in small["bias"]))
                noise["excess"] = max(noise["excess"], max(small["excess"]))
        i, v, r = defect_problems(rec["defects"], ("small",))
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        rows += r
    ident = {"patch_md5": (results / "patch_md5.txt").read_text().strip() if (results / "patch_md5.txt").exists() else None,
             "cuda_sha256": (results / "cuda_sha256.txt").read_text().strip() if (results / "cuda_sha256.txt").exists() else None}
    if ident["patch_md5"] != EXPECTED_PATCH_MD5 or ident["cuda_sha256"] != CUDA_SHA256:
        inv.append(f"run identity {ident} is not the sealed patch {EXPECTED_PATCH_MD5} with M0d's CUDA")
    art = {"rule": "bound = sqrt(N x D); if N == 0, bound = D / R; separable iff D / N >= R for both statistics", "R": R,
           "items": sorted(recs), **ident}
    separable = not inc and not inv
    for stat in ("bias", "excess"):
        # v4: |bias| (signed statistic); excess one-sided as the gate (excess < bound), never its absolute value. A negative
        # excess is already INVALID (defect_problems) and stays out of D, so the bound below is always a real number.
        vals = [abs(r["value"]) if stat == "bias" else r["value"] for r in rows
                if r["stat"] == stat and finite(r["value"]) and (stat == "bias" or r["value"] >= 0)]
        D, N = (min(vals) if vals else 0.0), noise[stat]
        ratio = D / N if N > 0 else (math.inf if D > 0 else 0.0)
        ok = D > 0 and ratio >= R
        art[stat] = {"N": N, "D": D, "ratio": ratio if math.isfinite(ratio) else "inf", "separates": ok,
                     "bound": math.sqrt(N * D) if N > 0 else D / R}
        separable = separable and ok
    art["separable"] = separable
    art["problems"], art["invalid"] = inc, inv
    code = 3 if inc else 7 if inv else 0 if separable else 5
    if write:
        d = results / "10_part_a"
        d.mkdir(parents=True, exist_ok=True)
        body = json.dumps(art, indent=1, sort_keys=True) + "\n"
        (d / "small_bounds.json").write_text(body)
        (d / "small_bounds.sha256").write_text(hashlib.sha256(body.encode()).hexdigest() + "\n")
    return code, art


def score_part_b(results: Path, art: dict, sealed_sha: str) -> list:
    inc, inv, out = [], [], []
    fail_s = []
    planned, recs, st = load_items(results, "B", inc, inv, fail_s)
    out += [("FAIL", p) for p in fail_s]   # a malformed hook record (the hook check, v6 rule text)
    small = (art["bias"]["bound"], art["excess"]["bound"])
    if st is not None:
        if st["small_bounds"] is not REJ and not SC.same(st["small_bounds"], list(small)):
            inv.append(f"Part B ran with bounds {st['small_bounds']}, the artifact says {list(small)}")
        if st["bounds_sha256"] is not REJ and st["bounds_sha256"] != sealed_sha:
            inv.append(f"Part B consumed artifact hash {st['bounds_sha256']}, the frozen one is {sealed_sha}")
    hooks = 0
    for tag, rec in recs.items():
        if "hook" in rec:   # present, valid or rejected: exactly one hook record is planned
            hooks += 1
        inc += [f"{tag}: {p}" for p in memory_problems(rec)]
        adm = rec["admission"]
        if adm is REJ:
            continue
        if adm["outcome"] != "fast":
            out.append(("FAIL", f"false fallback on a clean held-out item: {tag}: {adm['outcome']} ({adm['log']})"))
            continue
        inv += [f"{tag}: {p}" for p in path_problems(rec["path"])]
        i, v, f = clean_problems(rec["clean"], {"main": MAIN_BOUNDS, "small": small})
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        out += [("FAIL", f"{tag}: {p}") for p in f]
        mixed = rec["mixed"]
        if mixed is not REJ:
            if mixed["clean"] < 0:  # v4: a norm over positive route weights (selftest.mixed_statistic)
                inv.append(f"{tag}: mixed clean {mixed['clean']} is negative (impossible: the mixed statistic is a norm)")
            elif not mixed["clean"] < MIXED_BOUND:
                out.append(("FAIL", f"{tag}: mixed clean {mixed['clean']:.3g} >= {MIXED_BOUND} on an admitted item"))
            for m in MUTANTS:
                v = mixed[m]
                witness = mixed.get(m + "_witness")
                if witness is not None:  # v4: a rejection is exactly a None value with one of mixed_statistic's own witnesses
                    if v is None and witness in WITNESSES:  # v5 (Kimi 3): a RECORDED null (the schema requires the key)
                        continue  # rejected by the statistic itself: detected, with its witness
                    inv.append(f"{tag}: mixed mutant {m} = {v} with witness {str(witness)[:100]!r}: not a valid rejection record")
                    continue
                if not finite(v):
                    inv.append(f"{tag}: mixed mutant {m} = {v} without a rejection witness")
                elif v < 0:
                    inv.append(f"{tag}: mixed mutant {m} = {v} is negative (impossible: the mixed statistic is a norm)")
                elif not v >= MIXED_BOUND:
                    out.append(("FAIL", f"{tag}: mixed mutant {m} not caught ({v:.3g} < {MIXED_BOUND})"))
        i, v, rows = defect_problems(rec["defects"], ("main", "small"))
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        for r in rows:
            b = (MAIN_BOUNDS if r["build"] == "main" else small)[0 if r["stat"] == "bias" else 1]
            x = abs(r["value"]) if r["stat"] == "bias" else r["value"]  # v4: one-sided for excess, as the gate
            if finite(r["value"]) and not x >= b:
                out.append(("FAIL", f"{tag}: {r['defect']} ({r['build']}) not caught: {r['stat']} {r['value']:.3g} < {b:.3g}"))
        if "hook" in rec:
            out += [("FAIL", f"{tag} hook: {p}") for p in hook_problems(rec["hook"])]
    if hooks != 1:
        inc.append(f"want exactly one hook-path record, found {hooks}")
    return out + [("INCOMPLETE", p) for p in inc] + [("INVALID", p) for p in inv]


def fetch_state(results: Path) -> list:
    inc = []
    fs = load(results / "fetch" / "fetch_state.json", fetch_state_schema(), "fetch/fetch_state.json", sinks(inc, inc, inc))
    if (results / "fetch" / "FETCH_ABORT.json").exists() or (isinstance(fs, dict) and fs["status"] in ("refused", "aborted")):
        return [("FETCH FAILED CLOSED", f"the fetcher refused or aborted ({fs['status'] if isinstance(fs, dict) else fs})")] \
            + [("INCOMPLETE", p) for p in inc]
    if not isinstance(fs, dict) or fs["status"] != "complete":
        inc.append(f"fetch state {fs['status'] if isinstance(fs, dict) else 'missing or rejected'}, not complete")
    return [("INCOMPLETE", p) for p in inc]


def cleanup_state(results: Path) -> list:
    inc = []
    rec = load(results / "cleanup_receipt.json", cleanup_schema(), "cleanup_receipt.json", sinks(inc, inc, inc))
    if not isinstance(rec, dict):
        inc.append("cleanup not verified: no valid receipt")
    elif not (rec["verified"] is True and rec["container_absent"] is True and rec["scratch_absent"] is True):
        inc.append(f"cleanup not verified: {rec}")
    return [("INCOMPLETE", p) for p in inc]


def nvml_ok(results: Path) -> bool:
    p = results / "nvml_memory.csv"
    if not p.exists():
        return False
    rows = [ln.split(",") for ln in p.read_text().splitlines() if ln.count(",") >= 3]
    return any(r[1].strip().split()[0].isdigit() for r in rows if r[1].strip())


def final(results: Path) -> int:
    v = fetch_state(results)
    v += cleanup_state(results)
    if not nvml_ok(results):
        v.append(("INCOMPLETE", "no NVML memory samples"))
    wi, wv, wf = warm(results)
    v += [("INCOMPLETE", p) for p in wi] + [("INVALID", p) for p in wv] + [("FAIL", p) for p in wf]
    code_a, art = part_a(results, write=False)
    sealed, sealed_sha = results / "10_part_a" / "small_bounds.json", None
    if sealed.exists():
        sealed_sha = hashlib.sha256(sealed.read_bytes()).hexdigest()
        want = (results / "10_part_a" / "small_bounds.sha256").read_text().strip() if (results / "10_part_a" / "small_bounds.sha256").exists() else None
        status, frozen, _ = SC.load_json(sealed)   # v7: strict parse (a duplicate key is a mismatch)
        if status != "ok" or sealed_sha != want or json.dumps(frozen, sort_keys=True) != json.dumps(json.loads(json.dumps(art, sort_keys=True)), sort_keys=True):
            v.append(("INVALID", "the frozen Part A artifact does not match its hash or its recomputation"))
    else:
        v.append(("INCOMPLETE", "no frozen Part A artifact"))
    v += [("INCOMPLETE", p) for p in art["problems"]] + [("INVALID", p) for p in art["invalid"]]
    part_b_ran = (results / "20_part_b" / "run").exists()
    if code_a == 5:
        v.append(("NOT SEPARABLE", f"small build: bias {art['bias']}, excess {art['excess']}"))
        if part_b_ran:
            v.append(("INVALID", "Part B ran although Part A did not separate"))
    elif code_a == 0:
        v += score_part_b(results, art, sealed_sha)
    verdict = next(x for x in ORDER if x in {k for k, _ in v} | {"PASS"})
    write_summary(results, verdict, v, art)
    return CODES[verdict]


def write_summary(results: Path, verdict: str, findings: list, art: dict) -> None:
    lines = [f"# M0e v2 box smoke test: {verdict}", "",
             "A smoke test, not a fallback-rate estimate: zero failures in 20 held-out items bounds the per-item false-fallback "
             "rate only at 13.9 % (one-sided 95 %, independent items assumed).", "",
             f"M0E VERDICT {verdict} (exit {CODES[verdict]})", "",
             f"Small-build bounds (Part A): bias {art.get('bias')}, excess {art.get('excess')}", ""]
    lines += [f"- {k}: {why}" for k, why in findings] or ["- no finding"]
    (results / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (results / "summary.json").write_text(json.dumps({"verdict": verdict, "exit": CODES[verdict], "findings": findings, "part_a": art},
                                                     indent=1, default=str) + "\n")
    print(f"M0E VERDICT {verdict}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("warm", "part-a", "final"))
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    results = Path(a.results)
    if a.cmd == "warm":
        inc, inv, fail = warm(results)
        for p in inc + inv + fail:
            print(f"WARM {p}")
        print("WARM CLEAN" if not (inc or inv or fail) else "WARM NOT CLEAN")
        return 0 if not (inc or inv or fail) else 3
    if a.cmd == "part-a":
        code, art = part_a(results)
        word = {0: "SEPARABLE", 5: "NOT SEPARABLE", 3: "INCOMPLETE", 7: "INVALID"}[code]
        print(f"PART A {word} sha256 {(results / '10_part_a/small_bounds.sha256').read_text().strip()}")
        return code
    return final(results)


if __name__ == "__main__":
    sys.exit(main())
