#!/usr/bin/env python3
"""Mechanical, fail-closed scorer for the M0e box plan (PREREG_m0e.md sections 4 and 5). Standard library only.

  python3 -I m0e_score.py warm   --results DIR   the warm-up gate (0 clean, 3 otherwise); run before Part B
  python3 -I m0e_score.py final  --results DIR   the verdict -> SUMMARY.md, summary.json; then, apart from it, the
                                                 report-only section (SUMMARY.md's last section, report_only.json)

v13/v14: the one-build patch (serving/m0e_reshape_20261109_v3/BOXJOB_HANDOFF.md): one library per scale family, no small
build, no SMALL_BLOCK_BOUNDS, so no Part A, no frozen bounds artifact and no NOT SEPARABLE verdict. The verdict is Part B
on the one build with v2's main-build rules and bounds. v14: the self-test's 32-row iso1024 calls are back, so every item
carries two block records, t32 and main, and ten defect records, all judged by MAIN_BOUNDS (Yannic, 2026-11-09).

Every expectation is recomputed here from sealed constants; no producer conclusion (such as a path "ok") is trusted.
v7 (Yannic 2026-11-08, decision B): every record the verdict reads is checked ONCE at load against its producer's strict
schema (box/strict_schema.py; the schemas below); a violation takes the category the rule text gives it, and the rejected
unit is withheld from every decision.
Exit codes: 0 PASS (smoke), 1 FAIL, 3 INCOMPLETE, 4 FETCH FAILED CLOSED, 7 INVALID (v13: no 5, NOT SEPARABLE).

v14 REPORT ONLY (Yannic, 2026-11-09 ~09:45 and ~09:55 UTC): nothing below the verdict reads a report-only record.
- v15 (Sol's re-check of v14, finding 1): the decode-width rows are no longer in Part B's item records. They come from
  their own process after Part B is saved (m0e_probe.py decode, run_m0e.sh decode_report_only) and live only in
  25_decode/. Part B's item schema is v13's again: strict, no report-only field.
- report_only() runs after the verdict and summary.json are written, under try/except, and writes report_only.json and
  SUMMARY.md's last section: the decode rows (values and fractions of MAIN_BOUNDS, finiteness, and the decode step's own
  receipts) and the t32 / t1024 margins (Opus's notes N2 and N3). Its findings are for Yannic and the reviewers, never a
  verdict.
- The companion GPU test (40_companion/, box/report_only.sh) runs after both verdicts exist; this scorer,
  stage2b_score.py and verdicts.py never read 25_decode/ or 40_companion/ for a verdict.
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
EXPECTED_PATCH_MD5 = "8c74d628c594bf6cc44854312005b360"  # v14: the one-build patch itself (the scored bytes: no finalizer)
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"  # v14: build.cuda_source() of the patch
CUDA_SHA1_TAG = "738f2613"  # sha1(CUDA text)[:8], part of every extension name (tests/out/device_code_proof.json)
MAIN_BOUNDS = (0.130, 2.70e-3)
MIXED_BOUND = 2.0**-4
REQUIRED = {"Q-expert": "bias", "K-expert": "bias", "K-expert-neg": "bias", "K-scale16": "excess", "O-group16": "excess"}
MUTANTS = ("drop_second_route", "weight_pairing", "expert_swap")
NATIVES = {"gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale"}
BUFFERS = sorted(f"_fast_moe_{n}" for n in ("w13_bank", "w2_bank", "w13_global_scale", "w2_global_scale", "norm_weight"))
HOOK_WIDTHS = [1, 8, 33, 400]
# v13/v14 (BOXJOB_HANDOFF.md sections 1-2): iso1024 through the one build, first as 32 calls of 32 rows (v14: restored),
# then as one call; no constant defines (fixed in the source); the scale-family flags renamed
SEQUENCE = [["main", 32]] * 32 + [["main", 384], ["main", 384], ["main", 256]]
MAIN_DEFINES = []
FAMILIES = {"LUT": [], "PRMT": ["-DWGS_PRMT_SCALES=1"], "SC6": ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"]}
CODES = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "FETCH FAILED CLOSED": 4, "INVALID": 7}
ORDER = ("FETCH FAILED CLOSED", "INCOMPLETE", "INVALID", "FAIL", "PASS")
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
# (v13: no Part B bounds or hash any more); FAIL for the hook record (the hook check). The rejected unit is withheld: decisions skip REJ.
def _f(**kw):
    return SC.Float(**kw)


def memory_schema():
    """item_meter (m0e_probe.py:175-177): three torch byte counts, ints >= 0."""
    return SC.Obj(req={k: SC.Int(lo=0) for k in ("max_allocated", "max_reserved", "allocated_end")}, cat=INC, unit=True)


def phases_schema(inverse: int, reference: int):
    """item_meter: the timed verify_banks (inverse_s) and selftest._reference (reference_s) calls, round(seconds, 4) >= 0.
    A minimum of 1 only where the producer certainly made the call: admission (fast) runs verify_banks and the self-test's
    _reference; a refused admission may stop first."""
    return SC.Obj(req={"inverse_s": SC.List(_f(lo=0.0), min_n=inverse), "reference_s": SC.List(_f(lo=0.0), min_n=reference)},
                  cat=INC, unit=True)


def path_schema():
    """path_record (m0e_probe.py path_record): the define list (one list of str per build; v13: one build, and its list
    may be empty, the LUT build has no -D flag), the loaded library name, the exact launch sequence [build, tokens], the
    assembled CUDA's sha256. Any malformed path record is a failed path check: INVALID."""
    return SC.Obj(req={"defines": SC.List(SC.List(SC.Str(nonempty=True)), n=1), "names": SC.List(SC.Str(nonempty=True), n=1),
                       "sequence": SC.List(SC.Tuple(SC.Str(choices={"main"}), SC.Int(lo=1)), min_n=1),
                       "cuda_sha256": SC.Str(pattern=SC.SHA256_RE, desc="a 64-hex sha256")}, cat=INV, unit=True)


def clean_schema():
    """block_rec (m0e_probe.py block_rec) per iso1024 run: 32 float bias and 32 float excess (v14: `t32`, the 32 calls of
    32 rows, and `main`, the one call, both on the one build). A missing run or a wrong count is an incomplete inventory;
    a non-float statistic or a negative excess (a norm: selftest.block_stats) is INVALID. NaN parses and is left to the
    nonfinite rule (INVALID)."""
    blk = SC.Obj(req={"bias": SC.List(_f(finite=False, cat=INV), n=32), "excess": SC.List(_f(finite=False, lo=0.0, cat=INV), n=32)})
    return SC.Obj(req={"t32": blk, "main": blk}, cat=INC, unit=True)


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
    """run_items (m0e_probe.py run_items) around part_b_item. A Part B item whose admission did not take the fast path
    carries only its admission, meter and envelope (part_b_item returns early). v13/v14: Part B only; one build, two
    iso1024 runs (`main`, `t32`). v15: no report-only field (the decode rows live in 25_decode/, read by report_only()
    alone)."""
    if part != "B":
        raise ValueError(f"no part {part} in the one-build plan")
    env = {"item": SC.Str(nonempty=True), "part": SC.Const(part), "seconds": _f(lo=0.0), "utc": SC.Utc(), "memory": memory_schema()}
    full = {"build": SC.Str(choices={"SC6", "PRMT", "LUT"}), "path": path_schema(), "clean": clean_schema(),
            "defects": defects_schema(("main", "t32"))}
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
        bnd = SC.Obj(req={"main": SC.List(_f(finite=False), n=2), "mixed": _f(finite=False)}, cat=INV, unit=True)   # v13: no small
        thr_fast = SC.Obj(req={"bounds_used": SC.Str(nonempty=True), "memory": memory_schema(), "phases": phases_schema(1, 1),
                               "admission": admission_schema(), "path": path_schema(), "clean": clean_schema(),
                               "hook": hook_schema()}, unit=True)
        thr_stock = SC.Obj(req={"bounds_used": SC.Str(nonempty=True), "memory": memory_schema(), "phases": phases_schema(0, 0),
                                "admission": admission_schema()}, unit=True)
        body = {"built": SC.List(_f(lo=0.0), n=1, unit=True), "bounds_before": bnd, "bounds_after": bnd,   # v13: one build
                "bounds_restored": SC.Bool(cat=INV, unit=True), "seconds": _f(lo=0.0),
                "throwaway": SC.Switch(lambda v: thr_fast if type(v.get("admission")) is dict
                                       and v["admission"].get("outcome") == "fast" else thr_stock, unit=True)}
    else:
        failed = SC.Obj(req={"item": SC.Str(nonempty=True), "why": SC.Str()}, opt={"traceback": SC.Str()})
        body = {"items_planned": SC.List(SC.Str(nonempty=True), unit=True), "items_done": SC.List(SC.Str(nonempty=True), unit=True),
                "items_failed": SC.List(failed, unit=True), "started_epoch": _f(lo=0.0)}   # v13: Part B takes no bounds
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
    """v13: one build per scale family (build.kernel_defines returns one define tuple)."""
    return (MAIN_DEFINES + FAMILIES[family],)


def expected_name(defines: list) -> str:
    """build.extension_name for sm_90a (v13: prefix sgl_muse_wgs_moe, no DQ7 flag, `main` for an empty define list)."""
    tag = "_".join(x.replace("=", "").replace("-D", "").lower() for x in defines) or "main"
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
        out.append(f"launch sequence {str(path['sequence'])[:120]} != production order (32 x main 32, then main 384/384/256)")
    if path["cuda_sha256"] != CUDA_SHA256:
        out.append(f"assembled CUDA {path['cuda_sha256']} is not the one-build patch's")
    return out


def clean_problems(clean, bounds: dict) -> tuple:
    """(incomplete, invalid, fail) lists for a validated clean inventory (clean_schema: the two iso1024 runs, 32 floats
    each, no negative excess): nonfinite statistics and, where a bound is given, blocks outside it."""
    inc, inv, fail = [], [], []
    if clean is REJ:
        return inc, inv, fail
    if not isinstance(clean, dict):
        return ["clean inventory missing"], inv, fail
    for b in ("t32", "main"):   # v14: both iso1024 runs of the one build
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
    # v6 sweep, v7 schema: `built` is the list of the builds' seconds (v13: one), validated at load
    sealed = {"main": list(MAIN_BOUNDS), "mixed": MIXED_BOUND}
    if st["bounds_before"] is not REJ and st["bounds_after"] is not REJ and st["bounds_restored"] is not REJ:
        if not (SC.same(st["bounds_before"], sealed) and SC.same(st["bounds_after"], sealed) and st["bounds_restored"] is True):
            inv.append(f"warm-up gate thresholds before {st['bounds_before']} / after {st['bounds_after']} are not the sealed "
                       f"{sealed}")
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
    d = "20_part_b"   # v13: Part B only
    st = load_stage(results, d, "part_b", inc, inv, fail)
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


def run_identity(results: Path) -> list:
    """v13: the run's patch and CUDA identity (v2-v12 checked it inside Part A, which is gone): the launcher's patch_md5.txt
    and the container's cuda_sha256.txt must name the sealed one-build patch and its assembled CUDA. Else INVALID."""
    ident = {"patch_md5": (results / "patch_md5.txt").read_text().strip() if (results / "patch_md5.txt").exists() else None,
             "cuda_sha256": (results / "cuda_sha256.txt").read_text().strip() if (results / "cuda_sha256.txt").exists() else None}
    if ident["patch_md5"] != EXPECTED_PATCH_MD5 or ident["cuda_sha256"] != CUDA_SHA256:
        return [f"run identity {ident} is not the sealed patch {EXPECTED_PATCH_MD5} with its CUDA {CUDA_SHA256}"]
    return []


def score_part_b(results: Path) -> list:
    """v13/v14: Part B on the one build, against the sealed MAIN_BOUNDS (both iso1024 runs, v14) and MIXED_BOUND (no
    Part A bounds or artifact)."""
    inc, inv, out = [], [], []
    fail_s = []
    planned, recs, st = load_items(results, "B", inc, inv, fail_s)
    out += [("FAIL", p) for p in fail_s]   # a malformed hook record (the hook check, v6 rule text)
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
        i, v, f = clean_problems(rec["clean"], {"main": MAIN_BOUNDS, "t32": MAIN_BOUNDS})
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
        i, v, rows = defect_problems(rec["defects"], ("main", "t32"))
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        for r in rows:
            b = MAIN_BOUNDS[0 if r["stat"] == "bias" else 1]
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
    v += [("INVALID", p) for p in run_identity(results)]
    v += score_part_b(results)
    verdict = next(x for x in ORDER if x in {k for k, _ in v} | {"PASS"})
    write_summary(results, verdict, v)
    write_report_only(results)   # v14: after the verdict is written; it cannot change or stop it
    return CODES[verdict]


# ------------------------------------------------------------------------------------- report only (v14)
DECODE_WIDTHS = (1, 8)
REPORT_NOTE = ("REPORT ONLY (Yannic, 2026-11-09): no verdict input. The main bounds were set for 32-row expert blocks; a "
               "block of 1 row (T = 1, per expert) or 8 rows (T = 8) has a wider legitimate bias range (single-row common-mode "
               "shifts up to 1.35 grid steps were measured earlier, DESIGN_m0e_selftest.md section 5), so a per-expert "
               "fraction above 1 is not by itself a defect. The pooled rows (all 32 experts' rows in one block) and the "
               "excess are the comparable figures.")


def decode_rows_schema():
    """m0e_probe.py decode_rows (REPORT ONLY): {t1, t8}, each {T, calls, finite, per_expert {bias[32], excess[32]} | null,
    pooled {bias, excess} | null, error | null}. Statistics may be nonfinite (reported, not rejected). Used by report_only()
    alone: its violations are report findings."""
    stats = SC.Obj(req={"bias": SC.List(SC.Float(finite=False), n=32), "excess": SC.List(SC.Float(finite=False), n=32)})
    pooled = SC.Obj(req={"bias": SC.Float(finite=False), "excess": SC.Float(finite=False)})
    return SC.Obj(req={f"t{t}": SC.Obj(req={"T": SC.Const(t), "calls": SC.Const(32), "finite": SC.OneOf(SC.Bool(), SC.Null()),
                                           "per_expert": SC.OneOf(stats, SC.Null()), "pooled": SC.OneOf(pooled, SC.Null()),
                                           "error": SC.OneOf(SC.Str(), SC.Null())})
                       for t in DECODE_WIDTHS})


def _frac(v, bound):
    return abs(v) / bound if finite(v) else float("nan")


def _decode_item(tag: str, dr: dict, findings: list) -> list:
    rows = []
    for t in DECODE_WIDTHS:
        r = dr[f"t{t}"]
        row = {"T": t, "finite": r["finite"], "error": r["error"]}
        if r["error"] is not None:
            findings.append(f"decode rows {tag} T={t}: {r['error']}")
        if r["finite"] is False:
            findings.append(f"decode rows {tag} T={t}: NONFINITE kernel output")
        pe, po = r["per_expert"], r["pooled"]
        if pe is not None:
            fb = [_frac(b, MAIN_BOUNDS[0]) for b in pe["bias"]]
            fe = [_frac(e, MAIN_BOUNDS[1]) for e in pe["excess"]]
            eb = max(range(32), key=lambda i: fb[i] if fb[i] == fb[i] else float("inf"))
            ee = max(range(32), key=lambda i: fe[i] if fe[i] == fe[i] else float("inf"))
            row.update(per_expert_max_abs_bias=abs(pe["bias"][eb]), per_expert_bias_x_bound=fb[eb], worst_bias_expert=eb,
                       per_expert_max_excess=pe["excess"][ee], per_expert_excess_x_bound=fe[ee], worst_excess_expert=ee)
            if not all(finite(v) for v in pe["bias"] + pe["excess"]):
                findings.append(f"decode rows {tag} T={t}: NONFINITE per-expert statistic")
            elif fb[eb] >= 1 or fe[ee] >= 1:
                findings.append(f"decode rows {tag} T={t}: per-expert OUT OF THE MAIN BOUNDS: max |bias| {abs(pe['bias'][eb]):.3g} "
                                f"({fb[eb]:.2f} x {MAIN_BOUNDS[0]}, expert {eb}), max excess {pe['excess'][ee]:.3g} "
                                f"({fe[ee]:.2f} x {MAIN_BOUNDS[1]}, expert {ee}); see the note on 1- and 8-row blocks")
        if po is not None:
            row.update(pooled_bias=po["bias"], pooled_bias_x_bound=_frac(po["bias"], MAIN_BOUNDS[0]),
                       pooled_excess=po["excess"], pooled_excess_x_bound=_frac(po["excess"], MAIN_BOUNDS[1]))
            if not finite(po["bias"], po["excess"]):
                findings.append(f"decode rows {tag} T={t}: NONFINITE pooled statistic")
            elif row["pooled_bias_x_bound"] >= 1 or row["pooled_excess_x_bound"] >= 1:
                findings.append(f"decode rows {tag} T={t}: pooled OUT OF THE MAIN BOUNDS: |bias| {abs(po['bias']):.3g} "
                                f"({row['pooled_bias_x_bound']:.2f} x), excess {po['excess']:.3g} ({row['pooled_excess_x_bound']:.2f} x)")
        if r["error"] is None and (pe is None or po is None):
            findings.append(f"decode rows {tag} T={t}: no statistics and no error recorded")
        rows.append(row)
    return rows


def _margins_item(tag: str, rec: dict, notes: list) -> dict:
    """Opus's note N3: the clean margins of the two iso1024 runs apart (t32 = record key t32; t1024 = record key main),
    and the weakest planted defect of each run as a multiple of its bound. Read only from records that pass their schema."""
    out = {}
    clean, defects = rec.get("clean"), rec.get("defects")
    if clean_schema().validate(clean):
        notes.append(f"margins {tag}: the clean record does not pass its schema (the verdict reports it)")
        clean = None
    if defects_schema(("main", "t32")).validate(defects):
        notes.append(f"margins {tag}: the defect records do not pass their schema (the verdict reports them)")
        defects = None
    for run, key in (("t32", "t32"), ("t1024", "main")):
        m = {}
        if clean is not None:
            b, e = clean[key]["bias"], clean[key]["excess"]
            m.update(clean_max_abs_bias=max(abs(x) for x in b), clean_bias_x_bound=_frac(max(b, key=abs), MAIN_BOUNDS[0]),
                     clean_max_excess=max(e), clean_excess_x_bound=_frac(max(e), MAIN_BOUNDS[1]))
        if defects is not None:
            mult = [(_frac(d[d["stat"]], MAIN_BOUNDS[0 if d["stat"] == "bias" else 1]), d["defect"]) for d in defects if d["build"] == key]
            if mult:
                w = min(mult, key=lambda z: z[0] if z[0] == z[0] else float("-inf"))
                m.update(weakest_defect_x_bound=w[0], weakest_defect=w[1])
        out[run] = m
    return out


def _minmax(vals):
    v = [x for x in vals if isinstance(x, float) and x == x]
    return [min(v), max(v)] if v else None


def _read(p: Path):
    try:
        return p.read_text().strip()
    except OSError:
        return None


def decode_step(results: Path, findings: list) -> dict:
    """v15: the decode step's own receipts (run_m0e.sh decode_report_only, m0e_probe.py decode): every one only reported."""
    d = results / "25_decode"
    st = {"not_run": _read(d / "not_run"), "exitcode": _read(d / "exitcode"), "seconds": _read(d / "seconds"),
          "cap_s": _read(d / "cap"), "verdict_inputs": _read(d / "verdict_inputs.txt")}
    status, rec, _ = SC.load_json(d / "run" / "stage_decode.json")
    st["stage"] = rec if status == "ok" and type(rec) is dict else None
    if not d.exists():
        findings.append("decode rows: no 25_decode directory (the decode step did not run)")
    elif st["not_run"]:
        findings.append(f"decode rows NOT RUN: {st['not_run']}")
    else:
        if st["exitcode"] != "0":
            what = "TIMED OUT" if st["exitcode"] in ("124", "137") else "ended abnormally"
            findings.append(f"decode step {what}: exit {st['exitcode']} after {st['seconds']} s of a {st['cap_s']} s cap")
        if st["verdict_inputs"] != "unchanged":
            findings.append(f"decode step and the verdict inputs: {st['verdict_inputs'] or 'no check recorded'}")
        if st["stage"] is None:
            findings.append("decode step: no readable stage record (25_decode/run/stage_decode.json)")
        else:
            for f in st["stage"].get("items_failed") or []:
                findings.append(f"decode rows {f.get('item')}: {f.get('why')}")
    return st


def report_only(results: Path) -> dict:
    """REPORT ONLY: the decode rows (25_decode/, v15) and the t32 / t1024 margins of every admitted Part B item; never a
    verdict input."""
    findings, notes, dec, mar = [], [], {}, {}
    step = decode_step(results, findings)
    ran = step["not_run"] is None and (results / "25_decode").exists()
    planned = [it["tag"] for it in json.loads((MAN / "items.json").read_text())["items"] if it["part"] == "B"]
    for tag in planned:
        status, v, _ = SC.load_json(results / "20_part_b" / "run" / "items" / f"{tag}.json")
        if status != "ok" or type(v) is not dict:
            continue   # a missing or unreadable item is the verdict's finding
        adm = v.get("admission")
        if not (type(adm) is dict and adm.get("outcome") == "fast"):
            continue
        mar[tag] = _margins_item(tag, v, notes)
        if not ran:
            continue
        ds, dv, why = SC.load_json(results / "25_decode" / "run" / "items" / f"{tag}.json")
        if ds == "missing":
            if not any(f.startswith(f"decode rows {tag}:") for f in findings):
                findings.append(f"decode rows {tag}: no record for an admitted item")
            continue
        dr = dv.get("decode_rows") if ds == "ok" and type(dv) is dict and dv.get("item") == tag else None
        bad = decode_rows_schema().validate(dr) if dr is not None else [(None, "", "not a decode record of this item", None)]
        if ds != "ok" or bad:
            findings.append(f"decode rows {tag}: malformed record ({why if ds != 'ok' else bad[0][2]})")
        else:
            dec[tag] = _decode_item(tag, dr, findings)
    dsum = {}
    for t in DECODE_WIDTHS:
        rows = [r for rs in dec.values() for r in rs if r["T"] == t]
        dsum[f"T{t}"] = {k: _minmax([r.get(k) for r in rows]) for k in ("per_expert_bias_x_bound", "per_expert_excess_x_bound",
                                                                        "pooled_bias_x_bound", "pooled_excess_x_bound")}
        dsum[f"T{t}"]["items"] = len(rows)
    msum = {run: {k: _minmax([m[run].get(k) for m in mar.values()]) for k in ("clean_bias_x_bound", "clean_excess_x_bound",
                                                                               "weakest_defect_x_bound")} for run in ("t32", "t1024")}
    return {"note": REPORT_NOTE, "findings": findings, "notes": notes, "main_bounds": list(MAIN_BOUNDS), "decode_step": step,
            "decode_rows": {"items": dec, "summary": dsum}, "margins": {"items": mar, "summary": msum}}


def _fmt(x, fmt=".3g"):
    return format(x, fmt) if isinstance(x, float) else "-"


def report_md(rep: dict) -> list:
    lines = ["", "## Report only: no verdict input (Yannic, 2026-11-09)", "",
             f"**Report-only findings for Yannic and both reviewers: {len(rep['findings'])}** (REPORT_ONLY.md adds the companion "
             "GPU test, which runs after the verdicts).", ""]
    lines += [f"- {f}" for f in rep["findings"]] or ["- none"]
    lines += [f"- note: {n}" for n in rep["notes"]]
    lines += ["", "### Decode-width rows (T = 1 and T = 8, one local expert per launch: the 1-n-tile instance)", "", rep["note"], "",
              "| item | T | finite | per-expert max abs bias (x bound) | per-expert max excess (x bound) | pooled abs bias (x bound) | pooled excess (x bound) | error |",
              "|---|---|---|---|---|---|---|---|"]
    for tag, rows in rep["decode_rows"]["items"].items():
        for r in rows:
            lines.append(f"| {tag} | {r['T']} | {r['finite']} | {_fmt(r.get('per_expert_max_abs_bias'))} ({_fmt(r.get('per_expert_bias_x_bound'), '.2f')}) | "
                         f"{_fmt(r.get('per_expert_max_excess'))} ({_fmt(r.get('per_expert_excess_x_bound'), '.2f')}) | "
                         f"{_fmt(abs(r['pooled_bias']) if isinstance(r.get('pooled_bias'), float) else None)} ({_fmt(r.get('pooled_bias_x_bound'), '.2f')}) | "
                         f"{_fmt(r.get('pooled_excess'))} ({_fmt(r.get('pooled_excess_x_bound'), '.2f')}) | {r['error'] or ''} |")
    for t, s in rep["decode_rows"]["summary"].items():
        lines.append(f"- {t} over {s['items']} items, [min, max] as multiples of the bound: " + ", ".join(
            f"{k} {s[k]}" for k in ("per_expert_bias_x_bound", "per_expert_excess_x_bound", "pooled_bias_x_bound", "pooled_excess_x_bound")))
    lines += ["", "### Margins of the two iso1024 runs (t32: 32 calls of 32 rows; t1024: one call), as multiples of the main bounds", "",
              "| item | t32 clean abs bias | t32 clean excess | t32 weakest defect | t1024 clean abs bias | t1024 clean excess | t1024 weakest defect |",
              "|---|---|---|---|---|---|---|"]
    for tag, m in rep["margins"]["items"].items():
        cells = []
        for run in ("t32", "t1024"):
            x = m[run]
            cells += [_fmt(x.get("clean_bias_x_bound"), ".3f"), _fmt(x.get("clean_excess_x_bound"), ".3f"),
                      f"{_fmt(x.get('weakest_defect_x_bound'), '.2f')} ({x.get('weakest_defect', '-')})"]
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")
    for run, s in rep["margins"]["summary"].items():
        lines.append(f"- {run} over {len(rep['margins']['items'])} items, [min, max]: clean abs bias {s['clean_bias_x_bound']}, "
                     f"clean excess {s['clean_excess_x_bound']}, weakest defect {s['weakest_defect_x_bound']} (x bound)")
    return lines


def write_report_only(results: Path) -> None:
    """After the verdict: report_only.json and SUMMARY.md's last section. Never raises (a failure is itself reported)."""
    try:
        rep = report_only(results)
        md = report_md(rep)
    except Exception as exc:  # noqa: BLE001  (report only)
        rep = {"error": f"{type(exc).__name__}: {exc}"[:400], "findings": [f"the report-only section failed: {type(exc).__name__}: {exc}"[:400]]}
        md = ["", "## Report only: no verdict input (Yannic, 2026-11-09)", "", f"**The report-only section failed:** {rep['error']}"]
    try:
        (results / "report_only.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
        with open(results / "SUMMARY.md", "a") as fh:
            fh.write("\n".join(md) + "\n")
        print(f"REPORT-ONLY FINDINGS {len(rep.get('findings', []))} (no verdict input; SUMMARY.md, report_only.json)")
    except Exception as exc:  # noqa: BLE001
        print(f"REPORT-ONLY section not written: {type(exc).__name__}: {exc}")


def write_summary(results: Path, verdict: str, findings: list) -> None:
    lines = [f"# M0e v14 box smoke test (one-build patch {EXPECTED_PATCH_MD5[:8]}): {verdict}", "",
             "A smoke test, not a fallback-rate estimate: zero failures in 20 held-out items bounds the per-item false-fallback "
             "rate only at 13.9 % (one-sided 95 %, independent items assumed).", "",
             f"M0E VERDICT {verdict} (exit {CODES[verdict]})", ""]
    lines += [f"- {k}: {why}" for k, why in findings] or ["- no finding"]
    (results / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (results / "summary.json").write_text(json.dumps({"verdict": verdict, "exit": CODES[verdict], "findings": findings},
                                                     indent=1, default=str) + "\n")
    print(f"M0E VERDICT {verdict}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("warm", "final"))
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    results = Path(a.results)
    if a.cmd == "warm":
        inc, inv, fail = warm(results)
        for p in inc + inv + fail:
            print(f"WARM {p}")
        print("WARM CLEAN" if not (inc or inv or fail) else "WARM NOT CLEAN")
        return 0 if not (inc or inv or fail) else 3
    return final(results)


if __name__ == "__main__":
    sys.exit(main())
