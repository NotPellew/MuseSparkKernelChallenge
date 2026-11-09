#!/usr/bin/env python3
"""The M0e scorer (box/m0e_score.py) on fabricated result directories. Every expected verdict below is a
literal written from the PREREG, never computed by the scorer. Standard library only:
  python3 -I -B serving/m0e_20261109_v15/tests/fixtures_scorer.py   -> tests/out/fixtures_scorer.log
v7: the passing records are producer-complete (every key box/m0e_probe.py, the pinned hfrange.py and rp_lib.sh write, with
their types), because the v7 scorer checks each record against its producer's strict schema. M0E_SCORER_PACKET=<packet
dir> runs the same fixtures against another packet's scorer (the fail-first runs on v6's bytes).
v13 (the one-build patch 1f448599, BOXJOB_HANDOFF.md section 5): the passing records are the one-build producer's (one define
list, one library name, the sequence main 384/384/256, a `main`-only clean record, five `main` defect records, a warm-up
`built` of one time, bounds without `small`, a Part B stage record without bounds). Part A, its artifact and NOT SEPARABLE
are gone: their cases are removed, and every case about the small build is converted to its one-build meaning (marked v13).
Expected verdicts still come from the rule text (v2 PREREG sections 3-4, PREREG section 5), never from the scorer.
v14 (serving/m0e_reshape_20261109_v3/BOXJOB_HANDOFF.md section 5): the self-test's 32-row iso1024 calls are back on the one
build, so every item has two clean block records {t32, main} and ten defect records (5 x {main, t32}), all judged by the
main bounds (Yannic, 2026-11-09); the launch sequence is 32 x ["main", 32] then main 384/384/256. Y1-Y10 test that.
v14 REPORT ONLY (Yannic, 2026-11-09): a run also leaves the decode-width rows (v15: their own step's 25_decode/, one file
per admitted item; Part B's item records carry none) and 40_companion/ (the companion GPU test); neither may move a verdict.
Z1-Z18 test that: each case scores the same records with and without the report-only change and requires the same exit
code and byte-identical summary.json, and the report-only finding where one is due (report_only.json)."""
import copy
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKET = Path(os.environ.get("M0E_SCORER_PACKET") or HERE.parent)
spec = importlib.util.spec_from_file_location("m0e_score", PACKET / "box/m0e_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
ITEMS = json.loads((HERE.parent / "manifest/items.json").read_text())["items"]
A = [it["tag"] for it in ITEMS if it["part"] == "A"]   # v13: empty (no Part A items)
B = [it["tag"] for it in ITEMS if it["part"] == "B"]
CUDA = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"   # v14: the one-build patch's assembled CUDA
# Literal one-build identities (BOXJOB_HANDOFF.md section 1; tests/out/device_code_proof.json), not the scorer's derivation.
SC6_DEFINES = [["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"]]
SC6_NAMES = ["sgl_muse_wgs_moe_738f2613_wgs_prmt_scales1_wgs_sc6_scales1_sm90a"]
PRMT_DEFINES, PRMT_NAMES = [["-DWGS_PRMT_SCALES=1"]], ["sgl_muse_wgs_moe_738f2613_wgs_prmt_scales1_sm90a"]
LUT_DEFINES, LUT_NAMES = [[]], ["sgl_muse_wgs_moe_738f2613_main_sm90a"]
SEQ = [["main", 32]] * 32 + [["main", 384], ["main", 384], ["main", 256]]   # v14: the 32-row calls, then the one call
V13_SEQ = [["main", 384], ["main", 384], ["main", 256]]   # v13's sequence (no 32-row calls)
# The v12 (two-build, 6afbe2f6) identities, for the v13 cases that must reject them
V12_PATCH, V12_CUDA = "6afbe2f6bdd6579f4c71f4873abf3877", "2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527"
V12_SC6_DEFINES = [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"],
                   ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0",
                    "-DOKC_MRND=2", "-DOKC_DET=1"]]
V12_SC6_NAMES = ["sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a",
                 "sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a"]
V12_SEQ = [["small", 32]] * 32 + [["main", 384], ["main", 384], ["main", 256]]
RESULTS = []


def path():
    return {"defines": copy.deepcopy(SC6_DEFINES), "names": list(SC6_NAMES), "sequence": copy.deepcopy(SEQ), "cuda_sha256": CUDA}


def clean():
    return {b: {"bias": [0.01 * ((-1) ** i) for i in range(32)], "excess": [1e-4] * 32} for b in ("t32", "main")}   # v14


def meter(admitted=True):
    """item_meter (m0e_probe.py:175-177). Part A runs no admission, so it times no verify_banks call (inverse_s empty)."""
    return {"memory": {"max_allocated": 9 << 30, "max_reserved": 11 << 30, "allocated_end": 3 << 30},
            "phases": {"inverse_s": [0.12, 0.11] if admitted else [], "reference_s": [0.3, 0.4]}}


ENV = {"seconds": 31.4, "utc": "2026-11-10T17:20:00Z"}   # run_items' envelope of every item (m0e_probe.py:446)
SERVER = {"enable_two_batch_overlap": False, "enable_single_batch_overlap": False, "enable_pdmux": False,  # publish_judge()
          "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin", "moe_runner_backend": "MoeRunnerBackend.MARLIN"}


def admission(outcome="fast", log=()):
    return {"outcome": outcome, "seconds": 41.2, "log": list(log)}


def defects(builds):
    out = []
    for b in builds:
        # plant() (m0e_probe.py:252-274): both statistics, gate_lib.dose's {steps, rel, moved}, and each defect's own fields
        out += [{"defect": "Q-expert", "build": b, "stat": "bias", "bias": 0.46, "excess": 7e-5,
                 "dose": {"steps": 0.466, "rel": 0.004, "moved": 0.31}, "share": 0.465},
                {"defect": "K-expert", "build": b, "stat": "bias", "bias": 0.69, "excess": 6e-5,
                 "dose": {"steps": 0.7, "rel": 0.0045, "moved": 0.4}, "factor": 1.0 + 3.8e-3},
                {"defect": "K-expert-neg", "build": b, "stat": "bias", "bias": -0.68, "excess": 6e-5,
                 "dose": {"steps": 0.7, "rel": 0.0045, "moved": 0.4}, "factor": 1.0 - 3.8e-3},
                {"defect": "K-scale16", "build": b, "stat": "excess", "bias": -0.09, "excess": 0.024,
                 "dose": {"steps": 5.0, "rel": 0.04, "moved": 0.02}, "same_build": True,
                 "scale_change": {"expert": 5, "channel": 401, "kblocks": 16, "doubled": 16, "halved": 0}},
                {"defect": "O-group16", "build": b, "stat": "excess", "bias": 0.0, "excess": 0.016,
                 "dose": {"steps": 0.5, "rel": 0.9, "moved": 0.004}, "group_start": 400, "row": 167}]
    return out


def hook():
    return {"fast": True, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale"],
            "buffers": sorted(["_fast_moe_w13_bank", "_fast_moe_w2_bank", "_fast_moe_w13_global_scale", "_fast_moe_w2_global_scale",
                               "_fast_moe_norm_weight"]),
            "update_refusal": "Online weight updates are not supported while SGLANG_ENABLE_MUSE_SPARK_FAST_MOE is on ...",
            "forwards": [{"T": T, "finite": True, "equal_to_runner": True} for T in (1, 8, 33, 400)]}


def warm_record():
    """stage_warm (m0e_probe.py:371-417) plus main()'s envelope (:527-531)."""
    sealed = {"main": [0.130, 2.70e-3], "mixed": 0.0625}   # v13: no small gate
    return {"stage": "warm", "started_utc": "2026-11-10T17:05:00Z", "server": dict(SERVER), "built": [84.1],   # v13: one build
            "bounds_before": dict(sealed), "bounds_after": dict(sealed), "bounds_restored": True, "seconds": 260.3,
            "verdict": "DONE", "ended_utc": "2026-11-10T17:09:20Z",
            "throwaway": {"bounds_used": "WARMUP_ONLY (inf) for the main and mixed gates: synthetic weights, not a calibration",
                          "admission": admission(), "path": path(), "clean": clean(), "hook": hook(), **meter()}}


def part_a_items():
    return {}   # v13: no Part A


def decode_rows():
    """m0e_probe.py decode_rows (v14 REPORT ONLY), clean-looking values."""
    def row(t, b, pb):
        return {"T": t, "calls": 32, "finite": True, "per_expert": {"bias": [b * ((-1) ** i) for i in range(32)], "excess": [2e-4] * 32},
                "pooled": {"bias": pb, "excess": 1.5e-4}, "error": None}
    return {"t1": row(1, 0.05, 0.004), "t8": row(8, 0.03, 0.003)}


def part_b_items():
    recs = {}
    for i, t in enumerate(B):
        recs[t] = {"item": t, "part": "B", "admission": admission(), "build": "SC6", "path": path(), "clean": clean(),
                   "defects": defects(("main", "t32")), **meter(), **ENV,   # v14: ten records, 5 x {main, t32}
                   "mixed": {"clean": 0.002, "drop_second_route": 0.37, "weight_pairing": 0.75, "expert_swap": None,
                             "expert_swap_witness": "AdmissionRejected: mixed routes: a row without a local route is not exactly zero",
                             "bound": 0.0625}}
        if i == 0:
            recs[t]["hook"] = hook()
    return recs


def fetch_record(status):
    """The pinned fetcher's state record (hfrange.py:425-441), shaped as its real record of 2026-11-04
    (h200/results/gate_20261104T190317Z/raw_results/fetch/fetch_state.json), for this packet's fetch plan."""
    plan = json.loads((HERE.parent / "manifest/fetch_plan.json").read_text())
    groups = {}
    for it in plan["items"]:
        g = groups.setdefault(it["group"], {"items": 0, "done": 0, "bytes_planned": 0, "bytes_done": 0})
        g["items"] += 1
        g["bytes_planned"] += it["end"] - it["start"]
    for g in groups.values():
        g["done"], g["bytes_done"] = (g["items"], g["bytes_planned"]) if status == "complete" else (0, 0)
    used = sum(g["bytes_done"] for g in groups.values())
    return {"status": status, "started_utc": "2026-11-10T17:05:10Z", "updated_utc": "2026-11-10T17:07:40Z", "elapsed_s": 150.2,
            "cap_bytes": 25000000000, "bytes_used": used, "bytes_reserved": 0, "mb_per_s": 144.74, "items_total": len(plan["items"]),
            "items_done": len(plan["items"]) if status == "complete" else 0, "items_failed": [], "groups": groups,
            "client": {"resolves": 141, "gets": 141, "resets": 0, "http_errors": 0},
            "abort": None if status != "aborted" else {"kind": "budget", "error": "BudgetExceeded: injected", "utc": "2026-11-10T17:07:40Z"},
            "mirror": plan["mirror"], "deadline_epoch": 1794336000.0}


def cleanup_record(verified):
    """rp_verify_cleanup's receipt (rp_lib.sh:115)."""
    return {"verified": verified, "by": "launcher", "container": "m0e_4242_1794335000", "container_absent": verified,
            "scratch": "/var/tmp/m0e_weights_Ab12Cd", "scratch_absent": True, "checked_utc": "2026-11-10T17:21:30Z"}


def stage_env(stage):
    return {"stage": stage, "started_utc": "2026-11-10T17:10:00Z", "server": dict(SERVER), "started_epoch": 1794335400.5,
            "ended_utc": "2026-11-10T17:14:00Z"}


def decode_dir(d: Path, b_items, edit=None):
    """25_decode/ as run_m0e.sh decode_report_only and m0e_probe.py stage_decode leave it (v15 REPORT ONLY): the launcher's
    receipts, the stage record and one record per item Part B admitted. edit(recs, step) may change them first."""
    adm = [t for t, r in b_items.items() if r.get("admission", {}).get("outcome") == "fast"]
    recs = {t: {"item": t, "decode_rows": decode_rows(), "seconds": 1.4, "utc": "2026-11-10T17:16:00Z"} for t in adm}
    step = {"exitcode": "0", "cap": "180", "seconds": "35", "verdict_inputs.txt": "unchanged", "not_run": None,
            "stage": {"stage": "decode", "started_utc": "2026-11-10T17:15:30Z", "items_planned": list(adm), "items_done": list(adm),
                      "items_failed": [], "items_skipped": [], "started_epoch": 1794335730.0, "verdict": "DONE",
                      "ended_utc": "2026-11-10T17:16:05Z"}}
    if edit:
        edit(recs, step)
    dd = d / "25_decode"
    (dd / "run/items").mkdir(parents=True, exist_ok=True)
    if step["not_run"]:
        (dd / "not_run").write_text(step["not_run"] + "\n")
        return
    for k in ("exitcode", "cap", "seconds", "verdict_inputs.txt"):
        if step[k] is not None:
            (dd / k).write_text(step[k] + "\n")
    (dd / "verdict_inputs_before.md5").write_text("0" * 32 + "  ./20_part_b/run/stage_part_b.json\n")
    (dd / "verdict_inputs_after.md5").write_text("0" * 32 + "  ./20_part_b/run/stage_part_b.json\n")
    (dd / "decode.log").write_text("decode: done\n")
    if step["stage"] is not None:
        (dd / "run/stage_decode.json").write_text(json.dumps(step["stage"]))
    for t, r in recs.items():
        (dd / "run/items" / f"{t}.json").write_text(json.dumps(r))


def write(d: Path, w, a_items, b_items, *, fetch="complete", cleanup=True, nvml=True, patch_md5=None, cuda=CUDA,
          w_rc="0", b_stage=None, b_rc="0", b=True, warm_present=True, decode=True, decode_edit=None):
    """v13: no Part A stage and no artifact; Part B's stage record carries no bounds."""
    assert not a_items, "v13 has no Part A items"
    (d / "fetch").mkdir(parents=True)
    if fetch is not None:
        (d / "fetch/fetch_state.json").write_text(json.dumps(fetch_record(fetch)))
    (d / "cleanup_receipt.json").write_text(json.dumps(cleanup_record(cleanup)))
    (d / "patch_md5.txt").write_text((patch_md5 or S.EXPECTED_PATCH_MD5) + "\n")
    (d / "cuda_sha256.txt").write_text(cuda + "\n")
    if nvml:
        (d / "nvml_memory.csv").write_text("2026/11/10 17:01:00.000, 1200 MiB, 143771 MiB, 0 %\n2026/11/10 17:01:00.500, 48000 MiB, 143771 MiB, 97 %\n")
    if warm_present:
        (d / "01_warm/run").mkdir(parents=True)
        (d / "01_warm/exitcode").write_text(w_rc + "\n")
        (d / "01_warm/run/stage_warm.json").write_text(json.dumps(w))
    if b:
        pb = d / "20_part_b"
        (pb / "run/items").mkdir(parents=True)
        (pb / "exitcode").write_text(b_rc + "\n")
        st = {**stage_env("part_b"), "verdict": "DONE", "items_planned": list(B), "items_done": list(b_items), "items_failed": []}
        st.update(b_stage or {})
        st = {k: v for k, v in st.items() if v != "__DROP__"}
        (pb / "run/stage_part_b.json").write_text(json.dumps(st))
        for t, r in b_items.items():
            (pb / "run/items" / f"{t}.json").write_text(json.dumps(r))
        if decode:   # v15 REPORT ONLY: the decode step's own directory, as a passing run leaves it
            decode_dir(d, b_items, decode_edit)


def case(name, want, mutate=None, post=None, **kw):
    w, a, b = warm_record(), part_a_items(), part_b_items()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        if mutate:
            kw.update(mutate(w, a, b) or {})
        try:
            write(d, w, a, b, **kw)
            if post:
                post(d)
            got = S.final(d)
            verdict = json.loads((d / "summary.json").read_text())["verdict"]
        except Exception as exc:  # v7: a scorer crash is recorded as this case failing, never as a pass
            got, verdict = None, f"a crash ({type(exc).__name__}: {str(exc)[:120]})"
    ok = got == S.CODES[want] and verdict == want
    RESULTS.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: want {want}, got {verdict} ({got})", flush=True)


def fallback(b, tag, outcome, log):
    """A Part B item that was not admitted, as the producer writes it: part_b_item returns right after admit()
    (m0e_probe.py:476-478), so the record has its admission, meter and envelope only (v7: producer-shaped)."""
    r = b[tag]
    b[tag] = {"item": r["item"], "part": "B", "admission": admission(outcome, log), "memory": r["memory"],
              "phases": {"inverse_s": [], "reference_s": []}, **ENV}


def defect(r, name, build):
    return next(x for x in r["defects"] if x["defect"] == name and x["build"] == build)


WITNESSES = ("AdmissionRejected: mixed routes: nonfinite kernel output or reference",  # patch.diff selftest.mixed_statistic,
             "AdmissionRejected: mixed routes: a row without a local route is not exactly zero",  # its three raises;
             "AdmissionRejected: mixed routes: nonfinite statistic")  # m0e_probe.py:308 prefixes "AdmissionRejected: "


def v4_cases():
    """Sol's v3 harness review (REVIEW_harness_sol.md B1 and suggestions). Sources of the expected literals:
    - excess is a norm: selftest.block_stats (patch.diff) = L2 of (|delta| - step).clamp_min(0) over the block's
      reference L2, so a negative excess cannot come from the gate: an impossible record, INVALID;
    - the mixed statistic is a norm over a positive route weight x sqrt(H) (selftest.mixed_statistic): same, INVALID;
    - v2 PREREG section 3: "A defect is detected iff its assigned statistic is at or above the bound for its build";
    - v2 PREREG section 4: INCOMPLETE for "an unplanned item"; INVALID for "a nonfinite required statistic" and "a mutant
      without value or witness"; the probe records both statistics of every defect (m0e_probe.py:254) and a witness only
      with a None value (m0e_probe.py:306-308), so anything else is an impossible record, INVALID."""
    # ---- B1: Sol's two exact mutations
    case("V1 Sol: L17.r0 main K-scale16 excess -0.024 (the gate's excess < bound would not reject it)", "INVALID",
         lambda w, a, b: defect(b["L17.r0"], "K-scale16", "main").update(excess=-0.024))

    def negate_excess(w, a, b):
        for r in list(a.values()) + list(b.values()):
            for x in r["defects"]:
                if x["stat"] == "excess":
                    x["excess"] = -x["excess"]
    case("V2 Sol: every excess-designated defect negated", "INVALID", negate_excess)
    case("V2b v13 (was Part A's): one Part B O-group16 excess negated", "INVALID",
         lambda w, a, b: defect(b[B[1]], "O-group16", "main").update(excess=-0.016))
    # ---- B1: completed inventory must equal the planned one
    case("V3 Sol: an unplanned tag L999.r0 in Part B items_done (no item file)", "INCOMPLETE", b_stage={"items_done": B + ["L999.r0"]})
    # ---- B1: valid positive-excess controls (pass before and after the fix)
    case("V4 control: main K-scale16 excess exactly at the main bound 2.70e-3 (detected iff >= bound)", "PASS",
         lambda w, a, b: defect(b[B[1]], "K-scale16", "main").update(excess=2.70e-3))
    case("V4b control: main O-group16 excess just below the main bound (2.69e-3): missed", "FAIL",
         lambda w, a, b: defect(b[B[1]], "O-group16", "main").update(excess=2.69e-3))
    # ---- B1: negative clean excess and negative mixed values are impossible records
    case("V5a a negative warm-up clean excess", "INVALID", lambda w, a, b: w["throwaway"]["clean"]["main"]["excess"].__setitem__(3, -1e-4))
    case("V5c a negative Part B clean excess", "INVALID", lambda w, a, b: b[B[3]]["clean"]["main"]["excess"].__setitem__(5, -1e-4))
    case("V6a a negative mixed clean statistic", "INVALID", lambda w, a, b: b[B[4]]["mixed"].update(clean=-0.002))
    case("V6b a negative mixed mutant statistic", "INVALID", lambda w, a, b: b[B[4]]["mixed"].update(drop_second_route=-0.37))
    # ---- suggestion: the unselected statistic of a defect record
    case("V7a NaN in an unselected statistic (Q-expert's excess)", "INVALID",
         lambda w, a, b: defect(b[B[5]], "Q-expert", "main").update(excess=float("nan")))
    case("V7b NaN in an unselected statistic (K-scale16's bias; v13: Part B, main)", "INVALID",
         lambda w, a, b: defect(b[B[0]], "K-scale16", "main").update(bias=float("nan")))
    case("V7c a negative unselected excess (K-expert's; v13: main)", "INVALID", lambda w, a, b: defect(b[B[6]], "K-expert", "main").update(excess=-6e-5))
    case("V7d an unselected statistic missing (O-group16 without bias)", "INVALID", lambda w, a, b: defect(b[B[6]], "O-group16", "main").pop("bias") and None)
    # ---- suggestion: the AdmissionRejected witness schema
    case("V8a an arbitrary AdmissionRejected witness", "INVALID",
         lambda w, a, b: b[B[7]]["mixed"].update(expert_swap_witness="AdmissionRejected: anything"))
    case("V8b a witness beside a finite mutant value", "INVALID",
         lambda w, a, b: b[B[7]]["mixed"].update(weight_pairing=0.75, weight_pairing_witness=WITNESSES[1]))
    case("V8c a witness without the 'AdmissionRejected: ' prefix", "INVALID",
         lambda w, a, b: b[B[7]]["mixed"].update(expert_swap_witness=WITNESSES[1].split(": ", 1)[1]))
    for i, wit in enumerate(WITNESSES):
        case(f"V8d control: the exact witness {i + 1} of 3 with a None value", "PASS",
             lambda w, a, b, wit=wit: b[B[7]]["mixed"].update(expert_swap=None, expert_swap_witness=wit))
    # ---- v5 (Kimi's v4 review, blocker 3, and the absent-field sweep). A rejection is a RECORDED null value with its
    # witness (PREREG section 5; m0e_probe.py:307 writes rec[name] = None); an absent value is a malformed record, which
    # the verdict table's "a mutant without value or witness" makes INVALID. The probe always writes items_failed
    # (m0e_probe.py:431); a stage record without it is incomplete (v2 table: a planned item failed / a stage crash).
    case("V9a the mutant value key absent beside its exact witness", "INVALID",
         lambda w, a, b: b[B[8]]["mixed"].pop("expert_swap") and None)
    case("V9b control: the same exact witness with an explicit null value", "PASS",
         lambda w, a, b: b[B[8]]["mixed"].update(expert_swap=None))
    case("V10a Part B stage record without its items_failed list", "INCOMPLETE", b_stage={"items_failed": "__DROP__"})
    # ---- v6 truthiness sweep: a value of the wrong type must not stand in for the producer's record. m0e_probe.py:332-334
    # writes natives_freed as a list and update_refusal as the patch's message string (_FAST_MOE_UPDATE_ERROR); :385
    # appends each warm-up build's seconds to the list `built` (v13: one build). v2's verdict table: a failed hook check is
    # FAIL; a warm-up without its builds is not clean, INCOMPLETE.
    case("V11a the hook's natives_freed is a dict keyed by the four tensor names (not a list)", "FAIL",
         lambda w, a, b: b[B[0]]["hook"].update(natives_freed={n: 1 for n in b[B[0]]["hook"]["natives_freed"]}))
    case("V11b the hook's update_refusal is a list holding the message (not a str)", "FAIL",
         lambda w, a, b: b[B[0]]["hook"].update(update_refusal=[b[B[0]]["hook"]["update_refusal"]]))
    case("V11c the warm-up's built is a 1-character string (not the list of the one build's time)", "INCOMPLETE",
         lambda w, a, b: w.update(built="a"))


def dup_key(path: Path, key: str):
    """Rewrite a record with `key` written twice (first a decoy value, then the real one): strict JSON rejects it."""
    rec = json.loads(path.read_text())
    path.write_text("{" + json.dumps(key) + ": " + json.dumps(rec[key]) + ", " + json.dumps(rec)[1:])


def v7_cases():
    """v7 (Yannic 2026-11-08, decision B): strict schemas at load. Sol's v6 review, finding 6 (exact reproductions), then the
    strict-load rules. Expected verdicts from the rule text: v2 PREREG section 4 (INCOMPLETE: a missing memory or phase
    record, a malformed / missing stage record or inventory, the warm-up not clean; INVALID: a failed path check, a
    malformed defect or mutant record, Part B with other bounds; FAIL: the hook check) and PREREG section 5 (v4-v7)."""
    case("W1 Sol v6-6 hook_T_boolean: the hook's first forward width is true (not 1)", "FAIL",
         lambda w, a, b: b[B[0]]["hook"]["forwards"][0].update(T=True))
    case("W2 Sol v6-6 warm_built_invalid_list: warm-up built = [null, {}]", "INCOMPLETE", lambda w, a, b: w.update(built=[None, {}]))
    case("W3 Sol v6-6 items_done_mapping: Part B items_done = {tag: false} (a mapping, not the list)", "INCOMPLETE",
         lambda w, a, b: {"b_stage": {"items_done": {t: False for t in b}}})
    case("W4 Sol v6-6 memory_boolean: an item's memory counts true, true, false", "INCOMPLETE",
         lambda w, a, b: b[B[0]].update(memory={"max_allocated": True, "max_reserved": True, "allocated_end": False}))
    case("W5 Sol v6-6 phase_times_empty_negative: an admitted item's inverse_s [] and reference_s [-1]", "INCOMPLETE",
         lambda w, a, b: b[B[0]].update(phases={"inverse_s": [], "reference_s": [-1]}))
    case("W6 a duplicate JSON key in a Part B item record", "INCOMPLETE", post=lambda d: dup_key(d / f"20_part_b/run/items/{B[5]}.json", "clean"))
    case("W7 a duplicate JSON key in the Part B stage record", "INCOMPLETE", post=lambda d: dup_key(d / "20_part_b/run/stage_part_b.json", "items_done"))
    case("W8 a duplicate JSON key in the warm-up record", "INCOMPLETE", post=lambda d: dup_key(d / "01_warm/run/stage_warm.json", "built"))
    case("W9 a key the producer does not write, in a Part B item", "INCOMPLETE", lambda w, a, b: b[B[3]].update(verdict="PASS"))
    case("W10 a defect statistic written as the int 0 (the probe writes floats)", "INVALID",
         lambda w, a, b: defect(b[B[2]], "O-group16", "main").update(bias=0))
    case("W11 a clean bias written as a bool", "INVALID", lambda w, a, b: b[B[2]]["clean"]["main"]["bias"].__setitem__(0, False))
    case("W12 a launch-sequence token count 384.0 (a float, not the probe's int)", "INVALID",
         lambda w, a, b: b[B[4]]["path"]["sequence"].__setitem__(0, ["main", 384.0]))
    case("W13 a mixed witness that is a list", "INVALID",
         lambda w, a, b: b[B[7]]["mixed"].update(expert_swap_witness=[WITNESSES[1]]))
    case("W15 the probe's items_planned differs from the sealed plan", "INCOMPLETE",
         lambda w, a, b: {"b_stage": {"items_planned": B[:-1]}})
    case("W16 a complete fetch state whose bytes_used is a str", "INCOMPLETE",
         post=lambda d: (d / "fetch/fetch_state.json").write_text(json.dumps({**fetch_record("complete"), "bytes_used": "19 GB"})))
    case("W17 a cleanup receipt verified=true beside container_absent=false (an impossible receipt)", "INCOMPLETE",
         post=lambda d: (d / "cleanup_receipt.json").write_text(json.dumps({**cleanup_record(True), "container_absent": False})))
    case("W18 an admitted Part B item whose phase lists are both empty (it ran verify_banks and _reference)", "INCOMPLETE",
         lambda w, a, b: b[B[6]].update(phases={"inverse_s": [], "reference_s": []}))
    case("W19 a not-admitted Part B item that still carries path and clean records (not the producer's shape)", "INCOMPLETE",
         lambda w, a, b: b[B[9]].update(admission=admission("stock", ["block gate"])))
    case("W21 a refused fetch with a complete, producer-shaped record", "FETCH FAILED CLOSED", fetch="refused")
    case("W22 a warm CRASH record with its error and traceback", "INCOMPLETE",
         lambda w, a, b: w.update(verdict="CRASH", error="RuntimeError: injected", traceback="Traceback ...") or {"w_rc": "4"})
    case("W23 a hook record with an unknown key", "FAIL", lambda w, a, b: b[B[0]]["hook"].update(extra=1))
    case("W24 a defect dose given as {} (no steps, rel, moved)", "INVALID",
         lambda w, a, b: defect(b[B[3]], "K-expert", "main").update(dose={}))
    case("W25 a Part B item whose clean main build has 33 blocks", "INCOMPLETE",
         lambda w, a, b: b[B[3]]["clean"]["main"]["bias"].append(0.01))
    case("W26 control: a not-admitted Part B item exactly as the producer writes it: FAIL (false fallback), not INCOMPLETE",
         "FAIL", lambda w, a, b: fallback(b, B[11], "stock", ["block gate"]))


def v9_cases():
    """v9 limit sweep (Sol's v8 review, finding 3, applied to stage 3): every bound the verdict compares with is sealed
    (MAIN_BOUNDS, MIXED_BOUND, the dose window, the fetch plan; v13: no R and no Part A bounds any more);
    a value the record carries for display must never move a verdict. Rule: v2 PREREG sections 2-4."""
    case("L5 the record's mixed bound says 1.0; the mixed clean statistic 0.1 is above the sealed 0.0625: FAIL", "FAIL",
         lambda w, a, b: b[B[3]]["mixed"].update(bound=1.0, clean=0.1))
    case("L6 the record's mixed bound says 0.01; a mutant at 0.03 is below the sealed 0.0625: not caught, FAIL", "FAIL",
         lambda w, a, b: b[B[3]]["mixed"].update(bound=0.01, drop_second_route=0.03))
    case("L7 the record's mixed bound says 0.01 and every value is within the sealed bound: PASS (display only)", "PASS",
         lambda w, a, b: b[B[3]]["mixed"].update(bound=0.01))


def v13_cases():
    """v13: the one-build identities and record shapes (BOXJOB_HANDOFF.md sections 1, 2, 5); the scorer logic that changed.
    Expected verdicts from the rule text: a failed path check or an impossible / malformed defect record is INVALID; a
    malformed or missing stage record or inventory is INCOMPLETE; a run identity that is not the sealed patch is INVALID."""
    case("X1 the warm-up built two libraries (the two-build producer's `built` of 2 times)", "INCOMPLETE",
         lambda w, a, b: w.update(built=[84.1, 168.2]))
    def two_build_path(w, a, b):
        b[B[2]]["path"].update(defines=copy.deepcopy(V12_SC6_DEFINES), names=list(V12_SC6_NAMES), sequence=copy.deepcopy(V12_SEQ))
    case("X2 an item's path record of the two-build patch (two define lists, two names, 32 x small 32 first)", "INVALID", two_build_path)
    case("X3 the old -DOKC_* SC6 define list in the one-build shape", "INVALID",
         lambda w, a, b: b[B[2]]["path"].update(defines=[list(V12_SC6_DEFINES[0])]))
    case("X4 an item whose 32-row calls are labelled `small` (the two-build producer's label)", "INVALID",
         lambda w, a, b: b[B[2]]["path"].update(sequence=copy.deepcopy(V12_SEQ)))
    case("X5 a clean record that still carries the small build", "INCOMPLETE",
         lambda w, a, b: b[B[2]]["clean"].update(small=copy.deepcopy(b[B[2]]["clean"]["main"])))
    case("X6 the v12 patch md5 6afbe2f6 as the run identity", "INVALID", patch_md5=V12_PATCH)
    case("X7 M0d's CUDA 2db4a3d2 as the run identity", "INVALID", cuda=V12_CUDA)
    def lut(w, a, b):
        b[B[5]].update(build="LUT")
        b[B[5]]["path"].update(defines=copy.deepcopy(LUT_DEFINES), names=list(LUT_NAMES))
    case("X8 control: a LUT item (empty define list, name ..._main_sm90a)", "PASS", lut)
    def prmt(w, a, b):
        b[B[6]].update(build="PRMT")
        b[B[6]]["path"].update(defines=copy.deepcopy(PRMT_DEFINES), names=list(PRMT_NAMES))
    case("X9 control: a PRMT item", "PASS", prmt)
    case("X10 an SC6 define list with the LUT library name", "INVALID",
         lambda w, a, b: b[B[7]]["path"].update(names=list(LUT_NAMES)))
    case("X11 an empty defines list (no build at all)", "INVALID", lambda w, a, b: b[B[8]]["path"].update(defines=[], names=[]))
    case("X12 a defect missed against the sealed main bound only: K-scale16 excess 2.6e-3 (< 2.70e-3)", "FAIL",
         lambda w, a, b: defect(b[B[9]], "K-scale16", "main").update(excess=2.6e-3))


def v14_cases():
    """v14: the restored 32-row iso1024 calls on the one build, judged by the main bounds (Yannic, 2026-11-09;
    BOXJOB_HANDOFF.md section 5). Expected verdicts from the rule text: a clean block outside its bound on an admitted item
    is FAIL; a defect below its bound is not caught, FAIL; a missing required record or run is INCOMPLETE; a path record
    that is not the production order is INVALID."""
    case("Y1 a t32 clean block outside the main bound (excess 0.01) on an admitted item", "FAIL",
         lambda w, a, b: b[B[2]]["clean"]["t32"]["excess"].__setitem__(9, 0.01))
    case("Y2 a t32 clean |bias| exactly at the main bound 0.130 (inside means strictly below)", "FAIL",
         lambda w, a, b: b[B[2]]["clean"]["t32"]["bias"].__setitem__(4, -0.130))
    case("Y3 a t32 defect missed against the main bound: K-scale16 t32 excess 2.6e-3 (< 2.70e-3)", "FAIL",
         lambda w, a, b: defect(b[B[9]], "K-scale16", "t32").update(excess=2.6e-3))
    case("Y4 the t32 clean record missing (v13's record shape)", "INCOMPLETE", lambda w, a, b: b[B[3]]["clean"].pop("t32") and None)
    def no_t32_defects(w, a, b):
        b[B[4]]["defects"] = [x for x in b[B[4]]["defects"] if x["build"] != "t32"]
    case("Y5 the five t32 defect records missing (v13's record shape)", "INCOMPLETE", no_t32_defects)
    case("Y6 v13's sequence without the 32-row calls", "INVALID", lambda w, a, b: b[B[5]]["path"].update(sequence=copy.deepcopy(V13_SEQ)))
    case("Y7 the 32-row calls labelled `t32` in the launch sequence (the one extension's label is `main`)", "INVALID",
         lambda w, a, b: b[B[5]]["path"].update(sequence=[["t32", 32]] * 32 + copy.deepcopy(V13_SEQ)))
    case("Y8 31 instead of 32 calls of 32 rows", "INVALID",
         lambda w, a, b: b[B[5]]["path"].update(sequence=[["main", 32]] * 31 + copy.deepcopy(V13_SEQ)))
    case("Y9 control: a t32 clean |bias| 0.10, inside the main bound 0.130 (above v12's small-build bound 0.064)", "PASS",
         lambda w, a, b: b[B[6]]["clean"]["t32"]["bias"].__setitem__(4, 0.10))
    case("Y10 control: a t32 defect caught only by the main bound: K-scale16 t32 excess exactly 2.70e-3", "PASS",
         lambda w, a, b: defect(b[B[7]], "K-scale16", "t32").update(excess=2.70e-3))


def junit_xml(n, failed=(), skipped=(), suite="test_muse_spark_wgs"):
    """A pytest JUnit file of n cases (the shape pytest 7-9 writes)."""
    cases = []
    for i in range(n):
        inner = '<failure message="assert">AssertionError</failure>' if i in failed else (
            '<skipped type="pytest.skip" message="the WGS kernel is sm_90a only" />' if i in skipped else "")
        cases.append(f'<testcase classname="test.registered.{suite}" name="test_case[{i}]" time="0.5">{inner}</testcase>')
    return ('<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests"><testsuite name="pytest" errors="0" '
            f'failures="{len(failed)}" skipped="{len(skipped)}" tests="{n}" time="300.0">' + "".join(cases) + "</testsuite></testsuites>")


def companion_dir(d: Path, kind="pass"):
    """40_companion/ as box/report_only.sh leaves it (v14 REPORT ONLY; v15: its own tree copy). kind: pass | gpu_fail |
    timeout | no_junit | not_run."""
    c = d / "40_companion"
    c.mkdir(parents=True, exist_ok=True)
    (c / "started_utc.txt").write_text("2026-11-10T17:22:00Z\n")
    for k, v in (("tree.rc", "0"), ("tree.seconds", "9"), ("tree.cap", "180"), ("tree_removed.txt", "removed")):   # v15
        (c / k).write_text(v + "\n")
    if kind == "not_run":
        (c / "not_run").write_text("not run: the companion container did not start (container_run.err)\n")
        return c
    (c / "container_name.txt").write_text("m0e_comp_4242_1794336000\n")
    (c / "container_final.txt").write_text("absent\n")
    (c / "pytest_version.log").write_text("8.3.4\n")
    (c / "pytest_version.rc").write_text("0\n")
    for run, n, sec in (("cpu_companion", 72, 9), ("gpu_companion", 141, 351)):
        (c / f"{run}.cap").write_text(("120" if run.startswith("cpu") else "600") + "\n")
        (c / f"{run}.seconds").write_text(f"{sec}\n")
        (c / f"{run}.log").write_text(f"{n} passed in {sec}.00s\n")
        (c / f"{run}.rc").write_text("0\n")
        (c / f"{run}.xml").write_text(junit_xml(n))
    if kind == "gpu_fail":
        (c / "gpu_companion.rc").write_text("1\n")
        (c / "gpu_companion.xml").write_text(junit_xml(141, failed=(5, 90)))
        (c / "gpu_companion.log").write_text("2 failed, 139 passed\n")
    elif kind == "timeout":
        (c / "gpu_companion.rc").write_text("124\n")
        (c / "gpu_companion.seconds").write_text("600\n")
        (c / "gpu_companion.xml").unlink()
    elif kind == "no_junit":
        (c / "gpu_companion.xml").unlink()
    (c / "companion.json").write_text(json.dumps({"report_only": True, "fixture": kind}))
    return c


def ro_case(name, want, ro_mutate=None, base_mutate=None, finding=None, post=None, **kw):
    """v14 REPORT ONLY: the same records scored twice, without and with the report-only change (v15: ro_mutate(recs, step)
    on the decode step's records, post on the directory). Same exit code, byte-identical summary.json, the expected
    verdict, and (if given) a report_only.json finding containing `finding`."""
    out = []
    for with_ro in (False, True):
        w, a, b = warm_record(), part_a_items(), part_b_items()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            k = dict(kw)
            if base_mutate:
                k.update(base_mutate(w, a, b) or {})
            if with_ro and ro_mutate:
                k["decode_edit"] = ro_mutate
            try:
                write(d, w, a, b, **k)
                if with_ro and post:
                    post(d)
                got = S.final(d)
                summ = (d / "summary.json").read_text()
                rep = json.loads((d / "report_only.json").read_text()) if (d / "report_only.json").exists() else {}
                md = (d / "SUMMARY.md").read_text()
            except Exception as exc:  # a crash fails the case
                got, summ, rep, md = None, f"crash {type(exc).__name__}: {exc}", {}, ""
        out.append((got, summ, rep, md))
    (g0, s0, _, _), (g1, s1, rep, md) = out
    verdict = json.loads(s1)["verdict"] if s1.startswith("{") else s1
    found = finding is None or any(finding in f for f in rep.get("findings", []))
    ok = g0 == g1 == S.CODES[want] and s0 == s1 and verdict == want and found and "Report only: no verdict input" in md
    RESULTS.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: want {want}, got {verdict} ({g1}); exit and summary.json unchanged "
          f"{g0 == g1 and s0 == s1}; finding {finding!r} {'present' if found else 'MISSING'}", flush=True)


def v14_report_only_cases():
    """v14 REPORT ONLY (Yannic, 2026-11-09): the decode rows and the companion GPU test never move a verdict. v15: the decode
    rows are the decode step's own records (25_decode/), so the edits below act on those."""
    def pe(tag, t, key, i, v):
        def f(recs, step):
            recs[tag]["decode_rows"][t]["per_expert"][key][i] = v
        return f
    ro_case("Z1 a T=1 per-expert excess 0.01 (3.7x the main bound) is a report-only finding; the verdict stays PASS", "PASS",
            pe(B[2], "t1", "excess", 7, 0.01), finding="T=1: per-expert OUT OF THE MAIN BOUNDS")
    def nonfinite(recs, step):
        r = recs[B[3]]["decode_rows"]["t8"]
        r.update(finite=False)
        r["pooled"]["excess"] = float("nan")
        r["per_expert"]["bias"][0] = float("inf")
    ro_case("Z2 a nonfinite T=8 output and statistics: report-only findings; the verdict stays PASS", "PASS", nonfinite,
            finding="T=8: NONFINITE kernel output")
    def errored(recs, step):
        recs[B[4]]["decode_rows"]["t1"].update(per_expert=None, pooled=None, finite=None, error="RuntimeError: CUDA error: injected")
    ro_case("Z3 a T=1 row that raised: its error is a report-only finding; PASS", "PASS", errored, finding="RuntimeError: CUDA error")
    ro_case("Z4 decode rows missing for an admitted item: a report-only finding; PASS", "PASS",
            lambda recs, step: recs.pop(B[5]) and None, finding="no record for an admitted item")
    ro_case("Z5 decode rows malformed (a string): a report-only finding; PASS", "PASS",
            lambda recs, step: recs[B[6]].update(decode_rows="garbage"), finding="malformed record")
    def extra(recs, step):
        recs[B[7]]["decode_rows"]["t1"].update(T=2, surplus=1)
    ro_case("Z6 decode rows with a wrong width and an extra field: report-only finding; PASS", "PASS", extra, finding="malformed record")
    ro_case("Z7 pooled T=1 |bias| 0.2 (1.5x): a report-only finding; PASS", "PASS",
            lambda recs, step: recs[B[8]]["decode_rows"]["t1"]["pooled"].update(bias=-0.2), finding="T=1: pooled OUT OF THE MAIN BOUNDS")
    ro_case("Z8 v15: the decode step not run (too little spare time before the mandatory reserve): a finding; PASS", "PASS",
            lambda recs, step: step.update(not_run="not run: 150 s left before the mandatory cleanup and scoring reserve"),
            finding="decode rows NOT RUN: not run: 150 s left")
    def fail_base(w, a, b):
        b[B[2]]["clean"]["t32"]["excess"][9] = 0.01
    def bad_rows(recs, step):
        for t in B[:5]:
            recs[t]["decode_rows"]["t1"]["per_expert"]["excess"] = [float("nan")] * 32
    ro_case("Z9 a FAIL run (Y1's t32 clean block) stays FAIL with the same findings whatever its decode rows say", "FAIL",
            bad_rows, base_mutate=fail_base, finding="NONFINITE per-expert statistic")
    ro_case("Z10 an INCOMPLETE run (fetch state missing) stays INCOMPLETE with the same findings", "INCOMPLETE", bad_rows,
            finding="NONFINITE per-expert statistic", fetch=None)
    for kind in ("pass", "gpu_fail", "timeout", "no_junit", "not_run"):
        ro_case(f"Z11 {kind}: a 40_companion directory ({kind}) next to the records changes nothing the scorer writes", "PASS",
                post=lambda d, kind=kind: companion_dir(d, kind))
    def failing_report(d):
        (d / "20_part_b/run/items" / f"{B[0]}.json").write_text((d / "20_part_b/run/items" / f"{B[0]}.json").read_text())
    real = getattr(S, "report_only", None)   # absent on an older scorer (the fail-first runs): the case then fails, not crashes
    S.report_only = lambda results: (_ for _ in ()).throw(RuntimeError("injected report failure"))
    try:
        ro_case("Z12 the report-only section raising inside final(): the verdict and summary.json are unaffected", "PASS",
                post=failing_report)
    finally:
        if real is None:
            del S.report_only
        else:
            S.report_only = real
    # Z13: the margins section reads the two iso1024 runs apart, from the records' literal values
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        w, a, b = warm_record(), part_a_items(), part_b_items()
        b[B[1]]["clean"]["t32"]["excess"][3] = 1.35e-3            # 0.5 x 2.70e-3, t32 only
        write(d, w, a, b)
        S.final(d)
        ok = (d / "report_only.json").exists()   # absent on an older scorer: the case fails, it does not crash
        if ok:
            rep = json.loads((d / "report_only.json").read_text())
            m = rep["margins"]["items"][B[1]]
            ms = rep["margins"]["summary"]
            ok = (abs(m["t32"]["clean_excess_x_bound"] - 0.5) < 1e-9 and abs(m["t1024"]["clean_excess_x_bound"] - 1e-4 / 2.70e-3) < 1e-9
                  and abs(m["t32"]["clean_bias_x_bound"] - 0.01 / 0.130) < 1e-9 and len(rep["margins"]["items"]) == len(B)
                  and abs(ms["t32"]["clean_excess_x_bound"][1] - 0.5) < 1e-9 and abs(ms["t1024"]["clean_excess_x_bound"][1] - 1e-4 / 2.70e-3) < 1e-9
                  and m["t32"]["weakest_defect_x_bound"] > 1 and m["t1024"]["weakest_defect_x_bound"] > 1
                  and len(rep["decode_rows"]["items"]) == len(B) and rep["decode_rows"]["summary"]["T1"]["items"] == len(B)
                  and not rep["findings"])
        RESULTS.append(("Z13", ok))
        print(f"{'OK  ' if ok else 'FAIL'} Z13 margins: t32 and t1024 apart per item and as [min, max] (t32 excess 0.5 x on "
              f"{B[1]}, t1024 {1e-4 / 2.70e-3:.4f} x), weakest defects above 1 x, decode rows for all {len(B)} items, no finding",
              flush=True)
    def dup(d):
        p = d / "25_decode/run/items" / f"{B[11]}.json"
        p.write_text(p.read_text().replace('"t1": {"T": 1,', '"t1": {"T": 1, "T": 1,', 1))
    ro_case("Z14 v15: a duplicate key inside a decode record makes only that report-only file malformed; the verdict stays "
            "PASS (v14's parse-layer exception is gone)", "PASS", post=dup, finding="malformed record")
    def timed_out(recs, step):
        for t in B[12:]:
            recs.pop(t)
        step.update(exitcode="124", seconds="205")
        step["stage"]["items_done"] = [t for t in step["stage"]["items_done"] if t not in B[12:]]
        step["stage"]["items_failed"] = [{"item": t, "why": "NO TIME"} for t in B[12:]]
    ro_case("Z15 v15: the decode step timed out after 12 items: report-only findings; PASS", "PASS", timed_out,
            finding="decode step TIMED OUT: exit 124")
    ro_case("Z16 v15: the decode step changed a verdict input and the launcher restored it: a prominent report-only finding; PASS",
            "PASS", lambda recs, step: step.update(**{"verdict_inputs.txt": "RESTORED: the report-only process changed a verdict "
                                                       "input; the archive taken before it was put back"}),
            finding="decode step and the verdict inputs: RESTORED")
    def cuda_err(recs, step):
        recs.pop(B[0])
        step["stage"]["items_done"].remove(B[0])
        step["stage"]["items_failed"] = [{"item": B[0], "why": "ERROR AcceleratorError: CUDA error: an illegal memory access"}]
    ro_case("Z17 v15: a CUDA error on one item in the decode process: its failure is a report-only finding; PASS", "PASS",
            cuda_err, finding=f"decode rows {B[0]}: ERROR AcceleratorError")
    def v14_shape(w, a, b):
        b[B[3]]["decode_rows"] = decode_rows()
    case("Z18 v15: a Part B item record that still carries v14's `decode_rows` is malformed under the strict schema (the v15 "
         "producer never writes it): INCOMPLETE", "INCOMPLETE", v14_shape)


def main() -> int:
    case("S0 a complete clean run", "PASS")
    # ---- the reviewers' fabricated cases (Sol R1, Kimi B1, T3's list)
    case("R1 warm stage exit 137 with no successful warm record", "INCOMPLETE",
         lambda w, a, b: w.update(verdict="CRASH") or {"w_rc": "137"})
    case("R2 warm stage CRASH record", "INCOMPLETE", lambda w, a, b: w.update(verdict="CRASH", error="RuntimeError: injected"))
    case("R3 warm stage missing", "INCOMPLETE", warm_present=False)
    case("R4 warm bounds not restored", "INVALID", lambda w, a, b: w.update(bounds_restored=False))
    case("R4b v13: warm-up bounds_after with a small gate (the one-build warm-up has none)", "INVALID",
         lambda w, a, b: w["bounds_after"].update(small=[float("inf"), float("inf")]) and None)
    case("R4c v13: warm-up bounds_before with calibrated small bounds (no such gate)", "INVALID",
         lambda w, a, b: w["bounds_before"].update(small=[0.02, 5e-4]) and None)
    case("R4d warm-up left the main gate open", "INVALID", lambda w, a, b: w["bounds_after"].update(main=[float("inf"), float("inf")]) and None)
    case("R4e warm-up left the mixed gate open", "INVALID", lambda w, a, b: w["bounds_after"].update(mixed=float("inf")) and None)
    case("R5 warm admission fell back", "INCOMPLETE", lambda w, a, b: w["throwaway"]["admission"].update(outcome="stock"))
    case("R6 refused fetch", "FETCH FAILED CLOSED", fetch="refused")
    case("R7 missing fetch state", "INCOMPLETE", fetch=None)
    def empty_launch(w, a, b):
        for r in list(a.values()) + list(b.values()):
            r["path"]["sequence"] = []
    case("R8 empty launch arrays (path ok claimed by nobody)", "INVALID", empty_launch)
    def swapped(w, a, b):
        for r in b.values():
            r["path"]["sequence"] = [["main", 32]] * 32 + [["main", 256], ["main", 384], ["main", 384]]
    case("R9 v13: the one build's chunks in another order (256 / 384 / 384)", "INVALID", swapped)
    def swapped_names(w, a, b):
        b[B[3]]["path"]["names"] = list(PRMT_NAMES)
    case("R10 v13: an SC6 item recording the PRMT library's name", "INVALID", swapped_names)
    def no_clean(w, a, b):
        for r in b.values():
            r.pop("clean")
    case("R11 every Part B clean record removed", "INCOMPLETE", no_clean)
    case("R12 NaN in a Part B main-build clean bias", "INVALID", lambda w, a, b: b[B[2]]["clean"]["main"]["bias"].__setitem__(4, float("nan")))
    case("R13 a Part B clean block outside its bound on an admitted item", "FAIL",
         lambda w, a, b: b[B[2]]["clean"]["main"]["excess"].__setitem__(9, 0.01))
    def mixed_100(w, a, b):
        for r in b.values():
            r["mixed"]["clean"] = 100.0
    case("R14 every Part B mixed clean statistic 100", "FAIL", mixed_100)
    case("R15 v13: a Part B stage record that still carries the two-build producer's small_bounds and bounds_sha256 (keys "
         "the one-build producer does not write: a malformed stage record)", "INCOMPLETE",
         b_stage={"small_bounds": [0.064, 0.0027], "bounds_sha256": "0" * 64})
    def fake_hook(w, a, b):
        b[B[0]]["hook"].update(natives_freed=["a", "b", "c", "d"], buffers=["1", "2", "3", "4", "5"],
                               forwards=[{"T": 999, "finite": True, "equal_to_runner": True}] * 4)
    case("R17 fictitious hook native / buffer names and width 999", "FAIL", fake_hook)
    def inf_mutants(w, a, b):
        for m in ("drop_second_route", "weight_pairing", "expert_swap"):
            b[B[1]]["mixed"][m] = float("inf")
        b[B[1]]["mixed"].pop("expert_swap_witness", None)
    case("R18 unwitnessed infinite mutant statistics", "INVALID", inf_mutants)
    def dup_defect(w, a, b):
        b[B[4]]["defects"].append(copy.deepcopy(b[B[4]]["defects"][0]))
    case("R19 a duplicate defect record", "INVALID", dup_defect)
    def unplanned_defect(w, a, b):
        b[B[4]]["defects"].append({"defect": "Q-row", "build": "main", "stat": "bias", "bias": 1.0, "excess": 0.0, "dose": {"rel": 1}})
    case("R20 an unplanned defect record", "INVALID", unplanned_defect)
    case("R21 a missing memory record", "INCOMPLETE", lambda w, a, b: b[B[6]].pop("memory") and None)
    case("R22 no NVML memory samples", "INCOMPLETE", nvml=False)
    case("R23 a run identity that is not the sealed patch", "INVALID", patch_md5="f" * 32)
    case("R24 a CUDA that is not the one-build patch's", "INVALID", cuda="e" * 64)
    case("R25 the warm-up hook missing its rank-uniform update refusal", "FAIL",
         lambda w, a, b: w["throwaway"]["hook"].update(update_refusal=None))
    # ---- carried from round 1
    case("S1 a missing Part B item", "INCOMPLETE", lambda w, a, b: b.pop(B[3]) and None)
    case("S2 a duplicate item", "INCOMPLETE", b_stage={"items_done": B + [B[0]]})
    def no_main(w, a, b):
        for r in b.values():
            r["defects"] = [x for x in r["defects"] if x["build"] != "main"]
    case("S3 v13: an absent build (no main-build defects)", "INCOMPLETE", no_main)
    case("S4 an invalid dose", "INVALID", lambda w, a, b: b[B[5]]["defects"][0]["dose"].update(steps=0.2))
    case("S5 NaN in a required statistic", "INVALID", lambda w, a, b: b[B[6]]["defects"][3].update(excess=float("nan")))
    def small_too(w, a, b):
        for r in b.values():
            r["defects"] += [{**x, "build": "small"} for x in r["defects"]]
    case("S6 v13: small-build defect records beside the main ones (a build the one-build patch does not have)", "INVALID", small_too)
    case("S7 an exact-check failure on a clean item (falls back)", "FAIL",
         lambda w, a, b: fallback(b, B[2], "stock", ["stock Marlin (AdmissionRejected: repack is not lossless)"]))
    case("S8 a clean false fallback", "FAIL", lambda w, a, b: fallback(b, B[9], "stock", ["block gate"]))
    case("S9 a Part B crash", "INCOMPLETE", b_stage={"verdict": "CRASH", "error": "RuntimeError: injected"}, b_rc="4")
    case("S10 a Part B timeout (killed by its cap)", "INCOMPLETE", b_rc="137")
    case("S12 a missed required defect", "FAIL", lambda w, a, b: b[B[4]]["defects"][3].update(excess=0.001))
    case("S13 a missed mixed-route mutant", "FAIL", lambda w, a, b: b[B[7]]["mixed"].update(drop_second_route=0.03))
    case("S14 cleanup not verified", "INCOMPLETE", cleanup=False)
    case("S15 the fetch failed closed (aborted)", "FETCH FAILED CLOSED", fetch="aborted")
    def leftover_part_a(d):
        (d / "10_part_a").mkdir()
        (d / "10_part_a/small_bounds.json").write_text('{"separable": false}')
    case("S16 v13 control: a leftover 10_part_a artifact is never read (no Part A in the verdict)", "PASS", post=leftover_part_a)
    case("S18 an integrity failure on a clean item", "FAIL", lambda w, a, b: fallback(b, B[1], "integrity: bank bytes changed", []))
    case("S19 the hook-path record missing", "INCOMPLETE", lambda w, a, b: b[B[0]].pop("hook") and None)
    case("S19b the real hook forward differs from the runner", "FAIL", lambda w, a, b: b[B[0]]["hook"]["forwards"][2].update(equal_to_runner=False))
    case("S20 v13 (was Part A's): a Part B item's path names another CUDA", "INVALID", lambda w, a, b: b[B[0]]["path"].update(cuda_sha256="0" * 64))
    def unplanned(w, a, b):
        b["L99.r0"] = copy.deepcopy(b[B[1]])
        b["L99.r0"]["item"] = "L99.r0"
    case("S22 an unplanned extra item", "INCOMPLETE", unplanned)
    v4_cases()
    v7_cases()
    v9_cases()
    v13_cases()
    v14_cases()
    v14_report_only_cases()
    n = sum(ok for _, ok in RESULTS)
    print(f"M0E_SCORER_FIXTURES {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
