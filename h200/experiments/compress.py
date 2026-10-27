"""OBSOLETE FOR THE NEXT SESSION (2026-10-24 ~14:20 UTC refresh): the next rental runs plan `next` (experiments/next_session.py, order_next.txt, PLAN_NEXT.md) on the CURRENT board files (h200/BOARD.json). The entries below stay selectable only as --day saturday / --day sunday (their "60"/"120" tags were removed, so a plain go.sh no longer mixes them in); they reference round-2/3 files that are no longer on the board.

compress track: lossless 12-bit BF16 weight planes (dev/compress, MEASUREMENT ONLY -- adoption is Yannic's call).

What the judge already answered (do not re-buy): Triton decode-in-kernel loses everywhere (592f4a00); CUDA czk
(fragment-ordered 12-bit planes, exact 6-op decode, CSR exception patch) decodes bit-exactly on the H200 and decode is
~free (4.01 vs 3.88 TB/s raw vs decoded, +0.1-0.4 us in-GEMM), but czk's register-prefetch structure loses 0.4-8.8 us to
the round-1 Triton incumbent (18233e6c). Still queued on the judge: cz_check3 17e88335 (cp.async ring, modes 5/6) and
cz_check4 64125780 (two row tiles per warp, modes 7/8). Meanwhile the bf16 best moved to lsk (register-direct mma.sync
fragments, b157635c 1.279x), the same structural family as czk, and the bf16 notes call compression "the biggest
remaining lever for m <= 32".

Tags: `_day` = "saturday" (the ~6-minute block) or "sunday"; `_rule` = the decision rule (also inside `decides`).
Day selection (Integrate, 2026-10-24): plans=("saturday"|"sunday", "60", "120") like every other track, i.e.
`go.sh N --day saturday|sunday`. OKC_DAY=saturday|sunday|all still narrows further (unset = both days enabled);
needs_code entries are enabled only once their tool / pinned module exists
(tools/run_if_built.py exits 3 = "skipped" otherwise). Filter alternative: --only 'compress.sat.*' / 'compress.sun.*'.

Files: h200/candidates/compress/pinned/ (snapshots + pins.json with source path + sha256), tools/ (drivers), notes in
h200/notes/compress.md. Saturday order (by value): sat.lsk_bytes (P2, gates the lsk-cz build; builds lsk ~20 s and
warms its cache) -> sat.cz2_lab (P2) -> sat.ncu_czk (P3, reads sat.cz2_lab's summary for the czk configs).
"""
import os
from pathlib import Path

from common import shell

T = "{h200}/candidates/compress/tools"
HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "candidates" / "compress" / "tools"
PINNED = HERE.parent / "candidates" / "compress" / "pinned"
DAY = os.environ.get("OKC_DAY", "").strip().lower()
# Integrate (2026-10-24): day selection is the toolkit-wide `plans` tag (go.sh --day saturday|sunday ->
# run_all --plan-name). OKC_DAY still works as an extra filter (go.sh passes it into the container), unset = both.
SAT = DAY in ("", "sat", "saturday", "all")
SUN = DAY in ("", "sun", "sunday", "all")
PLANS_SAT, PLANS_SUN = ("saturday",), ("sunday",)  # 2026-10-24 refresh: "60"/"120" removed (compression PARKED)


def built(name: str) -> bool:
    """needs_code gate: tools/<name>.py, pinned/<lab>.py (lab:<lab>) or sunday/<cand>.py (cand:<cand>) exists."""
    if name.startswith("lab:"):
        return (PINNED / f"{name[4:]}.py").exists()
    if name.startswith("cand:"):
        return (HERE.parent / "candidates" / "compress" / "sunday" / f"{name[5:]}.py").exists()
    return (TOOLS / f"{name}.py").exists()


def sat(name, cmd, rule, **kw):
    return shell("compress", f"sat.{name}", cmd, enabled=SAT, plans=PLANS_SAT, _day="saturday", _rule=rule, **kw)


def sun(name, cmd, rule, needs_code=None, **kw):
    return shell("compress", f"sun.{name}", cmd, enabled=SUN and (needs_code is None or built(needs_code)),
                 plans=PLANS_SUN, _day="sunday", _rule=rule, _needs_code=needs_code, **kw)


R_LAB = ("exact_all must be True on the H200 (else stop all compression work: format bug). If any shape has "
         "margin_vs_best >= +0.3 us (inc - best compressed, minus cand_r2c's judge gain over the Triton board file) -> "
         "Sunday: fold that czk mode into a bf16 candidate for those shapes (needs_code); else czk is dead and "
         "compression continues only as lsk-cz (gated by sat.lsk_bytes). calib_inc_ratio outside [0.97, 1.03] -> "
         "read in-run deltas only.")
R_BYTES = ("proj_gain_pct (lsk-cz upper bound on cand_r2c's judge times, saving25 - 0.5 us patch/decode allowance) "
           ">= 3.0 -> build lsk-cz tonight and run sun.lskcz_lab first on Sunday; 1.5-3.0 -> build it only for the "
           "shapes with saving25 - 0.5 >= 1 us; < 1.5 -> park compression for bf16_proj (format solved, kernel gain "
           "absent) and say so to Yannic.")
R_NCU = ("czk1 (compressed) DRAM-bound (>= 70 % DRAM) with issue < 50 % at pooler m1 -> decode stays free under "
         "ncu: lsk-cz reuses czk's exact 6-op decode unchanged; issue/ALU-bound -> lsk-cz needs the cheaper decode "
         "(fewer ops per weight) or more warps; czk latency-bound (long_scoreboard) while lsk is DRAM-bound at the "
         "same shape -> x-fragment latency is czk's limiter: no more czk-structure work (modes 9/10 stay parked). "
         "read_vs_ideal of czk1 > 1.05 -> planes are over-fetched (fix the plane layout before lsk-cz).")

EXPERIMENTS = [
    # ------------------------------------------------------------------ SATURDAY (~5.6 min incl. builds)
    sat("cz2_lab", ["{py}", f"{T}/cz_lab.py", "--out", "{out}", "--budget", "240"], R_LAB,
        phase="P2", priority=45, est_s=110, timeout_s=420,
        decides="czk compressed vs Triton incumbent at m 1/8/16/32 x qkv/o/pooler/unpooler incl. the still-queued "
                "cp.async-ring / 2-row modes (judge checks 17e88335, 64125780), plain-bf16 control, H200 bit-exact "
                "self-check, decode-only throughput, rental-vs-judge calibration of the lab (vs 18233e6c). RULE: "
                + R_LAB),
    sat("lsk_bytes", ["{py}", f"{T}/lsk_bytes.py", "--out", "{out}"], R_BYTES,
        phase="P2", priority=44, est_s=75, timeout_s=360,
        decides="how much of lsk's time (bf16 best kernel, 1.279x) scales with weight bytes on its 13 shapes "
                "(100/75/50 % of the bytes, same config): the upper bound of a compressed lsk ('lsk-cz'), projected "
                "onto cand_r2c's judge times. RULE: " + R_BYTES),
    sat("ncu_czk", ["bash", f"{T}/cz_ncu.sh", "--out", "{out}", "--shapes", "pooler:1,pooler:32", "--from",
                    "{results}/exp/compress.sat.cz2_lab/cz_lab_summary.json", "--full-count", "2"], R_NCU,
        phase="P3", priority=45, est_s=150, timeout_s=480, needs=("gpu", "ncu"),
        decides="ncu fast set on Triton inc / czk compressed / czk plain / czk cp.async ring / lsk at pooler m1 and "
                "m32 + full set on 2 czk launches: is the compressed kernel DRAM-, issue/ALU- or latency-bound? "
                "RULE: " + R_NCU),
    # ------------------------------------------------------------------ SUNDAY (priority order; needs_code gated)
    sun("lskcz_lab", ["{py}", f"{T}/run_if_built.py", "lskcz_lab", "--out", "{out}"],
        "lskcz - lsk <= -0.3 us in-run at a shape (bit-exact, probe rows exact) -> that shape goes into the lsk-cz "
        "bf16 candidate (sun.lskcz_replica); no shape -> park compression for bf16_proj.",
        needs_code="lskcz_lab", phase="P2", priority=20, est_s=150, timeout_s=480,
        decides="NEEDS_CODE tools/lskcz_lab.py: lsk kernel streaming czk's 12-bit planes re-laid into lsk's fragment "
                "order (8 B low bytes + 4 B nibbles per lane per k16 block), czk's exact decode, CSR exception patch "
                "after the in-CTA / DSMEM reduce; timed vs pinned lsk on the 13 lsk shapes + m 2/4/12/24 + "
                "c2_exact-style bit-exact check. RULE: adopt per shape if >= 0.3 us faster in-run."),
    sun("lskcz_replica", ["{py}", f"{T}/run_if_built.py", "cand:10_lskcz", "--problem", "bf16", "--vs",
                          "h200/candidates/compress/pinned/cand_r2g.py", "--no-tests", "--check", "all",
                          "--out", "{out}"],
        "paired speedup vs cand_r2g >= +1 % with tests passing -> propose an okc check of the frozen file to Yannic "
        "(adoption is his call); < +1 % -> park.",
        needs_code="cand:10_lskcz", phase="P2", priority=22, est_s=200, timeout_s=600,
        decides="NEEDS_CODE h200/candidates/compress/sunday/10_lskcz.py: cand_r2g + lsk-cz dispatch on the shapes "
                "sun.lskcz_lab adopted, prepare-time coverage guard (non-finite weights or exceptions > 1e-3 -> plain "
                "lsk), paired judge-replica duel vs cand_r2g (all shapes, every repetition checked)."),
    sun("lskcz_tests", ["{py}", f"{T}/run_if_built.py", "cand:10_lskcz", "--problem", "bf16", "--tests-only",
                        "--out", "{out}"],
        "all judge tests pass (incl. the power-of-two probe rows within 0.1 %) -> the duel result counts; any fail -> "
        "the candidate is not proposed.",
        needs_code="cand:10_lskcz", phase="P2", priority=21, est_s=60, timeout_s=300,
        decides="NEEDS_CODE (as sun.lskcz_replica): the bf16 judge tests on the lsk-cz candidate"),
    sun("lskcz_nearby", ["{py}", f"{T}/run_if_built.py", "cand:10_lskcz", "--problem", "bf16", "--nearby-only",
                         "--no-tests", "--no-baseline", "--out", "{out}"],
        "nearby geo-mean within 2 % of cand_r2g's nearby run (bf16.nearby.*) -> robust; worse -> fix the guard / "
        "dispatch before proposing (final review reruns nearby shapes).",
        needs_code="cand:10_lskcz", phase="P2", priority=60, est_s=150, timeout_s=480,
        decides="NEEDS_CODE (as sun.lskcz_replica): robustness of the lsk-cz candidate on nearby m"),
    sun("ncu_lskcz", ["bash", f"{T}/cz_ncu.sh", "--out", "{out}", "--shapes", "pooler:1,qkv_gate:1",
                      "--full-count", "1"],
        "lsk-cz at >= 85 % of lsk's DRAM % with 75 % of the bytes -> structure transferred; else read its stalls "
        "before more tuning.",
        needs_code="lskcz_lab", phase="P3", priority=40, est_s=150, timeout_s=480, needs=("gpu", "ncu"),
        decides="NEEDS_CODE: cz_ncu_drv.py gains an 'lskcz' kernel once tools/lskcz_lab.py exists (same launcher); "
                "until then this re-profiles czk/lsk at pooler m1 + qkv m1."),
    sun("czk_ctap_lab", ["{py}", f"{T}/cz_lab.py", "--lab", "lab_cz2_ctap", "--only", "c2_exact,c2_main",
                         "--out", "{out}"],
        "only if sat.ncu_czk says czk is latency-bound AND lsk-cz is not built: a CTA-shared cp.async x ring "
        "(modes 9/10) that beats Triton inc at >= 4 shapes revives czk; else drop czk for good.",
        needs_code="lab:lab_cz2_ctap", phase="P2", priority=40, est_s=110, timeout_s=420,
        decides="NEEDS_CODE pinned/lab_cz2_ctap.py: wire czk modes 9/10 (pinned/czk_wip_modes9_10.cu, compiles for "
                "sm_90 via NVRTC, 0 spills) into lab_cz2_tmpl (GEMM_INST, smem = U x (warps x W stage + x stage), "
                "sweep tags X/Y), regenerate, compute-sanitizer locally, pin + add to pins.json."),
    sun("lsk_bytes_nearby", ["{py}", f"{T}/lsk_bytes.py", "--out", "{out}", "--shapes",
                             "pooler:2,pooler:4,pooler:12,pooler:24,qkv_gate:4,qkv_gate:12,unpooler:4,router:4"],
        "run only if Saturday's proj_gain_pct >= 1.5: saving25 at nearby m within 30 % of the bucket's -> the "
        "projection holds off the scored shapes.",
        phase="P4", priority=60, est_s=70, timeout_s=300,
        decides="nearby-m robustness of the lsk-cz upper bound (final review reruns nearby shapes)"),
    sun("cz2_lab_rep", ["{py}", f"{T}/cz_lab.py", "--only", "c2_main", "--out", "{out}", "--budget", "200"],
        "run only if Saturday's best margin_vs_best was within +-0.3 us: the median of both runs decides as in "
        "sat.cz2_lab; otherwise skip it (--skip compress.sun.cz2_lab_rep).",
        phase="P4", priority=70, est_s=90, timeout_s=360,
        decides="variance repeat of the czk-vs-incumbent table (only for near-threshold Saturday results)"),
    sun("router_hilo_lab", ["{py}", f"{T}/run_if_built.py", "router_hilo_lab", "--out", "{out}"],
        "hi 12 b + relative-lo 12 b (24 b/w) in lsk HILO >= 0.3 us faster per router shape (m1/8/16) and FP32-exact "
        "probe rows -> include in the lsk-cz candidate; else skip the router.",
        needs_code="router_hilo_lab", phase="P4", priority=75, est_s=90, timeout_s=360,
        decides="NEEDS_CODE tools/router_hilo_lab.py: router FP32 as BF16 hi + lo planes, lo exponent coded relative "
                "to hi (4-bit window d 8..22, misses 0.003 %), decoded in lsk's HILO path; ~0.5 us/shape potential"),
]

# Plan refresh (2026-10-24): cz_check3 17e88335 (modes 5/6) and cz_check4 64125780 (modes 7/8) both returned, so the
# judge already answered sat.cz2_lab's question (czk vs the Triton incumbent incl. the queued modes; czk still loses at
# m >= 16 and wins <= 0.8 us at pooler m1/m8). It is switched off while both profiles are in the repo; sat.ncu_czk
# stays selectable at the tail of the Saturday order (cz_ncu.sh ignores the missing --from summary).
_CZ_DONE = all(any((HERE.parents[1] / "dev" / "compress" / "profiles").glob(f"*.{j}.json"))
               for j in ("17e88335f9404a0c", "64125780b6e9408d"))
for _e in EXPERIMENTS:
    if _e["name"] == "compress.sat.cz2_lab" and _CZ_DONE:
        _e["enabled"] = False
