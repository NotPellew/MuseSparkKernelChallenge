"""OBSOLETE FOR THE NEXT SESSION (2026-10-24 ~14:20 UTC refresh): the next rental runs plan `next` (experiments/next_session.py, order_next.txt, PLAN_NEXT.md) on the CURRENT board files (h200/BOARD.json). The entries below stay selectable only as --day saturday / --day sunday (their "60"/"120" tags were removed, so a plain go.sh no longer mixes them in); they reference round-2/3 files that are no longer on the board.

muse_decode_layer track (h200 decode_layer track agent, 2026-10-24 ~00:00 UTC). Supersedes experiments/decode.py
(now a stub; the old content is in experiments/_decode_old.py, which run_all ignores). Names stay under the toolkit's
track key "decode" (common.py helpers, `--track decode`) with the rental day in the name: decode.sat.* / decode.sun.*.

DAY TAGS: every entry has plans=("saturday",) or plans=("sunday",). go.sh passes --plan-name 60/120 first and run_all
keeps the LAST --plan-name, so a day is selected with
    bash h200/go.sh 45 -- --plan-name saturday                    (every track's Saturday entries)
    bash h200/go.sh 45 -- --plan-name saturday --only 'decode.*'  (this track only)
Under plan 60/120 (no override) none of these entries run.

Scored indices (TASK.md order; weight 46 sliding / 16 full; score = geo-mean over the 6 loads):
  0 d1 s  1 d1 f  2 d16 s  3 d16 f  4 d32 s  5 d32 f  6 v1 s  7 v1 f  8 v16 s  9 v16 f  10 v32 s  11 v32 f
  plan bucket T = batch * q_len: d1 -> 1, d16 -> 16, d32 -> 32, v1 -> 8, v16 -> 128, v32 -> 256.

BLOCKER FOUND 2026-10-24 (read before submitting any round-2 file): every round-2 file (r2a, r2s, r2m, r2c, r2d,
r2e, f1a, f1b) stores post_expert_norm as FP32 (w.float() + 1.0) for the embedded MS combine -- the issue the
orchestrator flagged at 19:10 UTC and fixed only in cand_final_v2 ("BF16 weights stay BF16"). The *_nw files below
carry the same fix as cand_final_v2 (BF16 weight as given, 1 + w formed in FP32 inside moe_combine; outputs
bit-identical, see h200/notes/decode_layer.md). Only *_nw files are submit candidates; the unfixed files stay as
calibration points (their okc checks).

Candidates (h200/candidates/decode_layer/, SOURCES.json: source path, sha256, okc job):
  10_cand_f2r2d.py / 11_cand_f2r2d_nw.py  NEW frozen: cand_f1a + the plans the judge's own r2d sweep ran with
                     (r2d check 6b206a1743c94c0c, 1.499x as a TUNE file)
  20_cand_f1b.py / 21_cand_f1b_nw.py      frozen r2d + review fixes + h128_f@128/256 + k1pdl (check 8e003102)
  30_cand_f1a.py / 31_cand_f1a_nw.py      f1b without k1pdl (check a5d215bd)
  40_cand_r2s.py                          frozen r2a: no h128, older MoE table (check ce4d73fe)
  _tune_cand_r2d.py / _tune_cand_r2e.py   TUNE=True (r2e check 379b4fd6), Sunday only
LEAD = the frozen pinned file whose okc check returned passed with the highest speedup, read at manifest load from
problems/decode_layer/profiles/<name>.<job>.json (written by `okc status <job>`); f1b when none has returned.
LEAD_NW = its *_nw twin (the file we would submit). Every Saturday decision is a paired duel `X_nw --vs LEAD_NW`
in ONE process (same weights, swapped order, the judge's paired-ratio statistics): independent of the SGLang cache
and of the rental-vs-judge bias.

Round 3 (2026-10-24 ~07:50 UTC, plan integration): the decode submit file is cand_f1b_bf16nw (3b1b9218 passed
1.498x), pinned byte-identical as 22_cand_f1b_bf16nw.py and used as LEAD_NW (the older 21_cand_f1b_nw.py was never
checked). Round-3 files (round3/): 10_cand_r3_frozen_v (R3-1 lsk plans, R3-2 pending), 11_ clean twin, 20/21 cbnd
guesses, _tune3bc lab. Saturday: nearby of LEAD_NW in the 30-min block; the round-3 duels after the profiles.
State 2026-10-24 (every queued check returned): f1b 8e003102 1.493x (LEAD), f1a 1.460x, r2d (TUNE) 1.499x,
r2e 1.476x, r2s 1.462x, board run ad39fa0a 1.426x. The checked f1b stores post_expert_norm as FP32 (pre-submit review
B1, problems/decode_layer/PRESUBMIT_opus_cand_f1b.md): the SUBMIT candidate is its BF16-norm twin 21_cand_f1b_nw.py
(bit-identical outputs, needs its own okc check). Saturday runs that file's nearby robustness (sat.nearby_lead_nw)
before the 30-minute cut. The f2 duel moves behind the 40-minute cut: f2 = the plans r2d's judge sweep ran with, and
r2d's own check (1.499x) is +0.4 % over f1b, below the duel's 1.010 adopt rule. f3 is not built (r2e < f1b).

Optional f3 (r2e's sweep picks, judge-like MoE load): if r2e's check returned before the rental, build it with
    py=.venv-judge/bin/python; d=h200/candidates/decode_layer
    $py problems/decode_layer/freeze2.py problems/decode_layer/cand_r2e.py \
        problems/decode_layer/profiles/cand_r2e.379b4fd63cc84144.log /tmp/f3.py
    $py $d/_make_variants.py /tmp/f3.py 16_cand_f3r2e_nw.py "f3 = cand_r2e frozen with its judge sweep picks"
        (_make_variants.py resolves relative paths against its own folder; absolute paths pass through)
    dev/gpurun $py problems/decode_layer/local_check.py $d/16_cand_f3r2e_nw.py --cases tests --graph  (and scored)
and its Saturday duel runs before f2's.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

from common import ncu, nsys, replica

REPO = Path(__file__).resolve().parents[2]
CD = "h200/candidates/decode_layer"
PROF = "problems/decode_layer/profiles"
FINAL_V2_PROFILE = f"{PROF}/cand_final_v2.5e3dd5e422ae4a35.json"  # submitted file's check (1.416x)
FINAL_V2_FROZEN = "h200/calib/decode/cand_final_v2.5e3dd5e4.py"   # freeze_calib.py copy of that file
F2_NW = f"{CD}/11_cand_f2r2d_nw.py"
F3_NW = f"{CD}/16_cand_f3r2e_nw.py"  # only if built on Saturday morning (see docstring)
F1B_NW, F1A_NW = f"{CD}/21_cand_f1b_nw.py", f"{CD}/31_cand_f1a_nw.py"
R2E_TUNE = f"{CD}/_tune_cand_r2e.py"
# the decode submit candidate AS CHECKED (3b1b92185e764d92, 1.498x; okc_hash MATCH): byte-identical copy of
# problems/decode_layer/cand_f1b_bf16nw.py. 21_cand_f1b_nw.py is a different BF16 fix (_make_variants.py) that still
# declares an FP32 nw in the (unused) mega SSQ epilogue: never checked, so the rental runs the checked bytes instead.
F1B_BF16NW = f"{CD}/22_cand_f1b_bf16nw.py"
F1B_BF16NW_JOB = "3b1b92185e764d92"
# ---- round 3 drop zone (h200/notes/decode_layer_round3.md; round3/PINNED.json)
R3 = f"{CD}/round3"
R3V = f"{R3}/10_cand_r3_frozen_v.py"    # R3-1's lsk plans frozen (no-PDL lsk for qkv/o/pooler/unpooler/router at T<=32)
R3C = f"{R3}/11_cand_r3_frozen.py"      # same plans, no cluster-boundary code at all (clean twin)
R3B_P = f"{R3}/20_cand_r3b_guess_p.py"  # 10_ + cluster boundaries (8-CTA clusters, DSMEM row sums) T 1-32, own PDL
R3B_N = f"{R3}/21_cand_r3b_guess_n.py"  # same without their PDL launch
R3BC = f"{R3}/_tune3bc_cand_r3bc.py"   # H200 experiment: lsk PDL modes 2/3 + cuBLAS-T at T128/256, then cbnd A/B
R3_LAB_JOB = "61dea5d63f884a69"        # R3-2 = 10_ with the cbnd LAB A/B (pending at 07:45 UTC)
T_LE32 = "0,1,2,3,4,5,6,7"             # every shape whose bucket is T <= 32 (d1, d16, d32, v1 = T8)
# (pinned checked file, okc job, its BF16-norm twin)
FROZEN = [(f"{CD}/20_cand_f1b.py", "8e003102b3c64eaf", F1B_NW), (f"{CD}/30_cand_f1a.py", "a5d215bdfaf24cf0", F1A_NW),
          (f"{CD}/40_cand_r2s.py", "ce4d73fefd8a4114", f"{CD}/40_cand_r2s.py")]
SAT, SUN = ("saturday",), ("sunday",)
SLIDING = "0,2,4,6,8,10"  # weight 46 of 62 in every load: the cheapest subset that moves all 6 load ratios
# Saturday duels use --reps 60 on every shape (judge: 60 for decode-1, 20 elsewhere): a rep costs ~50 ms of input /
# fields work vs ~60-90 s of process start + builds, and the expected f2-vs-lead effect is ~0.5-1.5 %, so the
# narrower paired CI is worth ~20 s.
ALL12 = "0,1,2,3,4,5,6,7,8,9,10,11"


def okc_result(job: str) -> dict | None:
    """The okc check `job` if its profile JSON is in the repo: passed, speedup, profile path."""
    hits = sorted(glob.glob(str(REPO / PROF / f"*.{job}.json")))
    if not hits:
        return None
    try:
        s = json.loads(Path(hits[-1]).read_text())["summary"]
    except Exception:  # noqa: BLE001
        return None
    return dict(profile=str(Path(hits[-1]).relative_to(REPO)), passed=bool(s.get("passed")),
                speedup=float(s.get("speedup") or 0.0))


def pick_lead():
    """Integrate fix (2026-10-24 00:20 UTC): r2s's check returned first (ce4d73fe passed 1.462x) while f1b / f1a were
    still queued. r2s is the older design (no h128, older MoE table; r2d-based files are expected ~1.50x) and has no
    *_nw twin, so it must not become LEAD just because it returned first. LEAD = the best passed of f1b / f1a; while
    neither has passed, the first of f1b / f1a whose check has not failed (pending); r2s only if both failed."""
    res = {job: okc_result(job) for _, job, _ in FROZEN}
    best = None
    for path, job, nw in FROZEN[:2]:  # f1b, f1a
        r = res[job]
        if r and r["passed"] and (best is None or r["speedup"] > best[3]["speedup"]):
            best = (path, job, nw, r)
    if best:
        return best[0], best[2], best[3]["profile"], f"{Path(best[0]).stem} (check {best[1]}: {best[3]['speedup']:.3f}x)"
    for path, job, nw in FROZEN[:2]:
        if res[job] is None:  # still pending: expected best, judge's answer not in yet
            return path, nw, None, f"{Path(path).stem} (check {job[:8]} pending)"
    path, job, nw = FROZEN[2]
    if res[job] and res[job]["passed"]:
        return path, nw, res[job]["profile"], f"{Path(path).stem} (f1b/f1a failed; check {job[:8]}: {res[job]['speedup']:.3f}x)"
    path, _, nw = FROZEN[0]
    return path, nw, None, f"{Path(path).stem} (default: no frozen round-2 check passed)"


def pick_calib():
    """(file, profile, label) for sat.calib_lead: the LEAD if its check returned, else any returned passed frozen
    file (bytes the judge timed, e.g. r2s), else the frozen copy of the submitted cand_final_v2."""
    if LEAD_PROFILE:
        return LEAD, LEAD_PROFILE, Path(LEAD).stem
    for path, job, _ in FROZEN:
        r = okc_result(job)
        if r and r["passed"]:
            return path, r["profile"], Path(path).stem
    return FINAL_V2_FROZEN, FINAL_V2_PROFILE, "cand_final_v2"


LEAD, LEAD_NW, LEAD_PROFILE, LEAD_WHY = pick_lead()
if LEAD_NW == F1B_NW and (REPO / F1B_BF16NW).exists():  # round 3: run the checked bytes (3b1b9218 passed 1.498x)
    LEAD_NW = F1B_BF16NW
    LEAD_WHY += f"; BF16-norm file = cand_f1b_bf16nw (check {F1B_BF16NW_JOB[:8]} 1.498x)"
CALIB_FILE, CALIB_PROFILE, CALIB_LABEL = pick_calib()
LEAD_STEM = Path(LEAD).stem
HAVE_F3 = (REPO / F3_NW).exists()
DUEL_RULE = ("RULE: X becomes the next okc check (then the submit file if that check >= the lead's check) if the "
             "duel speedup (lead time / X time, load geo-mean) >= 1.010 with unfloored CI low (ci_raw_lo) > 1.000 "
             "and every check passes; 0.995-1.010 -> keep the lead (below what one judge run resolves; Sunday's all-12-shape duel decides); "
             "< 0.995 -> keep the lead")

EXPERIMENTS = [
    # ================================================================== SATURDAY (~8 min incl. builds)
    # Calibration block (P1): the checked LEAD file paired with SGLang on 2 shapes vs its own okc profile (or the
    # submitted file's frozen copy if no frozen round-2 check has returned). Builds C1 (~35 s) for everything after.
    replica("decode", "sat.calib_lead", CALIB_FILE,
            f"--no-tests --shapes 0,4 --check ends --compare {CALIB_PROFILE} --label {CALIB_LABEL}",
            phase="P1", priority=16, est_s=150, plans=SAT,
            decides=f"decode rental-vs-judge bias on d1 s (60 reps) + d32 s, file = {CALIB_LABEL} (vs its own okc profile). "
                    "RULE: our per-shape time within +-3% of the judge's -> duel ratios below read as judge ratios "
                    "and the Saturday ncu/nsys absolute times are judge-like; off by more -> trust only the paired "
                    "duel ratios, flag absolute numbers in the report"),
    # final-review robustness of the file about to be submitted (BF16-norm twin of the lead), paired with SGLang
    replica("decode", "sat.nearby_lead_nw", LEAD_NW, "--nearby-only --no-tests --max-reps 10 --check ends",
            phase="P2", priority=18, est_s=200, plans=SAT,
            decides=f"SUBMIT FILE ROBUSTNESS: {Path(LEAD_NW).name} ({LEAD_WHY}, BF16 norm) on the 6 nearby shapes "
                    "(batch 2-40, ctx 4-80K, q_len 1/8, page 1/64, kv_scale 1/64, full + sliding), paired with "
                    "SGLang, both ends checked. RULE: a failed check -> no submit of the _nw file until fixed; any "
                    "nearby shape < 1.00x vs SGLang or > 15% below the nearest scored shape's ratio -> fix the plan "
                    "gating (AD_TABLE span guard, h128 page gate) before the final; Sunday's sun.nearby_lead_nw "
                    "re-runs it with the judge's 20 repetitions"),
    replica("decode", "sat.duel_f3r2e_nw_vs_lead", F3_NW, f"--vs {LEAD_NW} --no-tests --shapes {SLIDING} --reps 60 --check ends",
            phase="P2", priority=20, est_s=210, plans=SAT, enabled=HAVE_F3,
            decides=f"submit lead: f3 (r2e's judge-like sweep picks, frozen, BF16 norm) vs {LEAD_WHY} [BF16 norm]. "
                    + DUEL_RULE.replace("X", "f3")),
    replica("decode", "sat.duel_f2r2d_nw_vs_lead", F2_NW, f"--vs {LEAD_NW} --no-tests --shapes {SLIDING} --reps 60 --check ends",
            phase="P2", priority=22, est_s=210, plans=SAT,
            decides=f"(behind the 40-min cut since the plan refresh: r2d's check 1.499x vs f1b's 1.493x) "
                    f"submit lead: f2 (the plans the judge's r2d sweep ran with: k1pdl@T1-32, pfu+mk2@T1, mk1@T16, "
                    f"pfu+mkn+mk1@T256; frozen, BF16 norm) vs {LEAD_WHY} [BF16 norm]. "
                    + DUEL_RULE.replace("X", "f2") + "; if < 0.995 also drop r2d's extra knobs from later freezes"),
    nsys("decode", "sat.lead_nw_d1s", LEAD_NW, index=0, iters=3, priority=20, est_s=75, plans=SAT,
         decides="d1 sliding (weight 46, a ~100 us chain of 14 kernels on 2 streams): kernel count, per-kernel "
                 "spans, PDL overlap, router/routing side-stream overlap, replay span S, uncovered time U = S minus the "
                 "union of kernel intervals (from NAME_cuda_gpu_trace.csv; the summary's 'idle' = S - sum goes negative "
                 "under PDL). RULE (with the ncu item): chain share C = 1 - sum(ncu isolated main-stream kernel times) / "
                 "S. C >= 0.25 or U > 5 us -> Sunday T1 code = fusions (boundary + row_norm into the pooler, boundary "
                 "into o's last arriver, PDL / stream-join fixes on the uncovered edges); C <= 0.10 -> T1 code = "
                 "per-kernel speed (ncu rule); in between -> both, pooler first"),
    # fast_kernel=".*" (Fix stage): the fast set covers EVERY kernel of the replay (attention, norms, router, ...)
    # so rule 13's chain share C = 1 - sum(isolated main-stream kernel times) / S is not inflated by a filtered set;
    # --set full stays on the first 6 _skinny / moe_gemm launches
    ncu("decode", "sat.lead_nw_d1s", LEAD_NW, index=0, kernel="_skinny_kernel|moe_gemm", count=1, full_count=6,
        fast_kernel=".*", priority=22, est_s=170, plans=SAT,
        decides="d1 sliding: fast metrics (time, DRAM TB/s, SM %, occupancy, stalls) of every kernel of one replay, "
                "--set full on the first 6 _skinny/moe_gemm launches (qkv, o, router, pooler, MoE K1, K2 = the 3 "
                "heaviest + 3), whole-graph DRAM total. RULE: pooler or qkv _skinny < 3.0 TB/s -> Sunday code: port "
                "the bf16 track's m1 kernel for it (bf16 pooler m1 19.5 us standalone vs ~25 us in-layer); MoE "
                "K1/K2 < 2.5 TB/s -> hand the in-layer numbers to the MoE track; all >= 3.5 TB/s -> T1 is "
                "gap/launch-bound, follow the nsys rule"),
    # ================================================================== SATURDAY round 3 (plan integration)
    replica("decode", "sat.duel_r3v_vs_lead_nw", R3V, f"--vs {LEAD_NW} --no-tests --check ends",
            phase="P2", priority=40, est_s=260, plans=SAT,
            decides="round 3: 10_cand_r3_frozen_v (R3-1's lsk plans frozen; R3-1 TUNE 1.505x, its own lab check "
                    "R3-2 61dea5d6 pending) vs the decode submit file cand_f1b_bf16nw (3b1b9218 1.498x), paired, all "
                    "12 shapes at the judge's repetitions (60 on d1, 20 elsewhere). RULE (round-3 notes): >= 1.005 "
                    "with ci_raw_lo > 1.000 and every check passing -> the lsk gains (-3.5..-8 us on d1/d16f/d32) "
                    "hold on the H200: 10_ is the next decode submission once R3-2 passes >= 1.498x; 0.995-1.005 -> "
                    "R3-2's judge number decides alone; < 0.995 -> keep cand_f1b_bf16nw"),
    replica("decode", "sat.duel_r3b_guess_p_vs_r3v", R3B_P, f"--vs {R3V} --no-tests --shapes {T_LE32} --check ends",
            phase="P2", priority=42, est_s=200, plans=SAT,
            decides="round 3 (UNMEASURED guess, H200-only cluster behaviour): 20_cand_r3b_guess_p = 10_ + cluster "
                    "boundaries (attention boundary, pre-expert RMSNorm, FFN boundary as 8-CTA clusters with DSMEM "
                    "row sums, own PDL; 5070 Ti -4..-12 us per layer at T 1/8/16) vs 10_, paired on every T <= 32 "
                    "shape. RULE (round-3 notes): load geo >= 1.010 with ci_raw_lo > 1.000 and every check passing -> "
                    "freeze the cbnd plans (freeze_r3.py ... r3b from R3-2's [plans_r3b] if 61dea5d6 is back, else "
                    "this guess) and one okc check; else cbnd stays off. Skip if R3-2's log already has [r3b] rows"),
    replica("decode", "sat.duel_r3b_guess_n_vs_r3v", R3B_N, f"--vs {R3V} --no-tests --shapes {T_LE32} --check ends",
            phase="P2", priority=43, est_s=200, plans=SAT,
            decides="as the guess_p duel, without the cluster boundaries' own PDL launch (R3-1: PDL on lsk cost "
                    "2-7 us per layer on the judge). RULE: as guess_p; if both win, the faster one (by this duel's "
                    "ratio) goes into the freeze"),
    replica("decode", "sat.lab_r3bc_tune", R3BC, "--no-tests --no-baseline --shapes 0 --check ends",
            phase="P2", priority=70, est_s=360, timeout_s=1200, plans=SAT,
            decides="LAB (tail): _tune3bc = frozen lsk plans + in-prepare A/Bs that adopt winners: TUNE3C (cuBLAS on "
                    "transposed pooler/unpooler at T128/256; lsk PDL modes 2 = wait first / 3 = no early trigger) "
                    "then TUNE3B (cluster boundaries all / leave-one-out, PDL on/off, buckets 1-256) + stage "
                    "attribution; [r3c]/[r3b] rows and [plans_r3c]/[plans_r3b] in the log. RULE (round-3 notes): "
                    "freeze the adopted plans (freeze_r3.py; [plans_r3c] by hand), then a same-session duel vs 10_ "
                    "(Sunday) and an okc check of the frozen file if it wins"),
    # ================================================================== SUNDAY (1-2 h, priority order)
    replica("decode", "sun.tests_coldcompile_r3v", R3V, "--cold-cache --tests-only",
            phase="P2", priority=24, est_s=240, plans=SUN,
            decides="round 3: the 13 tests + judge-like cold compile of 10_cand_r3_frozen_v (the next decode submit "
                    "file if R3-2 passes). RULE: any FAIL -> not submitted; prepare > 240 s -> trim before its check"),
    replica("decode", "sun.duel_all12_f2r2d_nw_vs_lead", F2_NW, f"--vs {LEAD_NW} --no-tests --check all",
            phase="P2", priority=20, est_s=240, plans=SUN,
            decides=f"all 12 shapes, every repetition checked: f2_nw vs {LEAD_WHY} [BF16 norm]. RULE: >= 1.005 with "
                    "unfloored CI low (ci_raw_lo) > 1.000 -> okc check f2_nw, submit if that check >= the lead's; "
                    "else submit LEAD_NW (after its own okc check)"),
    replica("decode", "sun.duel_all12_f3r2e_nw_vs_lead", F3_NW, f"--vs {LEAD_NW} --no-tests --check all",
            phase="P2", priority=21, est_s=240, plans=SUN, enabled=HAVE_F3,
            decides="all 12 shapes: f3_nw vs the lead (same rule as f2's all-12 duel)"),
    replica("decode", "sun.tests_coldcompile_lead_nw", LEAD_NW, "--cold-cache --tests-only",
            phase="P2", priority=22, est_s=240, plans=SUN,
            decides="the 13 tests on the H200 with real FA3/C1/h128 paths + judge-like cold compile of the file we "
                    "would submit. RULE: any FAIL -> do not submit it; prepare > 240 s or tests > 6 min -> trim the "
                    "MS variant set before the okc check"),
    replica("decode", "sun.tests_coldcompile_f2r2d_nw", F2_NW, "--cold-cache --tests-only",
            phase="P2", priority=23, est_s=240, plans=SUN,
            decides="same for f2_nw (its mk1/mk2 MS variants and pfu/mkn prefetch paths on the real H200)"),
    replica("decode", "sun.tune_r2e_on_h200", R2E_TUNE, "--no-tests --no-baseline --shapes 0 --check ends",
            phase="P2", priority=30, est_s=330, plans=SUN,
            decides="a third, independent in-prepare sweep (r2e: judge-like busiest-range MoE load) on a real H200; "
                    "its [plans_diff] line is in the experiment log. RULE: a plan key picked by >= 2 of the 3 sweeps "
                    "(judge r2d, judge r2e, this) goes into the next freeze (freeze2.py / set_plans.py, then "
                    "_make_variants.py for the BF16 norm); keys picked once stay at the default"),
    replica("decode", "sun.calib_all12_lead", CALIB_FILE,
            f"--no-tests --check ends --compare {CALIB_PROFILE} --label {CALIB_LABEL}",
            phase="P1", priority=40, est_s=300, plans=SUN,
            decides="full decode calibration (12 shapes, paired with SGLang) + SGLang cache for later --no-baseline "
                    "runs. RULE: shapes whose replica ratio is off the judge's by > 3% get their duel results "
                    "re-read with that bias"),
    replica("decode", "sun.nearby_lead_nw", LEAD_NW, "--nearby-only --no-tests --check ends",
            phase="P2", priority=60, est_s=260, plans=SUN,
            decides="final-review robustness (nearby batches / contexts / pages / kv_scale, paired with SGLang). "
                    "RULE: any nearby shape < 1.00x vs SGLang, or > 15% below the nearest scored shape's ratio -> "
                    "fix (plan gating) before the final submit"),
    replica("decode", "sun.duel_all12_k1pdl", F1B_NW, f"--vs {F1A_NW} --no-tests --check ends",
            phase="P2", priority=62, est_s=240, plans=SUN,
            decides="k1pdl isolated (f1b_nw vs f1a_nw, all 12 shapes), only needed if the two okc checks did not "
                    "separate them. RULE: keep k1pdl in a bucket whose load ratio >= 1.005, drop it where <= 0.995"),
    ncu("decode", "sun.lead_nw_d32s", LEAD_NW, index=4, kernel="moe::", count=1, full_count=3, priority=30,
        est_s=200, plans=SUN,
        decides="d32 sliding = the weakest shape (judge 1.23x, weight 46; MoE ~134 of ~230 us): MoE K1/K2/combine "
                "in-layer under the busiest-range load. RULE: K1/K2 issue-bound (SM % > 70, DRAM < 50 %) -> ask the "
                "MoE track for a T32 table/kernel change; DRAM-bound at > 3.5 TB/s -> nothing left in the MoE at T32"),
    nsys("decode", "sun.lead_nw_v32f", LEAD_NW, index=11, iters=3, priority=32, est_s=90, plans=SUN,
         decides="verify 32 full (h128 FA3 + MoE at T256): attention / MoE / projection split and side-stream overlap. "
                 "RULE: idle gaps > 5% of the replay -> PDL / stream fixes for T256; else per-kernel work"),
    nsys("decode", "sun.lead_nw_d32s", LEAD_NW, index=4, iters=3, priority=34, est_s=90, plans=SUN,
         decides="decode 32 sliding (weakest shape) timeline: where the 230 us go; routing / router on the side stream"),
    ncu("decode", "sun.sglang_d1s", "baseline.py", index=0, kernel="moe|gemm|attn|flash|fwd", count=1, full_count=3,
        priority=50, est_s=180, plans=SUN, needs=("gpu", "ncu", "sglang"),
        decides="SGLang's own d1 sliding kernels for comparison (which of its kernels beat ours per stage)"),
]

# f3 entries only when its file exists (run_all --validate checks every referenced .py, enabled or not)
EXPERIMENTS = [e for e in EXPERIMENTS if HAVE_F3 or F3_NW not in e.get("cmd", [])]
# day first in every name: decode.ncu.sat.x -> decode.sat.ncu_x (so --only 'decode.sat.*' / 'decode.sun.*' works)
for _e in EXPERIMENTS:
    for _tool in ("ncu", "nsys"):
        _pre = f"decode.{_tool}."
        if _e["name"].startswith(_pre):
            _day, _, _rest = _e["name"][len(_pre):].partition(".")
            _e["name"] = f"decode.{_day}.{_tool}_{_rest}"

