"""OBSOLETE FOR THE NEXT SESSION (2026-10-24 ~14:20 UTC refresh): the next rental runs plan `next` (experiments/next_session.py, order_next.txt, PLAN_NEXT.md) on the CURRENT board files (h200/BOARD.json). The entries below stay selectable only as --day saturday / --day sunday (their "60"/"120" tags were removed, so a plain go.sh no longer mixes them in); they reference round-2/3 files that are no longer on the board.

muse_moe_w4a16 track (toolkit track name `moe`): Saturday 2026-10-24 test block + Sunday 2026-10-25 list.
Replaces experiments/moe.py (now an empty stub, so no experiment runs twice). Notes: h200/notes/moe_w4a16.md.

Incumbent = problems/moe_w4a16/cand_tune3_frozen_bf16nw.py == submission.py (sha256 153b2575...), check 296cb762
1.578x, scored run 516a7e8d (queued at 23:40 UTC). Scored indices: 0 bs1, 1 bs16, 2 bs32, 3 bs8, 4 bs128, 5 bs256.

Day tags: plans=("saturday"|"sunday", "60", "120") on every entry (same as attention_decode.py / prefill_layer.py),
every name carries `sat_` or `sun_`, every `decides` starts with [saturday] / [sunday], DAY maps name -> day.
  Saturday only:  go.sh N -- --plan-name saturday [--only 'moe.*']     (run_all takes the LAST --plan-name)
  Sunday:         go.sh N -- --plan-name sunday --only 'moe.*'         (Saturday leftovers: --only 'moe.*sat_*')
In the plain 60/120 plans both days are included; Saturday items still go first (P0-P3 at priority < 60, Sunday
items at >= 60 = "extras").

Saturday budget (my share of the 30-45 min test block, ~9 min; the P1 calibration belongs to the calibration block):
  imports 25 s (P0) | tournament hybrid vs incumbent 120 s + paired duel 110 s if it wins by >0.5% | bulk-ring probe
  75 s | ncu bs32 fast set 90 s | XD A/B 90 s (priority 60 = if time allows)  ->  ~510 s.
Pending okc jobs that may answer things first (read-only `okc status <job> --json` before the block):
  3166ada878b8490c cand_r6_c3t (lean r6 build, F1 table: the hybrid's bs1/8/32 entries on the same build)
  25c3397341174986 cand_r5a_lab (compact CPA sweep)  f868e0f2c7214bee cand_r6c8_lab (lean reg vs CPA sweep)
Round 3 (2026-10-24 ~07:50 UTC, plan integration): root cause of the fallbacks = K3 PDL load hoisting (sm_90 only);
r8 fixes it. The buggy r6/r7 hybrids moved to candidates/moe_w4a16/buggy_k3pdl/ (no tournament reads them). Saturday
runs the r8 lead first: sat_r8_vs_inc (paired, tests), sat_sass_k3_r8 (image nvcc SASS audit), nearby.sat_r8_vs_inc;
then the round-3 duels (50 sweepA, 30 r8x, 20 hyb bs16) and the r9b XD lab at the tail. Rules: notes/moe_w4a16_round3.md.
State 2026-10-24 (all returned): r5a 1.000x, r6c8 1.002x, r6_c3t 1.001x = all three on the SGLang Marlin fallback
(bs=40 self-test failure on the judge's H200); scored run 516a7e8d of the incumbent 1.578x. Saturday therefore drops
the hybrid tournament and the XD A/B (both files fall back the same way) and runs lab.sat_selftest_diag instead.
"""
import glob
import json
from pathlib import Path

from common import REPO, calib, frozen_copy, ncu, nsys, replica, shell, tournament

T = "moe"
P = "problems/moe_w4a16"
CMP = f"{P}/profiles/cand_tune3_frozen_bf16nw.296cb7621caf47f3.json"
# pinned copy of the judged file (h200/calib/moe/cand_tune3_frozen_bf16nw.296cb762.py, same sha256 153b2575...);
# the live track file only if freeze_calib.py has not made one
INC = INC_PATH = frozen_copy(CMP) or f"{P}/cand_tune3_frozen_bf16nw.py"
CAND = "h200/candidates/moe_w4a16"
# DEMOTED 2026-10-24 (round 3): both r6/r7 hybrids carry the K3 PDL load-hoisting bug (an invariant y load scheduled
# above griddepcontrol.wait on sm_90 -> prepare self-test fails at bs=40 on the H200 -> SGLang Marlin fallback,
# h200/notes/moe_w4a16_round3.md). Moved out of the tournament folder into buggy_k3pdl/; only the (tail, confirmation)
# self-test diagnosis still runs one of them. Their fixed twins are round3/20_r8_hyb_c6big.py / 40_r8x_hyb_c6big.py.
HYB6 = f"{CAND}/buggy_k3pdl/10_hyb_r6_c6big.py"   # lean r6 freeze (K3 BUG): F1 table bs1/8/32 + C6 bs16 + CPA bs128/256
HYB7 = f"{CAND}/buggy_k3pdl/20_hyb_r7_c6big.py"   # same table on r7 (K3 BUG)
LAB = "{repo}/h200/candidates/moe_w4a16/lab"
# ---- round 3 drop zone (h200/notes/moe_w4a16_round3.md; SOURCES.json there): r8 = r6 lean build + K3 PDL-load fix
# (y read with asm volatile ld.global.cg after the wait) + dup-expert fix + BF16 post_norm_w
R3 = f"{CAND}/round3"
R8 = f"{R3}/10_r8_f1cpa.py"        # SUBMIT LEAD: F1 table bs1/8/16/32 + C6 cp.async ring k2r2n2s2m2c2 at bs128/256
R8HYB = f"{R3}/20_r8_hyb_c6big.py"  # = 10_ except bs16 (C6 k4d1m3c3 + k2d2m2c2): fixed twin of the old hybrid
R8X = f"{R3}/30_r8x_f1cpa.py"       # = 10_ on r8x: cp.async kernels prefetch x XD=2 k32 chunks ahead (bs128/256 only)
R8XHYB = f"{R3}/40_r8x_hyb_c6big.py"  # = 20_ on r8x
R8SWA = f"{R3}/50_r8_sweepA.py"     # = 10_ with check a4e2cc35's in-sweep picks at bs1/8/16 (each <= 1.7 % in-sweep)
R9B = f"{R3}/lab/r9b_xd_lab.py"     # LAB: XD 1/2/4 sweep in prepare, prints a freezable [table]
R8_JOB = "22f682fdee9147f0"         # okc check of the exact r8 frozen file (pending at 07:45 UTC; lab a4e2cc35 = 1.642x)
FUSED_PARSE = {"fused": r"\[prepare\] (fused path ok|using SGLang Marlin fallback)",
               "selftest_fail": r"(self-test failed bs=\d+ \w+: rel err [0-9.e+-]+)"}


# Fix stage (2026-10-24 01:10 UTC): check 3166ada8 (cand_r6_c3t) is the same lean r6 build with the same bucket-32
# tuple and the same prepare self-test (bs 1/5/40/128/257) as the hybrid, so its judge log answers the hybrid's main
# risk (r5a's bs=40 self-test failure). Read it at manifest load (prep_rental.sh fetches it with `okc status`):
#   pending  -> tournament_sat_hyb as planned (look at fused= first)
#   fused_ok -> tournament_sat_hyb as planned (the bs=40 path works on the judge's H200; only the duel is open)
#   fallback -> the hybrid would run at ~0.6x: tournament_sat_hyb is dropped; a short repro run of the hybrid's
#               prepare (sat_hyb_selftest_repro, one shape, no tests) captures the failing self-test on the rental
C3T_JOB = "3166ada878b8490c"


def c3t_state() -> tuple[str, str]:
    """('pending' | 'fused_ok' | 'fallback', evidence) from check 3166ada8's saved profile / log."""
    prof = REPO / P / "profiles"
    logs = sorted(glob.glob(str(prof / f"*.{C3T_JOB}.log")))
    jsons = sorted(glob.glob(str(prof / f"*.{C3T_JOB}.json")))
    if not logs and not jsons:
        return "pending", ""
    text = "".join(Path(f).read_text(errors="replace") for f in logs)
    for ln in text.splitlines():
        if "using SGLang Marlin fallback" in ln or "self-test failed" in ln or "fused path unavailable" in ln:
            return "fallback", ln.strip()[:160]
    if "fused path ok" in text:
        return "fused_ok", "fused path ok"
    try:  # no prepare line saved: a pass at ~1.0x means the Marlin fallback ran
        sp = float((json.loads(Path(jsons[-1]).read_text()).get("summary") or {}).get("speedup") or 0)
    except Exception:  # noqa: BLE001
        sp = 0.0
    return ("fallback" if 0 < sp < 1.05 else ("fused_ok" if sp >= 1.05 else "pending")), f"speedup {sp:.3f}"


C3T_STATE, C3T_WHY = c3t_state()

SAT = ("saturday",)   # 2026-10-24 refresh: "60"/"120" removed (superseded by next_session.py)
SUN = ("sunday",)


def _sat(e: dict) -> dict:
    e["decides"] = "[saturday] " + e["decides"]
    e["plans"] = SAT
    return e


def _sun(e: dict) -> dict:
    e["decides"] = "[sunday] " + e["decides"]
    e["plans"] = SUN
    return e


# ------------------------------------------------------------------------------------------------ SATURDAY
_tour = tournament(
    T, name="tournament_sat_hyb", candidates=[HYB6], incumbent=INC, compare=CMP, args="--no-baseline --check ends",
    est_s_each=90, priority=20, duel=True, duel_threshold=0.005, duel_args="--check all",
    enabled=C3T_STATE != "fallback",
    decides="SUBMIT DECISION hybrid table (C6's CPA winners at bs128/256 + C6 bs16 on the lean r6 build). Read "
            "fused= first: 'using SGLang Marlin fallback' -> hybrid out (r5a's H200 self-test failure reproduces). "
            "Rule: adopt 10_hyb_r6_c6big.py (one okc check of that exact file, then Yannic submits) if tests 5/5 AND "
            "the paired duel vs the incumbent gives >= 1.005 with unfloored CI low (ci_raw_lo) > 1.000 (all 6 shapes, "
            "every rep checked); if the duel does not run (unpaired vs_incumbent <= 1.005) or loses, keep "
            "cand_tune3_frozen_bf16nw. Per-shape: if the duel's bs16 paired_ratio (peek.py on the duel, shape 1) is "
            "< 0.99 (hybrid >= 1% slower there), refreeze without the bs16 override (freeze_r6.py, drop "
            "--override 16=...) before the check; without a duel use the unpaired per-shape times. Judge evidence: "
            "r4a_lab 1ec77642 timed bs128 271.4 / bs256 359.8 us vs 281.8 / 378.4 for the incumbent -> expected "
            f"~+1.7% geo (1.578 -> ~1.60). Check 3166ada8 (r6_c3t, same self-test): {C3T_STATE} {C3T_WHY}".strip())
_tour["duel_est_s"] = 110  # both files built by then (build cache), paired, all 6 shapes, every repetition checked
# Integrate (2026-10-24 00:20 UTC): check 25c33973 (cand_r5a_lab, compact CPA ring family r5) returned 1.000x because
# its prepare self-test FAILED on the judge's H200 ("self-test failed bs=40 normal: rel err 4.531e-01" -> SGLang
# Marlin fallback). The hybrid's prepare runs the same self-test (bs 1/5/40/128/257) and falls back to Marlin the same
# way, which would still pass the tests at ~0.6x of the incumbent. Surface the prepare outcome in results.jsonl:
#   fused=fused path ok -> the r6 kernels work on this H200;  fused=using SGLang Marlin fallback -> the r5 failure
#   reproduces (bad: hybrid rejected; the failing self-test line is in the log), selftest_fail = the failing case.
_tour["parse"] = {"fused": r"\[prepare\] (fused path ok|using SGLang Marlin fallback)",
                  "selftest_fail": r"(self-test failed bs=\d+ \w+: rel err [0-9.e+-]+)"}

_repro = replica(T, "sat_hyb_selftest_repro", HYB6, "--no-baseline --no-tests --shapes 2 --max-reps 10 --check ends",
                 phase="P2", priority=20, est_s=100, enabled=C3T_STATE == "fallback",
                 decides="ONLY when check 3166ada8 (r6_c3t) fell back to Marlin on the judge: does the hybrid's "
                         "prepare self-test fail on the rental too (fused= / selftest_fail= in the result, full "
                         "[prepare] lines in the log)? Reproduces -> Sunday's first MoE item is the r6 bucket-32 "
                         "(bs=40) debug on this H200 with that log; does not reproduce -> judge-specific (die / "
                         "driver): read 3166ada8's log tail, no MoE submit from the r6 family until it is understood")
_repro["parse"] = dict(_tour["parse"])
# Plan refresh (2026-10-24, after every queued check returned): r5a 25c33973, r6c8 f868e0f2 and r6_c3t 3166ada8 ALL
# fell back ("self-test failed bs=40 normal: rel err 0.45-0.54"), while r4a 1ec77642 (same DEFAULTS, same self-test,
# identical bucket-32 kernels by its [regs] line) and the incumbent passed. The r4 -> r5 code diff is only the CPA
# ring's stage index and the combine's duplicate-expert crediting. Locally (sm_120) the hybrid passes even with the
# H200's grid emulated (132 SMs x 3 CTAs/SM), NaN-poisoned scratch buffers and pdl 0/1, so the failure needs the
# H200 / sm_90 build. The replica repro above only shows THAT it fails; selftest_diag.py (same prepare, then ~40
# targeted runs) shows WHERE: failing bs, kernel variant, K1/K2 vs combine (y rows vs an fp32 per-slot reference),
# pdl / grid / CTAs-per-SM dependence, determinism, (token, slot, expert, rank) of the wrong rows; the incumbent
# runs the same steps as the control. It replaces the repro (same cost, superset of its log).
_repro["enabled"] = False
_diag = shell(T, "lab.sat_selftest_diag",
              ["{py}", f"{LAB}/selftest_diag.py", "--cand", HYB6, "--inc", INC, "--out", "{out}"],
              phase="P2", priority=20, est_s=110, timeout_s=420, needs=("gpu", "h200"),
              enabled=C3T_STATE == "fallback",
              decides="(round 3: ROOT CAUSE FOUND by the MoE track = K3 reads y through an invariant load that nvcc "
                      "hoists above griddepcontrol.wait on sm_90; fixed in r8. Tail item now: confirms the cause on the "
                      "buggy r6 hybrid; expected stage=K3 + pdl dependence. Anything else = a second bug r8 may share: "
                      "read before the r8 submit) "
                      "WHY the r5/r6/r7 family fails its prepare self-test on the H200 (judge: r5a, r6c8, r6_c3t all "
                      "fell back at bs=40; r4a with identical bucket-32 kernels passed). One process: the hybrid's own "
                      "prepare (the repro, [prepare] lines in the log), then bs sweep, every bucket's choice at bs=40, "
                      "K1/K2 cross with fallback3, kernel-by-kernel split (y rows vs fp32 per-slot reference; combine "
                      "vs torch combine of the same y), pdl 0/1, CTAs/SM and emulated SM counts, NaN-poisoned scratch, "
                      "x5 repeat, single-expert routing; the incumbent as control. RULE: verdict no_repro -> "
                      "judge-specific (die / memory state): no r6-family submit, read the judge logs again Sunday; "
                      "stage=K3 or every bucket's choice failing at bs=40 -> the r5 combine change (duplicate-expert "
                      "crediting) is the suspect, fix + local gate tonight; stage=K1+K2 with grid/pdl dependence -> a "
                      "race in the task loop (fix: ordering / fences), deterministic + rank pattern (e.g. ranks >= 32) "
                      "-> an index bug in that variant; nondeterministic -> race. Every outcome goes to the MoE track "
                      "as Sunday's first item, with this log")



def _replica_argv(name: str, cand: str, argv: list, **kw) -> dict:
    """replica() with an argv list (ad-hoc --shape values contain spaces and commas)."""
    return shell(T, name, ["{py}", "{h200}/judge_replica.py", cand, "--problem", T, "--out", "{out}"] + argv, **kw)


# ------------------------------------------------------------------ SATURDAY round 3 (plan integration 2026-10-24)
ROUND3_SAT = [
    # (1) the submit lead on the H200 against the board file, paired, its 5 tests, every repetition checked
    replica(T, "sat_r8_vs_inc", R8, f"--vs {INC} --check all --label r8_vs_inc", phase="P2", priority=15,
            est_s=230, needs=("gpu", "h200"), parse=dict(FUSED_PARSE),
            decides="SUBMIT GATE r8 (10_r8_f1cpa.py, judge lab a4e2cc35 1.642x, its own check 22f682fd pending): "
                    "FIRST fused= must read 'fused path ok' (Marlin fallback = the K3 fix did not hold on this "
                    "H200: no r8 submit, hand the [prepare] lines to the MoE track). RULE (round-3 notes): tests 5/5, "
                    "every rep passing, paired speedup vs the incumbent >= 1.03 (A says ~1.04) with ci_raw_lo > "
                    "1.000 and no shape slower (per-shape paired_ratio >= 1.00) -> r8 is the MoE submission once "
                    "22f682fd passes >= 1.62 with 'fused path ok' in its log (Yannic submits). 1.00-1.03 -> submit "
                    "only on the judge check's number; any shape < 0.98 -> refreeze that bucket with the "
                    "incumbent's entry first"),
    # (2) the K3 hoisting bug class, on the IMAGE's nvcc (the judge compiles with it, not with our CUDA 13.4)
    shell(T, "sat_sass_k3_r8",
          "cd {repo}/problems/moe_w4a16 && export TMPDIR=/tmp && nvcc --version | tail -1 && "
          f"MOE_ARCH=9.0 {{py}} {{repo}}/problems/moe_w4a16/dev_compile.py {{repo}}/{R8} && {{py}} {{repo}}/{R3}/tools/sass_dep.py {{repo}}/{R8}",
          phase="P2", priority=16, est_s=60, timeout_s=300, needs=("nvcc",),
          parse={"k3_hoisted": r"K3 hoisted y loads: (\d+)", "build_ok": r"(build ok)",
                 "nvcc": r"(Build cuda_[0-9.]+\S*)"},
          decides="PDL lesson (learned twice): build r8's extension for sm_90 with the judge image's own nvcc "
                  "(compile only, no GPU) and count moe_combine<true> 128-bit y loads scheduled ABOVE ACQBULK "
                  "(griddepcontrol.wait). RULE: k3_hoisted=0 -> the r8 fix holds under the judge's compiler; "
                  "k3_hoisted>0 -> r8 reads K2's output before it is complete on the judge: NO r8 submit, MoE track "
                  "fixes the load (volatile/after-wait) first; build failure -> read the log (nvcc version line)"),
    # (3) final-review robustness of the submit lead: nearby sizes + the self-test's bs=40 + a 1024-token batch
    _replica_argv("nearby.sat_r8_vs_inc", R8,
                  ["--vs", INC, "--nearby-only", "--no-tests", "--check", "all",
                   "--shape", "bs 40, sharding ep8", "--shape", "bs 1024, sharding ep8",
                   "--label", "nearby_r8_vs_inc"],
                  phase="P2", priority=17, est_s=150, timeout_s=480, needs=("gpu", "h200"), parse=dict(FUSED_PARSE),
                  decides="SUBMIT FILE ROBUSTNESS r8 vs the incumbent, paired, every rep checked (fresh routings): "
                          "the 12 nearby sizes (2..512, skewed 1/16/256) + bs 40 (the size every r5-r7 file failed "
                          "on) + bs 1024. RULE (round-3 notes): no nearby shape > 3 % slower than the incumbent "
                          "(paired_ratio >= 0.97) and no failed check -> r8 is submit-safe off the scored sizes; a "
                          "bucket with a shape < 0.97 -> refreeze that bucket with the incumbent's entry before the "
                          "final (freeze_r8.py --override), then one okc check"),
    # round-3 refinements: each changes only the named buckets, so each is a paired duel on those shapes only
    replica(T, "sat_r8sweepA_vs_r8", R8SWA, f"--vs {R8} --shapes 0,3,1 --no-tests --check all --label r8sweepA_vs_r8",
            phase="P2", priority=40, est_s=100, needs=("gpu", "h200"), parse=dict(FUSED_PARSE),
            decides="50_r8_sweepA (check a4e2cc35's in-sweep picks at bs1/8/16) vs 10_r8, paired on bs1/bs8/bs16. "
                    "RULE (round-3 notes): load-weighted paired speedup >= 1.01 with ci_raw_lo > 1.000 -> 50_ "
                    "replaces 10_ (one okc check of 50_ first); else stay on 10_"),
    replica(T, "sat_r8x_vs_r8", R8X, f"--vs {R8} --shapes 4,5 --no-tests --check all --label r8x_vs_r8",
            phase="P2", priority=41, est_s=100, needs=("gpu", "h200"), parse=dict(FUSED_PARSE),
            decides="30_r8x (x prefetch XD=2 in the cp.async kernels) vs 10_r8 on bs128/bs256, paired. RULE "
                    "(round-3 notes): both shapes >= 1.01 (paired_ratio) with the rest identical by construction "
                    "-> adopt r8x (30_ instead of 10_, 40_ instead of 20_), one okc check; else drop r8x"),
    replica(T, "sat_r8hyb_vs_r8", R8HYB, f"--vs {R8} --shapes 1 --no-tests --check all --label r8hyb_vs_r8",
            phase="P2", priority=42, est_s=90, needs=("gpu", "h200"), parse=dict(FUSED_PARSE),
            decides="20_r8_hyb_c6big (C6's bs16 entry) vs 10_r8 (F1's bs16 entry), paired on bs16 only (all other "
                    "buckets identical). RULE: paired_ratio >= 1.01 with ci_raw_lo > 1.000 -> 20_ (bs16 = C6) "
                    "becomes the lead; < 0.99 -> C6's bs16 entry is dead; in between -> keep 10_"),
    replica(T, "lab.sat_r9b_xd", R9B, "--no-baseline --no-tests --shapes 5 --max-reps 20 --check ends --label r9b_xd",
            phase="P2", priority=70, est_s=300, timeout_s=900, needs=("gpu", "h200"), parse=dict(FUSED_PARSE),
            decides="LAB (tail, only with a fast pull): r9 XD 1/2/4 x-prefetch sweep in prepare on A's top-2 "
                    "shapes per bs + the CPA shape at 128/256; [table] line in the log. RULE (round-3 notes): per "
                    "bs, an XD 2/4 shape >= 2 % faster than the XD 1 shape in FULL -> freeze the [table] "
                    "(freeze_r9.py <log> <out> --noknobs --strip) and duel it against 10_r8 on Sunday"),
]

SATURDAY = [
    _sat(shell(T, "lab.sat_imports", ["{py}", f"{LAB}/import_probe.py"], phase="P0", priority=50, est_s=25,
               needs=("sglang",),
               decides="whether humming-kernels (SM90 NVFP4xBF16 grouped GEMM) and SGLang's SM90 K3 replacement "
                       "FusedPostExpertNormWeightedSumTRTLLM import in the judge image (prints their signatures). "
                       "Rule: humming=1 -> Sunday humming A/B gets coded tonight, else dropped; k3_trtllm=1 -> Sunday "
                       "K3 A/B gets coded, else dropped (K3 is only ~0.6-1 us in the PDL chain anyway)")),
    _sat(calib(T, INC, CMP, name="sat_bf16nw", priority=13,
               decides="[calibration block, not the 9-min share] replica-vs-judge bias for MoE on the incumbent "
                       "(judge 296cb762: 36.9/131.2/169.3/94.2/281.8/378.4 us); fills the SGLang (Marlin) cache the "
                       "tournament's --no-baseline uses and stands in for its incumbent run (same sha256). Rule: "
                       "if any shape's |d_you| > 5%, read every MoE number below as relative only")),
    _sat(_tour),
    _sat(_repro),
    _sat(_diag),
    _sat(shell(T, "lab.sat_bulkring", ["{py}", f"{LAB}/bulkring_probe.py", "--sizes", "48,160,480", "--reps", "7",
                                       "--budget", "120"],
               phase="P2", priority=30, est_s=75, needs=("gpu", "h200"),
               decides="SUNDAY DIRECTION weight-ring hypothesis (research S1): does a producer-warp cp.async.bulk "
                       "ring reach >= 4.0 TB/s at <= 2 CTAs/SM AND keep overlap with dequant-like work (W8: "
                       "t <= 1.15 x max(t_mem, t_comp)) where the register double buffer does not (reg/bulk >= 1.15)? "
                       "Rule: VERDICT S1_GO -> Sunday's code goes into the TMA/bulk weight ring for K1 (then K2, "
                       "then W2-before-griddepcontrol.wait); S1_WEAK -> only W2 prefetch + deeper CPA stages; "
                       "S1_NO_GO -> drop S1, Sunday goes to dequant-once (S2) for bs>=32 and table/sweep work")),
    _sat(ncu(T, "sat_r8_bs32", R8, index=2, kernel="moe_gemm", count=1, full_count=0, set_="fast", priority=20,
             est_s=90,
             decides="(round 3: profiles the r8 lead's lean bs32 kernels, same K1/K2 configs as the incumbent) "
                     "SUNDAY DIRECTION bs32 (weakest shape, 1.29x on r8; K1 89 + K2 49 us): DRAM %, issue active, "
                     "long_scoreboard vs math/mio/no_instruction stalls of K1 and K2 (fast set, one replay). Rule: "
                     "long_scoreboard is the top stall AND dram__throughput < 70% -> bytes in flight (with the bulk "
                     "probe: S1); issue active > 60% or math/mio throttle top -> issue-bound (S2 dequant-once, SASS "
                     "diet); no_instruction > 10% -> icache (keep kernels <= 32 KB)")),
    _sat(replica(T, "sat_xd_r7_vs_r6", HYB7, f"--vs {HYB6} --shapes 4,5 --check all", phase="P2", priority=60,
                 est_s=90, enabled=C3T_STATE != "fallback",  # both hybrids run the failing self-test: Marlin vs Marlin
                 decides="r7 deeper x prefetch (XD=2) in the bs128/256 CPA kernels vs the same table on r6, paired, "
                         "tests included. Rule: if paired speedup >= 1.010 with unfloored CI low (ci_raw_lo) > 1.000 on shapes 4,5 and "
                         "tests 5/5 -> 20_hyb_r7_c6big.py replaces 10_hyb_r6_c6big.py as the submit candidate (if "
                         "the hybrid was adopted at all); else stay on r6 and drop XD")),
]
SATURDAY += [_sat(e) for e in ROUND3_SAT]
for _e in SATURDAY:
    if _e["name"] == "moe.ncu.sat_r8_bs32":
        _e["cmd"].append("--no-graph-totals")  # one ncu process only (fast set on K1+K2 of one replay)

# ------------------------------------------------------------------------------------------------ SUNDAY
SUNDAY = [
    _sun(replica(T, "nearby.sun_r8_vs_inc", R8, f"--vs {INC_PATH} --nearby-only --no-tests --check all",
                 phase="P2", priority=62, est_s=150,
                 decides="(round 3: the r8 lead replaces the buggy r6 hybrid) final-review guard, judge repetitions: "
                         "paired vs the incumbent on the nearby sizes. Rule: keep r8 submitted only if nearby "
                         "geomean >= 0.98 and no nearby shape < 0.97 vs the incumbent; else refreeze with the "
                         "incumbent's entry for the bucket that loses (Saturday's nearby.sat_r8_vs_inc ran it first)")),
    _sun(ncu(T, "sun_r8_bs256", R8, index=5, kernel="moe_gemm", count=1, full_count=1, set_="both", priority=63,
             est_s=200,
             decides="bs256 CPA kernels (r8 lead, research Test 4: 49.5 KB K1 vs the incumbent's 75 KB): still latency-bound (long_scoreboard, DRAM < 70%) -> deeper ring / "
                     "S1; issue/tensor-bound -> S2 dequant-once for bs>=128 (smem bf16 tile shared by token tiles)")),
    _sun(ncu(T, "sun_inc_bs1", INC, index=0, kernel="moe_gemm", count=1, full_count=2, set_="both", priority=64,
             est_s=220,
             decides="bs1 (2.1x; K1 24.6 + K2 15.3 us, 44+22 MB): ramp/latency vs bandwidth; how much of K2 is "
                     "spent before its weights arrive -> size of the W2-prefetch-before-griddepcontrol.wait win")),
    _sun(replica(T, "lab.sun_r7c8_sweep", f"{CAND}/sunday/r7c8_lab.py", "--no-baseline --shapes 0 --no-tests",
                 phase="P2", priority=66, est_s=420,
                 decides="fresh lean sweep (reg ring vs compact CPA with r7 XD, R8_CANDS x CTAs/SM, all 6 buckets, "
                         "TUNE=True in prepare, + LAB nearby) -> its [table] line in the log. Rule: run only if "
                         "C8 f868e0f2 (same sweep on r6) has not returned or Saturday's XD A/B won; freeze the "
                         "table with freeze_r6.py --src moe_cuda_src_r7.py --drv driver_r7.py --noknobs --strip, "
                         "gate locally (final_gate.sh), then one okc check")),
    _sun(ncu(T, "sun_sglang_bs32", "baseline.py", index=2, kernel="Marlin|marlin|moe", count=1, full_count=1,
             set_="both", priority=70, est_s=220, needs=("gpu", "ncu", "sglang"),
             decides="SGLang Marlin at bs32 for comparison: its DRAM % / stall mix vs ours (what the baseline "
                     "does better at bs32, our weakest ratio)")),
    _sun(nsys(T, "sun_r8_bs128", R8, index=4, priority=74, est_s=120,
              decides="kernel chain of the r8 lead at bs128 (route/K1/K2/K3 gaps under PDL): is K3 or the prologue "
                      "worth the Sunday K3 / routing work (gap > 2 us)?")),
    _sun(tournament(T, name="sun_tournament_r3", candidates=[f"{R3}/[2-9]0_*.py", f"{CAND}/[1-9][0-9]_*.py"],
                    incumbent=R8, compare=CMP, args="--no-baseline --no-tests --check ends", est_s_each=90,
                    priority=64, duel=True, duel_threshold=0.01, duel_args="--check all", duel_est_s=110,
                    parse=dict(FUSED_PARSE),
                    decides="round-3 twins (20_ hyb bs16, 30_ r8x, 40_ r8x hyb, 50_ sweepA) + any Sunday MoE "
                            "prototype dropped as candidates/moe_w4a16/[1-9][0-9]_*.py vs the r8 lead, all 6 shapes; "
                            "skip the files Saturday's paired duels already decided (--skip). Rule: winner >= 1.01 "
                            "vs_incumbent and its paired duel >= 1.01 with ci_raw_lo > 1.000, fused path ok, tests "
                            "in its okc check -> next MoE check")),
    _sun(replica(T, "nearby.sun_incumbent", INC, "--nearby-only --no-tests", phase="P2", priority=76, est_s=240,
                 decides="incumbent vs SGLang on nearby shapes (2..512, skewed): robustness record for the review")),
]

EXPERIMENTS = SATURDAY + SUNDAY
DAY = {e["name"]: ("saturday" if e in SATURDAY else "sunday") for e in EXPERIMENTS}

# Sunday work that needs NEW CODE first (not runnable entries yet; build locally Saturday evening, compile-check with
# nvcc -arch=sm_90a, gate with problems/moe_w4a16/final_gate.sh, drop into h200/candidates/moe_w4a16/, add entries).
SUNDAY_NEEDS_CODE = [
    dict(name="moe.sun_s1_k1_bulkring", needs_code=True, priority=1, condition="bulk probe VERDICT S1_GO (or S1_WEAK)",
         build="K1 variant with 1 producer warp issuing cp.async.bulk (1D) weight chunks of 8-32 KB into an S-stage "
               "smem ring guarded by full/empty mbarriers (same per-expert unit order as decode_task); consumer warps "
               "keep the L11 dequant + mma.sync; start at bs32/bs16 buckets, then K2",
         test="tournament vs incumbent / hybrid on shapes 1,2 then all; ncu dram % and long_scoreboard"),
    dict(name="moe.sun_s3_w2_prefetch", needs_code=True, priority=2, condition="always (bs1/bs8 most)",
         build="K2: issue the first ring stages of W2 (bulk or cp.async) BEFORE griddepcontrol.wait; K1 triggers "
               "launch_dependents early; weights do not depend on K1, only inter does",
         test="paired --vs incumbent on shapes 0,3,1 (bs1/bs8/bs16)"),
    dict(name="moe.sun_k3_trtllm_ab", needs_code=True, priority=3, condition="import probe k3_trtllm=1",
         build="replace moe_combine by SGLang FusedPostExpertNormWeightedSumTRTLLM (cluster/PDL), BF16 norm weight "
               "kept BF16, duplicate-expert crediting preserved; warm every (M, cluster) variant in prepare",
         test="paired --vs hybrid on all shapes (K3 is 4-36 us of GPU time, ~0.6-1 us on the critical path)"),
    dict(name="moe.sun_humming_ab", needs_code=True, priority=4, condition="import probe humming=1",
         build="lab script timing humming_gemm (INDEXED / GROUPED_CONTIGUOUS, ModelOpt NVFP4 schema, exact) for W13 "
               "and W2 at bs128/256 under cold L2, vs our K1/K2 at the same routing",
         test="lab only (reference point; adopt nothing unless it beats our K1/K2 by > 10%)"),
    dict(name="moe.sun_s2_dequant_once", needs_code=True, priority=5, condition="ncu bs32/bs256 issue-bound",
         build="CTA-cooperative dequant-once units for bs>=32: dequant a weight tile once into smem bf16, reuse "
               "across all token tiles of that expert; cost-aware split of hot experts",
         test="tournament on shapes 2,4,5"),
]
