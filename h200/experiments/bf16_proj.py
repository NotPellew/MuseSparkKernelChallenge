"""OBSOLETE FOR THE NEXT SESSION (2026-10-24 ~14:20 UTC refresh): the next rental runs plan `next` (experiments/next_session.py, order_next.txt, PLAN_NEXT.md) on the CURRENT board files (h200/BOARD.json). The entries below stay selectable only as --day saturday / --day sunday (their "60"/"120" tags were removed, so a plain go.sh no longer mixes them in); bf16: r2g is still the board file, its next-session runs are bf16.nx.* (board path from BOARD.json).

muse_bf16_proj rental manifest (bf16_proj track agent, 2026-10-24 00:00 UTC). Supersedes experiments/bf16.py (now a
stub, so its untagged entries cannot run on top of these). Names stay under the toolkit's track key "bf16" with the
rental day in the name: bf16.sat.* / bf16.sun.*. Notes and decision rules: h200/notes/bf16_proj.md. Pinned files and
provenance (source, sha256, okc job, content hash verified): h200/candidates/bf16_proj/PINS.json.

DAY TAGS: every entry has plans=("saturday",) or plans=("sunday",). go.sh passes --plan-name 60/120 first and run_all
takes the LAST --plan-name, so select a day with
    bash h200/go.sh 45 -- --plan-name saturday                  (all tracks' Saturday entries)
    bash h200/go.sh 45 -- --plan-name saturday --only 'bf16.*'
Without --plan-name saturday/sunday none of these entries run.

Scored indices (TASK.md order): 0 qkv m1, 1 o m1, 2 pooler m1, 3 unpooler m1, 4 router m1, 5-9 m16, 10-14 m32,
15-19 m8, 20-24 m128, 25-29 m256 (layer order qkv, o, pooler, unpooler, router inside each load). A load's speedup is
sum(SGLang us) / sum(ours us) over its 5 layers, the score the geo-mean over the 6 loads: every us counts the same
inside a load; v32 (m256, 1.107x) and v16 (m128, 1.17x) are the weakest loads.

The manifest adapts to the okc checks that return before the rental. Fetch them first (read-only):
    export PATH=$HOME/.okc/bin:$PATH
    for j in 90e5719608d64036 c54b7bc2b4cc4b5e fe4ba0d57bdb47b5; do okc status $j --json >/dev/null; done
(the profiles land in dev/r2/profiles/<file>.<job>.json and go to the rental with the rsync).
    G (10_r2g.py = dev/r2/cand_best.py) passed -> calibrated against its own judge profile (P1), lead for ncu / nearby
    G still pending                             -> Saturday tournament: G with tests vs the calibrated board file
    G failed                                    -> G --tests-only (does it reproduce?) + E calibrated (passed) or tested
State 2026-10-24 (every queued check returned): G 90e57196 passed 1.270x (= 10_r2g.py = dev/r2/cand_best.py, the bf16
SUBMIT candidate, content_hash MATCH), E 1.276x, F 1.265x, D 1.278x, C 1.279x (C/D are LSK_TUNE files). Branch: lead r2g,
judged -> calib.r2g in the calibration block; nearby.r2g moves before the 30-minute cut (submit-file robustness).
"""
import glob
import json
from pathlib import Path

from common import calib, frozen_copy, ncu, replica, shell, tournament

REPO = Path(__file__).resolve().parents[2]
T = "bf16"
CAND = "h200/candidates/bf16_proj"
SUB = "submission.py"  # board file (4b1fbcd4, 1.192x); calib() runs its frozen copy h200/calib/bf16/
SUB_PROF = "profiles/submission.4b1fbcd40e464cb7.json"
SUB_FROZEN = frozen_copy(SUB_PROF) or SUB
C_PROF = "dev/r2/profiles/cand_r2c.b157635cb08b4108.json"  # best returned check: C 1.279x
JOBS = {"G": "90e5719608d64036", "E": "c54b7bc2b4cc4b5e", "F": "fe4ba0d57bdb47b5"}
# alt/: conditional fallbacks, explicit paths only (tournaments skip '_' names; a subdir keeps them out of '*.py' globs)
FILES = {"G": f"{CAND}/10_r2g.py", "E": f"{CAND}/alt/r2e.py", "F": f"{CAND}/alt/r2f_sweep.py", "C": f"{CAND}/alt/r2c_check.py"}
# ncu shapes: qkv m1 (lsk cluster split-K), qkv m32 (one-kernel split-K), qkv m128 (addmm), pooler m128 (cublas_t),
# qkv m256 (cublas), pooler m256 (cublas_t), router m256 (Triton-TMA FP32 atomics + fill kernel)
NCU_SHAPES = "0,10,20,22,25,27,29"
# ---- round 3 drop zone (track bf16_r3; h200/notes/bf16_r3_round3.md, SOURCES.json there)
R3DIR = "h200/candidates/bf16_r3/round3"
R3F1 = f"{R3DIR}/10_r3f1_tmap.py"  # G + router m32/64/128/256: Triton TMA kernel launched with PDL after a zero-fill
#                                     node (gdc_wait right before its atomics); same entries as check aa95f4ea/d3b6bc26 1.289x
R3_ROUTER_SCORED = "14,24,29"       # router m32 / m128 / m256 = the scored shapes whose entries changed (m64 is nearby)
R3_ROUTER_NEARBY = [f"m {m}, layer router" for m in (24, 48, 64, 96, 192)]
SAT, SUN = ("saturday",), ("sunday",)


def judged(key: str):
    """(profile path, summary) of a returned okc check, else (None, None)."""
    hits = sorted(glob.glob(str(REPO / "dev" / "r2" / "profiles" / f"*.{JOBS[key]}.json")))
    if not hits:
        return None, None
    try:
        s = json.loads(Path(hits[-1]).read_text()).get("summary") or {}
    except Exception:  # noqa: BLE001
        return None, None
    return str(Path(hits[-1]).relative_to(REPO)), s


def state(summary) -> str:
    if not summary:
        return "pending"
    return "passed" if summary.get("passed") is True and summary.get("status") == "ok" else "failed"


G_PROF, G_SUM = judged("G")
E_PROF, E_SUM = judged("E")
F_PROF, F_SUM = judged("F")
G_STATE, E_STATE = state(G_SUM), state(E_SUM)
# lead = the frozen round-2 proposal G unless the judge failed it, then E, then C (passed, in-prepare sweeps)
if G_STATE != "failed":
    LEAD, LK, LEAD_PROF, LEAD_SUM = FILES["G"], "r2g", G_PROF, G_SUM
elif E_STATE != "failed":
    LEAD, LK, LEAD_PROF, LEAD_SUM = FILES["E"], "r2e", E_PROF, E_SUM
else:  # C as checked: passed 1.279x, but its in-prepare sweeps may pick a slightly different table on the rental
    LEAD, LK, LEAD_PROF = FILES["C"], "r2c", C_PROF
    try:
        LEAD_SUM = json.loads((REPO / C_PROF).read_text()).get("summary") or {}
    except Exception:  # noqa: BLE001
        LEAD_SUM = {}
LEAD_JUDGED = state(LEAD_SUM) == "passed"
# Fix stage (2026-10-24 01:10 UTC): C's file sweeps in prepare (LSK_TUNE + SK_TUNE, ~120 s + 250 s budgets), so
# calib / nearby runs of it would hit their timeouts and an ncu run would profile the sweep. In that branch (G and E
# both failed) calib.r2c and nearby.r2c are dropped and the ncu diagnostics run on G's frozen file (same lsk / sk /
# TMA / cuBLAS kernel families, no sweeps; ncu only profiles, a failing test does not matter there).
LEAD_SWEEPS = LK == "r2c"
NCU_FILE, NCU_KEY = (FILES["G"], "r2g") if LEAD_SWEEPS else (LEAD, LK)


def day(e: dict, plans: tuple) -> dict:
    """Helper output -> bf16.sat.* / bf16.sun.* with its day tag."""
    e = dict(e)
    tag = "sat" if plans == SAT else "sun"
    e["name"] = f"{T}.{tag}." + e["name"][len(T) + 1:]
    e["plans"] = plans
    return e


EXPERIMENTS = []

# ===================================================================================== SATURDAY (~6 min + calibration)
# P1 calibration block: the board file paired with SGLang like the judge. Fills the SGLang cache every later
# --no-baseline bf16 run reads, and stands in for the tournament's incumbent run (same sha256, all shapes).
EXPERIMENTS.append(day(calib(
    T, SUB, SUB_PROF, priority=10, args="--no-tests --check all", est_s=130,
    decides="replica-vs-judge bias per shape on the board file (judge 1.192x; Triton + cuBLAS kernels). RULE: median "
            "|ours d%| <= 3% and replica speedup within +-2% of 1.192 -> read later bf16 numbers as judge-equivalent "
            "after the per-shape bias; > 5% -> per-shape bias table only (no absolute claims), check P0 clock/flush "
            "and run bf16.sun.flushgate first on Sunday"), SAT))

if LEAD_JUDGED and not LEAD_SWEEPS:
    # the lead passed its okc check: calibrate it (lsk / Triton-TMA / sk kernel families) instead of re-testing it
    EXPERIMENTS.append(day(replica(
        T, f"calib.{LK}", LEAD, f"--no-tests --no-baseline --check all --compare {LEAD_PROF} --label {LK}",
        phase="P1", priority=12, est_s=110,
        decides=f"replica-vs-judge bias of the round-2 kernel families on the frozen lead {LK} (judge "
                f"{float(LEAD_SUM.get('speedup') or 0):.3f}x). RULE: lsk / TMA / sk shapes within the board file's "
                "bias +-3% -> Sunday numbers for these families are read at face value; a family offset > 3% (e.g. "
                "the cluster shapes) -> judge Sunday candidates only against the lead in the same session "
                "(vs_incumbent / paired duel) and read bf16.sat.battery_topo"), SAT))
elif not LEAD_SWEEPS:
    # lead not judged yet (G pending, or G failed and E pending): test it. Incumbent = calibrated board file (0 s).
    # (G and E both failed -> C, judged and passed, with in-prepare sweeps: nothing to re-test on the rental)
    EXPERIMENTS.append(day(tournament(
        T, name="tournament", candidates=[LEAD], incumbent=SUB_FROZEN, compare=C_PROF,
        args="--no-baseline --check all", est_s_each=120, priority=10, duel=False,
        decides=f"is the frozen round-2 proposal ({LK}; G = dev/r2/cand_best.py) correct on the H200 and at least "
                "C's 1.279x? Per-shape times are compared with C's judge profile (25/30 shapes run the same kernels "
                "as C). RULE (correctness is the gate, speed is the okc check's job): tests pass and every rep's "
                "check passes -> it stays the submit proposal; the speed decision waits for its own okc check "
                "(the board file's bias comes from Triton/cuBLAS kernels, not lsk cluster/TMA, and calibration only "
                "aims for +-2%, so a 0.5% replica margin decides nothing). A test fails -> do not submit it, fall "
                "back to E/C, debug the failing case Sunday. Only a gross miss (bias-corrected < 1.24, i.e. > 3% "
                "under C) -> list the shapes > 0.3 us slower than C's judge times for Sunday"), SAT))
if G_STATE == "failed":
    EXPERIMENTS.append(day(replica(
        T, "r2g_tests_only", FILES["G"], "--tests-only --label r2g", phase="P2", priority=12, est_s=70,
        decides="the judge failed G: does the failure reproduce on the rental (H200-only race like prefill's)? "
                "RULE: reproduces -> Sunday: bisect the table entry (tma / sk / lsk) that fails and freeze without it; "
                "does not reproduce -> one more okc check of G before dropping it"), SAT))

# ---- round 3 (plan integration 2026-10-24): G vs its tmap twin, and research test T5 (measurement only)
EXPERIMENTS.append(day(shell(
    T, "duel_r3f1_vs_r2g",
    ["{py}", "{h200}/judge_replica.py", R3F1, "--problem", "bf16", "--out", "{out}", "--vs", LEAD, "--shapes",
     R3_ROUTER_SCORED] + [x for sh in R3_ROUTER_NEARBY for x in ("--shape", sh)]
    + ["--check", "all", "--label", "duel_r3f1_vs_r2g"],
    phase="P2", priority=40, est_s=100, timeout_s=420, needs=("gpu", "h200"),
    decides="round-3 bf16 submit candidate 10_r3f1_tmap vs the lead G (10_r2g), paired, its 9 tests first, every rep "
            "checked, on the router shapes whose entries changed (m32/m128/m256 scored + m24/48/64/96/192 nearby); "
            "all other shapes run identical code. RULE (round-3 notes): tests pass and the scored router shapes are "
            "together >= G (load-weighted paired speedup >= 1.000; expected -0.5 us per router shape) and no router "
            "shape (scored or nearby) is > 0.3 us slower than G -> 10_r3f1_tmap is the next bf16 okc check / submit "
            "proposal (its same-entries twin cand_r3a scored 1.289x vs G's 1.270x); a gross router regression -> "
            "keep G"), SAT))
EXPERIMENTS.append(day(shell(
    T, "t5_bw_ceiling",
    "( {py} {h200}/candidates/moe_w4a16/lab/bulkring_probe.py --sizes 64,36,16,8 --reps 9 --budget 60 ; "
    "{py} {repo}/dev/h200_lab/run_local.py {repo}/dev/h200_lab/exp_dram.py --only dram_size --budget 45 "
    "--max-chars 20000 ) 2>&1 | {py} {h200}/candidates/bf16_proj/tools/t5_fit.py",
    phase="P2", priority=30, est_s=75, timeout_s=300, needs=("gpu", "h200"),
    decides="research test T5 (hypotheses_bf16_proj.md; measurement only, existing code): bandwidth ceiling vs "
            "bytes in flight at the bf16 weight sizes (8/16/36/64 MiB): cp.async.bulk ring and register double "
            "buffer (MoE bulk-ring probe; build shared with moe.lab.sat_bulkring) + Triton LDG ramp (h200 lab), "
            "CUPTI spans, cold L2; t5_fit.py fits marginal TB/s and intercept between 36 and 64 MiB per mode (the "
            "lsk mode itself is compress.sat.lsk_bytes). RULE: t5_verdict=H5_CONFIRM (some mode >= 4.40 TB/s "
            "marginal, intercept <= 2.0 us) -> an lsk variant fed by a bulk-copy ring is the bf16 day-2 item and a "
            "no-compression 1.45-1.5x is possible; H5_REFUTE (every mode <= 4.25 TB/s) -> the leaders' ~1.5x is "
            "compression: bf16 effort goes to lsk + 12-bit planes (H1/T1, needs code); H5_UNCLEAR -> read the "
            "per-mode lines next to lsk_bytes' slope"), SAT))

# P3: the one ncu item -- all decisive shapes in ONE process (one import + prepare instead of seven ncu.sh runs)
EXPERIMENTS.append(day(shell(
    T, f"ncu.{NCU_KEY}_multi",
    ["{py}", "{h200}/candidates/bf16_proj/tools/ncu_multi.py", "--cand", NCU_FILE, "--problem", "bf16", "--indices",
     NCU_SHAPES, "--out", "{out}", "--name", f"{NCU_KEY}_multi"],
    phase="P3", priority=10, est_s=150, timeout_s=480, needs=("gpu", "ncu"),
    decides="where the lead's time goes on 7 decisive shapes (qkv m1 lsk cluster split-K, qkv m32 one-kernel "
            "split-K, qkv/pooler m128 and m256 cuBLAS, router m256 TMA atomics + fill): DRAM TB/s, SM and tensor-pipe "
            "%, grid, stall_no_instruction share. RULES: (1) cuBLAS m128/m256 with tensor pipe < 60% AND DRAM < 75% "
            "of peak (or a separate splitK-reduce kernel > 1 us) -> Sunday #1 = Hopper wgmma swap-AB cluster split-K "
            "GEMM for BF16 m>=128; both > 80% -> m>=128 is at the roof, Sunday goes to router m>=64 instead. "
            "(2) no_instruction > 10% of stalls on lsk / sk / TMA kernels -> SASS shrinking (constexpr "
            "specialisation) becomes a Sunday item; < 5% -> the icache question is closed for bf16. (3) qkv m32 sk "
            "kernel < 3.5 TB/s -> the split-K tail is still the cost: 132-CTA stream-K variant Sunday"), SAT))

# P3: cheap die probe (no candidate; ~20 s nvcc + a few launches)
EXPERIMENTS.append(day(shell(
    T, "battery_topo", ["{py}", "{repo}/dev/tough/h200_battery.py", "topo"], phase="P3", priority=20, est_s=45,
    needs=("gpu", "nvcc"),
    parse={"s8_116kb": r"smem=116KB .*?\bS8:(-?\d+)", "s4_64kb": r"smem=64KB .*?\bS4:(-?\d+)",
           "s8_16kb": r"smem=16KB .*?\bS8:(-?\d+)"},
    decides="cluster capacity of this die vs the judge's (116 KB: S2 66, S4 30, S6 17, S8 15, S16 7). lsk uses "
            "cluster split-K up to S=8 (router m1-16), so this explains lsk-shape calibration offsets. RULE: same "
            "numbers -> lsk timings comparable, nothing to do; fewer clusters -> treat lsk offsets as die effects and "
            "(Sunday) prefer S<=4 lsk configs wherever they cost <= 0.1 us (the reviewers' dies may differ too)"),
    SAT))

# extra (priority >= 60: only if the block still has time after P1-P3; Sunday has the full-repetition version)
EXPERIMENTS.append(day(replica(
    T, f"nearby.{LK}", LEAD, "--nearby-only --no-tests --max-reps 20 --check ends", phase="P2", priority=60,
    est_s=160, needs=("gpu", "sglang"), enabled=not LEAD_SWEEPS,
    decides="final-review robustness of the lead on the 40 nearby shapes (m 2,4,12,24,48,64,96,192 x 5 layers; "
            "its buckets were tuned at the scored m only), paired with SGLang. RULE: geomean >= 1.10 and every shape "
            ">= 0.97 -> submit-safe as is; any shape < 0.97 -> fix that (layer, m-bucket) entry before the final "
            "submit (Sunday)"), SAT))

# ===================================================================================== SUNDAY (1-2 h; refine after Sat)
EXPERIMENTS.append(day(calib(
    T, SUB, SUB_PROF, priority=10, args="--no-tests --check all", est_s=130,
    decides="fresh-session calibration on the board file (drift vs Saturday); refills the SGLang cache. RULE: "
            "per-shape bias moved > 2% vs Saturday -> re-read Saturday's numbers with Sunday's bias"), SUN))
if LEAD_JUDGED and not LEAD_SWEEPS:
    EXPERIMENTS.append(day(replica(
        T, f"calib.{LK}", LEAD, f"--no-tests --no-baseline --check all --compare {LEAD_PROF} --label {LK}",
        phase="P1", priority=12, est_s=110,
        decides="lead calibration again; doubles as the incumbent run of bf16.sun.tournament (same sha, all shapes)"),
        SUN))
EXPERIMENTS.append(day(replica(
    T, "flushgate.submission", SUB_FROZEN,
    f"--no-tests --shapes 0,2,4,9,20 --order flush_gate --check ends --compare {SUB_PROF} --label submission",
    phase="P1", priority=14, est_s=70,
    decides="(toolkit methodology, moved from bf16.py) flush-then-gate vs gate-then-flush: which matches the judge? "
            "RULE: only matters if Saturday's calibration missed by > 3%: the closer order becomes --order for "
            "every later run"), SUN))

sun_cands = [f"{CAND}/[1-9][0-9]_*.py",  # 20_r2g2.py + anything frozen after Saturday (30_* G3, 50_* wgmma ...)
             f"{R3DIR}/[1-9][0-9]_*.py"]  # round 3: 10_r3f1_tmap (+ later round-3 freezes)
if F_PROF is None:
    sun_cands.append(FILES["F"])  # F's okc check never returned: its in-prepare finalist sweep runs here instead
EXPERIMENTS.append(day(tournament(
    T, name="tournament", candidates=sun_cands, incumbent=LEAD, compare=LEAD_PROF or C_PROF,
    args="--no-baseline --check all", est_s_each=120, priority=20, duel=True, duel_threshold=0.003,
    decides="which frozen variant beats the lead in one session: 20_r2g2 (D's in-run finalists: router32 lsk L13, "
            "router128 TMA s33), a G3 from F's finalists if built (30_*), Sunday prototypes (50_* wgmma m>=128). "
            "RULE: vs_incumbent >= 1.003 AND the paired duel's point estimate >= 1.003 with tests passing -> that file "
            "is the next okc check / submit proposal; else the lead stays"), SUN))
EXPERIMENTS.append(day(replica(
    T, f"nearby_full.{LK}", LEAD, "--nearby-only --no-tests --check all", phase="P2", priority=40, est_s=240,
    needs=("gpu", "sglang"),
    decides="nearby robustness with the judge's 60 repetitions (Saturday ran 20, if it got there). RULE: geomean "
            ">= 1.10 and min >= 0.97 -> submit-safe; else fix the slow (layer, m-bucket) entries first"), SUN))
for nm, idx, kern, why in (
        ("poo256_full", 27, "nvjet|gemm|splitK|cutlass|sm90",
         "pooler m256 cuBLAS (largest m>=128 gap, ~10 us): instruction-level hotspots, L2->SM vs DRAM, tile and "
         "split-K plan -> the wgmma prototype's tile / split choice"),
        ("qkv32_full", 10, "_sk_kernel|_sk_piece",
         "qkv m32 one-kernel split-K: is the remaining ~1.8 us the reduce tail or the x re-reads -> stream-K or "
         "x-in-smem variant, or stop"),
        ("rou256_full", 29, "_tma_kernel|elementwise|Fill",
         "router m256 TMA FP32 atomics + fill (9.6 us vs ~2.7 SOL): atomics vs MMA vs fill node -> hi/lo wgmma router "
         "kernel or PDL on the fill")):
    EXPERIMENTS.append(day(ncu(T, f"{LK}_{nm}", LEAD, index=idx, kernel=kern, count=1, full_count=2, set_="full",
                               priority=30, est_s=150,
                               decides=f"{why}. RULE: design input for the Sunday prototype, no adopt decision"), SUN))
EXPERIMENTS.append(day(ncu(
    T, "sglang_poo256", "baseline.py", index=27, kernel=".*", count=1, full_count=2, set_="fast", priority=45,
    est_s=120, needs=("gpu", "ncu", "sglang"),
    decides="SGLang's own cuBLAS kernel at pooler m256 vs our cublas_t (same bytes). RULE: SGLang's faster per byte -> "
            "use F.linear's algo for that bucket (table change, PREC_GUARD applies)"), SUN))
EXPERIMENTS.append(day(shell(
    T, "battery_diag", ["{py}", "{repo}/dev/tough/h200_battery.py", "diag"], phase="P4", priority=80, est_s=90,
    needs=("gpu", "nvcc"),
    decides="wstream instruction-fetch diagnosis by timing (o m1: Triton vs wstream TMA / LDGSTS, 1 vs 2 launches in "
            "one graph; the 2nd launch runs with a warm icache). Demoted from Saturday: wstream is dead code since lsk "
            "(A 1.275x), m<=16 sits within 0.3-0.6 us of the floor, ca88's SASS-size probe measured the icache cost, "
            "and bf16.sat.ncu.*_multi reads stall_no_instruction on the live kernels. RULE: lab data for the big "
            "MoE / decode kernels: wstream x2-x1 >= 2 us larger than Triton's -> icache confirmed as its fixed cost"),
    SUN))
for nm, flag, why in (("flush128", "--flush-mb 128", "L2 flush size 128 vs 512 MB"),
                      ("nogate", "--gate-us 0", "no launch gate (the judge uses ~300 us)"),
                      ("writeflush", "--flush-kind write", "write flush (dirty L2) vs the judge's read flush")):
    EXPERIMENTS.append(day(replica(
        T, f"{nm}.submission", SUB, f"--no-tests --no-baseline --shapes 0,2,4,9,20 {flag}", phase="P4",
        priority=85, est_s=60,
        decides=f"(toolkit methodology, moved from bf16.py) does the {why} change our times? RULE: > 2% -> the "
                "replica's timer is sensitive to it; note it next to every number that depends on it"), SUN))
