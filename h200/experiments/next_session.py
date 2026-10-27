"""The NEXT H200 session (plan 'next'): `bash h200/rental_start.sh okc-h200 --day next --minutes 60` (or 120).
Written 2026-10-24 ~13:50-14:20 UTC (plan refresh after round 4; rounds 1-3 Saturday/Sunday entries are superseded:
their plan tags no longer include "60"/"120" and go.sh defaults to --day next). Order and @cut marks:
h200/order_next.txt; reasoning, timings and decision rules: h200/PLAN_NEXT.md.

Every entry here starts from the CURRENT board files, read at load time from h200/BOARD.json (path + sha256 + okc
profile per track). When a board file changes, edit BOARD.json only; names stay stable (`<track>.nx.*.board`).
The manifest REFUSES TO LOAD if a pinned board file's sha256 differs from BOARD.json (preflight then fails).

Blocks (order_next.txt):
  1. robustness of the five board files: bf16 full calibration (also the bf16 tournament's incumbent run), then per
     board file ONE replica run = 2 scored anchors (calibration vs the judge's profile) + the nearby shapes + ad-hoc
     edge shapes at its routing / bucket boundaries, paired with SGLang, EVERY repetition checked (the final review
     reruns nearby shapes; a slow or wrong nearby shape is the biggest remaining risk).
  2. rental-only unknowns: ncu counters, the attention WGMMA-verify fence diagnostic, the decode chain-tax
     microbenchmark (new: candidates/decode_layer/lab/chain_tax.py), bf16 bandwidth ceiling, our MoE kernel at
     prefill's T=753 (port probe), MoE ncu at bs1/16/32/256.
  3. round-5 drop zones (bf16 + MoE tournaments vs the board files) and the one open round-4 A/B (attention SL
     source of d1).
  4. (120 min) calibrations of the rest, ncu of the heaviest kernels of every board file, nsys, the remaining
     probes (MoE dynamic tasks r13b, prefill T=753 quack tiles + W4A16 per-expert, WV forced ncu), edge stress,
     nearby of round-5 leads, cold compiles.
"""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

from common import REPO, ncu, nsys, replica, shell, tournament

NEXT = ("next", "60", "120")
H = REPO / "h200"
BOARD = {k: v for k, v in json.loads((H / "BOARD.json").read_text()).items() if not k.startswith("_")}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


for _t, _b in BOARD.items():
    _p = REPO / _b["file"]
    if not _p.exists():
        raise FileNotFoundError(f"BOARD.json {_t}: {_b['file']} does not exist")
    if _b.get("sha256") and _sha(_p) != _b["sha256"]:
        raise ValueError(f"BOARD.json {_t}: sha256 of {_b['file']} differs from BOARD.json (not the board bytes)")


def bf(t: str) -> str:
    return BOARD[t]["file"]


def prof(t: str) -> str:
    return BOARD[t]["profile"]


def lab(t: str) -> str:
    return BOARD[t]["label"]


def nx(e: dict) -> dict:
    """helper output '<track>.<rest>' -> '<track>.nx.<rest>', tagged for plan 'next' (and the 60/120 phase plans)."""
    e = dict(e)
    t = e["track"]
    e["name"] = f"{t}.nx." + e["name"][len(t) + 1:]
    e["plans"] = NEXT
    return e


def rargv(track: str, name: str, cand: str, argv: list, **kw) -> dict:
    """judge_replica with an argv list (ad-hoc --shape values contain spaces and commas)."""
    return nx(shell(track, name, ["{py}", "{h200}/judge_replica.py", cand, "--problem", track, "--out", "{out}"]
                    + argv, **kw))


def shapes(lst: list) -> list:
    return [x for s in lst for x in ("--shape", s)]


def drop_zone(*dirs: str) -> list:
    """round-5 tournament files (top-level [1-9][0-9]_*.py of the drop-zone folders)."""
    return [f"{d}/[1-9][0-9]_*.py" for d in dirs]


def r5_lead(*dirs: str) -> str | None:
    """the round-5 lead: the path in <dir>/LEAD.txt if present, else the lowest-numbered tournament file."""
    for d in dirs:
        f = REPO / d / "LEAD.txt"
        if f.exists():
            p = f.read_text().strip()
            if p and (REPO / p).exists():
                return p
    hits = sorted(h for d in dirs for h in glob.glob(str(REPO / d / "[1-9][0-9]_*.py")))
    return str(Path(hits[0]).relative_to(REPO)) if hits else None


RENTAL = ("gpu", "h200", "sglang")
NCU = ("gpu", "h200", "ncu")
NCU_MULTI = "{h200}/candidates/bf16_proj/tools/ncu_multi.py"
FUSED_PARSE = {"fused": r"\[prepare\] (fused path ok|using SGLang Marlin fallback)",
               "selftest_fail": r"(self-test failed bs=\d+ \w+: rel err [0-9.e+-]+)",
               "selftest_warn": r"(WARNING self-test failed bs=\d+ \w+)"}
VALIDATE = {"val_moe16k": r"\[validate\] moe T16384 .*?-> (ok|FAIL|FALLBACK|default)",
            "val_moe3012": r"\[validate\] moe T3012 .*?-> (ok|FAIL|FALLBACK|default)"}
NEARBY_RULE = ("RULE (every board file): a failed check on ANY shape -> that file has a correctness bug off the "
               "scored shapes: tell Yannic first, the track fixes the route/guard of that shape class (one local gate "
               "+ one okc check of the fixed file) before the contest ends; a nearby / ad-hoc shape < 0.97x SGLang -> "
               "route that shape class back to the incumbent path or SGLang's kernel at the next freeze; geo-mean of "
               "the nearby shapes >= ~0.9x the board score and every shape >= 1.00x -> submit-safe, nothing to do. "
               "Anchors (2 scored shapes) read as calibration: |d%| <= 3% -> the rental's absolute numbers are "
               "judge-equivalent for this file")

# ---------------------------------------------------------------- ad-hoc edge shapes per board file (routing edges)
ATT_ADHOC = [  # board r4d: table entries apply at page 1, tp8, attended span 0.8-1.25x the tuned span (full 66-104K)
    "batch 1, ctx 100000, heads tp8, layer full, page 1, dist coherent",           # SL-full n2/c132 at the span edge
    "batch 1, ctx 120000, heads tp8, layer full, page 1, dist coherent",           # past the span: C1 heuristic at B1
    "batch 1, ctx 100000, heads tp8, layer full, page 1, q_len 8, dist coherent",  # WV full verify at the span edge
    "batch 1, ctx 200000, heads tp8, layer sliding, page 1, q_len 8, dist soft",   # WV sliding verify, long table
    "batch 40, ctx 50000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft",  # SL verify cap
    "batch 48, ctx 40000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft",  # past cap: FA3
    "batch 48, ctx 40000, heads tp8, layer sliding, page 1, spread agentic, dist soft",  # SL decode > resident clusters
    "batch 4, ctx 50000, heads tp8, layer sliding, page 1, q_len 4, dist soft",    # q_len 4
    "batch 2, ctx 120000, heads tp8, layer sliding, page 64, dist soft, kv_scale 0.015625",  # SL heuristic page 64
    "batch 3, ctx 70000, heads dp, layer sliding, page 1, dist soft",              # dp heads: must route away from SL
]
MOE_ADHOC = [f"bs {b}, sharding ep8" for b in (40, 300, 362, 489, 724, 1100)]  # bs40 = old fallback size; 257-362 =
#   untimed shared-x-ring range; 363-724 = the 512 bucket (cp.async x4) at real sizes; 1100 = above the 1024 bucket
DEC_ADHOC = [  # board r4c: plan buckets T <= 1/8/16/32/64/128/256 (T = batch * q_len), SL / C1 tuned spans
    "batch 33, ctx 40000, layer sliding, page 1, spread agentic, dist soft",           # T33: bottom of the 64 bucket
    "batch 64, ctx 20000, layer full, page 1, spread agentic, dist soft",              # T64: top of the 64 bucket
    "batch 20, ctx 40000, layer full, page 1, q_len 8, spread agentic, dist soft",     # T160: 256 bucket, full verify
    "batch 1, ctx 150000, layer full, page 1, dist soft",                              # T1 full past the C1 span
]
PRE_TSWEEP = [  # board f4: _t_bucket = nearest of 753 / 3012 / 16384 in log space (edges T=1506, T~7025)
    "batch 1, ctx 0, layer sliding, q_len 1536, page 1, dist soft",      # smallest T of the 3012 hybrid (quack+Marlin)
    "batch 1, ctx 20000, layer full, q_len 7000, page 1, dist soft",     # top of the 3012 bucket
    "batch 1, ctx 20000, layer full, q_len 7168, page 1, dist soft",     # bottom of the 16384 bucket (quack qk)
]
BF16_EDGES = [f"m {m}, layer {ly}" for m in (33, 129, 257, 300) for ly in ("qkv_gate", "o", "pooler", "unpooler", "router")]

# ---------------------------------------------------------------- drop zones / labs
ATT4 = "h200/candidates/attention_decode/round4"
R4A = f"{ATT4}/21_r4_frozen_a.py"            # R4-1/R4-2 SL source, same d1 configs as the board (n16 / n2 c132)
WV_LAB = f"{ATT4}/_r4d_wv_only_lab.py"       # _r4d_h200_lab_nofence.py, LAB wv only
WV_FORCE = f"{ATT4}/_r4d_force_wv16_lab.py"  # WV DEFER s16 forced on every shape (ncu only)
BF16_R5 = ("h200/candidates/bf16_r5/round5", "h200/candidates/bf16_proj/round5")
MOE_R5 = ("h200/candidates/moe_w4a16/round5",)
R3F1 = "h200/candidates/bf16_r3/round3/10_r3f1_tmap.py"  # G + tmap router (never checked as a frozen file)
MOE_LAB = "{repo}/h200/candidates/moe_w4a16/lab"
R13B = "h200/candidates/moe_w4a16/round4/lab/r13b_dyn_adapt_lab.py"
CHAIN = "{h200}/candidates/decode_layer/lab/chain_tax.py"
T753 = "h200/candidates/prefill_layer/round4/_lab_r4_t753_tiles.py"
bf16_r5_files = sorted(h for d in BF16_R5 for h in glob.glob(str(REPO / d / "[1-9][0-9]_*.py")))
moe_r5_files = sorted(h for d in MOE_R5 for h in glob.glob(str(REPO / d / "[1-9][0-9]_*.py")))

EXPERIMENTS = []
E = EXPERIMENTS.append

# ===================================================================== 1. robustness of the board files (+ calibration)
E(nx(replica("bf16", "calib.board", bf("bf16"), f"--no-tests --check all --compare {prof('bf16')} --label {lab('bf16')}",
             phase="P1", priority=10, est_s=130, needs=("gpu", "sglang"),
             decides=f"bf16 board file {lab('bf16')} (judge {BOARD['bf16']['judge']}x) vs its judge profile, all 30 "
                     "shapes paired with SGLang, every rep checked; fills the SGLang cache and IS the incumbent run of "
                     "bf16.nx.tournament_r5. RULE: median |ours d%| <= 3% and replica within +-2% of the judge -> bf16 "
                     "absolute numbers are judge-equivalent; > 5% -> read offsets only (paired numbers unaffected)")))
E(rargv("attention", "nearby.board", bf("attention"),
        ["--no-tests", "--shapes", "1,7", "--nearby", "--max-reps", "20", "--check", "all", "--compare",
         prof("attention"), "--label", f"nearby_{lab('attention')}"] + shapes(ATT_ADHOC),
        phase="P2", priority=12, est_s=340, timeout_s=1000, needs=RENTAL,
        decides=f"attention board file {lab('attention')} off the scored shapes: anchors 1 (full d1, SL-full n2/c132) "
                "and 7 (full v1, WV wgmma), the 8 nearby shapes, 10 ad-hoc edges (SL-full / WV at the tuned-span "
                "edge, past it, SL verify at its batch cap 40 and past it (FA3), SL decode B48, q_len 4, page 64 + "
                "kv_scale, dp heads). WV and SL-full only ever ran on the scored shapes on an H200. " + NEARBY_RULE))
E(rargv("moe", "nearby.board", bf("moe"),
        ["--no-tests", "--shapes", "1,2", "--nearby", "--max-reps", "30", "--check", "all", "--compare", prof("moe"),
         "--label", f"nearby_{lab('moe')}"] + shapes(MOE_ADHOC),
        phase="P2", priority=13, est_s=280, timeout_s=900, needs=RENTAL, parse=FUSED_PARSE,
        decides=f"MoE board file {lab('moe')} off the scored sizes, paired with SGLang Marlin: anchors bs16 / bs32 "
                "(the weakest shapes), the 12 nearby sizes (2..512, skewed 1/16/256) and bs 40 / 300 / 362 / 489 / "
                "724 / 1100 (the 257-362 shared-x-ring range was never timed on an H200; the 512 bucket's cp.async x4 "
                "was only forced locally at bs <= 300 because of the 99 KB smem cap). fused must read 'fused path ok' "
                "and no selftest_warn. " + NEARBY_RULE + "; a bucket losing > 3% to the next-smaller bucket's config "
                "-> move the bucket boundary at the next freeze"))
E(rargv("decode", "nearby.board", bf("decode"),
        ["--no-tests", "--shapes", "0,4", "--nearby", "--max-reps", "12", "--check", "all", "--compare", prof("decode"),
         "--label", f"nearby_{lab('decode')}"] + shapes(DEC_ADHOC),
        phase="P2", priority=14, est_s=320, timeout_s=1000, needs=RENTAL,
        decides=f"decode_layer board file {lab('decode')} off the scored shapes: anchors d1s / d32s, the 6 nearby "
                "shapes (T 2..96, page 64, kv_scale, q_len 8 at batch 2/12) and T33 / T64 (the 64 bucket, never "
                "scored), T160 full verify (256 bucket below its tuned T), T1 full at ctx 150K (attention past the C1 "
                "span). SL, the MoE r8 kernels and the lsk / cluster-boundary plans were tuned at the scored T only. "
                + NEARBY_RULE + "; a shape > 15% below the nearest scored shape's ratio -> fix that bucket's plan"))
E(rargv("prefill", "nearby.board", bf("prefill"),
        ["--no-tests", "--shapes", "2", "--nearby", "--max-reps", "4", "--check", "all", "--compare", prof("prefill"),
         "--label", f"nearby_{lab('prefill')}"] + shapes(PRE_TSWEEP),
        phase="P2", priority=15, est_s=290, timeout_s=1000, needs=RENTAL, parse=VALIDATE,
        decides=f"prefill board file {lab('prefill')} off the scored shapes: anchor 2 (t4 sliding = the 3012 hybrid), "
                "the 6 nearby shapes (T 257-4096; T=2048 / 4096 run the 3012 hybrid, batch 2 x 753 = T 1506 sits on "
                "the 753|3012 edge -> Marlin) and T 1536 / 7000 / 7168 at the bucket edges (hybrid with the fewest "
                "tokens, top of 3012, quack qk with the fewest tokens). val_moe16k / val_moe3012 must read ok. "
                + NEARBY_RULE + "; a hybrid / qk shape < 0.97x -> move that T range to the next bucket's MoE choice"))
E(rargv("bf16", "nearby.board", bf("bf16"),
        ["--no-tests", "--nearby-only", "--max-reps", "30", "--check", "all", "--label", f"nearby_{lab('bf16')}"],
        phase="P2", priority=16, est_s=200, timeout_s=700, needs=("gpu", "sglang"),
        decides=f"bf16 board file {lab('bf16')} on the 40 nearby shapes (m 2,4,12,24,48,64,96,192 x 5 layers; its "
                "buckets were tuned at the scored m only), paired with SGLang, every rep checked. " + NEARBY_RULE
                + "; bf16 specific: geo-mean >= 1.10 and every shape >= 0.97 -> submit-safe"))

# ===================================================================== 2. rental-only unknowns (ncu, labs, probes)
E(nx(shell("moe", "ncu.board_multi",
           ["{py}", NCU_MULTI, "--cand", bf("moe"), "--problem", "moe", "--indices", "0,1,2,5", "--out", "{out}",
            "--name", f"{lab('moe')}_multi"],
           phase="P3", priority=10, est_s=180, timeout_s=600, needs=NCU,
           decides="MoE board kernels at bs1 / bs16 / bs32 / bs256 (K1 + K2 moe_gemm, combine), one import: DRAM "
                   "TB/s, issue / SM %, occupancy, registers, SASS size, stall mix incl. no_instruction. The round-5 "
                   "question (bs16/32: dequant-once vs scheduling). RULE (research tests 1/2/4): long_scoreboard on "
                   "top and DRAM < 70% -> bytes in flight (bulk ring, H1); issue > 60% or math/mio on top -> dequant-"
                   "once (H2); no_instruction > 10% -> compact SASS (H4); K2 at bs16/32 with a low SM % and short "
                   "duration -> the granularity tail (hot-expert split, H3)")))
E(nx(replica("attention", "lab.wv_fence", WV_LAB, "--no-tests --no-baseline --shapes 0 --max-reps 5 --check ends "
             "--label wv_fence_lab", phase="P2", priority=20, est_s=260, timeout_s=800, needs=("gpu", "h200"),
             parse={"wv_lines": r"(LAB wv .*)"},
             decides="attention research Test 2 (full-verify WGMMA prototype, WV): the 'LAB wv' lines time every "
                     "WV variant vs the board's choice on full B1/16/32 and sliding B1/16/32 (self-checked first): "
                     "/d (DEFER, the board's full v1), /d/b and /d/f/b (BATCH: STAGES tiles, one wait + one fence, "
                     "correct by construction), /d/t (per-row TMA, no cp.async fence), /d/nf (fences skipped: "
                     "DIAGNOSTIC only, read its err). RULE (notes/attention_decode_round4.md): /nf ~3x faster at "
                     "fB16/fB32 -> the per-tile fence.proxy.async serializes the ring: /b (or /t) is the fix; /b "
                     "beats h128 (fB16 < 164 us in-sweep, fB32 < 298) -> freeze WV for full v16/v32 (r4/freeze_r4.py) "
                     "+ one okc check (+4-8% attention geo); /b not faster than /d -> the hypothesis is wrong: "
                     "attention.nx.ncu.wv_force_v16 (120-min block) shows the real stall")))
E(nx(shell("decode", "lab.chain_tax", ["{py}", CHAIN, "--reps", "30"], phase="P2", priority=21, est_s=110,
           timeout_s=420, needs=("gpu", "h200", "nvcc"),
           decides="decode research T2 (H3 deep PDL pre-staging / H7 persistent megakernel), new microbenchmark: "
                   "the d1s weight chain (187 MB in 7 dependent GEMV stages) as plain graph / PDL / PDL + 32 or 64 KB "
                   "pre-staged before griddepcontrol.wait / one persistent kernel with grid barriers; outputs "
                   "bit-identical across variants (check=ok required). RULE: h3=CONFIRM (best pre - pdl <= -6 us) -> "
                   "deep pre-stage for o and the T<=8 unpooler slice behind a plan key (1 day, in-prepare A/B); "
                   "h7=BUILD (mega <= 60 us and pre - mega >= 10 us) -> a persistent d1 layer is worth a multi-day "
                   "attempt; h7=REFUTE -> keep the kernel chain; ct_tax (plain - sum_iso) says what the chain costs "
                   "at all (judge d1s 86 us vs 43.5 us ideal)")))
E(nx(shell("bf16", "t5_bw_ceiling",
           "( {py} {h200}/candidates/moe_w4a16/lab/bulkring_probe.py --sizes 64,36,16,8 --reps 9 --budget 60 ; "
           "{py} {repo}/dev/h200_lab/run_local.py {repo}/dev/h200_lab/exp_dram.py --only dram_size --budget 45 "
           "--max-chars 20000 ) 2>&1 | {py} {h200}/candidates/bf16_proj/tools/t5_fit.py",
           phase="P2", priority=22, est_s=75, timeout_s=300, needs=("gpu", "h200"),
           decides="bf16 research T5 (bandwidth ceiling vs bytes in flight at the bf16 weight sizes 8-64 MiB: bulk "
                   "ring, register double buffer, Triton LDG ramp; t5_fit.py fits marginal TB/s + intercept). RULE: "
                   "t5_verdict=H5_CONFIRM (some mode >= 4.40 TB/s marginal, intercept <= 2.0 us) -> an lsk fed by a "
                   "bulk-copy ring is the next bf16 item (no-compression ~1.45x possible); H5_REFUTE (every mode <= "
                   "4.25) -> the leaders' 1.5x needs compression: hand the number to Yannic's compression decision "
                   "(PARKED, nothing is built); H5_UNCLEAR -> read with bf16.nx.lsk_bytes")))
E(rargv("moe", "port_probe_t753", bf("moe"),
        ["--no-tests", "--shapes-re", "^$", "--shape", "bs 753, sharding ep8", "--shape",
         "bs 753, sharding ep8, dist skewed", "--shape", "bs 1506, sharding ep8, dist skewed", "--shape",
         "bs 3012, sharding ep8, dist skewed", "--check", "ends", "--max-reps", "30", "--label", "moe_board_prefill_sizes"],
        phase="P2", priority=23, est_s=110, timeout_s=420, needs=RENTAL, parse=FUSED_PARSE,
        decides="prefill T=753 probe (no code): the MoE board kernels (r11_f3, NVFP4 in-kernel, 512/1024 buckets) "
                "vs SGLang Marlin at prefill token counts (prefill turn-1 spends 682 of ~1022 us in Marlin; the "
                "hybrid quack path lost in-layer at 753). Speedup here = ours / Marlin directly. RULE: bs753 (either "
                "dist) >= 1.20x -> port the MoE board kernels into prefill's 753 bucket (turn-1 load +12-20%); also "
                "bs1506 >= 1.20x -> the nearby T=1506 too; bs3012 skewed >= 1.65x -> also beats the 3012 hybrid "
                "(indicative only: the moe problem's skew is not prefill's routing); bs753 < 1.10x -> Marlin stays "
                "(then prefill.nx.lab.t753_tiles decides the hybrid's small-M path)"))
E(nx(tournament("bf16", name="tournament_r5", candidates=drop_zone(*BF16_R5) + ([] if bf16_r5_files else [R3F1]),
                incumbent=bf("bf16"), compare=prof("bf16"), args="--no-baseline --check all", est_s_each=120,
                priority=24, duel=True, duel_threshold=0.003, duel_est_s=130, needs=("gpu",),
                decides="round-5 bf16 drop zone (bf16_r5/round5 or bf16_proj/round5 [1-9][0-9]_*.py: wgmma / stream-K "
                        "m>=128 GEMMs, fused router; or, if round 5 left nothing, round 3's tmap-router file) vs the "
                        "board file in one session (incumbent = bf16.nx.calib.board, 0 s); tests first, every rep "
                        "checked. RULE: vs_incumbent >= 1.003 AND the paired duel >= 1.003 with ci_raw_lo > 1.000 and "
                        "tests passing -> the file's okc check decides the submit (Yannic); a test or check failure "
                        "-> never submit that file; < 1.000 -> the board stays")))
E(nx(shell("moe", "lab.bulkring", ["{py}", f"{MOE_LAB}/bulkring_probe.py", "--sizes", "48,160,480", "--reps", "7",
                                   "--budget", "120"],
           phase="P2", priority=25, est_s=75, timeout_s=300, needs=("gpu", "h200"),
           decides="MoE research test 1 / decode T1 premise: does a producer-warp cp.async.bulk ring reach >= 4.0 "
                   "TB/s at <= 2 CTAs/SM and keep overlap with dequant-like work where the register double buffer "
                   "does not? RULE: VERDICT S1_GO -> K1 bulk weight ring at bs32/bs256 (1 day; then K2); S1_WEAK -> "
                   "only W2-before-griddepcontrol.wait + deeper cp.async stages; S1_NO_GO -> dequant-once (H2) / "
                   "scheduling (H3) for bs16/32, no ring work")))
E(rargv("attention", "duel_r4a_vs_board_d1", R4A,
        ["--vs", bf("attention"), "--shapes", "0,1", "--no-tests", "--check", "all", "--label", "r4a_vs_board_d1"],
        phase="P2", priority=26, est_s=140, timeout_s=500, needs=RENTAL,
        decides="the one open round-4 attention A/B: sliding d1 (SL n16) and full d1 (SL-full n2/c132) run the same "
                "configs in 21_r4_frozen_a (R4-1/R4-2 SL source) and the board file (R4-4 source: grouped merge loop, "
                "hoisted page-table loads); the judge saw d1 6.60 / full d1 16.33 us on 21_ vs ~10.2-11.2 / 19.9-21.5 "
                "raw on later sources. Paired, swapped order. RULE: shape 0 or 1 paired_ratio >= 1.02 (21_ faster) "
                "with ci_raw_lo > 1.000 -> refreeze the board with the R4-2 SL kernel for d1 shapes (~+1.5% attention "
                "geo) + one okc check; within +-2% -> nothing"))

# ===================================================================== 3. (120 min) second tier
E(nx(replica("moe", "calib.board", bf("moe"), f"--no-tests --check all --compare {prof('moe')} --label {lab('moe')}",
             phase="P1", priority=30, est_s=240, needs=("gpu", "sglang"), parse=FUSED_PARSE,
             decides=f"MoE board file {lab('moe')} (judge {BOARD['moe']['judge']}x) vs its judge profile, all 6 shapes x "
                     "100 reps paired with Marlin, every rep checked; IS the incumbent run of moe.nx.tournament_r5 "
                     "(listed right before it). RULE: any shape |d| > 5% -> MoE absolute numbers relative only")))
E(nx(tournament("moe", name="tournament_r5", candidates=drop_zone(*MOE_R5), incumbent=bf("moe"), compare=prof("moe"),
                args="--no-baseline --check all", est_s_each=170, priority=31, duel=True, duel_threshold=0.01,
                duel_est_s=230, needs=("gpu",), parse=FUSED_PARSE,
                decides="round-5 MoE drop zone (moe_w4a16/round5/[1-9][0-9]_*.py: bs16/bs32 dequant-once / hot-"
                        "expert scheduling) vs the board r11_f3, tests first, every rep checked; fused= must read "
                        "'fused path ok' for every file. RULE: vs_incumbent >= 1.01 and the paired duel >= 1.01 with "
                        "ci_raw_lo > 1.000 and every shape's paired_ratio >= 0.98 -> its okc check decides the submit; "
                        "a Marlin fallback / failed test -> never submit that file")))
_bl, _ml = r5_lead(*BF16_R5), r5_lead(*MOE_R5)
E(rargv("bf16", "nearby.r5lead", _bl or bf("bf16"),
        ["--no-tests", "--nearby-only", "--max-reps", "30", "--check", "all", "--label", "nearby_r5lead"],
        phase="P2", priority=32, est_s=200, timeout_s=700, needs=("gpu", "sglang"), enabled=bool(_bl),
        decides=f"nearby robustness of the bf16 round-5 lead ({Path(_bl).name if _bl else 'none yet'}; LEAD.txt or "
                "the lowest-numbered drop-zone file): only matters if it is submitted (if it becomes the board file, "
                "edit BOARD.json instead and bf16.nx.nearby.board covers it). " + NEARBY_RULE))
E(rargv("moe", "nearby.r5lead", _ml or bf("moe"),
        ["--no-tests", "--nearby", "--shapes", "1,2", "--max-reps", "30", "--check", "all", "--label", "nearby_r5lead"]
        + shapes(MOE_ADHOC),
        phase="P2", priority=33, est_s=280, timeout_s=900, needs=RENTAL, parse=FUSED_PARSE, enabled=bool(_ml),
        decides=f"nearby + edge sizes of the MoE round-5 lead ({Path(_ml).name if _ml else 'none yet'}), same shapes "
                "as moe.nx.nearby.board. " + NEARBY_RULE))
E(nx(shell("bf16", "lsk_bytes", ["{py}", "{h200}/candidates/compress/tools/lsk_bytes.py", "--out", "{out}"],
           phase="P2", priority=34, est_s=75, timeout_s=300, needs=("gpu", "h200"),
           decides="MEASUREMENT ONLY (compression stays PARKED until Yannic decides): how much of lsk's time scales "
                   "with weight bytes (t at 100/75/50% of the bytes, same lsk config). Read with bf16.nx.t5_bw_ceiling: "
                   "proj_gain_pct is the upper bound a 12-bit format could buy; it goes into Yannic's decision, "
                   "nothing is built from it")))
for t, idx, est, why in (
        ("bf16", "0,10,20,22,25,27,29", 150,
         "bf16: qkv m1 lsk cluster split-K, qkv m32 one-kernel split-K, qkv/pooler m128 + m256 cuBLAS (pooler128 pays a "
         "3 us splitKreduce), router m256 TMA atomics + fill. RULE (research H2): cuBLAS m128/m256 with tensor pipe < "
         "60% AND DRAM < 75% -> the round-5 wgmma swap-AB / stream-K direction has headroom; both > 80% -> m>=128 is "
         "at the roof; no_instruction > 10% on lsk / sk / TMA -> SASS diet"),
        ("attention", "0,5,7,10,11", 170,
         "attention: SL sliding d1 / v32, C1 dec_kernel at full d32 (182 us, the heaviest own kernel), WV + wv_merge "
         "at full v1 (the merge is 13.5 of 30.9 us), FA3 h128 at full v32 (284 us). RULE: C1 at >= 3.4 TB/s -> at the "
         "gather ceiling, leave it; wv_merge > 40% of full v1 -> fewer splits / a cluster merge; FA3 h128 DRAM < 2.4 "
         "TB/s with long_scoreboard -> the WV direction (lab.wv_fence) has the headroom"),
        ("decode", "0,4,8,11", 220,
         "decode_layer: d1s (lsk x3, MoE r8 K1/K2, combine 11 us), d32s (MoE + skinny + lsk), v16s / v32f (MoE K1 "
         "150-224 us, FA3 h128 287 us). RULE: MoE K1/K2 here use the r8 kernels: if their DRAM % / issue mix matches "
         "moe.nx.ncu.board_multi's r11 numbers at the same tokens, porting the r11 MoE (x smem ring, 1.677x board) "
         "into the layer is the next decode item; combine > 8 us at T<=32 -> fold it (H4b); skinny / lsk < 3.0 TB/s "
         "-> port the bf16 kernel"),
        ("prefill", "0,2,5", 260,
         "prefill: t1 sliding (Marlin 682 us = 2/3 of the shape), t4 sliding (hybrid: quack + Marlin + dequant), "
         "ft s32k sliding (weight 138: nvjet 2569 us x3, quack GEMMs, boundary 830, dequant 553). RULE: Marlin at "
         "T=753 < 2.5 TB/s with issue-bound stalls -> the MoE port (moe.nx.port_probe_t753) is the lever; dequant < "
         "3 TB/s -> wider tiles; boundary kernels < 3 TB/s -> research T5 (2-4 rows per program)")):
    E(nx(shell(t, "ncu.board_multi", ["{py}", NCU_MULTI, "--cand", bf(t), "--problem", t, "--indices", idx, "--out",
                                       "{out}", "--name", f"{lab(t)}_multi"],
               phase="P3", priority=40, est_s=est, timeout_s=3 * est, needs=NCU,
               decides=f"heaviest kernels of the {t} board file {lab(t)}, one import: fast metrics + stall mix per "
                       f"kernel (ncu_multi, every kernel starts with a cold L2). {why}")))
E(nx(nsys("decode", "board_d1s", bf("decode"), index=0, iters=3, priority=41, est_s=80,
          decides="decode chain on the real layer (d1s, the 46-weight shape): kernel start/end gaps, PDL overlap, "
                  "graph span S vs the sum of kernel times -> chain share C = 1 - sum / S. Read with "
                  "decode.nx.lab.chain_tax: C >= 0.25 and h3=CONFIRM -> PDL pre-staging in the layer; C <= 0.10 -> "
                  "per-kernel work (MoE port) first")))
E(rargv("attention", "calib.board", bf("attention"),
        ["--no-tests", "--check", "all", "--compare", prof("attention"), "--label", lab("attention")],
        phase="P1", priority=42, est_s=200, timeout_s=700, needs=RENTAL,
        decides=f"attention board file {lab('attention')} (judge {BOARD['attention']['judge']}x), all 12 shapes "
                "paired with SGLang (FA3), every rep checked. RULE: median |d| <= 3% -> absolute attention numbers "
                "judge-equivalent; a shape > 5% slower than its judge time -> look at it before trusting any A/B there"))
E(rargv("decode", "calib.board", bf("decode"),
        ["--no-tests", "--check", "ends", "--compare", prof("decode"), "--label", lab("decode")],
        phase="P1", priority=43, est_s=330, timeout_s=1000, needs=RENTAL,
        decides=f"decode board file {lab('decode')} (judge {BOARD['decode']['judge']}x), all 12 shapes at the judge's "
                "repetitions, paired with SGLang. RULE: median |d| <= 3% -> decode numbers judge-equivalent (note: the "
                "judge draws router weights per run, so MoE-heavy shapes move +-3% between judge runs too)"))
E(rargv("prefill", "calib.board", bf("prefill"),
        ["--no-tests", "--shapes", "0,2,5", "--check", "ends", "--compare", prof("prefill"), "--label", lab("prefill")],
        phase="P1", priority=44, est_s=230, timeout_s=800, needs=RENTAL, parse=VALIDATE,
        decides=f"prefill board file {lab('prefill')}: shapes 0 / 2 / 5 (Marlin, hybrid, quack qk; 5 = weight 138) vs "
                "the judge, paired with SGLang. RULE: |d| <= 5% -> prefill ratios judge-equivalent; larger -> the "
                "replica's default router differs from the judge's router-load targets: ratios as direction only"))
E(rargv("bf16", "nearby.board_edges", bf("bf16"),
        ["--no-tests", "--shapes-re", "^$", "--max-reps", "30", "--check", "all", "--label", "edges_board"]
        + shapes(BF16_EDGES),
        phase="P2", priority=45, est_s=120, timeout_s=500, needs=("gpu", "sglang"),
        decides="bf16 board file just past its bucket edges (m 33, 129, 257, 300 x 5 layers: every table bucket's "
                "first m above the tuned one, and m 300 > 256). " + NEARBY_RULE))
E(nx(shell("moe", "stress.board_512",
           ["{py}", "{repo}/problems/moe_w4a16/r11/judgelike.py", bf("moe"), "400,489,600,724,1100:skewed", "100"],
           phase="P2", priority=46, est_s=120, timeout_s=600, needs=("gpu", "h200"),
           parse={"stress": r"^(ALL OK|FAIL \d+)\s*$"},
           decides="pre-submit review to-do (PRESUBMIT_opus_r4.md, MoE): the 512 bucket (cp.async x4) at its real "
                   "sizes bs 363-724 + bs 1100 skewed, 100 judge-like replays each (graph captured once, fresh routing "
                   "+ activations, cold L2, reference check every replay). RULE: 0 bad -> safe; any bad replay -> "
                   "a race in that bucket: tell Yannic, the MoE track moves those sizes to the safe config")))
E(nx(ncu("attention", "wv_force_v16", WV_FORCE, index=9, kernel="wv_kernel", count=1, full_count=1, set_="both",
         priority=47, est_s=160, needs=NCU, graph_totals=False,
         decides="why WV loses on long splits (2.2 us per 64-key tile at fB16): ncu --set full on wv_kernel (DEFER, "
                 "16 splits forced) at full verify B16. RULE: membar / barrier stalls dominant -> the per-tile fence "
                 "(BATCH /b or TMA /t fix, see lab.wv_fence); long_scoreboard dominant with DRAM < 50% -> too few "
                 "bytes in flight (deeper ring / producer warp, FA3 style); gmma waits dominant -> overlap QK of tile "
                 "k+1 with softmax k")))
E(nx(ncu("prefill", "board_fa3_s7", bf("prefill"), index=7, kernel="flash|fwd", count=1, full_count=1, set_="full",
         priority=48, est_s=170, needs=NCU, graph_totals=False,
         decides="prefill research T4 (H5 go/no-go): FA3 at shape 7 (16K, ctx 64K full, 7.6 ms = 41% of the shape): "
                 "XU (MUFU exp) pipe vs tensor vs FMA. RULE: XU >= 55% with tensor <= 40% and FMA <= 50% -> an "
                 "exp-offload FP8 attention kernel (FA4 style) is worth a multi-day effort (+2-3% geo); issue- or "
                 "smem-bound -> attention stays FA3")))
E(nx(shell("prefill", "quack_w4_t753",
           ["{py}", "{h200}/candidates/prefill_layer/tools/quack_w4_probe.py", "--ms", "256,512,128,64,1024",
            "--budget", "100"],
           phase="P2", priority=49, est_s=140, timeout_s=420, needs=RENTAL,
           decides="prefill T=753 hot experts (M ~200-470 per expert) on quack's dense NVFP4 W4A16 (no dequant "
                   "scratch): per-expert graph times at M 64-1024 vs cuBLAS on the dequantized weight. Judge L1 "
                   "measured only M64 (21.3 us = 0.89 TB/s). RULE: G1 at M 256/512 within 1.3x of cuBLAS-on-dequant "
                   "-> a no-dequant hot path for the 753 hybrid (drops its 153 us dequant); else the hybrid needs the "
                   "dequant and stays behind Marlin at 753")))
E(nx(replica("prefill", "lab.t753_tiles", T753, "--no-tests --no-baseline --shapes 0 --max-reps 2 --check ends "
             "--label t753_tiles_lab", phase="P2", priority=50, est_s=260, timeout_s=800, needs=RENTAL,
             parse={"lab_moe": r"(LAB moe T=\d+.*)"},
             decides="prefill T=753 bucket, MoE alone on judge-like counts (T=753 and T=1506 = 2x): Marlin vs the "
                     "hybrid at thresholds 32-512 with quack 128x256 (L3's) and 128x128 / 128x192 tiles, pingpong and "
                     "cluster variants (LAB moe lines, every choice error-checked vs the torch reference). RULE: a "
                     "hybrid choice <= 0.85x Marlin's MoE time at T=753 (in-layer the dequant + quack hot path lost "
                     "~2% at 0.91x) -> freeze it for the 753 bucket + one okc check; T=1506 hybrid < Marlin -> move "
                     "the 753|3012 edge below 1506")))
E(nx(replica("moe", "lab.r13b_dyn", R13B, "--no-tests --no-baseline --shapes 1 --max-reps 10 --check ends "
             "--label r13b_dyn_lab", phase="P2", priority=51, est_s=420, timeout_s=1200, needs=("gpu", "h200"),
             parse=FUSED_PARSE,
             decides="MoE bs16/bs32 schedule probe (never run on an H200): dynamic task fetching (dy) + adaptive tile "
                     "widths on F2's build, in-prepare sweep + LAB tail / nearby (CTA end-time spread 20-30% on the "
                     "judge). RULE: a dy / adaptive entry >= 2% faster in FULL at bs16 or bs32 -> hand the [table] to "
                     "the MoE track (spill-free rewrite first: the lab build spills); else the tail is not the "
                     "lever. Skip if the round-5 MoE notes (notes/moe_w4a16_round5.md) already answer it")))
for t, est in (("moe", 200), ("decode", 300), ("attention", 150), ("prefill", 300)):
    E(nx(replica(t, "coldcompile.board", bf(t), "--cold-cache --tests-only", phase="P4", priority=60 + len(t),
                 est_s=est, timeout_s=3 * est, needs=RENTAL,
                 decides=f"{t} board file {lab(t)}: the problem's own tests on the H200 with empty compile caches "
                         "(judge-like: compile + tests count toward the 10-minute run limit). RULE: tests pass and "
                         "wall time < 5 min -> fine; > 7 min -> the next freeze must trim compiled variants")))
E(nx(ncu("bf16", "sglang_poo256", "baseline.py", index=27, kernel=".*", count=1, full_count=2, set_="fast",
         priority=70, est_s=120, needs=("gpu", "ncu", "sglang"), graph_totals=False,
         decides="SGLang's own cuBLAS kernel at pooler m256 vs the board's (same bytes, 25.3 us judge): RULE: "
                 "SGLang's faster per byte -> use F.linear's algo for that bucket at the next freeze")))

# ===================================================================== 2026-10-25 round-9 refresh (h200/PLAN_NEXT.md)
# BOARD.json now holds the 2026-10-25 board files (bf16 cz7_f3, attention r4d, MoE r15_f1, decode o8a, prefill r8_f2);
# every '.board' entry above follows it (their decides texts still name the round-4 files: the rules are unchanged).
# The round-9 entries (submit candidates from h200/LEADS.json, sanitizer, WV9 lab, ncu / nsys) are in r9_session.py.
# Entries answered or superseded since round 4 stay in the file but are switched off:
OBSOLETE_R9 = {
    "bf16.nx.t5_bw_ceiling": "compression decided (Yannic 10-24) and on the board (cz7_f3)",
    "bf16.nx.lsk_bytes": "compression decided (Yannic 10-24) and on the board (cz7_f3)",
    "bf16.nx.tournament_r5": "round-5 bf16 files superseded (r7 / cz7 / r9 lines)",
    "bf16.nx.nearby.r5lead": "round-5 bf16 files superseded",
    "bf16.nx.ncu.board_multi": "replaced by bf16.nx.r9.ncu_m128 (m1 / m32 now run the compressed lzk / lskc kernels)",
    "moe.nx.port_probe_t753": "answered by prefill rounds 6-8 (the MoE track's fx kernels already run prefill's 753 "
                              "cold experts)",
    "moe.nx.lab.bulkring": "answered: TMA weight rings refuted in round 11; LA U rider 50673d2d: flat stream 3.6-3.7 "
                           "TB/s on our buffers, the probes reach ~95% of it",
    "moe.nx.tournament_r5": "round-5 MoE files superseded by r15_f1 (board)",
    "moe.nx.nearby.r5lead": "round-5 MoE files superseded",
    "moe.nx.lab.r13b_dyn": "dynamic task queue re-done as r16b (DQ, failed its local build); DFz is the live lever",
    "attention.nx.lab.wv_fence": "answered by WV9 (round 9: warp-specialized loader warps, -16..-17% vs h128)",
    "attention.nx.ncu.wv_force_v16": "replaced by attention.nx.r9.ncu_full_wv9_fB16 (WV9 is the full-verify kernel)",
    "attention.nx.ncu.board_multi": "replaced by attention.nx.r9.ncu_multi_verify on r9b (same SL / C1 kernels + WV9)",
    "decode.nx.ncu.board_multi": "replaced by decode.nx.r9.ncu_multi on o9i (T8f / T128f / T256f)",
    "prefill.nx.lab.t753_tiles": "round-4 hybrid question; the 753 bucket now runs the r8 hot path + fx cold path",
    "prefill.nx.quack_w4_t753": "round-4 question; superseded by the r8 / r9 753 paths (hot dequant + quack, fx / ck)",
    "moe.nx.coldcompile.board": "the judge result JSON now reports prepare_s for every board file (MoE 97 s)",
    "decode.nx.coldcompile.board": "judge prepare_s known (o8a 162.5 s); o9i's is read from decode.nx.r9.nearby.o9i",
    "attention.nx.coldcompile.board": "judge import ~195 s of the 15-min run limit (5 builds), known from the logs",
    "prefill.nx.coldcompile.board": "judge prepare_s known (r8_f2 58.3 s)",
}
for _e in EXPERIMENTS:
    if _e["name"] in OBSOLETE_R9:
        _e["enabled"] = False
        _e["decides"] = f"[OFF since 2026-10-25: {OBSOLETE_R9[_e['name']]}] " + _e["decides"]
