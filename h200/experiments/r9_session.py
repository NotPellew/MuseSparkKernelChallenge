"""Round-9 additions to plan 'next' (written 2026-10-25 ~04:00 UTC with dev/research/ROUND9_REPORT.md).

One command as before: `bash h200/rental_start.sh okc-h200 --minutes 60` (or 120). Order + @cut marks:
h200/order_next.txt; ranking, timings and decision rules: h200/PLAN_NEXT.md.

What is new here (everything else of plan 'next' is experiments/next_session.py, now on the 2026-10-25 board files):
  - the submit candidates (h200/LEADS.json, sha256-pinned; the manifest REFUSES TO LOAD on a mismatch). Round-10
    leads as of 2026-10-26: attention r10e (cand_r10_frozen_e, check 2.102x), decode o9i (cand_o9i_frozen, check
    1.715x), prefill r10f4 (cand_r10_f4, check 1.484x, ckw at 753/3012), MoE r17fe (cand_r17_fe, check 1.796x),
    bf16 r10c (cand_r10_c, check 1.350x). Nearby + edge shapes paired with SGLang, every rep checked (the final
    review reruns nearby shapes). Labels that used to say r9b / r9f2 now say r10e / r10f4; o9i stays o9i.
  - WV9 on the real sm_90a path under compute-sanitizer (local runs only reach the mma.sync emulation build);
  - WV9 forced on every full-layer verify shape vs frozen_b's routes (design L3: widen the route or not);
  - ncu with counters (rental-only): WV9 consumer stalls, MoE K1/K2 per-SASS-line stalls at bs256 (LB engine
    choice), cuBLAS at m128/m256 (bf16 verify shapes + decode T128/T256 qkv/o), prefill ck vs fx cold path, decode
    o9i in-layer at T8f/T128f/T256f; nsys of the o9i chain (qkv_post -> wv9 gap, gate-row overlap);
  - labs that would otherwise each cost a judge-queue slot: MoE r16c DFz (lazy release), prefill R9-6 lab4 (ck
    variants), bf16 r9_s1 (lzx sweep).
Names: <track>.nx.r9.<what>. Helper scripts: h200/experiments/r9tools/ (not manifests: run_all only loads *.py here).
"""
from __future__ import annotations

import hashlib
import json

from common import REPO, ncu, nsys, shell

NEXT = ("next", "60", "120")
H = REPO / "h200"
LEADS = {k: v for k, v in json.loads((H / "LEADS.json").read_text()).items() if not k.startswith("_")}
BOARD = {k: v for k, v in json.loads((H / "BOARD.json").read_text()).items() if not k.startswith("_")}
for _k, _v in LEADS.items():
    _p = REPO / _v["file"]
    if not _p.exists():
        raise FileNotFoundError(f"LEADS.json {_k}: {_v['file']} does not exist")
    if hashlib.sha256(_p.read_bytes()).hexdigest() != _v["sha256"]:
        raise ValueError(f"LEADS.json {_k}: sha256 of {_v['file']} differs from LEADS.json (not the pinned bytes)")


def lf(k: str) -> str:
    return LEADS[k]["file"]


def bf(t: str) -> str:
    return BOARD[t]["file"]


def r9(e: dict, short: str) -> dict:
    """name '<track>.nx.r9.<short>', tagged for plan 'next' (and the 60 / 120 phase plans)."""
    e = dict(e)
    e["name"] = f"{e['track']}.nx.r9.{short}"
    e["plans"] = NEXT
    return e


def rep(track: str, short: str, cand: str, argv: list, **kw) -> dict:
    """judge_replica with an argv list (ad-hoc --shape values contain spaces and commas)."""
    return r9(shell(track, short, ["{py}", "{h200}/judge_replica.py", cand, "--problem", track, "--out", "{out}"]
                    + argv, **kw), short)


def shapes(lst: list) -> list:
    return [x for s in lst for x in ("--shape", s)]


RENTAL = ("gpu", "h200", "sglang")
NCU = ("gpu", "h200", "ncu")
NCU_MULTI = "{h200}/candidates/bf16_proj/tools/ncu_multi.py"
SAN = "{h200}/experiments/r9tools/sanitize_one.sh"
FUSED_PARSE = {"fused": r"\[prepare\] (fused path ok|using SGLang Marlin fallback)",
               "selftest_fail": r"(self-test failed bs=\d+ \w+: rel err [0-9.e+-]+)",
               "selftest_warn": r"(WARNING self-test failed bs=\d+ \w+)"}
VALIDATE = {"val_moe16k": r"\[validate\] moe T16384 .*?-> (ok|FAIL|FALLBACK|default)",
            "val_moe3012": r"\[validate\] moe T3012 .*?-> (ok|FAIL|FALLBACK|default)",
            "ck_selftest": r"^\[ck\] (self-test.*)$"}
O9I_PARSE = {"csl2": r"^\[csl2\] (.*)$", "swv": r"^\[swv\] (.*)$", "lt": r"^\[lt\] (T256 .*)$",
             "a9_not_ok": r"^\[a9\] (\S+ \S+: (?!ok).*)$", "wv9_build": r"^\[wv9\] (.*)$"}
NEARBY_RULE = ("RULE: a failed check on ANY shape = a correctness bug off the scored shapes -> tell Yannic before any "
               "submit of this file; the track fixes the guard / route of that shape class (local gate + one okc check "
               "of the fixed file). A shape < 0.97x SGLang -> that shape class goes back to the board route at the "
               "next freeze. Every shape >= 1.00x and the nearby geo-mean >= ~0.9x the scored score -> submit-safe. "
               "Anchors |d| <= 3% vs the judge profile -> this box's absolute numbers are judge-equivalent")

# ---------------------------------------------------------------- ad-hoc shapes
# attention r10e: WV9 routes = full verify (q_len 8, page 1, tp8) at B1 / B16 / B32 within 0.8-1.25x of the tuned span
# 83000 (page-table width 66.4K-103.75K; agentic spread makes the width ~1.075x ctx); B5-32 full verify is TU OVL +
# merge_tu (the mixed-length band B16/B32 ctx 16.6K-26K is where static splits lost to h128). Else the r4d routes.
ATT9_ADHOC = [
    "batch 16, ctx 64000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",   # WV9 s8, low edge
    "batch 16, ctx 96000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",   # WV9 s8, high edge
    "batch 16, ctx 100000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",  # past it: h128
    "batch 32, ctx 64000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",   # WV9 s4, low edge
    "batch 1, ctx 70000, heads tp8, layer full, page 1, q_len 8, dist coherent",                    # WV9 BN64 s132
    "batch 1, ctx 100000, heads tp8, layer full, page 1, q_len 8, dist soft",                       # WV9 BN64 edge
    "batch 16, ctx 20000, heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft",         # mixed band, mid
    "batch 16, ctx 16600, heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft",         # mixed band, low edge
    "batch 16, ctx 25900, heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft",         # mixed band, high edge
    "batch 32, ctx 16600, heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft",         # B32 mixed band, low
    "batch 32, ctx 20000, heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft",         # B32 mixed band, mid
    "batch 32, ctx 25900, heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft",         # B32 mixed band, high
    "batch 16, ctx 80000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent, kv_scale 0.015625",
    "batch 4, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist edges",                       # B4: hyb (control)
    "batch 8, ctx 80000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",    # B8: h128 (control)
    "batch 16, ctx 80000, heads tp8, layer full, page 16, q_len 8, spread agentic, dist coherent",  # page 16: h128
    "batch 2, ctx 80000, heads dp, layer full, page 1, q_len 8, dist soft",                         # dp heads
    "batch 1, ctx 100000, heads tp8, layer full, page 1, dist coherent",                            # SL-full n2/c132 edge
    "batch 40, ctx 50000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft",    # SL verify cap 40
    "batch 48, ctx 40000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft",    # past it: FA3
    "batch 2, ctx 120000, heads tp8, layer sliding, page 64, dist soft, kv_scale 0.015625",         # SL page 64
]
# forced-WV9 lab vs r10e: full verify shapes where the r9 wide lab's base does NOT take WV9 (+1 control)
ATT9_WIDE = [
    "batch 16, ctx 80000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",   # control: both WV9
    "batch 2, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent",                    # hyb vs WV9 s66
    "batch 4, ctx 80000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",    # hyb vs s33
    "batch 8, ctx 80000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",    # h128 vs s16
    "batch 24, ctx 80000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",   # h128 vs s5
    "batch 40, ctx 50000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",   # h128 vs s3
    "batch 64, ctx 20000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist soft",       # h128 vs s2
    "batch 16, ctx 40000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",   # below the span
    "batch 16, ctx 120000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist coherent",  # above the span
    "batch 16, ctx 80000, heads tp8, layer full, page 16, q_len 8, spread agentic, dist coherent",  # page 16
    "batch 16, ctx 80000, heads tp8, layer full, page 64, q_len 8, spread agentic, dist soft, kv_scale 0.015625",
    "batch 16, ctx 80000, heads tp8, layer full, page 1, q_len 4, spread agentic, dist coherent",   # q_len 4
    "batch 1, ctx 30000, heads tp8, layer full, page 1, q_len 8, dist coherent",                    # B1 below span
    "batch 1, ctx 300000, heads tp8, layer full, page 1, q_len 8, dist soft",                       # B1 long
]
# decode o9i: WV9 in the layer at T8f / T128f / T256f (same span guard), + the never-scored 64 bucket and T160
DEC9_ADHOC = [
    "batch 33, ctx 40000, layer sliding, page 1, spread agentic, dist soft",               # T33: 64 bucket bottom
    "batch 64, ctx 20000, layer full, page 1, spread agentic, dist soft",                  # T64: 64 bucket top
    "batch 20, ctx 40000, layer full, page 1, q_len 8, spread agentic, dist soft",         # T160 full verify
    "batch 16, ctx 64000, layer full, page 1, q_len 8, spread agentic, dist soft",         # T128f WV9 low edge
    "batch 1, ctx 100000, layer full, page 1, q_len 8, dist soft",                         # T8f WV9 high edge
    "batch 16, ctx 20000, layer full, page 1, q_len 8, spread mixed, dist soft",           # review i1: WV9, mixed
    "batch 32, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft, kv_scale 0.015625",  # WV9 + kv
    "batch 8, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft",          # T64 full verify (no WV9)
]
MOE_R17 = [f"bs {b}, sharding ep8" for b in (384, 512, 700, 1024, 1100)]  # 512 / 1024 buckets at real sizes;
#   384 and 700 sit inside them, 1100 is above 1024. a4 K1 (bs >= 256) does not fit the local sm_120 card.
PRE_TSWEEP = [  # _t_bucket = nearest of 753 / 3012 / 16384 in log space (edges T=1506, T~7025)
    "batch 1, ctx 0, layer sliding, q_len 1536, page 1, dist soft",      # smallest T of the 3012 bucket (ck thr 256)
    "batch 1, ctx 20000, layer full, q_len 7000, page 1, dist soft",     # top of the 3012 bucket
    "batch 1, ctx 20000, layer full, q_len 7168, page 1, dist soft",     # bottom of the 16384 bucket (ck thr 128)
]

EXPERIMENTS = []
E = EXPERIMENTS.append

# ===================================================================== attention (r10e = the 2.102x submit candidate)
E(rep("attention", "nearby.r10e", lf("attention"),
      ["--no-tests", "--shapes", "7,9", "--nearby", "--max-reps", "20", "--check", "all", "--compare",
       LEADS["attention"]["profile"], "--label", "nearby_r10e"] + shapes(ATT9_ADHOC),
      phase="P2", priority=10, est_s=450, timeout_s=1500, needs=RENTAL,
      decides="attention submit candidate r10e (check 5ac71a49 2.102x vs board 1.852x; WV9 + merge_t / merge_tu, "
              "TU OVL on full verify B5-32): anchors 7 (full v1, WV9 BN64) / 9 (full v16, WV9 s8), the 8 nearby "
              "shapes, ad-hoc shapes at the WV9 span-guard edges (B1/B16/B32, ctx 64K-100K), the mixed-length band "
              "B16/B32 ctx 16.6K-26K (where r9b's static splits ran 1.32-1.52x slower than h128; TU is the fix), "
              "kv_scale, page 16, dp heads, controls just past the guard, SL verify cap B40/B48, SL page 64. "
              + NEARBY_RULE))
E(r9(shell("attention", "san.wv9",
           f"bash {SAN} --py {{py}} --cand {lf('attention')} --problem attention --index 9 --kns wv9 "
           f"--tools memcheck,synccheck --out {{out}} --name fB16 ; "
           f"bash {SAN} --py {{py}} --cand {lf('attention')} --problem attention --index 7 --kns wv9 "
           f"--tools memcheck,synccheck --out {{out}} --name fB1 ; "
           f"bash {SAN} --py {{py}} --cand {lf('attention_lab_wide')} --problem attention --shape 'batch 2, ctx 3000, "
           f"heads tp8, layer full, page 1, q_len 8, dist coherent' --kns wv9 --tools racecheck,memcheck --out {{out}} "
           f"--name B2_bn128 ; "
           f"bash {SAN} --py {{py}} --cand {lf('attention_lab_wide')} --problem attention --shape 'batch 1, ctx 3000, "
           f"heads tp8, layer full, page 1, q_len 8, dist coherent' --kns wv9 --tools racecheck --out {{out}} "
           f"--name B1_bn64 ; "
           f"bash {SAN} --py {{py}} --cand {lf('attention')} --problem attention --shape 'batch 16, ctx 16600, "
           f"heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft' --kns wv9 --tools memcheck,synccheck "
           f"--out {{out}} --name mxB16 ; "
           f"bash {SAN} --py {{py}} --cand {lf('attention')} --problem attention --shape 'batch 32, ctx 20000, "
           f"heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft' --kns wv9 --tools memcheck,synccheck "
           f"--out {{out}} --name mxB32",
           phase="P2", priority=11, est_s=280, timeout_s=1200, needs=("gpu", "h200")), "san.wv9")
  | dict(decides="lesson 3 on the REAL sm_90a WV9 path (wgmma + cp.async/mbarrier ring + PDL merge_t / merge_tu; "
                 "locally only the mma.sync emulation ran under the sanitizer; kns=wv9 also matches wv9t::merge_tu): "
                 "memcheck + synccheck on r10e at full v16 (s8, BN128 SYNC) and full v1 (s132, BN64 OVL), and on the "
                 "mixed-length band (B16 ctx 16.6K, B32 ctx 20K: TU OVL + merge_tu), racecheck on small forced-WV9 "
                 "shapes of both configs. RULE: any memcheck / synccheck error -> r10e and o9i are NOT submit-safe: "
                 "tell Yannic, the attention track fixes WV9 first; racecheck hazards outside the 'invalid "
                 "memcpy_async synchronization' class (san_*_racecheck_other > 0; that class is the known "
                 "cp.async.mbarrier.arrive false positive) -> read the log with the attention track before "
                 "submitting; every verdict CLEAN -> nothing to do. Metrics: "
                 "san_<fB16|fB1|B2_bn128|B1_bn64|mxB16|mxB32>_<tool> and _verdict, one set per call"))
E(rep("attention", "wide_vs_r10e", lf("attention_lab_wide"),
      ["--vs", lf("attention"), "--no-tests", "--shapes-re", "^$", "--max-reps", "20", "--check", "all",
       "--label", "wv9_wide_vs_r10e"] + shapes(ATT9_WIDE),
      phase="P2", priority=12, est_s=300, timeout_s=1000, needs=("gpu", "h200"),
      decides="design L3 (NOTES ROUND 9 HANDOFF step 4): WV9 forced on 13 full-verify shapes where the r9 wide "
              "lab's base takes FA3 h128 / hyb / wv8 (B2/4/8/24/40/64, ctx 40K/120K/30K/300K, page 16/64 + "
              "kv_scale, q_len 4) + 1 control where both take WV9, paired against r10e in one process, every rep "
              "checked. Per-shape paired_ratio > 1 = the forced lab faster. RULE: a check failure -> WV9 has a bug "
              "off the scored shapes: tell the attention + decode tracks (o9i uses the same kernel) before either "
              "submits; a shape class with ratio >= 1.05 on all its shapes -> widen the WV9 route to that class at "
              "the next freeze (upstream value, faster nearby shapes; one okc check); ratio < 0.97 -> keep the "
              "guard as frozen; the control row reads ~1.00 (noise floor)"))
E(r9(ncu("attention", "r9_full_wv9_fB16", lf("attention"), index=9, kernel="wv9_kernel", count=1, full_count=1,
         set_="both", priority=13, est_s=200, needs=NCU, graph_totals=False), "ncu_full_wv9_fB16")
  | dict(decides="WV9 at full v16 (s8 BN128 SYNC NLD2, 121 us of the 133.6 us judge time): --set full with per-SASS-"
                 "line stall sampling. R9-3 showed the consumers bind (softmax+pack ~1,500-1,750 cycles per 128-key "
                 "tile vs the XU floor 1,024) and that FMASK / PP / PEXP / VTR / FUSE did not help. RULE: consumer "
                 "lines dominated by math_pipe_throttle on XU -> exp offload / fewer MUFU ops per score is the lever; "
                 "short_scoreboard / barrier on the max-sum shuffles and named barriers -> restructure the row "
                 "reductions (e.g. 2 rows per thread); loader warps on lg_throttle with DRAM < 80% -> a third loader "
                 "warp / TMA. Each consumer-side cut of 10% at full v16/v32 = ~+1.6% attention geo"))
E(r9(shell("attention", "ncu_multi_verify",
           ["{py}", NCU_MULTI, "--cand", lf("attention"), "--problem", "attention", "--indices", "7,9,11,0,5",
            "--out", "{out}", "--name", "r10e_multi"],
           phase="P3", priority=14, est_s=220, timeout_s=700, needs=NCU), "ncu_multi_verify")
  | dict(decides="r10e, one import, fast metrics + stall mix per kernel at full v1 / v16 / v32 (WV9 + merge + "
                 "pre-kernel), sliding d1 (SL n16) and full d32 (C1, the heaviest own kernel, 183 us): DRAM TB/s, "
                 "issue %, occupancy. RULE: wv_merge > 25% of full v1 -> cluster DSMEM merge for B1; C1 at >= 3.4 "
                 "TB/s -> at the gather ceiling, leave it; SL d1 with long_scoreboard on top and < 1 TB/s -> latency "
                 "bound (the R4-2 source duel below decides the +1.5%)"))
E(r9(nsys("attention", "r9_sv1", lf("attention"), index=6, iters=3, priority=15, est_s=100), "nsys_sv1")
  | dict(decides="design N5: sliding v1 (WV s33/d/f + wv_merge, 10.1 us judge, 16% of the attention gap with the "
                 "other sliding verify shapes): kernel spans, PDL overlap of the merge, launch gaps. RULE: merge + gap "
                 "> 3 us -> a one-node sliding verify (cluster merge) is worth building; else per-kernel work"))

# ===================================================================== MoE (board r15_f1; LB engine; DFz)
E(r9(ncu("moe", "r9_full_bs256", bf("moe"), index=5, kernel="moe_gemm", count=1, full_count=2, set_="full",
         priority=20, est_s=240, needs=NCU, graph_totals=False), "ncu_full_bs256")
  | dict(decides="MoE DESIGN_r9 N1: board r15_f1 K1 + K2 (moe_gemm) at bs256 (356 us judge, verify 32), --set full "
                 "with per-SASS-line stall sampling (read with moe.nx.ncu.board_multi's bs1/16/32/256 stall mix). "
                 "RULE (DESIGN_r9 2.2 step 2): HMMA accumulator / dequant chain stalls (wait, short_scoreboard, "
                 "math_pipe_throttle) with the tensor pipe busy -> RS-wgmma engine (LB, central -20 us at bs256); "
                 "barrier / mio_throttle / LDS or x-ring long_scoreboard -> XP x path; neither -> stop verify-engine "
                 "work (keep the board kernels). Expected value: LB ~+2.5% MoE if an engine is indicated"))
E(rep("moe", "nearby.r17fe", lf("moe"),
      ["--no-tests", "--shapes", "1,5", "--max-reps", "30", "--check", "all", "--compare",
       LEADS["moe"]["profile"], "--label", "nearby_r17fe"] + shapes(MOE_R17),
      phase="P2", priority=23, est_s=240, timeout_s=900, needs=RENTAL, parse=FUSED_PARSE,
      decides="MoE submit candidate r17fe (check 0c5cbce7 1.796x vs board r15_f1 1.741x; DFL dataflow + a4k1L3 at "
              "the 512 bucket). Judge-like nearby replays, every rep checked, paired with SGLang: anchors bs16 "
              "(index 1, DFL) and bs256 (index 5, a4 K1; that kernel does not fit sm_120's 99 KB smem, so the local "
              "gate ran fallback3 there) plus bs 384 / 512 / 700 / 1024 / 1100 (nearby 362-724 was -6..-7% vs the "
              "board on the judge). fused must read 'fused path ok' and no selftest_warn. " + NEARBY_RULE))
E(r9(shell("moe", "san.r17fe",
           f"bash {SAN} --py {{py}} --cand {lf('moe')} --problem moe --index 1 --kns moe_gemm "
           f"--tools racecheck,synccheck --out {{out}} --name bs16 ; "
           f"bash {SAN} --py {{py}} --cand {lf('moe')} --problem moe --index 4 --kns moe_gemm "
           f"--tools racecheck,synccheck --out {{out}} --name bs128 ; "
           f"bash {SAN} --py {{py}} --cand {lf('moe')} --problem moe --index 5 --kns moe_gemm "
           f"--tools racecheck,synccheck --out {{out}} --name bs256",
           phase="P2", priority=24, est_s=280, timeout_s=1100, needs=("gpu", "h200")), "san.r17fe")
  | dict(decides="lesson 3 on the REAL sm_90a DFL path (K1 releases per-expert counters, K2 acquire-polls; the a4 "
                 "K1 at bs256 does not fit the local sm_120 card, so buckets 256/512 never ran under the sanitizer "
                 "here): racecheck + synccheck on r17fe moe_gemm at bs16 (index 1), bs128 (index 4) and bs256 "
                 "(index 5, a4 K1). RULE: any synccheck error, or racecheck hazards outside the 'invalid "
                 "memcpy_async synchronization' class (san_*_racecheck_other > 0), -> r17fe is NOT submit-safe: "
                 "tell Yannic, the MoE track fixes DFL / a4 first; every verdict CLEAN -> nothing to do. Metrics: "
                 "san_<bs16|bs128|bs256>_<tool> and _verdict, one set per call"))
E(rep("moe", "lab.r16c_dfz", lf("moe_lab_dfz"),
      ["--no-tests", "--no-baseline", "--shapes", "0,1,5", "--max-reps", "30", "--check", "all",
       "--compare", BOARD["moe"]["profile"].split(";")[0], "--label", "r16c_dfz_lab"],
      phase="P2", priority=21, est_s=260, timeout_s=900, needs=("gpu", "h200"),
      parse=dict(FUSED_PARSE, lab_bs256=r"^(bs256 experts=.*FULL.*)$", lab_bs1=r"^(bs1 experts=.*FULL.*)$"),
      decides="MoE LB (never checked): DFz = S3-lite with a lazy release (K1 releases finished experts in the CTA's "
              "last FL tasks; LA 50673d2d: a per-task release costs 3-7% of K1 alone, while the K1->K2 overlap is "
              "worth 4-10 us at most sizes). In-prepare paired A/B per bucket + nearby sizes: R1 / DFk (codegen "
              "cost) / DFg / DFz1/2/3 (lines 'bsN experts=... FULL ...' in the log); timed = DFz2 everywhere at "
              "bs1/16/256, every rep checked. RULE: a DFz mode >= 1.5% faster than R1 (decode sizes) / >= 3% "
              "(verify), mean AND median, nearby not slower -> freeze it (r16/freeze_r16.py) + one okc check; "
              "fused must read 'fused path ok'; a check failure -> DFz has a race: never freeze. Also the MoE track's "
              "first check of the day if no rental happens"))
E(r9(shell("moe", "ncu_dfz_k1",
           ["{py}", NCU_MULTI, "--cand", lf("moe_lab_dfz"), "--problem", "moe", "--indices", "5,0", "--out", "{out}",
            "--name", "r16c_dfz_multi"],
           phase="P3", priority=22, est_s=260, timeout_s=800, needs=NCU), "ncu_dfz_k1")
  | dict(decides="DESIGN_r9 N6 (release cost): the DFz2 K1/K2 at bs256 / bs1 (r16c lab's timed table) next to "
                 "moe.nx.ncu.board_multi's board kernels: membar / long_scoreboard share and duration of K1 with the "
                 "release, K2's poll time. RULE: membar stalls > 5% of K1 -> the release still waits on in-flight ring "
                 "loads (try st.release on a per-expert flag after cp.async.wait_all); < 2% -> the release is cheap "
                 "and the remaining gap is K2's poll / schedule"))

# ===================================================================== bf16 (board cz7_f3) + decode GEMMs at M=128/256
E(r9(shell("bf16", "ncu_m128",
           ["{py}", NCU_MULTI, "--cand", bf("bf16"), "--problem", "bf16", "--indices", "20,21,22,23,25,26,27,28",
            "--out", "{out}", "--name", "cz7f3_m128_m256"],
           phase="P3", priority=30, est_s=220, timeout_s=700, needs=NCU), "ncu_m128")
  | dict(decides="cross-track: the board's cuBLAS / addmm kernels at m128 / m256 (bf16 verify 16/32: 8 shapes at "
                 "0.98-1.10x SGLang = the bf16 board's weakest loads; decode T128/T256 qkv/o use the same GEMMs: qkv "
                 "15.6 us vs ~6 us floor at T128). DRAM %, tensor-pipe %, issue, waves, splitKreduce share. RULE "
                 "(bf16 research H2): tensor < 60% AND DRAM < 75% -> a swap-AB wgmma split-K kernel for M=128/256 has "
                 "headroom (bf16 +2-4% geo, decode +0.4-1%): build it after the rental; both > 80% -> m>=128 is at the "
                 "roof: stop there"))
E(rep("bf16", "sweep_s1", lf("bf16_sweep"),
      ["--no-tests", "--no-baseline", "--check", "all", "--compare", BOARD["bf16"]["profile"].split(";")[0],
       "--label", "sweep_r9_s1"],
      phase="P2", priority=31, est_s=360, timeout_s=1000, needs=("gpu", "h200"),
      parse={"r9_table": r"^\[r9-table\] (.*)$", "r9_budget": r"^(R9 BUDGET at .*)$"},
      decides="bf16 check 2 that never launched (dev/r9/NOTES.md): lzx (x staged once per CTA in smem, ring variants "
              "140-153, NB1 123/124) swept in prepare against the r9_a table (R9 lines: inc / plain / top 6 / LAB "
              "patch); timed = the adopted table on all 30 shapes vs the cached SGLang times (run after "
              "bf16.nx.calib.board), every rep checked. RULE: an lzx entry adopted (>= 0.3 us) at poo32 / unp32 / "
              "qkv32 / o32 -> freeze it into the next bf16 file with qkv16 back on cz7's lskc C138 (r9_a's var19 "
              "S4 cost +1.8 us at qkv16 on the judge) + one okc check; nothing adopted -> lzx is not the m=32 lever"))

# ===================================================================== decode (o9i = the WV9 decode candidate)
E(rep("decode", "nearby.o9i", lf("decode"),
      ["--no-tests", "--shapes", "7,9", "--nearby", "--max-reps", "12", "--check", "all", "--compare",
       LEADS["decode"]["profile"], "--label", "nearby_o9i"] + shapes(DEC9_ADHOC),
      phase="P2", priority=40, est_s=500, timeout_s=1500, needs=RENTAL, parse=O9I_PARSE,
      decides="decode submit candidate o9i (UNCHECKED; = o9h's kernels / routes, check 714d4bec 1.684x; board now "
              "o8a 1.686x): anchors 7 (T8f, WV9 BN64) / 9 (T128f, WV9 s8) vs o9h's judge profile, the 6 nearby "
              "shapes, 8 ad-hoc shapes (WV9 span edges in the layer, review item i1: mixed spread ctx 20K on WV9, "
              "kv_scale, the never-scored 64 bucket T33/T64, T160 full verify, T64 full verify control). This is "
              "the FIRST o9i run on the VM: its prepare_s is close to a cold build of the two combined modules "
              "(csl2 / swv lines must say 'one module'; a9_not_ok must stay empty; lt must read 'lt'). RULE: "
              "prepare_s > 1.3x o8a's on this box (decode.nx.nearby.board, 162.5 s on the judge) -> o9i may still "
              "be near 300 s on a slow judge node: tell Yannic before its exact-file check. " + NEARBY_RULE))
E(r9(shell("decode", "ncu_multi",
           ["{py}", NCU_MULTI, "--cand", lf("decode"), "--problem", "decode", "--indices", "9,11,7", "--out", "{out}",
            "--name", "o9i_multi"],
           phase="P3", priority=41, est_s=330, timeout_s=1000, needs=NCU), "ncu_multi")
  | dict(decides="o9i in the layer at T128f / T256f / T8f, one import: every kernel's DRAM %, issue, stall mix "
                 "(stage-2 open questions). RULE: qkv / o cuBLAS at T128 with tensor < 60% and DRAM < 75% -> the "
                 "swap-AB split-K GEMM (with bf16.nx.r9.ncu_m128) is worth +0.4-1% decode; in-layer MoE K1/K2 at "
                 "T128/T256 below the MoE board's standalone DRAM % at bs128/bs256 -> a chain effect (L2 / launch) "
                 "is left to fix in the layer; wv9_kernel in-layer within 5% of standalone (attention ncu) -> no "
                 "layer-specific WV9 work"))
E(r9(nsys("decode", "r9_o9i_T128f", lf("decode"), index=9, iters=3, priority=42, est_s=150), "nsys_T128f")
  | dict(decides="o9i chain at T128f (stage-2 question 2 and 4): the gap between _qkv_post_kernel's end and the "
                 "non-PDL wv9_kernel's start, and whether the qkv gate rows could overlap wv9. RULE: gap > 3 us -> a "
                 "PDL wv9 that issues its K/V tiles before griddepcontrol.wait (+~0.25% geo); wv9 leaves SMs idle "
                 "while the gate GEMM waits -> the merge-only side-stream launcher (-4..-6 us per layer)"))
E(r9(nsys("decode", "r9_o9i_T8f", lf("decode"), index=7, iters=3, priority=43, est_s=150), "nsys_T8f")
  | dict(decides="o9i chain at T8f (B1 verify, 134.9 us judge): same gap questions at the shape where launch "
                 "latency weighs most; also the lsk pooler PDL mode (stage-1 question: +5..+8 us in every mode)"))

# ===================================================================== prefill (r10f4 = ckw at 753 / 3012)
E(r9(shell("prefill", "ncu_ck",
           ["{py}", NCU_MULTI, "--cand", lf("prefill"), "--problem", "prefill", "--indices", "2,0", "--out",
            "{out}", "--name", "r10f4_ck_fx"],
           phase="P3", priority=50, est_s=300, timeout_s=900, needs=NCU), "ncu_ck")
  | dict(decides="prefill r10f4 at t4 sliding (index 2, T=3012: ckw on experts <= 256) and t1 sliding (index 0, "
                 "T=753: ckw on every local expert), every kernel of the layer. R9-2 measured the ck predecessor "
                 "at 181 TF / 1.1 TB/s ('latency-bound': 8 warps/SM at 255 regs, one barrier per k64 step); ckw is "
                 "the same scheduler with decode-once RS-wgmma. RULE: barrier + long_scoreboard on top with < 2 "
                 "TB/s -> more stages in flight per barrier (KPS2) or 2 CTAs/SM (NW4) is the lever (read with "
                 "prefill.nx.r9.lab4); math / tensor-pipe bound -> fewer padded MMAs (LSPLIT, T2 classes)"))
E(rep("prefill", "lab4", lf("prefill_lab4"),
      ["--no-tests", "--no-baseline", "--shapes", "2", "--max-reps", "4", "--check", "ends", "--compare",
       LEADS["prefill"]["profile"], "--label", "r9_lab4"],
      phase="P2", priority=51, est_s=360, timeout_s=1100, needs=("gpu", "h200"),
      parse={"lab_start": r"^(LAB start: .*)$", "lab_ck_753": r"^(LAB ck T=753#0 .*)$"},
      decides="prefill R9-6 lab4 (never launched): ck cold-alone on 4 judge-like lists, F2 pair (8,2,16,8,T2) vs "
              "KPS2 (two k64 chunks per barrier) / NW4 (4 warps, 2 CTAs/SM) / LSPLIT32 / PR1 (memory-path floor), "
              "and in-layer paired thresholds at 1x753 x3 seeds, 4x753, 2x1506, 16K (LAB ck / LAB layer9 lines). "
              "RULE: a variant >= 5% under the F2 pair on the light-expert lists AND in-layer 1x753 better on >= 2 "
              "of 3 seeds -> freeze ck at 753 (thr 256) with it + one okc check (t1 +3-6% if it holds); PR1 >= 70% "
              "of the full kernel -> memory-bound after all: stop ck kernel work"))
E(rep("prefill", "nearby.r10f4", lf("prefill"),
      ["--no-tests", "--shapes", "2", "--nearby", "--max-reps", "4", "--check", "all", "--compare",
       LEADS["prefill"]["profile"], "--label", "nearby_r10f4"] + shapes(PRE_TSWEEP),
      phase="P2", priority=52, est_s=330, timeout_s=1100, needs=RENTAL, parse=VALIDATE,
      decides="prefill submit candidate r10f4 (check 06a520c9 1.484x; board r8_f2 1.393x; ckw = decode-once "
              "RS-wgmma): anchor 2 (t4 sliding, T=3012, ckw on experts <= 256), the 6 nearby shapes (T 257-4096: "
              "T 2048 / 4096 run the 3012 bucket), T 1536 / 7000 / 7168 at the bucket edges (7168 = the 16K bucket "
              "with the fewest tokens). val_moe16k / val_moe3012 and ck_selftest must read ok. " + NEARBY_RULE))
E(r9(shell("prefill", "san.r10f4",
           f"bash {SAN} --py {{py}} --cand {lf('prefill')} --problem prefill --index 0 --kns ckw "
           f"--tools racecheck,memcheck --out {{out}} --name t753 ; "
           f"bash {SAN} --py {{py}} --cand {lf('prefill')} --problem prefill --index 2 --kns ckw "
           f"--tools racecheck,memcheck --out {{out}} --name t3012",
           phase="P2", priority=53, est_s=240, timeout_s=1000, needs=("gpu", "h200")), "san.r10f4")
  | dict(decides="lesson 3 on the REAL Hopper wgmma ckw path (locally only the sm_120 mma.sync emulation ran; "
                 "race_ckw.sh was racecheck + memcheck at T=40/300): racecheck + memcheck on r10f4's ckw kernels "
                 "at index 0 (t1 sliding, T=753, ckw on every local expert) and index 2 (t4 sliding, T=3012, ckw "
                 "on experts <= 256). RULE: any memcheck error, or racecheck hazards outside the 'invalid "
                 "memcpy_async synchronization' class (san_*_racecheck_other > 0), -> r10f4 is NOT submit-safe: "
                 "tell Yannic, the prefill track fixes ckw first; every verdict CLEAN -> nothing to do. Metrics: "
                 "san_<t753|t3012>_<tool> and _verdict, one set per call"))
