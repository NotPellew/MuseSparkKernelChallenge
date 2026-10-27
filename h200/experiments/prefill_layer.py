"""OBSOLETE FOR THE NEXT SESSION (2026-10-24 ~14:20 UTC refresh): the next rental runs plan `next` (experiments/next_session.py, order_next.txt, PLAN_NEXT.md) on the CURRENT board files (h200/BOARD.json). The entries below stay selectable only as --day saturday / --day sunday (their "60"/"120" tags were removed, so a plain go.sh no longer mixes them in); they reference round-2/3 files that are no longer on the board.

muse_prefill_layer track: rental manifest for Sat 2026-10-24 (test block) and Sun 2026-10-25. Supersedes
experiments/prefill.py (now empty, so the two never double-schedule). Notes: h200/notes/prefill_layer.md.

Toolkit track key is "prefill" (common.PROBLEM_DIR, judge_replica --problem prefill); every entry is named
prefill.sat.* (Saturday, priority < 60) or prefill.sun.* (Sunday, priority >= 60 = "extras": never steals core time
in an unfiltered run). Select a day with  --only 'prefill.sat.*'  or  --plan-name saturday / sunday  (the numeric
60/120 plans include both days; Sunday entries then only run after every core item).

Scored indices (TASK.md order, weights): 0 t1 sliding T=753 (46), 1 t1 full (16), 2 t4 sliding T=3012 (46),
3 t4 full (16), 4 ft ctx0 full T=16384 (16), 5 ft ctx32K sliding T=16384 (138), 6 ft ctx32K full (16),
7 ft ctx64K full (16). Loads: turn 1 = {0,1}, turn 4 = {2,3}, first turn = {4..7}. Shape 5 is ~70% of the
first-turn load time, shape 2 ~2/3 of turn 4, shape 0 ~2/3 of turn 1. MoE (Marlin) is 65-70% of every Marlin shape.

State 2026-10-24 (every queued check returned): F1 e15271ba PASSED 1.197x (first prefill candidate clearly above
1.0; the prefill SUBMIT candidate, = 10_f1.py, content_hash MATCH); r2e 9268a22a and F0 6114f0df failed (the racy
pre-fix builds). check_state.json -> F1_STATE "pass": Saturday runs sat.f1_nearby_tsweep (all nearby + T-sweep),
sat.moe_port_probe and sat.ncu_f1_moe16k; f1_gate / replay_debug and sun.f1_full8 are off.

State (23:50 UTC Oct 23): submission.py = cand_sweep1 (check f41c1f67, 1.013x, Marlin everywhere). Candidate #1 =
cand_f1 (pinned 10_f1.py): frozen, align-kernel race fixed, dequant scratch + Triton bf16 grouped GEMMs at T=3012 and
T=16384, Marlin at 753, fa3c on full-with-context, prepare() replay-validates and falls back to Marlin per bucket.
Its okc check e15271ba5102415e is queued. Saturday's entries switch on its state from
h200/candidates/prefill_layer/check_state.json (refresh LOCALLY before the rsync:
`PATH=$HOME/.okc/bin:$PATH python3 h200/candidates/prefill_layer/tools/check_state.py`; override: OKC_PREFILL_F1=
pending|pass|fail). Saturday, in run order (P2 before P3; cut from the bottom if the block is tight):
  pending -> sat.f1_gate 200 s + sat.moe_port_probe 90 s + sat.ncu_f1_moe16k 110 s            = 6.7 min
  pass    -> sat.f1_nearby_tsweep 230 s + sat.moe_port_probe 90 s + sat.ncu_f1_moe16k 110 s  = 7.2 min
  fail    -> sat.f1_replay_debug 120 s + sat.f1_replay_marlin 100 s + sat.moe_port_probe 90 s
             + sat.ncu_f1_moe16k 110 s                                                         = 7.0 min
"""
from __future__ import annotations

import json
import os

from common import REPO, ncu, nsys, replica, shell, tournament

T = "prefill"
C = "h200/candidates/prefill_layer"
F1 = f"{C}/10_f1.py"  # problems/prefill_layer/cand_f1.py sha256 6467449a... (okc check e15271ba queued)
R2E = f"{C}/20_r2e_fix.py"  # cand_r2e.py with the align fix, TUNE=True: TMA deq GEMMs, pre-gathered GEMM1, Marlin bsm
R2F = f"{C}/30_r2f_dg.py"  # cand_r2f.py = r2e + DeepGEMM m-grouped contiguous bf16 path ("dg"), TUNE=True
INC = "h200/calib/prefill/cand_sweep1.f41c1f67.py"  # frozen copy of submission.py (= cand_sweep1, check f41c1f67)
MOE_INC = "h200/calib/moe/cand_tune3_frozen_bf16nw.296cb762.py"  # moe_w4a16 incumbent (check 296cb762, 1.578x)
BATTERY = "{repo}/" + f"{C}/tools/battery.py"
# judge numbers to compare with: F1's own okc profile once it is in the repo, else the newest passing all-8-shape
# profile (r2b, f7b0ecd9: Marlin plan, so its SGLang column is the calibration point, its "yours" column is not F1)
CMP = ("problems/prefill_layer/profiles/cand_f1.e15271ba5102415e.json;"
       "problems/prefill_layer/profiles/cand_r2b.f7b0ecd921844a40.json")
SAT = ("saturday",)  # 2026-10-24 refresh: "60"/"120" removed (superseded by next_session.py)
SUN = ("sunday",)
# F1's prepare() prints one [validate] line per non-default MoE bucket: "... -> ok" or "-> FALLBACK" (= Marlin, i.e.
# a pass at ~1.0x would NOT mean the deq path works)
VALIDATE = {"val_moe16k": r"\[validate\] moe T16384 .*-> (ok|FALLBACK)\s*$",
            "val_moe3012": r"\[validate\] moe T3012 .*-> (ok|FALLBACK)\s*$"}
# the two nearby shapes (replica_core.NEARBY) that land in F1's deq buckets (T=2048 and T=4096 -> bucket 3012)
NEARBY_DEQ = ["batch 1, ctx 0, layer full, q_len 2048, page 1",
              "batch 1, ctx 40000, layer sliding, q_len 4096, page 1, dist soft"]
# T-sweep at F1's bucket edges (_t_bucket = nearest of 753 / 3012 / 16384 in log space: 753|3012 at T=1506, ties go
# to 753; 3012|16384 at T~7025): the smallest T the deq path serves (dequant cost over the fewest tokens), the 3012
# config at the top of its range, the 16384 config at the bottom of its range (+ fa3c full-with-context, ctx bucket
# 32768). Final review reruns "nearby" shapes; a bucket map that is only right at the scored T fails exactly here.
TSWEEP = ["batch 1, ctx 0, layer sliding, q_len 1536, page 1, dist soft",
          "batch 1, ctx 20000, layer full, q_len 7000, page 1, dist soft",
          "batch 1, ctx 20000, layer full, q_len 7168, page 1, dist soft"]


def _jobs() -> dict:
    try:
        return json.loads((REPO / C / "check_state.json").read_text()).get("jobs", {})
    except Exception:  # noqa: BLE001
        return {}


JOBS = _jobs()
F1_STATE = os.environ.get("OKC_PREFILL_F1") or JOBS.get("e15271ba5102415e", {}).get("state", "pending")
# pass_fallback (check_state.py): F1 passed but at < 1.05x or with a FALLBACK validate line, i.e. the judge ran
# Marlin, not the deq path -> the deq path is still ungated: run the gate, not the nearby check
GATE = F1_STATE in ("pending", "pass_fallback")
D_STATE = JOBS.get("9268a22a08a945f4", {}).get("state", "pending")  # old (racy) r2e: its sweep tables = TMA answer
_ff = (JOBS.get("e15271ba5102415e", {}).get("first_fail") or {})
FAIL_IDX = _ff.get("index") if _ff.get("event") == "benchmark" and isinstance(_ff.get("index"), int) else 5


def _named(d: dict, name: str, no_graph_totals: bool = False) -> dict:
    d["name"] = f"{T}.{name}"
    if no_graph_totals:  # ncu.sh's whole-graph pass is one more process (prepare + inputs again): not needed here
        d["cmd"] = list(d["cmd"]) + ["--no-graph-totals"]
    return d


def _replica_argv(name: str, cand: str, problem: str, argv: list, **kw) -> dict:
    """replica() with an argv list (ad-hoc --shape values contain spaces and commas)."""
    return shell(T, name, ["{py}", "{h200}/judge_replica.py", cand, "--problem", problem, "--out", "{out}"] + argv,
                 **kw)


EXPERIMENTS = [
    # ================================================================ SATURDAY (~5 min of rental incl. prepare/tests)
    replica(T, "sat.f1_gate", F1, f"--shapes 5,2 --check all --kernels --compare {CMP} --label f1",
            phase="P2", priority=24, est_s=260, needs=("gpu", "sglang"), parse=VALIDATE, plans=SAT,
            enabled=GATE,  # est 200 -> 260 (Fix stage): cold Triton JIT + 5 tests + validation replays + SGLang
            decides="GATE for cand_f1 (deq MoE at T=3012/16384 + align-race fix; check e15271ba not back, or back "
                    "with the Marlin fallback): FIRST read sglang_time_median_dpct (SGLang times here vs the judge's, "
                    "r2b f7b0ecd9 / F1's own profile): the replica uses the default router, not the judge's "
                    "router_load targets, so if |d| > 5% the thresholds below are not judge-comparable -> treat the "
                    "gate as correctness + direction only and let the okc check decide the speed. ADOPT = ask "
                    "Yannic to okc submit cand_f1.py if tests 5/5, all 12 checked reps of shapes 5+2 pass, "
                    "val_moe16k=ok and val_moe3012=ok, paired speedup >=1.30 on shape 5 and >=1.08 on shape 2 "
                    "(expected ~1.5 / ~1.15; geo >=1.10 vs 1.013 now). Passes but a FALLBACK or slower -> keep "
                    "submission.py, Sunday sun.r2e_moe_sweep + ncu. ANY failed check -> deq path still broken: "
                    "no submit, Sunday sun.f1_replay_debug"),
    # plan refresh (2026-10-24, F1 passed 1.197x and is about to be submitted): the old f1_nearby_deq (the 2 deq-bucket
    # nearby shapes) grew into ALL 6 nearby shapes + the 3 T-sweep shapes in one process (one import / Triton JIT /
    # prepare instead of two); 4 repetitions each (prefill shapes are ms-long, the paired ratio is stable), all checked
    _replica_argv("sat.f1_nearby_tsweep", F1, T,
                  ["--no-tests", "--nearby-only"] + [a for sh in TSWEEP for a in ("--shape", sh)]
                  + ["--max-reps", "4", "--check", "all", "--label", "f1_nearby_tsweep"],
                  phase="P2", priority=24, est_s=230, needs=("gpu", "sglang"), parse=VALIDATE, plans=SAT,
                  enabled=F1_STATE == "pass",
                  decides="F1 (cand_f1, judge 1.197x, the prefill SUBMIT candidate) off the scored shapes: the 6 "
                          "nearby shapes (T 257-4096, batch 1-2, page 1/64, kv_scale, two of them in the deq bucket) "
                          "+ T-sweep 1536 / 7000 / 7168 at the bucket edges, paired with SGLang, every rep checked. "
                          "RULE: all pass and every shape >=0.97x -> submit-safe; a failed check in a deq-bucket shape "
                          "-> restrict deq to the scored T ranges (or T>=8192) before the final; a deq shape <0.97x -> "
                          "move that T range to Marlin in the bucket map (T=1536 is the likeliest: dequant cost over "
                          "the fewest tokens); a Marlin-bucket shape (T<=1506) <0.97x or failing -> F1's 753-bucket "
                          "attention / router plan, compare with cand_sweep1's"),
    shell(T, "sat.f1_replay_debug", ["{py}", BATTERY, "--cand", f"{{repo}}/{F1}", "--what", "replay", "--shape",
                                     str(FAIL_IDX), "--reps", "12"],
          phase="P2", priority=24, est_s=120, needs=("gpu", "sglang"), parse=VALIDATE, plans=SAT,
          enabled=F1_STATE == "fail",
          decides=f"F1's okc check FAILED: do 12 judge-like fresh-input graph replays of shape {FAIL_IDX} (F1's own "
                  "plan) fail here too? replay_fail>0 -> reproducible on the rental: sat.f1_replay_marlin isolates "
                  "MoE; replay_fail=0 and val_*=ok -> judge-specific (router seed / data): read the check's log_tail"),
    shell(T, "sat.f1_replay_marlin", ["{py}", BATTERY, "--cand", f"{{repo}}/{F1}", "--what", "replay", "--shape",
                                      str(FAIL_IDX), "--reps", "8", "--moe", "('marlin',)"],
          phase="P2", priority=25, est_s=100, needs=("gpu", "sglang"), plans=SAT, enabled=F1_STATE == "fail",
          decides="same replays with the MoE forced to SGLang Marlin: all pass -> the bug is in the deq path "
                  "(align/scatter/GEMM/wsum) -> Sunday fix there; still fails -> outside MoE (fa3c attention, "
                  "boundary kernels, router) -> fall back to cand_sweep1's attention choices"),
    _replica_argv("sat.moe_port_probe", MOE_INC, "moe",
                  ["--no-tests", "--shapes-re", "^$", "--shape", "bs 753, sharding ep8",
                   "--shape", "bs 753, sharding ep8, dist skewed", "--shape", "bs 3012, sharding ep8, dist skewed",
                   "--check", "ends", "--max-reps", "40", "--label", "moe_inc_prefill_sizes"],
                  phase="P2", priority=26, est_s=90, needs=("gpu", "sglang"), plans=SAT,
                  decides="NO-CODE go/no-go for prototype D: the moe_w4a16 incumbent (same experts: 4096/4096, 32 of "
                          "256, top-8; 1.64x over Marlin at bs256) paired vs SGLang Marlin at prefill token counts. "
                          "bs753 (either dist) >=1.20x -> port it into F-next's T=753 bucket (Marlin is 642 us there, "
                          "~65% of shapes 0/1; turn-1 load +12-20%); bs3012 skewed >=1.65x (beats F1's deq, 1.59x "
                          "over Marlin) -> also the 3012 bucket; bs753 <1.10x -> drop D, T=753 stays Marlin. "
                          "CAVEAT: 'dist skewed' is the moe problem's synthetic skew, F1's 1.59x was measured with "
                          "the prefill router's routing: the 3012 comparison is indicative only (a margin < 5% "
                          "either way decides nothing; Sunday's tournament settles it on the prefill shapes)"),
    # research T1 (hypotheses_prefill_layer.md; plan integration 2026-10-24): quack's NVFP4 W4A16 RS-wgmma GEMM per
    # expert at prefill token counts. A probe script (library calls, no kernel of ours); quack is not installed on the
    # dev box, so its first rental run is also its smoke test (every stage guarded; a failure costs ~1 min)
    shell(T, "sat.quack_w4_probe", ["{py}", "{h200}/candidates/prefill_layer/tools/quack_w4_probe.py", "--budget", "110"],
          phase="P2", priority=27, est_s=150, timeout_s=420, needs=("gpu", "h200", "sglang"), plans=SAT,
          decides="GO / NO-GO for prefill H1 (fused NVFP4 W4A16 grouped MoE on quack's GemmSm90 + TransformAW4 "
                  "mainloop; +17-19 % geo at T=753 if it lands): quack 0.6.5 gemm_w4a16(wformat='nvfp4') per expert "
                  "(G1 8192x4096, G2 4096x4096) at M 64..16384, graph replays after a 512 MB flush, vs cuBLAS BF16 on "
                  "the dequantized weight; rel. error vs quack's FP32 dequant reference; JIT time and subprocesses "
                  "spawned by the compile; grouped estimates for judge-like routings. RULE (research T1): "
                  "verdict=H1_GO (G1 >= 600 TF at some M >= 1024 AND T=753 estimate <= 350 us AND G1 M=64 >= 3.3 "
                  "TB/s) -> the 1-day CuTe-DSL grouped kernel at T=753 starts tonight; H1_NO_GO (< 450 TF at M >= "
                  "1024 or estimate > 500 us) -> keep Marlin at 753, prefill goes to H2/H3; quack=0 / NO_API / "
                  "CALL_FAILED -> H1 via quack is off (read the error line); spawned > 0 -> ask before relying on it "
                  "(no processes in a submission)"),
    _named(ncu(T, "f1_moe16k", F1, index=5, kernel="_moe_gemm_kernel|_dequant_kernel|Marlin", count=1, set_="fast",
               priority=22, est_s=110, needs=("gpu", "ncu", "sglang"), plans=SAT,
               decides="where F1's deq-path MoE time goes at T=16384 (G1 ~3.0 ms ~590 TF, G2 ~1.5 ms ~630 TF, "
                       "dequant 0.44 ms for 11 touched experts): G1/G2 tensor-pipe active >=80% -> GEMMs near the "
                       "roof, Sunday code goes elsewhere (prototype D / B); <70% with long_scoreboard / barrier / "
                       "wait stalls on top -> TMA / warp-specialized deq GEMM (sun.r2e_moe_sweep, prototype C); "
                       "dequant <3 TB/s DRAM -> wider dequant tiles"),
           "sat.ncu_f1_moe16k", no_graph_totals=True),

    # ================================================================ SUNDAY (prioritised; refine from Saturday)
    replica(T, "sun.f1_full8", F1, f"--check all --kernels --compare {CMP} --label f1_full8", phase="P2",
            priority=60, est_s=420, needs=("gpu", "sglang"), parse=VALIDATE, plans=SUN,
            enabled=F1_STATE != "pass",
            decides="pre-submit verification of F1 on all 8 shapes + tests when its okc check has not passed: "
                    "ask Yannic to submit if every check passes and the replica geo-mean >=1.10 (paired); "
                    "a failure anywhere -> no submit, debug"),
    shell(T, "sun.r2e_moe_sweep", ["{py}", BATTERY, "--cand", f"{{repo}}/{R2E}", "--what", "moe", "--reps", "7"],
          phase="P2", priority=61, est_s=150, needs=("gpu", "sglang"), plans=SUN,
          decides="H200 MoE sweep of r2e WITH the align fix (TMA weight descriptors cfg[8]=1, pre-gathered TMA GEMM1 "
                  "cfg[8]=2, Marlin block size 16-64) at T=753/3012/16384, judge-like skew. A TMA/pre-gather pair "
                  ">=3% faster (MoE total) than F1's deq pair at 16384 or 3012 with no BAD line, or Marlin bsm!=64 "
                  ">=3% faster at 753 -> freeze F2 = r2e code + that table (tests/freeze_r2.py, local frozen mock), "
                  "duel it in sun.tournament_new. Skip if check 9268a22a's log already has clean tables"
                  + (" [9268a22a returned: compare first]" if D_STATE != "pending" else "")),
    _named(tournament(T, name="x", candidates=[f"{C}/4*_*.py"], incumbent=F1,
                      args=f"--shapes 5,4,2,0 --check all --compare {CMP}", priority=62, plans=SUN,
                      decides="Sunday prototypes (h200/candidates/prefill_layer/4*_*.py: F2 freeze, moe_w4a16 kernel "
                              "at T=753 (D), deq-wide configs (C), dequant overlap (B)) vs F1 on shapes 5/4/2/0, every "
                              "rep checked; paired duel if >1%: okc check the winner if the duel's unfloored CI (ci_raw_lo) is >1.0 and every "
                              "check passed"),
           "sun.tournament_new"),
    _named(ncu(T, "f1_g1_full", F1, index=5, kernel="_moe_gemm_kernel", count=1, full_count=1, set_="full",
               priority=63, est_s=180, needs=("gpu", "ncu", "sglang"), plans=SUN,
               decides="--set full + SASS source counters on F1's GEMM1 at T=16384 (run if Saturday's fast set "
                       "showed tensor pipe <75%): which loop instructions stall (A gather, B loads, wgmma wait) -> "
                       "what prototype C must fix"),
           "sun.ncu_f1_g1_full"),
    _named(ncu(T, "sglang_marlin753", "baseline.py", index=0, kernel="Marlin|marlin", count=1, set_="fast",
               priority=64, est_s=150, needs=("gpu", "ncu", "sglang"), plans=SUN,
               decides="SGLang Marlin MoE at T=753 (2 calls ~790 us on the judge; floor ~170 us): tensor-pipe % and "
                       "stalls, read next to sat.moe_port_probe: explains how much a W4A16 wgmma kernel (D) can gain"),
           "sun.ncu_sglang_marlin753", no_graph_totals=True),
    replica(T, "sun.f1_nearby", F1, "--nearby-only --check all --label f1_nearby", phase="P2", priority=65,
            est_s=200, needs=("gpu", "sglang"), parse=VALIDATE, plans=SUN,
            decides="final-review robustness of F1 on all 6 nearby shapes (paired, every rep checked): any failure "
                    "or <0.97x -> fix the bucket map before the final"),
    _named(ncu(T, "f1_fa3_s7", F1, index=7, kernel="flash|fwd", count=1, full_count=1, set_="full",
               priority=67, est_s=150, needs=("gpu", "ncu", "sglang"), plans=SUN,
               decides="research T4 (H5 go/no-go): FA3 at shape 7 (16K, ctx 64K full): XU (MUFU exp) pipe vs tensor "
                       "FP8 vs FMA vs issue. RULE: XU >= 55 % with tensor <= 40 % and FMA <= 50 % -> an FA4-style "
                       "exp-offload kernel is worth a multi-day effort (+2-3 % geo); issue- or smem-bound -> attention "
                       "stays FA3 + fa3c"),
           "sun.ncu_f1_fa3_s7", no_graph_totals=True),
    _named(nsys(T, "f1_s5", F1, index=5, iters=2, priority=66, est_s=150, plans=SUN,
                decides="F1 shape-5 timeline: idle gaps, side-stream router overlap, dequant on the critical path; "
                        ">=0.3 ms of serial dequant with SMs idle -> build prototype B (dequant on the router's side "
                        "stream, overlapping the pooler GEMM)"),
           "sun.nsys_f1_s5"),
    _named(tournament(T, name="x", candidates=[R2F], incumbent=F1,
                      args=f"--shapes 5,2 --check all --compare {CMP}", phase="P4", priority=80, duel=False,
                      plans=SUN,
                      decides="r2f (+DeepGEMM m-grouped contiguous path, TUNE=True) end to end: only if "
                              "sun.r2e_moe_sweep / check 9018aaf0's LAB dg (182 TF on the padded layout) suggest dg "
                              "can win; adopt its dg choice only if it beats F1 >=3% on shape 5 and validates"),
           "sun.tournament_r2f_dg"),
]

# tournament timing: prefill shapes are cheap to time; tests + prepare dominate (TUNE files: up to 215 s sweep)
for _e in EXPERIMENTS:
    if _e.get("kind") == "tournament":
        tuned = "r2f" in _e["name"]
        _e["est_s_inc"] = 150
        _e["est_s_each"] = 330 if tuned else 220
        _e["duel_est_s"] = 200
