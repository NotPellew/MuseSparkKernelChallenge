"""OBSOLETE FOR THE NEXT SESSION (2026-10-24 ~14:20 UTC refresh): the next rental runs plan `next` (experiments/next_session.py, order_next.txt, PLAN_NEXT.md) on the CURRENT board files (h200/BOARD.json). The entries below stay selectable only as --day saturday / --day sunday (their "60"/"120" tags were removed, so a plain go.sh no longer mixes them in); they reference round-2/3 files that are no longer on the board.

muse_attention_decode track manifest (toolkit track name "attention"; replaces experiments/attention.py, which is
now an empty stub). Notes: h200/notes/attention_decode.md. Pinned files: h200/candidates/attention_decode/PINNED.md.

State (2026-10-23 23:50 UTC): submitted cand_c1_frozen (= submission.py) 1.473x (check 9b50b8b9, run 98d1f966).
Round-2 checks (TUNE=True, in-import sweep): r2a 1.550 [1.527, 1.573], r2b_lab 1.561 [1.537, 1.590],
r2c_lab 1.568 [1.544, 1.591]. Queued: r2a_frozen 8eb3f803 (frozen check-A table), r2d 6a246b9c (sweep on r2c
kernels -> table for F2). Frozen leads pinned here: 10_r2c_frozen (check C's table on r2c kernels, never judged),
20_r2a_frozen (= cand_r2a_frozen.py, the 8eb3f803 payload). 05_r2d_frozen.py appears if _build_f2.sh ran.

Scored indices: 0 d1 sliding, 1 d1 full, 2 d16 sliding, 3 d16 full, 4 d32 sliding, 5 d32 full,
6 v1 sliding, 7 v1 full, 8 v16 sliding, 9 v16 full, 10 v32 sliding, 11 v32 full.
Sensitivity (geo-mean per us, from load = 46 x sliding + 16 x full): d1-sliding ~1.0 %, v1-sliding ~0.57 %,
d1-full ~0.35 %, d16-sliding ~0.35 %, v16-sliding ~0.21 %, d32-sliding ~0.2 %, full verify B16/B32 ~0.07 / 0.04 %.

State 2026-10-24 (every queued check returned): r2a_frozen 8eb3f803 1.562x (passed; the attention SUBMIT
candidate, = 20_r2a_frozen.py, content_hash MATCH), r2d 6a246b9c 1.556x (r2c kernels + re-based sweep). The r2c
family as judged (r2c_lab TUNE 1.568, r2d 1.556) sits within +-0.4 % of r2a_frozen, below S1's 0.5 % adopt
threshold, so S1 / S2 (r2c refreeze) move behind the 40-minute cut. Saturday instead runs the submit file's
nearby-shape robustness (sat_nearby_r2a_frozen) before the 30-minute cut and calibrates on r2a_frozen's own judge
profile (calib.r2a_frozen, after the cut); c1_frozen's calibration stays for Sunday.

Round 3 (2026-10-24 ~07:50 UTC, plan integration): the lead is round3/10_r3_v2_frozen.py (SL sliding kernel, check
916f5b4e pending; TUNE twin 2e0dda1d 1.718x). Saturday runs, in this order: sat_nearby_r3_frozen (submit-file
robustness), sat_r3n6_vs_r3v2 (13_/14_ cluster fixes, one duel), ncu.sat_r3_sv1_sl, then sat_r3w16_vs_r3v2 and the
TUNE_SL lab (lab.sat_r3b_tune) after the cuts. The r2a/r2c-family items (nearby r2a, S1/S2, ncu sv1/sd1 on r2c's
dec_kernel) are fast-pull extras now: SL replaced every sliding path they measure. LEAD (Sunday) = 10_r3_v2_frozen.

Day tags: every entry has plans=SAT or SUN. Both lists also contain the go.sh plan names ("60", "120"), so a plain
`go.sh N` runs everything in priority order (Saturday items first); `go.sh N -- --plan-name saturday` (or sunday)
runs only that day's entries of THIS track. Names carry the tag too: --only 'attention.*sat_*'.
"""
from pathlib import Path

from common import REPO, calib, ncu, nsys, replica, shell, tournament

T = "attention"
CD = "h200/candidates/attention_decode"
INC = "submission.py"  # = cand_c1_frozen.py (sha a1cffca0), the submitted file
PROF_C1F = "problems/attention_decode/profiles/cand_c1_frozen.9b50b8b9e0a14aef.json"
PROF_R2C = "problems/attention_decode/profiles/cand_r2c_lab.ee9a0a2f45574865.json"
PROF_R2A = "problems/attention_decode/profiles/cand_r2a_frozen.8eb3f8034dbb426f.json"  # the submit candidate's check
R2C = f"{CD}/10_r2c_frozen.py"
R2A = f"{CD}/20_r2a_frozen.py"
MIX = f"{CD}/_v_r2c_mix.py"  # 10_r2c_frozen + RoPE mode 2 on every shape + d32-sliding chunk 256 (r2a's judge winner)
F2 = f"{CD}/05_r2d_frozen.py"  # built by _build_f2.sh from check 6a246b9c's [table] once it returns
# ---- round 3 drop zone (h200/notes/attention_decode_round3.md): SL = one-launch cluster/DSMEM sliding kernel; full
# layers keep r2a_frozen's code and table. Check 2e0dda1d (TUNE twin of 12_) 1.718x; 10_ is check 916f5b4e (pending).
R3D = f"{CD}/round3"
R3V2 = f"{R3D}/10_r3_v2_frozen.py"     # NEXT SUBMIT LEAD (= cand_r3_frozen.py, okc_hash MATCH with 916f5b4e)
R3W16 = f"{R3D}/11_r3_v2w16_frozen.py"  # 10_ but verify on the 16-warp SL kernel: v1 n16/w16, v16 n8/w16, v32 n4/w16
R3V1 = f"{R3D}/12_r3_v1_frozen.py"     # the checked v1 kernel (TUNE off), same table: fallback twin of 10_
R3M3 = f"{R3D}/13_r3_v2m3_frozen.py"   # 10_ but d32 = sl/n8/m3 (80 regs -> 3 CTAs/SM: all 32 clusters co-resident)
R3N6 = f"{R3D}/14_r3_v2n6_frozen.py"   # 13_ + v32 = sl/n6 (cluster of 6) instead of hyb
R3LAB = f"{R3D}/_r3b_v2_tune_lab.py"    # latest SL + TUNE_SL (NS 4-16 incl. 6/7, w16, m3) + LAB slprof + [sl-occ]
R3_JOB = "916f5b4ea1d14e69"
# SL-specific off-scored sliding shapes for the nearby run (SL serves decode at any batch and verify batch <= 16 at
# any power-of-two page size / kv scale; tp8 only): q_len 4, decode B48 (more clusters than co-resident), verify B24
# (must route to r2a), page 64 + kv_scale, heads dp sliding (must route away from SL)
R3_SL_NEARBY = ["batch 4, ctx 50000, heads tp8, layer sliding, page 1, q_len 4, dist soft",
                "batch 48, ctx 40000, heads tp8, layer sliding, page 1, spread agentic, dist soft",
                "batch 24, ctx 60000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft",
                "batch 2, ctx 120000, heads tp8, layer sliding, page 64, dist soft, kv_scale 0.015625",
                "batch 3, ctx 70000, heads dp, layer sliding, page 1, dist soft"]


def _lead() -> str:
    """The file to verify for submission: the repo-relative path in candidates/attention_decode/LEAD.txt if that
    file exists (a file, not an env var: run_all runs inside the container), else 05_r2d_frozen, else 10_r2c_frozen."""
    f = REPO / CD / "LEAD.txt"
    if f.exists():
        p = f.read_text().strip()
        if p and (REPO / p).exists():
            return p
    if (REPO / R3V2).exists():  # round 3: SL frozen v2 is the lead (Saturday's nearby + duels run on it first)
        return R3V2
    return F2 if (REPO / F2).exists() else R2C


LEAD = _lead()

SAT = ("saturday",)  # 2026-10-24 refresh: "60"/"120" removed (superseded by next_session.py)
SUN = ("sunday",)
BOTH = ("saturday", "sunday")  # calibration: every rental session needs its own
RENTAL = ("gpu", "h200", "sglang")  # sglang = judge image: FA3 is there (hyb / h128 routes need it)
NCU = ("gpu", "h200", "ncu")



def _replica_argv(name: str, cand: str, argv: list, **kw) -> dict:
    """replica() with an argv list (ad-hoc --shape values contain spaces and commas)."""
    return shell(T, name, ["{py}", "{h200}/judge_replica.py", cand, "--problem", T, "--out", "{out}"] + argv, **kw)


ROUND3_SAT = [
    # (1) submit-lead robustness: the 8 nearby shapes + 5 SL-specific sliding shapes, paired with SGLang (FA3)
    _replica_argv("sat_nearby_r3_frozen", R3V2,
                  ["--nearby-only", "--no-tests", "--max-reps", "20", "--check", "ends"]
                  + [x for sh in R3_SL_NEARBY for x in ("--shape", sh)] + ["--label", "sat_nearby_r3_frozen"],
                  phase="P2", priority=12, est_s=230, timeout_s=600, needs=RENTAL, plans=SAT,
                  decides="SUBMIT FILE ROBUSTNESS of the round-3 lead 10_r3_v2_frozen (SL sliding kernel; check "
                          "916f5b4e pending, TUNE twin 1.718x): the 8 nearby shapes (full-layer ones run r2a_frozen's "
                          "code) + 5 SL-specific sliding shapes (q_len 4, decode B48, verify B24 -> r2a route, page 64 + "
                          "kv_scale 1/64, heads dp), paired with SGLang, 20 reps, both ends checked. RULE: a failed "
                          "check -> no r3 submit until fixed (the shape names the SL gate: L, batch, page, scale, "
                          "heads); any shape < 1.00x SGLang -> tighten SL's routing guard for that class to the r2a "
                          "route before the submit (one local gate + one okc check); every shape >= 1.00x and "
                          "916f5b4e >= ~1.70x -> 10_r3_v2_frozen is submit-safe off the scored shapes"),
    # (2) H200-only unknown: two-wave B32 fix (13_: d32 m3) and cluster of 6 (14_: v32 n6). 14_ contains 13_'s d32
    # change, so ONE paired duel on shapes 4 (d32 s) and 10 (v32 s) answers both; every other shape is identical code.
    replica(T, "sat_r3n6_vs_r3v2", R3N6, f"--vs {R3V2} --shapes 4,10 --check all --label sat_r3n6_vs_r3v2",
            phase="P2", priority=19, est_s=150, needs=RENTAL, plans=SAT,
            decides="13_/14_ vs 10_ (never ran on an H200): 14_r3_v2n6 = 13_'s d32 sl/n8/m3 (80-reg cap -> all 32 "
                    "clusters of 8 co-resident, no second wave) + v32 sl/n6 (cluster of 6) instead of hyb; paired on "
                    "shape 4 (d32 sliding = 13_'s change) and 10 (v32 sliding = 14_'s extra change), 14_'s 16 tests "
                    "first (MINB template + non-power-of-two cluster on sm_90a). RULE (round-3 notes): tests 16/16 "
                    "and every rep passing; shape 4 paired_ratio >= 1.02 -> 13_ replaces 10_ as the next attention "
                    "check; shape 4 AND shape 10 >= 1.02 -> 14_ instead; any shape < 0.98 or a failed test -> stay "
                    "on 10_. Expected: d32 s ~16 -> ~10 us judge (+~1 % geo) if the two-wave diagnosis holds, v32 s "
                    "hyb 30 -> SL ~22-25 us (+~0.5 %). Any replacement needs one okc check of the exact file"),
    replica(T, "sat_r3w16_vs_r3v2", R3W16, f"--vs {R3V2} --shapes 6,8,10 --no-tests --check all "
            "--label sat_r3w16_vs_r3v2", phase="P2", priority=45, est_s=120, needs=RENTAL, plans=SAT,
            decides="11_r3_v2w16 (16-warp verify: v1 n16/w16, v16 n8/w16, v32 n4/w16 SL instead of hyb) vs 10_, "
                    "paired on the verify sliding shapes 6/8/10. RULE (round-3 notes): 11_'s changes adopted only "
                    "if EACH of shapes 6, 8, 10 wins by > 2 % (paired_ratio > 1.02); shape 10 alone > 2 % while 14_ "
                    "also won shape 10 -> keep the faster of n6 / n4w16 for v32 in the next freeze"),
    # (3) research Test 1: SL sweep + phase profile on the H200 (TUNE_SL at import, ~150 s + LAB 60 s)
    replica(T, "lab.sat_r3b_tune", R3LAB, "--no-tests --no-baseline --shapes 0 --max-reps 10 --check ends "
            "--label r3b_tune_lab", phase="P2", priority=46, est_s=330, timeout_s=900, needs=RENTAL, plans=SAT,
            decides="LAB (research hypothesis H1 / Test 1): the latest SL source with its in-import sweep (NS 4/6/7/8/"
                    "16, w16, m3) A/B'd against r2a_frozen per sliding shape ([tune-sl] lines), co-resident clusters "
                    "per config ([sl-occ]), per-phase %globaltimer profile (LAB slprof: seq, kvissue, newkv, qnorm, "
                    "kvland, tiles, part, cbar1, merge, store) and a [sl-table] to freeze (freeze_r3.py <log> out.py "
                    "--sl-maxb '1:1 << 30,8:16'). RULES: research Test 1 confirms if the cold-graph SL times reach "
                    "SD <= 8/11/14 and SV <= 10/14/17 us (B1/16/32); a frozen table that beats 10_'s by > 2 % on a "
                    "shape (same-run A/B) -> refreeze + one okc check; tiles short but merge/cbar1 dominant -> next "
                    "SL work = DSMEM merge (st.async + mbarrier), not tile tuning; [sl-occ] < 32 clusters at the "
                    "B32 config -> 13_'s m3 / 14_'s n6 direction"),
    # (4) profile of the new kernel itself (attention note item 3)
    ncu(T, "sat_r3_sv1_sl", R3V2, index=6, kernel="sl_kernel", count=1, full_count=1, set_="both",
        priority=26, est_s=150, needs=NCU, plans=SAT,
        decides="SL verify kernel (sl_kernel<true,8,0>) at v1 sliding (weight 46, 0.57 % geo per us): issue / "
                "tensor / F2FP vs barrier / long_scoreboard. RULE (round-3 notes): tensor + F2FP (e4m3 -> f16 "
                "conversion) issue dominant -> convert each K/V tile to f16 once per CTA and read it with "
                "ldmatrix(.trans) (4 warps per kv head now convert the same bytes); cluster barrier "
                "(MEMBAR.ALL.GPU on arrive.release) visible -> push partials with st.async + mbarrier; "
                "no_instruction >= 10 % -> trim the verify SASS (34 KB)"),
]

EXPERIMENTS = ROUND3_SAT + [
    # ------------------------------------------------------------------ SATURDAY calibration block (~3 min; Sunday too)
    calib(T, INC, PROF_C1F, name="c1_frozen", priority=14, plans=BOTH,
          decides="rental-vs-judge bias per shape for attention (2 judge runs of this file: 9b50b8b9 1.473, 98d1f966 "
                  "1.473); fills the SGLang (FA3) cache for every later --no-baseline run. Rule: if the median |dt| "
                  "of OUR times vs the judge is > 3 %, read every attention number below as relative only"),

    # the submit candidate against its own judge profile (8eb3f803): bias of the r2a kernels + the submit file's
    # first all-12-shape H200 run; SGLang (FA3) cache for later --no-baseline runs. Reading aid on Saturday.
    replica(T, "calib.r2a_frozen", R2A, f"--no-tests --compare {PROF_R2A} --label r2a_frozen", phase="P1",
            priority=13, est_s=180, needs=RENTAL, plans=SAT,
            decides="rental-vs-judge bias per shape on the attention SUBMIT file (r2a_frozen, judge 1.562x, check "
                    "8eb3f803). Rule: median |dt| of OUR times vs the judge > 3 % -> read every attention number "
                    "as relative only; a shape > 5 % slower than its judge time -> look at it before the final"),
    # ------------------------------------------------------------------ SATURDAY test block (~8.5 min)
    # final-review robustness of the file about to be submitted (paired with SGLang FA3; 20 of the judge's 60 reps)
    replica(T, "sat_nearby_r2a_frozen", R2A, "--nearby-only --no-tests --max-reps 20 --check ends "
            "--label sat_nearby_r2a_frozen", phase="P2", priority=18, est_s=170, needs=RENTAL, plans=SAT,
            decides="SUBMIT FILE ROBUSTNESS: r2a_frozen (the attention submit candidate) on the 8 nearby shapes "
                    "(batch 2-48, ctx 30-120K, q_len 1/4/8, page 1/16/64, kv_scale 1/64, heads dp), paired with "
                    "SGLang, every shape checked at both ends. RULE: a failed check -> stop the submission, debug "
                    "that shape class first; any nearby shape < 1.00x SGLang -> route that shape class to FA3 hyb "
                    "(or the default plan) before the final; geo-mean < 1.3x -> review the table's gating "
                    "(context-span / page guards) Sunday"),
    # S1: the submit decision. Paired (same process, swapped order), the lead's 16 tests, every rep checked.
    replica(T, "sat_lead_vs_r2a_frozen", LEAD, f"--vs {R2A} --check all --label sat_lead_vs_r2a_frozen",
            phase="P2", priority=20, est_s=300, needs=RENTAL, plans=SAT,  # 240 -> 300: two cold C1 builds
            decides="(round 3: LEAD = round3/10_r3_v2_frozen, so this is r3 vs r2a_frozen on all 12 shapes with "
                    "r3's 16 tests: a paired stand-in for check 916f5b4e if that never returns; tail item) "
                    "(behind the 40-min cut since the plan refresh: the judged r2c family is within +-0.4 % of "
                    "r2a_frozen) SUBMIT FILE. Adopt the lead (05_r2d_frozen if built, else 10_r2c_frozen) as the next attention "
                    "submission if its tests are 16/16, every rep passes its check, the paired load-weighted "
                    "speedup vs 20_r2a_frozen (point estimate; the replica's CI has the judge's +-1.5 % floor) is "
                    ">= 1.005 and no load is below 0.98; within +-0.5 %: prefer 20_r2a_frozen if check 8eb3f803 "
                    "passed (judge-verified bytes), else the lead; < 0.995 or a failed test -> 20_r2a_frozen"),
    # S2: two table refinements on the same r2c kernels (C1 build cached by S1). Shape 0 is a null control
    # (identical config in both files: K1, RoPE mode 2).
    replica(T, "sat_mix_vs_r2c_frozen", MIX, f"--vs {R2C} --shapes 0,4,6,10 --no-tests --check all "
            "--label sat_mix_vs_r2c_frozen", phase="P2", priority=22, est_s=75, needs=RENTAL, plans=SAT,
            decides="(OBSOLETE since round 3: r2c refreeze; tail only) "
                    "REFREEZE. Per shape 4 (d32 sliding: c256+rr2 vs c384+rr1), 6 (v1 sliding decv: rr2 vs rr1), "
                    "10 (v32 sliding hyb: rr2 vs rr1): put the mix entry into the next freeze (freeze2 --override / "
                    "--rr) if its per-shape paired ratio (shapes_detail[].paired_ratio, median of 60 swapped-order "
                    "pairs) is >= 1.015, else keep check C's entry. Shape 0 (identical config) is the noise floor "
                    "(H200 events tick 32 ns; the 5070 Ti's ~1 us tick gave 0.96-1.05 locally): if it reads outside "
                    "1.00 +- 0.01 on the H200, require >= 1.03"),
    # N1/N2: the two shapes worth the most per us, on the kernels the lead actually runs there.
    ncu(T, "sat_sv1_decv", R2C, index=6, kernel="dec_kernel", count=1, full_count=1, set_="both",
        priority=20, est_s=150, needs=NCU, plans=SAT,  # 120 -> 150: S1 no longer builds R2C's C1 first
        decides="(OBSOLETE since round 3: SL replaced the r2c sliding kernels; tail only) "
                "SUNDAY CODE for the 46x sliding shapes: if no_instruction is >= 15 % of the stall cycles of the "
                "decv dec_kernel (SASS ~100 KB vs cold icache) -> build the compact sliding kernel (SASS diet, "
                "needs_code); if long_scoreboard / barrier dominate -> work the split-merge latency chain instead "
                "(fewer split levels, DSMEM cluster combine)"),
    ncu(T, "sat_sd1_k1", R2C, index=0, kernel="_k1", count=1, full_count=0, set_="fast",
        priority=24, est_s=70, needs=NCU, plans=SAT,
        decides="(OBSOLETE since round 3: SL replaced the r2c sliding kernels; tail only) "
                "same decision for d1 sliding (K1, 1 % geo-mean per us): no_instruction share and SASS size of _k1 "
                "-> replace K1 at batch-1 sliding with a compact CUDA kernel (needs_code) only if fetch-bound"),

    # ------------------------------------------------------------------ SUNDAY (1-2 h rental, refined by Saturday)
    tournament(T, name="sun_tournament", candidates=[f"{CD}/[03]*_*.py", f"{R3D}/1[0-9]_*.py"], incumbent=INC,
               compare=PROF_C1F,
               args="--no-baseline --check ends", duel=False, priority=30, needs=RENTAL, plans=SUN,
               decides="absolute speedup (cached SGLang, bias from calib) of the frozen leads 05_r2d / 30_* (if built) "
                       "and round 3 (10_r2c / 20_r2a dropped: r2c obsolete, r2a judged) (round3/10_-14_; --skip the ones Saturday's duels "
                       "already decided): the file to submit is the best one whose tests pass, if it "
                       "beats the best judge-verified file by >= 0.5 % (paired confirmation: sun_lead_vs_r2a_frozen)"),
    replica(T, "sun_nearby_lead", LEAD, "--nearby-only --no-tests --label sun_nearby_lead", phase="P2",
            priority=34, est_s=200, needs=RENTAL, plans=SUN,
            decides="final-review robustness of the submit lead (nearby batches, contexts, page 16/64, kv_scale, "
                    "q_len 4, ctx 1): any nearby shape below 1.00x SGLang -> route that shape class to FA3 hyb "
                    "before the final submission; nearby geo-mean < 1.3x -> look at the heuristics"),
    replica(T, "sun_lead_vs_r2a_frozen", LEAD, f"--vs {R2A} --check all --label sun_lead_vs_r2a_frozen",
            phase="P2", priority=28, est_s=240, needs=RENTAL, plans=SUN,
            decides="Sunday's submit gate for a NEW lead (05_r2d_frozen or the refreeze named in LEAD.txt), same "
                    "rule as Saturday's S1; skip it (--skip) when LEAD is the file Saturday's S1 already ran"),
    ncu(T, "sun_v32_full_h128", LEAD, index=11, kernel="enable_sm90_or_later", count=1, full_count=1, set_="both",
        priority=30, est_s=180, needs=NCU, plans=SUN,
        decides="custom WGMMA verify kernel (needs_code, the biggest open lever: v16/v32 loads 1.27/1.31x): FA3 "
                "h128 runs at ~2.2 TB/s vs the 3.7 TB/s 128-B gather ceiling; if long_scoreboard dominates and "
                "the tensor pipe is < 30 % busy, a deeper cp.async ring (C1's) with wgmma should reach ~3.2 TB/s "
                "(v32 full 296 -> ~200 us) -> build it; if gmma / barrier stalls dominate, the gain is smaller"),
    ncu(T, "sun_sd32_dec", R2C, index=4, kernel="dec_kernel", count=1, full_count=1, set_="both",
        priority=36, est_s=120, needs=NCU, plans=SUN,
        decides="why r2b/r2c's dec_kernel is ~1.2 us slower than r2a's at d32 sliding (judge 18.6 vs 17.4 us): "
                "registers / occupancy after the cp.async-before-prologue change; if occupancy dropped, gate that "
                "change to full layers (needs_code, small)"),
    ncu(T, "sun_sd32_dec_r2a", R2A, index=4, kernel="dec_kernel", count=1, full_count=0, set_="fast",
        priority=37, est_s=70, needs=NCU, plans=SUN,
        decides="the r2a side of the d32-sliding comparison above (same metrics, r2a kernels)"),
    nsys(T, "sun_sv16_hyb_chain", LEAD, index=8, priority=40, est_s=120, needs=("gpu", "h200", "nsys"),
         plans=SUN,
         decides="v16 sliding runs pre + prepare + FA3 + combine + post (5 launches, ~24 us): gaps between them; "
                 "if gaps sum to > 3 us -> PDL / fuse the pre-kernel into FA3's prepare slot (needs_code)"),
    replica(T, "sun_lead_cold_compile", LEAD, "--no-tests --shapes 0 --cold-cache --label sun_lead_cold_compile",
            phase="P2", priority=70, est_s=150, needs=RENTAL, plans=SUN,
            decides="judge-like cold import time of the lead (C1 build 35-48 s on the judge + Triton JIT): must "
                    "stay far below the 10-minute run limit; > 120 s -> trim kernel instantiations"),
    ncu(T, "sun_sglang_v32_full", "baseline.py", index=11, kernel="enable_sm90_or_later", count=1, full_count=1,
        set_="both", priority=46, est_s=180, needs=("gpu", "h200", "ncu", "sglang"), plans=SUN,
        decides="SGLang's FA3 64-dim call on v32 full for comparison with sun_v32_full_h128 (64-B vs 128-B "
                "gathers: DRAM TB/s, stalls)"),
]

# Sunday items that need code first (listed here and in h200/notes/attention_decode.md; NOT experiments yet):
SUNDAY_NEEDS_CODE = [
    "wgmma_verify: native warp-specialised verify kernel for full B16/B32 (M=64 per kv head, 2 consumer warpgroups "
    "+ 1 producer WG feeding C1's 128-B cp.async ring, FP8 QK wgmma on K-major K, PV f16 wgmma with V converted in "
    "smem); lab first: a full submission-format file _lab_wgmma_verify.py (first line '# okc: problem=...', so "
    "preflight / judge_replica / ncu.sh can drive it) routing full verify B>=8 to the new kernel; nvcc -arch=sm_90a. "
    "Adopt for fv16/fv32 if <= 0.85x of FA3-h128 and tests pass (+4-8 % geo-mean)",
    "compact_sliding: SASS diet for the sliding B1 kernels (dec_kernel instantiation without the full-layer / VER "
    "branches, smaller unroll; or a compact CUDA replacement for K1 at d1 sliding) if Saturday's ncu shows "
    "no_instruction >= 15 %",
    "cluster_combine: DSMEM cluster split-merge for sliding / batch-1 (replaces atomics + second-level merge; lab "
    "profile shows ~2-5 us between the last atomic and the merged output at sB1L1)",
    "refreeze 30_r2c_frozen_v2: freeze2.py with Saturday S2's per-shape winners (--override sB32L1=..., --rr ...); "
    "only a freeze, no kernel change: build with _build_f2.sh-style local checks",
]
