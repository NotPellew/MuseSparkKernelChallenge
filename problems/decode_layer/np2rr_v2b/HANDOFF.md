# np2rr v2b + Problem-4 fix on the decode freeze base (gld_hw2) — HANDOFF

Owner: Opus sub-agent (orchestrator task 2026-10-29). Git read-only, no okc, <= 3 parallel compiles. Do NOT touch
_boundary1 / _boundary2 (Grok's glue lane). Gate to build: ESTIMATED ~+1.3 % decode (np2rr_p4/HANDOFF.md §4).

## CHECKPOINT (05:27 UTC 10-29, before the PC restart; make_v2b.py md5 412b05ee) — exact resume state
Files (all in problems/decode_layer/np2rr_v2b/):
- `make_v2b.py` (generator) -> `cand_v2b.py` **md5 386f1532918733f9b143f12e95071705** (787,895 B). Base
  gemm_largeT/cand_gld_hw2.py md5 408fee1e (checked). np2rr v1 + v2a are applied by exec'ing rebase/make_np2rr.py's
  own edit list against gld_hw2 (single source of truth), then the v2b edits:
  - B1 router stages FIRST in the fused sk2f launch: logical stage order (4 router stages, then 16 pooler) in the
    producer, the PDL prologue (P <= 4 router stages pre-wait) and the escape warps (turns by pooler index).
  - B2 router k-warp reduction through a static 4 KB buffer (np_redr; the ring is busy then); no cbar wait needed.
  - B3 2 routing warps (warps NW+1+NESC..), fused 8 / 16-token instances only (MT == 1): bar.sync 2 on the consumers'
    bar.arrive 2 (np_rtop verdict), then np_rr_route_warp (np_rr_topk's exact selection; bias once, next token's
    logits prefetched). 32-token fused instance (MT == 2; never on the rr path, T <= 16): no extra warps (its regs were
    full: spill 16/28 in the first build), consumers route as v1 / v2a if ever asked.
  - P4 MoE rstd loop: FAST1 warp excluded, all of a warp's tokens' loads issued before reducing (same order: bitwise).
  - extension names np2rrb_ (bf16_proj, MoE); attention unchanged.
- Local MEASURED gates done:
  - preflight vs gld_hw2 (judge nvcc 13.0): **VERDICT PASS**, no spills. Fused MT=1 instances 416 -> 480 threads,
    regs 84–90, war 0 (base 0), arrives 17 (= base); MT=2 instance unchanged shape (384 thr, 124–134 regs, war 0).
    MoE tiny / tiny2 / mid regs 145 / 145 / 152 (base 149 / 149 / 153), war 9 (unchanged vs base), no spill.
  - KernelLab sk2 cross-block WAR analyzer (dev/research/sk2_xblock_war_2026-10-28.py) on the dumped SASS
    (~/glt_tmp/sass_v2b): cand 36 functions, 390 arrives, 92 fence-protected pairs (L1), **0 unprotected (L2)**;
    base 83 / 0. The four load-bearing sk2 fences untouched.
- NOT done yet: localwarm (judge-image build + push), local correctness, prepare RR check result, any box job, KB row.

## NEXT STEP (resume here)
1. `bash dev/tools/localwarm.sh problems/decode_layer/rebase/lab/warm_build.py problems/decode_layer/np2rr_v2b/cand_v2b.py`
   (judge-image build of bfp + MoE np2rrb_; box is in batch mode, so local build only, ship via an ext_cache dir if
   the box is not RUNNING, as np2rr_p4 did).
2. Local: python import + the RR check cannot run on sm_120 (sm_90a kernels); rely on the box gate.
3. Box lines to the END of h200/next_window/queue.txt (tell the orchestrator; KernelLab gets the batch list first):
   a. smoke + gate (rebase/gate_vj.py on cand_v2b; watch the "[np2rr] RR on ... worst rel" prepare line and ids exact),
   b. spans vs gld_hw2 at T 1/8/16/32 sliding + full (fusion_driver nsys, same session; gemm_largeT/spans_multi.sh
      style with base = cand_gld_hw2.py),
   c. 6-block A/B + A/A (rebase/lab/ab_block.py + merge_ab.py, order-alternating, abstat v2.1) vs gld_hw2.
4. KB row in dev/kb/decode_layer.md (D-RF-NP2RR2B) once measured.

## 06:06 UTC 10-29 — resumed after the restart; built and queued
- Regeneration byte-exact after restart (make_v2b.py 412b05ee -> cand_v2b.py 386f1532).
- localwarm (judge image, local only: box STOPPED): cand_v2b WARM BUILD OK in 109 s (bf16_proj np2rrb_ + 4 MoE np2rrb_).
- A/A copy `v_aa_gldhw2.py` md5 c3a790d4 = gld_hw2 with extension names aahw2_ only (attention, MoE, bf16_proj, G1
  cuBLASLt); WARM BUILD OK in 129 s.
- Builds staged in `ext_cache/` (11 dirs, 86 MB, cp -a, .gitignore'd); `v2b_jobs.sh` installs them if missing.
- Queued at the END of h200/next_window/queue.txt (batch 2): `opus-v2b-gate` (20m), `opus-v2b-spans` (25m: nsys
  gld_hw2 / v2b / gld_hw2, all 12 scored shapes incl. T 1/8/16/32 sliding + full), `opus-v2b-ab` (30m: 6 blocks, A/B
  vs gld_hw2 + A/A v_aa_gldhw2, order-alternating, abstat v2.1). Results: rebase/lab/results/fusion/v2b_*,
  np2rr_v2b/results/ab/.

## 06:33 UTC 10-29 — batch-2 results (MEASURED) and follow-ups
- 0560 gate cand_v2b: GATE ALL OK (tests, scored, nearby, extra; eager + graph).
- 0561 spans (gld_hw2 / v2b / gld_hw2, one session): RR on at T <= 16 (route column 0). Span deltas vs base:
  d1 sliding -3.1, d1 full -2.55, v1 (T8) sliding -0.25, full -1.1, **d16 sliding +4.8, d16 full +4.3**; T >= 32 same.
  pr (sk2f) +1.5 / +1.9 (T1), +2.8 / +2.5 (T8), **+9.3 / +8.9 (T16)**; MoE -0.4 / +0.6 / +0.3–0.6 (**P4 fix works**: v2a
  was +1.7 / +3.6); _route_split -3.6…-4.3 gone.
- 0562 A/B (6 blocks + A/A, fixed harness, abstat v2.1): aggregate NOISE, paired A/A-corrected 0.9997 [0.9956, 1.0039];
  REAL WIN d1 sliding 0.9686, d1 full 0.9687, v1 full 0.9887; NOISE v1 sliding; **REAL LOSS d16 sliding 1.0370, d16
  full 1.0241**; all T >= 32 NOISE. v2b NOT promotable (REAL LOSS shapes).
- Diagnosis: at T16 the 2 routing warps carry 8 tokens each and outlast the pooler stream (sk2f +9 us).
- Follow-ups (make_v2b.py <variant>; cand_v2b still byte-exact 386f1532):
  - `cand_v2b8.py` f28a4f22 = v2b with RR only at T <= 8 (NP_RR_MAXT = 8; T 9..16 keep _route_split); same CUDA as v2b
    (preflight PASS, device code identical). ESTIMATED from 0562's per-shape wins: ~+0.5–0.6 % decode, no loss shape.
  - `cand_v2bw4.py` 7e60888d = v2b with 4 routing warps (NP_RRW 4; 8 warps spilled 16/32 + 20/68 in the 16-token
    instance at the 96-reg cap): preflight PASS (fused 8 / 16-token instances 544 threads, 84 / 90 regs, no spill, war 0);
    sk2 WAR analyzer 0 unprotected (92 protected); localwarm pushed to the box cache (+ ext_cache).
- Queued at the END of next_window/queue.txt: `opus-v2b-spans2` (25m: gld_hw2 / v2b8 / v2bw4 / gld_hw2) and
  `opus-v2b-ab2` (40m: 6 blocks, shared A/A, both arms vs gld_hw2).

## 06:47 UTC 10-29 — batch-3 results (MEASURED): PROMOTE cand_v2bw4.py 7e60888d
- 0565 spans2 (gld_hw2 / v2b8 / v2bw4 / gld_hw2, one session; base = runs 1 / 4), span us:
  d1s 83.1/83.1 -> v2b8 79.3, w4 79.7; d1f 87.9/88.1 -> 85.2, 85.2; d16s 137.8/138.3 -> 139.4, 136.9;
  d16f 227.2/226.8 -> 227.8, 225.8; v1s 104.6/103.8 -> 103.8, 102.9; v1f 105.5/105.1 -> 104.5, 103.2.
  w4 pr at T16 19.5 / 18.9 vs 16.3 (2-warp v2b +9). v2b8 d16 pr 18.0 vs 16.2 even with RR off (router-first order cost).
- 0566 ab2 (6 blocks, shared A/A v_aa_gldhw2, order-alternating, abstat v2.1, Holm over 12 shapes):
  - **v2bw4: VERDICT REAL WIN**, paired A/A-corrected 0.9918 [0.9875, 0.9961] p=0.0047. REAL WIN d1 full 0.9689,
    d1 full q8 0.9798, d1 sliding 0.9692, d1 sliding q8 0.9893; d16 sliding 0.9946 (p=0.063, NOISE); **no REAL LOSS**;
    all T >= 16 NOISE within ±0.2 % except d16 sliding.
  - v2b8: NOISE, paired 0.9959 [0.9913, 1.0004]; REAL LOSS d16 full 1.0065, d16 sliding 1.0107 (router-first order
    cost with RR off). Not promotable.
- Results: np2rr_v2b/results/ab2/{v2bw4,v2b8}.json + .verdict.json (fetched).
- Promotion: cand_v2bw4.py md5 7e60888d543edc5393147394516746db (base gld_hw2 408fee1e). Next (orchestrator): DeepSeek
  + 2 different-vendor reviews, then okc check of this md5 beside a same-day gld_hw2 baseline check (gain ~0.8 % vs
  judge decode noise ±0.4 %).

## 07:34 UTC 10-29 — promotion gate 0567 (MEASURED, partial: box preempted 07:32)
- cand_v2bw4.py 7e60888d: gate_vj GATE ALL OK (tests, scored, nearby, extra; eager + graph; guards OK).
  soak_vj 300 reps x 15 shapes + interleaved: SOAK ALL OK (0 fails; id flips only on near-tie shapes, all ref-checked
  PASS). soak_change 150 reps x 14 shapes: CHANGE SOAK ALL OK.
- Sanitizer part VOID: kns=sk2f matches no device kernel (the kernel is sk2_kernel; sk2f is the host launcher), and the
  full local_check prepare under compute-sanitizer did not finish in 900 s (rc 124, 0 cases) even uninstrumented.
  Fix: mode sanw4 = nsys launch census (cases only, cudaProfilerApi range) + synccheck / memcheck kns=sk2_kernel and
  kns=moe_fused through san_w4.py (prepare minus warm-up / attention self-test / v18 / gld prep), 360 s caps.
  Queued as opus-v2bw4-san3 (0569 holds the old script: cancel it).
- KernelLab ask 2 (SASS, local judge nvcc 13.0): every moe_fused instance (4 builds x 2) has ONE ACQBULK
  (griddepcontrol.wait) at /*0030*/, unpredicated, before any branch; only LDC c[0x28], S2R TID, ULDC.64 c[0x208]
  precede it. No global load can be above the wait (M-K3BUG class excluded). Source l.8443.
- 0568 (A/B vs board np2b) not run yet (queued behind the preemption).

## 07:47 UTC 10-29 — 0568 A/B vs the BOARD file + 0570 san3 (MEASURED): both pass
- 0568 v2bw4 7e60888d vs cand_vj_np2b.py 37a33891 (board, e617b3e2), A/A v_aa_np2b.py, warm + 6 blocks order-alternating,
  abstat v2.1: **VERDICT REAL WIN, paired A/A-corrected 0.9887 [0.9868, 0.9905] p=1.8e-05** (gain 1.13 %, CI 0.95–1.32 %;
  A/A band ±0.31 %). Per shape (Holm): REAL WIN on 10/12 — d1 full 0.9678, d1 sliding 0.9721, v1 full 0.9806, v1
  sliding 0.9889, d16 full 0.9956, d16 sliding 0.9961, v16 full 0.9900, v16 sliding 0.9873, v32 full 0.9936, v32
  sliding 0.9901; NOISE d32 full 1.0012, d32 sliding 0.9989; no REAL LOSS. Results np2rr_v2b/results/ab_np2b/
  (+ copy h200/results/v2bw4_ab_np2b/ on the box).
- 0570 san3 (light driver san_w4.py, eager cases T 1/8/8/12/16/16, every case PASS with rr=True):
  - census (nsys, cases only): sk2_kernel block 544 grid 128 x6 = the fused instance with the 4 routing warps, once per
    case; **0 _route_split launches**; moe_fused x6 (block 288, grid 132).
  - synccheck sk2_kernel 0 errors; synccheck moe_fused 0 errors.
  - memcheck sk2_kernel / moe_fused: 0 device errors; 1 host API error each = CUDA_ERROR_INVALID_VALUE on
    cuFuncSetAttribute inside Triton's loadBinary for _gemm_splitk (dense(), l.13095) — pre-existing: the same line is in
    the board file np2b and the same report is in 10-27 memchecks (jobs 0062/0063/0068/0082). Not a changed kernel.
- Logs fetched: h200/results/v2bw4_gate/ (gate, soak, soak_change, census, san2_*; san_* = the void 0567 runs).
