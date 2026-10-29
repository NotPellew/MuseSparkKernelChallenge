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
