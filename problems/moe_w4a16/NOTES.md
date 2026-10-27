**HANDOFF round 14 (r21 fsk; Opus small-batch agent, 10-27 ~19:10-21:00 UTC). Design: DESIGN_r21.md. Files in r21/.
OUTCOME: fsk STOPPED by its pre-registered rule after 2 judge labs (aa9d638b, f0f80812). Kept findings: TMA bulk beats LDG
by 10-15% on the judge (feed lesson below); fsk's main kernel alone beats the board's whole path by 2.5-4.8 us at
bs1-32, but the cross-CTA combine costs >= 6 us on the judge. Details below; running context in r21/HANDOFF.md.**
- **fsk** = fused split-K column-strip engine for bs <= 64:
  - one persistent CTA/SM, 16 mma.sync consumer warps + 1 TMA producer, 36,864-B stages;
  - each CTA streams one contiguous, balanced range of the touched experts' inter columns;
  - phase A: W13 gate/up over all K, x fragments in registers, fixed-order in-CTA k-reduction + SwiGLU, inter in smem;
  - phase B: W2 columns -> a partial y per segment;
  - no cross-CTA dependency in the main kernel; deterministic fsk_sum (slot runs in CTA order) + fsk_fin (norm +
    combine) on PDL.
  - Weights: FA / FB, lossless permutations of the board's L13 copies (+1.8 GB).
  - NT = 8 tokens per (virtual) expert: hot experts split into virtual experts. Skew is its known weakness: locally
    bs32 skewed +205%, bs16s +82%. Normal routing costs +3.1% decode work at bs16 and +9.3% at bs32.
- Local gate (sm_120 twin S2 D2 SEGG8 MAXSEG40, i.e. same code, smaller constants): r21/t_fsk.py ALL OK.
  - bs 1-48 normal + skewed x 3 seeds: worst 2.7e-3 vs the fp32 reference, 7.4e-4 vs r19.
  - graph replays bitwise = eager at bs 1-33.
  - sm_90 build: 96 regs (17 warps cap one SMSP at 96), a few L1-hit spill reloads per row block, hot loop clean.
- Local timings (5070 Ti, DRAM-bound at 0.8 TB/s, not evidence): F +9-14% vs B at bs1 / 8. Every stream probe sits at
  the same 0.79-0.83 TB/s locally.
- **New evidence (dev/kl_probe/moe_feed_2026-10-27.md, checked against its logs):**
  - on judge nodes an LDG flat read of the touched experts ran 3.5-3.7 TB/s (r16-era LABSTREAM);
  - the board's weight-only probe was 3.57;
  - but r20b on a judge node read a contiguous 512 MB at 4.31-4.37 (ldg) / 4.38-4.41 (TMA >= 8 KB ops).
  - So whether fsk's big-TMA feed beats ~3.6 on the touched experts decides bs >= 16. Lab r21b measures exactly that
    first.
- **Lab r21b = r21/cand_r21b_lab.py (md5 77b92636; r20_fc + fsk_post + r21a_post + r21b_post; check only).**
  - Timed = r20_fc minus wsk / mkw, for the prepare budget; bs <= 90 is unchanged.
  - [smb] stream probes on the touched experts' FA+FB bytes (T37c / T64c / T37i TMA, Lc / Li LDG) + 512 MB calibration.
  - Then FULL B vs F / F3 (S3 ring), MAIN Fm / F3m / Pm (loads-only fsk) at bs 16, 8, 1, 32, 16s, 12, 4, 24, 48.
  - **Hypotheses (written before the check):**
    - H1: the best TMA probe over the touched experts reaches >= 3.9 TB/s at bs16 / 32, against Lc <= 3.7. If every
      TMA probe is <= 3.7, the steady feed has no headroom on the judge and fsk can only win at bs1-8
      (ramp / tail / combine).
    - H2: the 512 MB calibration reaches >= 4.2 TB/s. If the touched-expert probes trail it by >= 0.4, the access
      pattern matters, and T37i vs T37c shows whether interleaving helps.
    - H3: Pm >= 0.9 x the best stream at bs8 / 16 / 32.
    - H4: Fm <= 1.10 x Pm at bs8 / 16.
    - H5: F beats B by >= 2% (mean and median) at bs1 and bs8; within +-3% at bs16 / 32; loses at 16s.
    - **Rule:**
      - Continue fsk (NT16, combine, freeze) only if H5 holds at bs1 or bs8 by >= 5%, or if H1 + H4 both hold.
      - Otherwise write it up, keep the engine as a component, and move to the narrower bs1-8 levers (tails / combine)
        on the board path.
- **Check r21b aa9d638b156341c2 (judge H200, 10-27 ~21:05 UTC; md5 95ac06c0 = 77b92636 + batched slot loads in
  fsk_sum).**
  - [smb] stream probes, TB/s net of the empty graph; 2 routings per size:
    | bytes | T37c TMA contig | T64c | T37i TMA interleaved | Lc LDG contig | Li LDG interleaved |
    |---|---|---|---|---|---|
    | 512 MB calibration | 4.04 | 4.05 | 4.09 | 3.61 | 3.93 |
    | bs1 (57-85 MB) | 3.44-3.57 | 3.41-3.55 | 3.64-3.78 | 3.17 | 3.36-3.43 |
    | bs8 (170-255 MB) | 3.77-3.78 | 3.72-3.79 | 3.89-3.92 | 3.39-3.45 | 3.52-3.64 |
    | bs16 (198-396 MB) | 3.70-3.90 | 3.74-3.89 | 3.84-4.00 | 3.41-3.42 | 3.57-3.62 |
    | bs32 (368-566 MB) | 3.87-4.00 | 3.84-3.97 | 3.98-4.05 | 3.47-3.55 | 3.51-3.57 |
  - FULL paired (5 routings x 3 rounds x 2 orders), B = r19 board; mean / median us:
    | size | B | F | F3 (S3) | Fm main alone (TB/s) | Pm loads-only (TB/s) |
    |---|---|---|---|---|---|
    | bs1 | 36.2 | +3.9 / +3.9 (+10.7%) | +3.2 (+8.7%) | 28.2 (2.38) | 21.6 (3.12) |
    | bs4 | 59.5 | +4.3 (+7.2%) | +3.0 (+5.1%) | 51.2 (2.97) | 44.1 (3.45) |
    | bs8 | 84.7 | +5.0 / +5.4 (+5.9%) | +3.5 (+4.1%) | 76.2 (3.24) | 67.9 (3.65) |
    | bs12 | 100.6 | +1.7 (+1.7%) | +0.6 (+0.6%) | 88.5 (3.38) | 80.2 (3.73) |
    | bs16 | 113.9 | +8.1 (+7.2%) | +6.2 (+5.4%) | 106.9 (3.30) | 96.6 (3.65) |
    | bs24 | 131.9 | +12.1 (+9.2%) | +9.3 (+7.1%) | 127.8 (3.31) | 116.1 (3.64) |
    | bs32 | 141.9 | +12.4 (+8.7%) | +10.1 (+7.1%) | 137.5 (3.23) | 125.2 (3.55) |
    | bs48 | 149.9 | +26.2 (+17.5%) | +23.3 (+15.5%) | 158.0 (2.84) | 141.1 (3.17) |
    | bs16 skewed | 65.4 | +7.8 (+11.9%) | +3.6 (+5.4%) | 60.0 | 45.4 |
  - H1 (TMA >= 3.9 at bs16 / 32): **holds**, 3.84-4.05 interleaved, against LDG 3.4-3.55. TMA beats LDG by ~10-15% on
    the touched experts.
  - H2: the calibration reached 4.05, not >= 4.2 (node-dependent; r20b had 4.4).
  - H3 (Pm >= 0.9 x stream): **holds**, 0.92-0.96.
  - H4 (Fm <= 1.10 Pm): **fails narrowly**, 1.10-1.12 at bs8 / 16 / 32 and 1.31 at bs1.
  - H5: **fails**, F is slower everywhere.
  - **Rule: NO-GO for fsk as built.**
  - Loss accounting (net = time - empty 5.6 us):
    - **combine (fsk_sum + fsk_fin, two PDL boundaries) = F_net - Fm = 6.3 (bs1), 7.9 (bs8), 9.5 (bs16), 11.2 (bs32)
      us.** The budget was ~2.
    - consumer = Fm - Pm = 6.6 (bs1), 8.3 (bs8), 10.3 (bs16), 12.3 (bs32) us.
    - The board's whole path (B_net) is 30.6 / 79.1 / 108.3 / 136.3. fsk's loads-only path (Pm, incl. routing and
      launch) is 21.6 / 67.9 / 96.6 / 125.2.
    - So a single persistent TMA kernel *can* move the bytes 9-11 us faster than the board at every size; fsk's
      consumer and combine give it all back.
- **Board-path feed lesson (judge aa9d638b, valid beyond fsk):**
  - On judge H200 nodes, 1D cp.async.bulk (TMA) of 36-64 KB contiguous ops into a 3-4 stage smem ring (1 CTA/SM, one
    issuing lane, mbarrier) streams the touched experts at **3.7-4.05 TB/s** (bs8-32) and 3.44-3.78 (bs1).
  - ld.global.nc.v4 (4 CTA/SM x 256 thr, unroll 8) gets **3.17-3.55**.
  - Block-interleaved order (block k -> CTA k mod G) adds 2-6% over contiguous-per-CTA for both.
  - A node's 512 MB calibration was TMA 4.05 / LDG 3.61; r20b's node was 4.4 / 4.35.
  - => A board / decode MoE feed moved from LDG register rings to TMA bulk stages has ~10-15% steady-state feed
    headroom, if its consumer keeps up.
  - Probe code: r21/r21b_post.py (_SMB_CUDA).
- **Check r21c f0f80812fb394fef (launched 20:29 UTC; md5 c289bdbc).**
  - Changes: per-warp arrivals on the phase-A reduction mbarriers (16 per row block, was 512); one combine kernel
    fsk_comb in place of fsk_sum + fsk_fin; entries F (S4), F3 (S3); main-alone Fm / F3m; loads-only P3m;
    no-reduction R3m.
  - Hypotheses: F3 beats B by >= 3% at bs1 and bs8; combine (F_net - Fm) <= 3.5 us; F3m / P3m <= 1.06.
  - **Stop rule (agreed with the orchestrator): F3 not >= 3% faster than B at bs1 AND bs8 -> stop fsk, write up.**
  - SASS: the consumer core is ~13-14 instr / code word, ~17.5 with ring and reduction (board ~21.6). The consumer
    loss is latency (IPC ~0.39 / SMSP under the 96-reg cap of 17 warps), not issue count.
- **Check r21c f0f80812fb394fef RESULT (judge H200, 5/5 timed = r20_fc minus wsk / mkw): STOP RULE TRIGGERED -> fsk
  stopped.** Paired FULL, mean us (B = r19 board) and main-alone / probes:
  | bs | B | F3 | F | F3m (main alone) | P3m (loads-only) | R3m (no phase-A reduction) | combine = F3_net - F3m |
  |---|---|---|---|---|---|---|---|
  | 1 | 36.1 | +11.8 (+32.8%) | +13.6 | 27.6 | 22.3 | 27.2 | 15.5 |
  | 4 | 59.5 | +12.6 (+21.3%) | +13.7 | 50.1 | 44.9 | 50.5 | 17.2 |
  | 8 | 84.3 | +13.3 (+15.7%) | +14.5 | 74.7 | 68.4 | 74.8 | 18.1 |
  | 12 | 100.3 | +8.6 (+8.5%) | +9.6 | 86.9 | 81.0 | 86.9 | 17.2 |
  | 16 | 113.9 | +13.1 (+11.5%) | +14.6 | 104.5 | 97.4 | 104.8 | 17.7 |
  | 24 | 131.4 | +14.0 (+10.7%) | +16.1 | 124.1 | 116.8 | 124.3 | 16.5 |
  | 32 | 141.4 | +17.3 (+12.2%) | +18.5 | 134.1 | 125.1 | 133.2 | 19.8 |
  - The single-kernel combine fsk_comb **regressed** to 15.5-19.8 us, against 6.3-11.2 for r21b's sum + fin. It is my
    rewrite's fault, not inherent:
    - per-pair slot-run recomputation on 8 threads (local arrays, 64-bit division);
    - __threadfence + a per-token global atomic over 16-128 CTAs;
    - the serial last-arriver.
  - Per-warp reduction arrivals did nothing: F3m 74.7 (r21b 74.6). R3m ~= F3m, so the phase-A reduction is not the
    consumer cost.
  - The consumer loss F3m - P3m = 5.3 / 6.3 / 7.1 / 9.0 us at bs1 / 8 / 16 / 32.
  - **What fsk proves:** a single persistent TMA-fed kernel's main part (F3m) beats the board's ENTIRE path at every
    size:
    | bs | F3m | B_net |
    |---|---|---|
    | 1 | 27.6 | 31.3 |
    | 8 | 74.7 | 79.5 |
    | 16 | 104.5 | 109.1 |
    | 32 | 134.1 | 136.6 |
    Its loads-only form is 9-11 us faster. But split-K over inter forces a cross-CTA y reduction, and on the judge that
    costs >= 6 us as a separate kernel (best measured: r21b's 6.3-11.2). That eats the gain.
  - The untested levers are written up in r21/HANDOFF.md:
    - NP 1, the 16-warp producer-less ring at 116 regs, built and locally green;
    - a combine fused into the main kernel's tail with cooperative in-grid waits (no kernel boundary).
- H200 requests: r21/H200_REQUESTS.md (Q1 the same lab on real sm_90, Q2 ncu incl. the K2 inter L2 hit rate).
- Scale compression (orchestrator 10-27): FA / FB keep scales as separate 256-B / 128-B blocks with one scale2x per
  chunk, so a compressed-scale index + LUT can replace that path alone if it verifies.

**FINAL HANDOFF round 13 (r20; agent 10-27 ~20:30 UTC; session ended to save Claude usage).**
**r20 state.**
- **Submit candidate = `r20/cand_r20_fc.py` (md5 06c8d8f0).** It is r19_fc (the board row) + the fused warp-specialized
  NVFP4 wgmma kernel "wsk" Fh (one persistent cooperative K1 + K2 launch: NC4 KS1 KPS4 S4 NT32) at bucket 128 (bs 91-181)
  and bucket 256 (bs 182-362). Every other size runs r19_fc unchanged.
- The review fixes are in:
  - WS_MINBS {128: 91};
  - the consumer WAR fence (WSK_PFENCE 1);
  - the cooperative launch;
  - the prepare sweep (every dispatchable size launched once before a bucket is enabled);
  - dormant-branch fences (board SASS identical to FA).
- Judge checks on the MoE (score geomean):
  - FA e197b550 2.0025x;
  - FB c66627ca 1.9775x;
  - **FC 8bac3aa1cd0a4af0 1.9754x [1.946, 2.005], 5/5**: bs128 211.6 us 2.186x, bs256 268.5 us 2.323x; the sweep ran on the
    judge (91 + 181 sizes, worst 4.0e-4 vs r19); wsk prepare 46.4 s;
  - for comparison, the scored board row r19_fc 9578a411 was 1.930x.
  - FA / FB / FC differ only by node noise; the coop A/B (940fe6ba) shows the cooperative launch is free.
- Gates (local): gate_frozen ALL_SECTIONS_OK on the fb and fc twins; t_fb / t_fc ALL OK; local soak 0 / 2,000 bitwise at
  every scored + nearby + skewed shape. Earlier on the H200: memcheck / synccheck 0 errors (jobs 0077-0079).
**Submit path (coordinator-owned; never submit from an agent):**
1. FC exact check 8bac3aa1: done, see above;
2. Kimi + Grok fc-delta reviews (running at handoff);
3. **the H200 soak = the submit gate** (item S below);
4. the coordinator asks Yannic.
**H200 items** (commands in "Next H200 session" below):
- **S (gate):** `r20/rev/soak_graph.py r20/cand_r20_fc.py`. 4,000 queued replays per scored shape, sync every 20, bitwise;
  plus a SOAK_FLUSH=3 pass and nearby / skewed sizes. Use fc's file, not fb's.
- **L (upstream note only):** the fence half of the cost. Rebuild the lab on fc (`cat r20/cand_r20_fc.py r20/fbl_post.py >
  r20/cand_r20fb_lab.py`); C11 vs C01 is the fence cost. The coop half is settled at 0.
**Decode port:** the "r20 -> decode port" note below (port FC; ws_min {128: 91}; copy `_WSK_CUDA` verbatim = module hash
of the audited build; replace mkw256 instead of stacking it; keep the self-tests + the sweep; add the two dormant fences to
the layer's `_ms_CUDA_SRC` at D:1648 / D:1661).
**Dead ends (do not retry):**
- an NVFP4 dequant below 9 integer ops per word: exhaustive search over shift / rotate / byte-permute layouts, 0 found;
- r20 wsk at small batch (bs 8-64): r20e lab, no variant wins, best near-misses are ties at bs12 / 48 / 64. Closing the gap
  needs a redesign: task granularity vs x traffic at small N, e.g. a deterministic cross-CTA split-K;
- NT64 at the scored buckets: loses at 128 / 181 / 256 normal routing (wins only at bs362 and on skew);
- scale sharing via a 4-B x permutation for K1: the x warps pay what the consumers save;
- deeper rings with smaller stages: KPS4 S4 beats KPS2 S8.
**Open (not urgent):**
- a nearby-only shape split of bucket 256 (Fq from ~bs300 up: bs362 -3.8%), needs a bs300 point;
- the r19 mkw real-HW memcheck (out of memory in the full prepare; needs a slim driver).

**HANDOFF round 13b (r20 fb; agent 10-27 ~18:50 UTC). NEW CANDIDATE = `r20/cand_r20_fb.py` (md5 a507374d) = FA + the
three review fixes (Kimi / Grok / Astra / Argon on FA).** Kernel, table and timed paths at bs >= 91 are FA's.
- **WS_MINBS = {128: 91}.** Bucket 128 owns bs 65-181 (the MoE BUCKETS have no 64), but its self-tests run at 91 / 128 / 180,
  and H200 timings start at bs96 (Fc / Fk lost at bs64; Fh was not measured below 96). So bs 65-90 keep r19_fc's path.
  Bucket 256 (182-362) is covered by the bs192 / 256 / 300 / 361 wins. Kimi medium, Grok low.
- **Consumer WAR proxy fence (WSK_PFENCE 1):** every consumer lane runs `fence.proxy.async.shared::cta` before its warp's
  `__syncwarp` and empty arrive, in both the steady release and the task-end release (12 FENCE.VIEW.ASYNC.S, one before each
  of the 12 consumer arrives; sm_90a 88 regs local, 0 spill).
  - Astra, Argon and Grok: the fence is MISSING by the PTX contract. The SASS shows no hazard (LDS -> decode -> HGMMA ->
    DEPBAR drains the scoreboard before the arrive), so it is a contract fix, not an observed bug. jakozaur's forum report
    is the motivation.
  - Hygiene in the dormant board branches (no compiled variant; all 27 board kernels SASS-identical to FA,
    r20/rev/board_sass_diff.py):
    - PT ring (LH & 16): fence before its empty arrive;
    - BK ring (LH & 8): every lane fences before the `__syncwarp`. Argon: the lane-0 fence after an elided `__syncwarp` left
      lanes 1-31 unfenced.
- **Cooperative fused launch (WSK_COOP 1, cudaLaunchAttributeCooperative):** grid co-residency becomes a driver guarantee
  (Astra (c)). It is valid in graphs.
  - Probe (r20/rev/coop_probe.py, local): coop == plain cost per graph replay (4.11 vs 4.11 us); a PDL dependent after it
    works; an oversized grid is refused (rc 720) instead of hanging.
  - A refusal inside a stream capture invalidates the capture (CUDA rule, probed). So the runtime fallback (refused -> r19
    path, logged once) is eager-only. Under capture, safety rests on prepare: grid = SMs x occupancy(bs) at every bs is
    exactly the cooperative limit, and the eager + captured self-tests launch it at lo / mid / hi.
- Local: r20/rev/t_fb.py T_FB ALL OK (bs 65-90 skip wsk, 91+ use it; coop == plain bitwise incl. 4 fresh-input graph
  replays; forced refusal falls back correctly with rdy 0). Frozen gate: r20/logs/gate_frozen_fb.log (see the line below).
- **Next, in the coordinator's order:**
  1. exact-file check of cand_r20_fb.py (the coordinator launches it);
  2. short delta review;
  3. H200 soak, the SUBMIT GATE: r20/rev/soak_graph.py, >= 2,000 queued graph replays per scored shape, host sync every 20,
     bitwise vs a synced replay (agenda item S below);
  4. the submit question to Yannic. Never submit from an agent.
- Fence / coop cost: r20/cand_r20fb_lab.py (md5 ea99a8e2 = final fb + r20/fbl_post.py; rebuild with
  `cat r20/cand_r20_fb.py r20/fbl_post.py`). It is a check-only lab: kernel_fn = fb, and prepare builds a fence-0 twin
  module for paired C11 / C10 / C01 / C00 at bs 128 / 256 / 96 / 181 / 200 (C00 = FA's kernel + launch). Run it on the
  H200, or as a judge check if the coordinator wants one.

**r20e lab check 7ad9029cfd134216 (judge H200, 5/5; timed = r19 path, 1.932x, irrelevant): the small-batch round's
answer.** Paired FULL, mean / median us vs B (B = the board path; at bucket 256 the lab empties kw, so B has no hybrid;
H = r19_fc's hot / cold hybrid as timed); log r20/profiles/cand_r20e_lab.7ad9029cfd134216.log.
| bs | B | Fh | others |
|---|---|---|---|
| 8 | 84.8 | +9.3 / +9.5 | Fm +4.9 / +4.5, Fn +4.7 / +4.6 |
| 12 | 100.9 | +1.6 / +1.9 | Fm -0.3 / +1.9 |
| 16 | 114.3 | +10.8 / +13.4 | FeE +8.4 / +10.5, Fm +6.1 / +8.4, Fn +6.2 / +8.3 |
| 24 | 132.2 | +7.3 / +10.7 | Fm +6.4 / +6.1 |
| 32 | 142.2 | +1.6 / +2.5 | Fm +5.7 / +5.6, Fn +5.6 / +5.3 |
| 48 | 151.0 | +1.0 / +1.1 | |
| 64 | 169.4 | +0.3 / -2.1 | |
| 128 | 231.0 | **-11.9 / -10.0** | Fp +1.7 / +4.5, Fq -2.1 / -1.0 |
| 181 | 264.9 | **-26.9 / -27.4** | Fp -15.1 / -7.1, Fq -18.8 / -12.9 |
| 256 | 319.4 | **-61.6 / -60.3** | H -35.0 / -36.4, HWh -50.0 / -44.0, Fp -48.5 / -42.6, Fq -55.8 / -50.7 |
| 362 | 399.1 | -85.3 / -89.3 | H -46.1 / -45.3, Fp -87.6 / -91.6, **Fq -97.5 / -100.1** |
| 127 skewed | 189.1 | -62.6 / -60.6 | Fq -83.7 / -66.7, HWh -56.9 / -50.3 |
| 255 skewed | 286.9 | -86.2 / -83.5 | H -94.5 / -98.2, HWh -93.5 / -98.0, **Fq -136.7 / -138.8** |
- **H14 (skew) REJECTED.** On skew Fh is only 4% behind r19's hybrid (200.7 vs 192.4 us at bs255), not >= 10%. The audit's
  1.019x cliff is the board path: B on skew ~= SGLang's 293 us. Both r19's H and r20's Fh are ~1.45-1.5x faster than B
  there. Fq (NT64) is the skew champion (150 us, -25% vs Fh). **Keep Fh at bucket 256;** no robustness regression vs r19.
- **H16 (NT64) REJECTED at the scored shapes.** Fh beats Fq / Fp at normal 128 (+9.8 us for Fq), 181 and 256 (+5.8 us).
  Fq only wins at bs362 (-12.2 us, -3.8%) and on skew. Optional nearby-only follow-up: a shape-only sub-split of bucket
  256 (Fq from bs ~300 up). It needs a bs300 point; not proposed.
- **H15 (small batch): no entry qualifies; wsk does not win at bs 8-64 in this form.**
  - Best near-misses: ties at bs12 (Fm) and bs64 / 48 (Fh). Fm / Fn (KS2 KPS4) beat FeE by ~2.2 us at bs16 but stay +6 us
    behind B.
  - The dequant floor is reached (dead end above). The remaining gap (2-10 us) is task granularity vs x traffic at small
    N: KS1 tasks are ~20 us each (4-5 per CTA, tail imbalance); KS2 / KS4 multiply the x traffic and add reductions.
  - Closing it needs a different decomposition (e.g. cross-CTA split-K with a deterministic two-pass reduction). That is
    a redesign, not a tuning step. **Recommendation: stop the r20 small-batch push; bs <= 90 keeps r19_fc's board path.**
- **Fence / coop cost hint (unpaired, dev box vs judge):** Fh's deltas vs B are ~2-3 us worse than in the r20d / P1b /
  P1c dev-box runs at every size (bs32 -0.4 -> +1.6, bs128 -14.6 -> -11.9, bs181 -29.0 -> -26.9, bs256 -63.7 -> -61.6). A
  roughly constant amount per call fits a launch-side cost (the cooperative attribute) better than the per-stage fence.
  This is a cross-machine comparison, not evidence; lab L (C11 / C10 / C01 / C00, paired) on the H200 settles it.
  - Ready as a judge check if wanted: **r20/cand_r20fcl_lab.py** (md5 d3a7dc5a = cand_r20_fc.py + r20/fcl_post.py,
    r20/mk_fcl.sh). This is the coop-only cut of L, no second module: C11 (fc) vs C10 (same module, ordinary launch), paired,
    6 rounds x 2 orders x 5 routings at bs 128 / 256 / 96 / 181 / 200 / 362; kernel_fn = fc. Local smoke: C11 - C10 within
    +-1 us, outputs bitwise identical. The fence half stays lab L on the H200.
  - **Check hypothesis H17 (written before the launch; coordinator go, 1 of my 3 remaining checks):** coop costs <= 1 us
    per call (C11 - C10, paired mean and median) at bs128 and bs256; the 2-3 us cross-machine gap was node noise.
    **Rule (coordinator):**
    - <= 1 us at bs128 / 256: fc (coop) stays the submit candidate.
    - more: the coordinator weighs that cost against the co-residency contract and takes the choice to Yannic. The
      alternative is costed below: an ordinary launch with fc's prepare sweep plus the documented isolated-node
      assumption.
    **Result 940fe6badaf345a0 (judge H200, 5/5): H17 HOLDS.** C11 - C10, paired mean / median (us): bs128 +0.15 / +0.21,
    bs256 -0.00 / +0.02, bs96 +0.07 / +0.16, bs181 -0.15 / -0.10, bs200 -0.01 / -0.03, bs362 -0.20 / -0.10. Outputs are
    bitwise identical (eq 0), rdy 0, and the sweep ran on the judge. **Coop costs nothing measurable -> fc (coop) stays
    the submit candidate.**
    - The alternative (ordinary launch + fc's sweep + a documented isolated-node assumption) would save <= 0.2 us per call
      and give up the co-residency guarantee: not worth it.
    - The 2-3 us cross-machine gap in r20e was node noise.

**Round 13b results (10-27 evening).**
- **fb exact check c66627ca60e141bb (coordinator): 1.9775x [1.948, 2.007], 5/5** (FA e197b550 2.0025x).
  - Per shape (us, FA in brackets): bs1 33.1 (33.6), bs16 109.1 (103.2), bs32 138.5 (134.3), bs8 78.5 (75.5),
    bs128 215.2 (204.6), bs256 266.8 (268.1).
  - In speedup terms the unchanged r19 shapes moved -2.7 .. +0.7% and the wsk shapes -2.2% (bs128) / -0.9% (bs256); the
    SGLang baselines were 3-4% slower on this run. This is node noise: a single check cannot resolve the fence / coop cost.
    The paired lab L (cand_r20fb_lab.py, C11 vs C00) can.
- **Final-text gates of fb (md5 a507374d):**
  - gate_frozen ALL_SECTIONS_OK (r20/logs/gate_frozen_fb_final.log);
  - t_fb ALL OK (r20/logs/t_fb_final.log);
  - board SASS 27/27 identical to FA (r20/rev/board_sass_diff.py).
- **Local soak smoke:** the first run reported 75% mismatches on every shape, board paths included. That was a script bug:
  the pool's static input dicts were not kept alive, so graphs 0-2 replayed against freed and reused input memory. It is
  fixed (soak_graph.py keeps them). **Rerun: SOAK ALL OK twice.** 0 mismatching replays of 2,000 queued replays
  at each of the 6 scored shapes, and again at bs 96 / 181 / 200 / 362 + 128 / 256 skewed with SOAK_FLUSH=3
  (r20/logs/soak_fb_local.log, soak_fb_local2.log). Bitwise deterministic, rdy 0 at every sync. This is the local
  emulation path; the H200 run (item S) is the real gate.
- **fc = fb + the prepare sweep (r20/cand_r20_fc.py md5 06c8d8f0; NOT checked; coordinator's request "no refusable
  launch may reach the timed capture"):**
  - Before a WS bucket is enabled, every size kernel_fn can dispatch to it is launched once, eagerly, with its exact grid
    and compared with the r19 path. Locally that is bucket 128: bs 91-181 (91 sizes, worst 4.2e-4); bucket 256: 182-362
    (181 sizes, worst 3.1e-4); wsk prepare 1.6 s in total.
  - A refusal there keeps r19 (r20/rev/t_fc.py: a refusal injected at bs 150 only, i.e. not a self-test size, keeps bucket
    128 on r19 and 256 on wsk). gate_frozen on the fc twin: ALL_SECTIONS_OK (r20/logs/gate_frozen_fc.log).
  - fb is already safe by construction. Occupancy query and launch use the same block size and the same dynamic smem
    (wsk_smem_bytes(vi, bs)), and grid = SMs x that occupancy, which is CUDA's documented cooperative limit. fc makes that
    empirical.
- **DEAD END (do not retry): an NVFP4 dequant below 9 integer ops per 32-bit word.** No layout reaches 8 ops per word (exhaustive search over rotations and byte permutes as
  sources, masked by LOP3: 3 shifted copies + 5 pieces, 92.6M configurations; 2 shifted copies + 6 pieces, 734k; 0 found).
  L13's 9 ops is optimal in that family. SASS per word: 9 dequant + 2 scale (PRMT + LEA; HMUL2 takes .H0_H0 / .H1_H1) + 4
  HMUL2 + ~5 overhead. The 32-bit integer pipe (16 lanes / SMSP) carries ~9 of the ~20 instructions at 2 cycles each.
  - Scale sharing (1 scale prep per k64 instead of per word) needs a 4-byte-granular k-permutation of x. It is free for
    K2 (phase A writes inter permuted), but for K1 the 4-B cp.async x copies cost the x-warp SMSPs about what the consumers
    save. Not built.
- **H8 (nearby-route audit, bs256 dist=skewed 1.019x): measured on round11/05_r18_fb.py (r18's board path), NOT on r19 /
  r20.** SGLang itself drops to 293 us there. Fh (NT32) is expected to be weak on skew: a hot expert is decoded and
  re-streamed once per 32 tokens. r19's hybrid H was built for it. Not measured yet; r20e (below) measures it.
- **r20e lab prepared (r20/cand_r20e_lab.py md5 f0d52a49 = fc + r20d_post.py + r20e_post.py; check only, timed = r19).**
  - Fh at bs 8 / 12 / 16 / 24 / 48 / 64 (never timed below 32).
  - KS2 KPS4 stages Fm / Fn at bs 8 / 16 / 32 (KPS4 beat KPS2 at bs32).
  - NT64 Fp / Fq vs Fh at 128 / 181 / 256 / 362.
  - Skewed routing at bs 255 / 127: B, H, Fh, Fq, and HWh = Fh cold + mkw hot.
  - sm_90a build: 6 variants, 66-96 regs, 0 spill. A local twin smoke goes into r20/logs/r20e_local.log.
  - Local twin smoke GREEN (r20/logs/r20e_local.log): every entry eq <= 6.3e-4 vs B, ref <= 4.9e-4, rdy 0. The skewed
    routing is extreme: 2-6 local experts take 500-750 pairs, up to 255 tokens on one expert. Local timings are not
    sm_90a evidence.
  - **Check r20e hypotheses (written before the launch; coordinator go 10-27 evening, 1 of my 4 checks):**
    - H14 (skew, bs255 = bucket 256 skewed): H and HWh (hot experts on mkw W128) beat Fh by >= 10%; Fq (NT64) lies between.
      Rule: if Fh is >= 10% behind the best of H / HWh at bs255, propose HWh (or H) for bucket 256 to the coordinator,
      provided its normal-routing cost at bs256 is <= 2% vs Fh. Otherwise keep Fh and record the skew risk. The bucket-128
      analogue is bs127 (Fh / Fq / HWh vs B).
    - H15 (small batch): Fh loses to B at bs 8 / 12 / 16 by >= 3 us (tail imbalance: ~4-5 tasks per CTA) and ties at 24 /
      32. Fm / Fn (KS2 KPS4) beat FeE at bs16 by >= 2 us. Rule: an entry joins WS_TABLE at a bucket only if it is >= 1% mean
      AND median faster than B at every measured size of that bucket (bucket 8: 8; 16: 12, 16; 32: 24, 32, 48, 64).
    - H16 (NT64): Fp / Fq beat Fh by 2-8% at bs256 / 362 (hot experts > 32 tokens) and tie at 128 / 181. Rule: replace Fh
      at a bucket only if >= 1% mean and median better at all its measured sizes. Report to the coordinator before any
      table change.

**Next H200 session: r20 fb submit gate (MoE ~25 min). From the repo root, `R=problems/moe_w4a16/r20`, `L=$R/logs`; sync
first (`bash h200/remote_dev.sh sync okc-h200 problems/moe_w4a16`).**
- **S. Soak (the submit gate, ~10 min incl. the cold build):**
  `bash h200/remote_dev.sh run okc-h200 --timeout 25m -- python3 $R/rev/soak_graph.py $R/cand_r20_fb.py 2>&1 | tee $L/h200_soak_fb.log`
  - What it runs: 4,000 queued graph replays per scored shape (bs 1 / 16 / 32 / 8 / 128 / 256), a pool of 4 fresh-input graphs
    per shape, host sync every 20, every replay's output compared bitwise with its graph's synced replay, rdy == 0 at every
    sync.
  - Second pass with L2 pressure (+~5 min): `SOAK_FLUSH=3` (a 256 MB memset queued after every 3rd replay); and the nearby
    sizes `"96:normal,181:normal,200:normal,362:normal,128:skewed,256:skewed"`.
  - Rule: "SOAK ALL OK" in every pass, or no submit. Any mismatching replay -> the report's first bad replay and 16-row block
    go to the reviewers, and the wsk buckets fall back (WS_TABLE = {}) until it is explained.
- **L. Fence / coop cost (~6 min):** `... -- python3 $R/run_lab.py $R/cand_r20fb_lab.py 2>&1 | tee $L/h200_fbl.log`. First rebuild
  the lab on the final fb: `cat $R/cand_r20_fb.py $R/fbl_post.py > $R/cand_r20fb_lab.py`.
  - Lines "bsN FB C00=... C11+d/+d C10+d/+d C01+d/+d": paired mean / median us vs C00 (= FA's kernel + launch).
  - Expect |C11 - C00| <= 0.5% at bs128 / 256.
  - Rule: the fence stays ON regardless (contract fix). If coop costs > 0.5% at both sizes, report it to the coordinator.

**HANDOFF round 13 (r20 FA; agent 12:23 UTC 10-27 -> ~16:50; board = cand_r19_fc.py 1.930x, scored 9578a411f18646a5).
Candidate = `r20/cand_r20_fa.py` (md5 82ac212a).** It is r19_fc + the fused warp-specialized NVFP4 wgmma kernel "wsk" Fh
(one persistent K1 + K2 launch: NC4 KS1 KPS4 S4 NT32) at buckets 128 and 256 (WS_TABLE). Buckets 1-32 and 512-2048
are r19_fc's paths unchanged. Grok's three r19_fc lows are folded in (r20/freeze_r20.py + the rdy reset in _run_chunk).
**Measured on the H200 dev box today (paired FULL in prepare, judge-like):**
- bs128 -14.6 / -12.7 and -14.6 / -12.5 us (-6.4%, 2 samples);
- bs256 -30.6 / -28.4 us vs r19_fc's own hybrid (-10.9%);
- nearby bs96 -4.7%, bs181 -11%, bs192 -11.6%, bs300 -13.9%, bs361 -17%;
- projected judge ~+3% geomean (bs128 x1.068, bs256 x1.12), i.e. ~1.99.
**Gates:**
- local frozen gate r20/rev/gate_frozen.sh on the twin: ALL SECTIONS OK (r20/logs/gate_frozen_fa2.log):
  - G1 t_wsk 30 sizes x 2, 0 fallbacks;
  - G2 20 judge-like replay shapes;
  - G3 poison 0/64, control 12/64;
  - G4 late failures build / repack / selftest;
  - G5 memcheck / synccheck 0;
- **real-HW sanitizers on the H200** (exact config; jobs 0077 / 0078 / 0079): memcheck bs128/181 and bs256/361
  0 errors, synccheck bs128-361 0 errors;
- SASS ordering audit A / B / C PASS for the EP 0 fused kernels (incl. this variant), 51 mutation controls detected.
**Exact-file check e197b55008564161 (coordinator, 10-27 after the cap was raised to 20): 2.0025x [1.973, 2.033], 5/5**
(hypothesis 5/5, bs128 ~2.24, bs256 ~2.36, geomean ~1.98-2.0: HELD). Per shape (us, vs FC 5b993804 / scored 9578a411):
bs128 204.6 (221.4 / 227.3) 2.235x; bs256 268.1 (300.4 / 300.1) 2.344x. bs1 33.6, bs8 75.5, bs16 103.2 and bs32
134.3 run unchanged r19 code (inside FC's range). wsk build 44.2 s cold (1 variant), wsk prepare 44.5 s (self-tests
0.3 s); profile: one wsk_gemm 189.9 / 290.5 us + combine 4.8 / 8.5 us. Next: pre-submit reviews (Kimi + Opus / Grok),
then the orchestrator asks Yannic. Never submit from an agent. Decode port: see "r20 -> decode port" below.
**Where wsk loses (bs1-32) and why (H200 P1 / P2):**
- the producer side is close (~3.8 TB/s streaming, plus 2.6-5.4 us launch + routing per launch, M7 confirmed);
- the consumers are issue-bound: ~20 instr / code word, SM issue 59.6% at bs16;
- consumers are starved in 23% of their samples (ring intermittently dry);
- the board's mma.sync loop with register-permuted x (1 scale prep per 2 words) stays ahead at N <= 16.
**Plan for 10-28:**
1. the cand_r20_fa check + reviews;
2. port the fused wsk (buckets 128 / 256) into decode_layer's _ms_ block (T = 128 / 256 run the MoE in-layer; the
   overall board follows decode). Recipe in the "Decode-layer port" paragraph below;
3. small-N consumer diet / deeper ring (bs8-32), only with a clear lever (H200 profile: wsk_f_i1, r20/ncu_roles.py);
4. open: real-HW memcheck of r19_fc's mkw paths. The board + mkw prepare runs out of memory under memcheck (~140 GB);
   it needs a slim driver.
Files (problems/moe_w4a16/r20/):
- engine and freeze: wsk_post.py, freeze_r20.py, table_fa_post.py;
- labs: r20d_post.py / cand_r20d_lab.py (H200 logs r20/logs/h200_r20d.log, h200_p1b.log, h200_p1c.log);
- helpers: pick_table.py, ncu_roles.py;
- gates: rev/ (gate_frozen.sh, mk_twin.py, latefail_wsk.py, san_fused.py, san_lean.py, sass_wsk.py);
- H200 ncu: h200/results/dev_20261027/dev_r20/.
Checks 10-27: 2 of 2 (r20a 3daaaa29 v1 lab, r20b 78ea6fad microbench).

**H200 dev session results (2026-10-27 15:45-16:45 UTC; jobs on okc-h200 under the shared queue):**
- P1 0016 r20d lab (r20/logs/h200_r20d.log):
  - producer probes P1 / P6 3.3-3.7 TB/s incl. launch + routing (~3.8 streaming); R0 launch + routing 2.6-5.4 us
    above an empty graph (M7 confirmed);
  - FULL vs B: bs16 best FeE +5.6, bs1 FaE +2.7, bs32 Fh -0.4 / -1.0 (tie), bs8 Fj +8.3;
  - bs128 Fh -14.6 / -12.7, Fk -13.8; bs256 Fk -54.6 / -48.5 vs B (H -33.2);
  - EP helped at KS 4 / 2 (FaE < Fa by ~4 us, FeE < Fe) but not at KS1 (FcE > Fc). RW 2 helped at 256.
- P1b 0032 nearby sizes (h200_p1b.log): bs96 Fh -8.9; bs181 Fh -29.0; bs192 Fk / Fh -47.7 / -45.7 (H -14.8);
  bs300 Fh -68.1 (H -25.4); bs361 Fh -87.7 (H -29.4).
- P1c 0046 (h200_p1c.log): bs256 Fh -63.7 / -63.0, Fk -54.7 / -48.5, H -33.1 / -34.6; bs128 Fh -14.6 / -12.5.
  -> Fh at both buckets.
- P2 0033 ncu fused Fa at bs16 (wsk_f_i1.*; r20/ncu_roles.py):
  - 2.72 TB/s, DRAM 57%, SM 59.6%, 96 regs, top stalls long_scoreboard / wait / not_selected;
  - consumer task code 72% of samples and 76% of instructions;
  - full-barrier waits (starved) ~23% of the consumer samples; producers waiting on empty ~6%; decode ALU ops 34%
    of all samples -> consumer-bound.
- P3 0017 ncu FC bs256: cold K1 <8,2,2,2> 160 us 2.49 TB/s, DRAM 52%, SM 54%, wait / selected stalls ->
  I1 (dequant-once 2 CTA/SM) dropped (rule not met; wsk Fh wins there instead).
- P4 0018 ncu FC bs128 full: x / weight L2 sectors = 0.19 (< 0.25) -> I3 (x staging) dropped; ~97% of the stall
  samples in non-memory instructions.
- P5: 0049-0061 failed with out-of-memory under compute-sanitizer (the process grew to ~140 GB: mkw prepare +
  big-bucket self-tests + the fp32 reference). The lean driver r20/rev/san_lean.py (no mkw, single variant, exact
  sizes, SAN_NOREF) gave 0077 / 0078 memcheck 0 errors and 0079 synccheck 0 errors. 0076 r19 mkw memcheck: out of
  memory in prepare (open).

**H200 dev session agenda (moved to 10-27 ~16:15-16:30 UTC; MoE needs ~75 GPU minutes; one GPU job at a time under the
VM lock, so every run is time-boxed with --timeout).** All files are built and locally green, and they share compiled
modules: board + mkw = cand_r19_fc's, wsk = hash 123774cdab2c for r20d and all three profiling candidates. So after
item 1's cold compile (~2.5 min) every later prepare is cache hits. Run from the repo root with `R=problems/moe_w4a16/r20` and
`L=problems/moe_w4a16/r20/logs`. Keep a local copy of each run's stdout with `| tee $L/h200_<item>.log`; ncu / nsys files go to
h200/results/dev_r20 on the VM, so fetch them after each item:
`bash h200/remote_dev.sh fetch okc-h200 h200/results/dev_r20`.
0. (1 min) `bash h200/remote_dev.sh sync okc-h200 problems/moe_w4a16` (the VM itself is brought up by the coordinator).
1. **[P1] r20 engine A/B vs the board (8-10 min, the cold compile included):**
   `bash h200/remote_dev.sh run okc-h200 --timeout 15m -- python3 $R/run_lab.py $R/cand_r20d_lab.py 2>&1 | tee $L/h200_r20d.log`
   - Output per bs 16 / 1 / 32 / 8 / 128 / 256 / 64 / 12: FULL deltas vs B; K1 / K2 alone vs the board's kernels (TB/s);
     P1 / P6 (producer only); R0 (launch + routing).
   - Rules:
     - (H8) P1 / P6 >= 4.0 TB/s means the producer is fixed. Below 3.6, profile item 2 on the producer warp first.
     - (H9) If the best wsk K1 alone is <= 0.92 x K1b at bs16 / 32, the engine wins: freeze the per-bucket FULL winners
       (>= 1% mean and median vs B). Use r20/freeze_r20.py <out> <table_post>, then the gate r20/rev/gate_frozen.sh,
       then the judge check of the exact file.
     - (H10-H12) Choose fused vs separate, EP vs not, and RW 2 per bucket from the FULL rows.
     - (H13, M7) R0 - empty > 3 us means routing per call is a real cost.
   - Then locally: `python3 problems/moe_w4a16/r20/pick_table.py $L/h200_r20d.log > problems/moe_w4a16/r20/table_fa_post.py`.
     That gives the per-bucket winners at >= 1% mean and median vs B (vs FC's hybrid H at 256) and flags nearby sizes
     (bs12 / bs64) that regress. Then `python3 r20/freeze_r20.py r20/cand_r20_fa.py r20/table_fa_post.py`, then the
     frozen gate. The H200 numbers decide what goes into the first judge check after the 00:00 UTC rollover.
2. **[P2] stall split of the winning family (2 x 7 min):**
   `bash h200/remote_dev.sh run okc-h200 --timeout 12m -- bash h200/ncu.sh --cand $R/cand_r20_ncu.py --problem moe --index 1 --kernel wsk_gemm --set both --out h200/results/dev_r20 --name wsk_f_i1`
   - Use `$R/cand_r20_ncu3.py` instead if EP won in item 1, `$R/cand_r20_ncu2.py` if the separate K1 + K2 won; then
     the same with `--index 2 --name wsk_f_i2`. The ncu index follows the scored order: 0 bs1, 1 bs16, 2 bs32, 3 bs8,
     4 bs128, 5 bs256.
   - Read (the -lineinfo source view splits by role):
     - dram__throughput;
     - issue active and IPC per SMSP;
     - warp-state samples per PC: producer warp 0 (try_wait on empty vs UBLKCP); x warps 1-2 (LDGSTS / DEPBAR / empty
       wait); epilogue / release warp 3; consumers (try_wait on full = starved; wait / selected = decode-bound;
       WARPGROUP.DEPBAR = wgmma wait).
   - Role split locally (after fetch): `python3 problems/moe_w4a16/r20/ncu_roles.py h200/results/dev_r20/wsk_f_i1.full.ncu-rep problems/moe_w4a16/r20/cand_r20_ncu.py`.
     It attributes every SASS line via -lineinfo to produce_w / produce_x / task / consume / epilogue / routing, with
     inlined helpers such as mbar_wait under their caller, and sums each source-page column (stall samples,
     instructions, sectors).
   - Rules:
     - consumers starved (> 40% of their samples in the full wait) with DRAM < 85%: producer side (S, KPS 4, 2 CTA / SM);
     - consumers issuing at IPC > 0.6 per SMSP: consumer diet (RW 2 / EP already built; next would be fewer LEA);
     - x warps in DEPBAR with consumers starved: raise XP or stage x per task.
3. **[P3, M3] ncu of the bs256 cold <8,2,2,2> kernel (FC's path), 6 min:**
   `bash h200/remote_dev.sh run okc-h200 --timeout 10m -- bash h200/ncu.sh --cand problems/moe_w4a16/cand_r19_fc.py --problem moe --index 5 --kernel moe_gemm --set both --out h200/results/dev_r20 --name fc_i5`
   - Rule: if the cold K1 moe_gemm<8,2,2,2,...> is issue-bound (issue active > 60%, DRAM < 70%), I1 (dequant-once at
     2 CTA / SM) is worth building. If long_scoreboard / latency, drop I1.
4. **[P4, M4] x vs weight L2 sector split at bs128, 6 min:**
   `bash h200/remote_dev.sh run okc-h200 --timeout 10m -- bash h200/ncu.sh --cand problems/moe_w4a16/cand_r19_fc.py --problem moe --index 4 --kernel moe_gemm --set full --out h200/results/dev_r20 --name fc_i4`
   - Then locally: `ncu --import h200/results/dev_r20/fc_i4.full.ncu-rep --page source --csv --print-source sass`.
     Sum the L2 global sectors of the weight-load lines (LDG.E.128 .CONSTANT / no_allocate) against the x lines (LDGSTS
     and LDG of x / inter).
   - Rule: x sectors > 25% of the weight sectors means x staging at bs >= 128 (I3) is worth trying; otherwise drop I3.
   - Optional (+5 min): the same on `$R/cand_r20_ncu.py --index 4` for the wsk x path.
5. **[P5] real-HW sanitizers (judge-only paths; the local card cannot fit them), ~30 min:**
   - (a) wsk at H200 sizes. memcheck: `bash h200/remote_dev.sh run okc-h200 --timeout 20m -- compute-sanitizer --tool memcheck --kernel-name regex=wsk python3 $R/rev/san_fused.py $R/cand_r20_ncu.py 2>&1 | tee $L/h200_san_wsk_mem.log`
     (~10 min, one wsk recompile with WSK_SPIN 31). Then `--tool synccheck` (~6 min), then memcheck on
     `$R/cand_r20_ncu3.py` (EP + HW, ~8 min).
   - (b) r19_fc's mkw / a4 paths: `bash h200/remote_dev.sh run okc-h200 --timeout 15m -- compute-sanitizer --tool memcheck --kernel-name regex=mkw python3 problems/moe_w4a16/r20/rev/san_mkw_rel.py problems/moe_w4a16/cand_r19_fc.py "256:normal:HD32:(2,1,128,8,1);512:normal:HD32:(2,1,128,8,1);1024:skewed:HD32:(2,1,128,8,1);1100:normal:(2,1,128,8,1):(2,1,128,8,1)"`
     (~8 min); the same with `--kernel-name regex=moe_gemm` for the a4 cold kernels.
   - racecheck is not usable for the mbarrier protocols (blind spot, r20/logs/gate_san_wsk.log).
   - Rule: any memcheck / synccheck error -> that path is not frozen and goes to the review with the report;
     0 errors -> recorded as real-HW gate evidence.
6. If time remains: sweeps via run_lab.py KEY=literal overrides, e.g.
   `python3 $R/run_lab.py $R/cand_r20d_lab.py 'LAB_SIZES=(16,32)' 'LAB_E={16:("B","B0","Fa","FaE"),32:("B","B0","Fc","FcE")}'`.
   Overrides of WSK_VARIANTS change the module hash, so each costs a ~50 s compile.
   Also nsys: `bash h200/nsys.sh --cand $R/cand_r20_ncu.py --problem moe --index 1 --out h200/results/dev_r20 --name nsys_f_i1`
   (~4 min), and the one-shot $R/h200_first.sh (items 1 + 2 + nsys, ~25 min) if the lock allows one long run.
7. Afterwards: the verified backlog (dev/research/ideas/BACKLOG_2026-10-27.md):
   - M8, the bs16 K2 tail;
   - M5, combine fusion, only after the r20 A/B;
   - M6, bf16 y as a ride-along;
   - FUSE at the mkw buckets (OVERHEAD_SWEEP lead).
   Physics: read TB/s against ~4.0 (best measured on this weight data 4.02-4.10; 4.4 is the contiguous-copy roof).

**r20 -> decode port (for the decode_layer `_ms_` block; written 10-27 for Grok, target o15/make_o12_moe.py on
cand_o11a).** Proven on the judge: e197b55008564161 = cand_r20_fa.py 2.0025x, bs128 204.6 us (FC 221.4 / 227.3),
bs256 268.1 (FC 300.4 / 300.1). Only T128 and T256 change; T1-T64 keep the layer's r18 entries.
1. **Copy** from r20/cand_r20_fa.py (md5 82ac212a; the "r20: wsk" block, lines 3694-5089; pin a snapshot as o13 did):
   - verbatim: `_WSK_CUDA` (namespace wsk, its own load_inline module, only @@WGRS@@ / @@WSK_VARIANTS@@, no reference
     to the board's CUDA string), `_WSK_PYBIND`, `_wsk_gen_rs`;
   - Python, F path only: `_wsk_s _wsk_norm _wsk_key _wsk_source _wsk_vid _wsk_build _wsk_repack _wsk_grid
     _ws_fused1_core _ws_fused1`; globals `WSK_VARIANTS = [(4, 1, 4, 4, 32, 1, 0, 2, 1, 0)]`,
     `WS_TABLE = {128: ("F", (4, 1, 4, 4, 32, 1, 0, 2)), 256: ("F", (4, 1, 4, 4, 32, 1, 0, 2))}`, `WSK_LOCAL_S =
     WSK_LOCAL_KPS = None`, `WSK_SLOW = 0`, `_WSK = {}`, `_WSK_TEST = {}`, `WSK_DEFINES = ""`;
   - verbatim copy => module `moe_wsk_04d59db9224f` on sm_90a, log `[wsk] #0(4, 1, 4, 4, 32, 1, 0, 2, 1, 0):66r0L/
     210KB@32/occ1` (66 regs, 0 spill, 640 threads, 1 CTA/SM). The same hash = the same SASS as the audited build;
   - NOT: `_ws_fused`'s non-F branches (`_ws_k2_df`, `_ws_hybrid`: they use DEFAULTS / _bucket / _dfl / _kw_k2 /
     _mkw_gemm and are not in the table), the `prepare` / `_run_chunk` wrappers (MoE-harness glue), `_wsk_prepare` as
     is (its self-test uses the MoE problem's `_synth` / `_ref_out`); rewrite it per item 4;
   - renames: `_num_sms` -> `_ms_num_sms`, `_EXT.combine` -> `_ms_EXT.combine` (same signature mkw_layer uses), `HD`
     -> `_ms_HD`, `LOCAL0, NLOCAL` -> `0, LOCAL_EXPERTS`, `_mkw_repack_one` -> the layer's copy (o14/mkw_layer.py, pure
     torch on `_ms_row_order` / `_ms_POS`), `_log` -> the layer's logger. `_wsk_*` / `_ws_*` are unused in the layer, so
     they may keep their names (as mkw_layer kept `_mkw_*`).
2. **Protocol vs r18 / r19** (the layer's `_ms_fused2` / `_ms_kw_fused`):
   - one persistent kernel instead of K1 -> K2: phase A = K1 tasks (W13 + SwiGLU -> inter bf16), phase B = K2 tasks
     (W2 -> y fp32). Each K1 task releases rdy[e] (fence.acq_rel.gpu + red.relaxed.gpu.add); phase-B tasks
     acquire-poll rdy[e] >= ceil(cnt_e / 32) x 32 (NRBG = ntile / (RG x RW)). The need is computed in-kernel from
     wsk's own tiling: no k1_need / nt8 / adapt arguments, no DF knob, no DF-off twin (`_ms_df_check` does not apply;
     the fallback is the layer's own bucket path);
   - plain launch (no PDL attribute), grid = SMs x occupancy (132 x 1). The phase-B spins are safe only because every
     CTA is (or becomes) resident: anything else on the GPU must finish without waiting on the MoE. So k1pdl is
     ignored, and no `after_k1` runs between K1 and K2 (call it after `_ws_fused1_core` if a plan ever sets one). The
     pfw2 L2 prefetch would warm the board's `w2_q`, not `ws_w2`. Today's plans have k1pdl 0, pfu 0, pfw2 0, pf 0 and
     no mk1 / mk2 / mkn at T128 / T256. Keep it that way on wsk buckets;
   - the kernel runs griddepcontrol.launch_dependents at entry; the combine (PDL) waits for the whole fused grid;
   - combine always `(ids, topw, y, norm_w, out, 0, LOCAL_EXPERTS, True, rdy, 32)` (nrdy 32: the grid always releases).
     The 32-int `st["rdy"]` the layer already has must be zero between calls. On an exception, zero rdy when not
     capturing and re-raise (mkw_layer's pattern);
   - ids: the layer's lids with -1 for remote experts work as is (routing tests `(unsigned)(id - lstart) < lcount`);
   - state: `ws_w13` [32][128][64][2304] B + `ws_w2` [32][64][64][2304] B (+906 MB; a lossless permutation of the mkw
     copy, which is itself a permutation of the given NVFP4 bytes), `ws_w13_ntile` 128 / `ws_w2_ntile` 64,
     `w13_gs` / `w2_gs`, `rdy`, `norm_w` (BF16), `ws_occ`; requires `sf_fast`;
   - dispatch: in `_ms_moe_dispatch`, a WS entry for `_ms_ms_bucket(T)` with `ws_min[b] <= T <= st["ws_mx"][b]`
     goes first, before the mkw check. Set `ws_min = {128: 91}` (= r20 fb's WS_MINBS). Correction: the MoE file has no
     64 bucket either, so its bucket 128 also starts at 65. FA ran wsk at 65-90 untested; fb fixed that. F was measured
     at bs96 -4.7%, bs181 -11%, bs192 -11.6%, bs300 -14%, bs361 -17%. At bs64, the fused Fc / Fk lost by +4-6 us (Fh
     not measured), so T 65-90 keep the layer's path (like `_MKW_MINBS`);
   - **port FC (= FB + the prepare sweep), not FA:** copy `_WSK_CUDA` from r20/cand_r20_fc.py (identical to FB's), which has the consumer WAR fence (WSK_PFENCE 1) and the
     cooperative fused launch (`wsk_fused(..., coop)` returns the cudaError code; `_WskRefused` -> the layer's path when not
     capturing). Also give the layer's own `_ms_CUDA_SRC` the two dormant-branch fences, both SASS-neutral for compiled
     variants: PT before its empty arrive (D:1648), and BK all lanes before the `__syncwarp` (D:1661);
   - **replace mkw256, don't stack it:** F beat r19_fc's hot / cold hybrid (= the layer's mkw256 path) by -10.9% at
     bs256 (H200 paired; judge 300.4 -> 268.1 us). Both modules would add ~44 s to o11a's 213.8 s prepare (deadline
     250). With mkw off, `_wsk_repack` builds the per-expert mkw copy itself from the given weights.
3. **Prepare cost** (judge, e197b550): wsk build 44.2 s cold (1 variant; r20a's 8 variants took 37.9 s on another
   node, so it is mostly fixed extension overhead), repack < 0.5 s from the kw copies (+ ~1 s to rebuild them when
   absent), self-tests 0.3 s for both buckets. Peak memory +~0.9 GB transient in the fallback repack. Local sm_120
   twin: WSK_LOCAL_S = 3, WSK_LOCAL_KPS = 1 (99 KB smem), build ~23 s.
4. **Self-tests to keep** (per WS bucket b; a failure keeps the layer's path for b; an exception anywhere = wsk off,
   rdy zeroed):
   - runnable: `wsk_set_max_smem` ok and occupancy > 0 up to hi = min(int(1.41 b), 1024). `ws_mx[b]` = the largest
     runnable T;
   - eager at lo = int(b / 1.42) + 1, b and hi (normal / skewed / normal routings, -1 lids included) vs the layer's
     board path for b: rel < 1e-2 and finite. The MoE track tests against the fp32 torch path: 5.1e-4 on the judge;
     wsk vs board <= 5.4e-4;
   - graph: warm-up on a side stream, capture, 2 replays vs eager: rel < 1e-3;
   - `rdy` all zero afterwards;
   - the FC sweep: every T the layer can dispatch to the entry (`ws_min[b]` up to its bucket's top) is launched once,
     eagerly, before the entry is enabled. A refused cooperative launch keeps the layer's path, so a refusal can never
     reach the layer's graph capture (it would invalidate it). Cost ~0.3 s.
   - Evidence to cite, not rerun: the local frozen gate (r20/logs/gate_frozen_fa2.log), the SASS audit A / B / C
     (r20/rev/sass_wsk.py), H200 memcheck / synccheck 0 errors (jobs 0077-0079 via r20/rev/san_lean.py). The in-layer
     sanitizer item is new: wsk inside the layer's graph with the side-stream prefetches.

**Round 13 (r20, agent 12:23 UTC 10-27 ->): warp-specialized NVFP4 wgmma K1 "wsk" for buckets 8-128 (DESIGN_r20.md).
Base = cand_r19_fc.py (submitted 12:55 UTC as run 9578a411f18646a5), unmodified; all work in r20/.**
- Why: judge floor counts 0.75 of the touched experts; on the true bytes (28.3 MB/expert) at 4.0 TB/s + 5 us every shape
  gives geomean ~2.59 (leader 2.62). H200 plain reads sustain 4.40-4.45 TB/s at >= 64 KB in flight per SM (rental
  lab.dram_cuda); our weight stream alone 3.5-3.75, full K1 3.15-3.42 (ncu). Lever = decoupled weight stream + fewer
  consumer instructions (target ~16.5 per code word vs the board's 21.6).
- wsk (r20/wsk_post.py, appended by r20/make_r20.py): CTA = producer warpgroup (warp 0: TMA 1D bulk copies of weights +
  2D tensor-map copies of the x rows, 128B swizzle by address) + NC consumer warpgroups (RS-wgmma, mkw's dequant13 /
  A layout; consumer = 64-row tile x k-slice); S-stage CTA-wide ring, full (1 arrive + tx) / empty (1 arrive per consumer
  warp) mbarriers, ring across task boundaries; k-slices reduce through smem with red_full / red_empty mbarriers;
  bounded mbarrier spin (trap after 2^26 tries) so a protocol bug fails fast. Weights = permutation of mkw's lossless
  W13 copy ([e][tile][k64][2 KB codes], [e][tile][k64][256 B scales]). Chain: wsk K1 (plain launch) -> bucket's board
  K2 (PDL, DF off) -> combine (nrdy 0).
- Local (sm_120 emulation, real TMA / mbarrier / tensor maps): r20/t_wsk.py 18 sizes 1-181 x normal / skewed, 4 variants
  (KS 1 / 2 / 4, KPS 1 / 2, NT 16 / 32, 1 or 2 CTAs/SM) eager + graph with 3 fresh inputs: ALL OK (vs fp32 ref 2.5e-3 =
  board, vs r19 path <= 7e-4), rdy 0 (r20/logs/t_wsk_1.log). sm_90a ptxas (nvcc 13.4): 8 lab variants 72-86 regs, 0 spill,
  STACK 0 (r20/logs/build90_a2.log).
- **Check 1 = r20a lab (r20/cand_r20a_lab.py = FC + wsk + r20/r20a_post.py; timed = FC exactly, 4th FC sample).** In
  prepare: FULL paired A/B (5 routings x 3 rounds x 2 orders, graph + cold L2) of B (board DFL), B0 (board, DF off), V1
  (4,4,2,5,16) / V2 (4,4,1,10,16) / V3 (4,2,2,5,32) / V4 (2,2,2,5,16, 2 CTA/SM) / V5 (2,1,2,5,32, 2 CTA/SM) / V6
  (4,1,2,8,32) [(nc, ks, kps, s, ntmax)] at bs 16 / 32 / 8 / 128 / 64 / 12; K1-alone B0's K1 vs every wsk K1 + streaming
  probes P2 / P6 (producer ring only). **Hypotheses:** (H1) best wsk K1-alone beats the board K1 by >= 8% at bs16 / 32 and
  the probes reach >= 4.0 TB/s of W13 bytes; (H2) FULL beats B by >= 1% at bs 16 / 32 / 128 (K1 gain > the lost DFL
  overlap, B0 - B = 3-6 us); (H3) KS4 (V1 / V2) is best at bs 8 / 16, KS2 / KS1 (V3 / V6) at bs128.
  Decision: a bucket with a >= 1% FULL win (mean and median) -> freeze cand_r20_fa.py (check 2); K1 wins but FULL does
  not -> stage 2 (DFL release warp) first; probes < 3.8 TB/s -> producer / ring work in the H200 session.
- **r20a 3daaaa29944c48d9 returned 13:01: timed (FC) 1.927x, 5/5** (4th FC sample: 1.928 / 1.927). wsk build 37.9 s
  (8 variants), judge regs 55-90, 0 spill; every entry eq <= 5.4e-4 vs B, ref <= 5.2e-4, rdy 0. us (B mean; deltas vs B):
  | bs | B FULL | B0 | best wsk FULL | K1b alone (TB/s) | best wsk K1 | probe P2 / P6 (TB/s) |
  |---|---|---|---|---|---|---|
  | 8 | 84.2 | +3.2 | V4 +27.7 | 58.3 (2.85) | V4 +23.4 (2.03) | P2 1.75 |
  | 12 | 100.4 | +4.0 | V4 +34.1 | 65.7 (3.05) | V4 +30.1 (2.09) | |
  | 16 | 113.8 | +0.6 | V4 +42.7 | 76.5 (3.11) | V4 +41.0 (2.02) | 1.61 / 2.78 |
  | 32 | 141.7 | +5.7 | V6 +66.5 | 96.3 (3.10) | V6 +52.8 (2.00) | 1.31 / 2.76 |
  | 64 | 168.3 | +9.4 | V6 +107 | 115.5 (3.07) | V6 +86.1 (1.76) | |
  | 128 | 229.4 | +5.4 | V5 +122 | 155.8 (3.00) | V5 +112 (1.75) | P6 2.26 |
  **H1 refuted at the producer: the streaming-only probes reach 1.3-2.8 TB/s** (P2: 10 stages x 9 KB, ~16 TMA ops per
  stage; P6: 8 x 18 KB, ~12 ops). The rate scales with bytes in flight (P6/P2 1.6x for 1.6x in flight), implying a
  ~7 us per-stage round trip, far above DRAM latency. So the per-TMA-op cost (small 2-4 KB bulk copies plus 128-B x
  rows) or a TMA throughput cap is the limit, not DRAM. Same family as r14 BK / r15 PT (TMA rings ~3 TB/s). The consumers
  add more on top (V6 = P6 + 41 us at bs32), partly because they hold stages, which lowers the in-flight depth of a
  latency-bound ring. H2 / H3 moot. Next: pin down the TMA cost model (op size x ops in flight x issuing lanes, LDG and
  cp.async baselines) before any producer redesign: check 2 = r20b streaming microbenchmark lab.
- **Check 2 = r20b lab (r20/cand_r20b_lab.py = FC + wsk (off) + r20/smb_post.py; timed = FC, 5th FC sample).** After
  FC's prepare, 25 streaming kernels (r20/smb_post.py) each read a 512 MB buffer once (contiguous chunk per CTA, graph
  replay, median of 7): ldg (U 4/8, 256/512 thr, 4 CTA/SM); producer-only TMA 1D rings (op 2-32 KB x 1/4/8 issuing lanes
  x S, 64-192 KB in flight, 1/2/4 CTA/SM); the same ring with 4 / 16 consumer warps (wait full / arrive empty); cp.async
  rings (64-192 KB); 128-B tensor-map row copies (ns per row). Local (sm_120): all run, DRAM-bound at 0.84 TB/s.
  **Hypotheses:** (H4) ldg reaches >= 4.3 TB/s (rental: 4.40); (H5) if TMA has a per-op cost, at equal bytes in flight
  op 32K >> op 8K >> op 2K, and op 32K x S4-6 reaches >= 4.2 TB/s; if every TMA config stays <= 3.3 TB/s, TMA is
  capped per SM and the producer must be LDG/cp.async; (H6) consumer round trips (tmac) cost <= 5% at the same depth;
  (H7) a 128-B row copy costs >= 20 ns per CTA (x rows need batching or another path).
  Decision: TMA with big ops wins -> stage-block layout (one bulk copy per stage) + x path redesign; else an LDG-based
  producer warpgroup.
- **r20b 78ea6fad54d24821 returned 13:09: timed (FC) 1.933x, 5/5** (5th FC sample). Streaming microbenchmarks over 512 MB
  (r20/profiles/cand_r20b_lab.78ea6fad54d24821.log):
  | path | config (in flight / SM) | TB/s |
  |---|---|---|
  | ldg | U4-8, 256-512 thr x 4 CTA/SM | 4.31-4.37 |
  | tma 1D, 1 issuing lane | op 2K S32 / S64 (64 / 128K) | **2.38 / 2.33** (2 CTA/SM: 4.25) |
  | tma 1D, 8 lanes | op 2K x8 S8 (128K) | 4.40 |
  | tma 1D, 1 lane | op 4K (96-192K) / op 8K (64-128K) / op 32K (64-192K) | 4.14-4.33 / 4.37-4.38 / 4.38-4.41 |
  | tma + 4 / 16 consumer warps (full / empty round trip) | op 8K-32K / op 4K x4 c16 / op 2K x4 c16 | 4.36-4.40 / 4.37 / 3.94 |
  | cp.async 128 thr | 64-192K, 1-2 CTA/SM | 4.38-4.41 |
  | tensor-map rows (128 B) | NR 8 / 32 / 64 per slot | 50.6 / 30.9 / 28.4 ns per row per SM |
  **H4 confirmed, H5 refined, H6 confirmed, H7 confirmed.** TMA is not capped: 1D bulk copies of >= 8 KB, or several
  issuing lanes, run at the DRAM roof (4.4 TB/s) even with 64 KB in flight and 1 CTA/SM. **Cost model: each TMA
  warp-instruction costs the issuing warp ~110-130 ns** (1 lane x 2 KB = 2.4 TB/s; 2 independent issuers or 8 lanes in
  one instruction = 4.3-4.4). Tensor-map row copies serialise in the TMA unit at ~30 ns each per SM.
  wsk v1's producer issued ~4 TMA warp-instructions per stage (codes, scales, 2-8 x-row loops): ~0.6-0.9 us per 18 KB
  stage = P6's 2.78 TB/s, P2's 1.6 (16 instructions / 9-17 KB). x rows per task = cn x 64, so at cn >= 4 the row path
  also hits the 30 ns/op TMA-unit limit. Also measured (sm_90a SASS of V6): the consumer runs ~98-117 instructions per
  k64 step (~25-29 per code word, board 21.6). Per-wgmma descriptor rebuild + 2 R2UR, and slot / modulo address math.
  **wsk v3 plan:** (1) weights [e][tile][k64][2 KB codes + 256 B scales]: one bulk copy per consumer per stage, NC lanes
  in ONE TMA instruction per stage; (2) x via cp.async by WG0 warps 1-3 into the swizzled layout. Each thread runs
  wait_group, fence.proxy.async, then a per-warp arrive on full (no per-row TMA); (3) consumer diet: role dispatch on
  a __shfl_sync'd warpgroup index (uniform datapath for descriptors), RW 2 option (2 m64 tiles share one descriptor and
  one B tile).
- **wsk v3 built (13:15-13:50 UTC; r20/wsk_post.py).** (1) weights per (64-row tile, k64) one 2304-B block (4 rb x
  512 B codes, 4 x 64 B scales): 1 TMA warp-instruction per stage. (2) x by cp.async from WG0 warps 1-2: wait_group,
  fence.proxy.async, per-warp arrive on full. **XP <= S - 2 is required**: release(v) waits for stage v+1's first wgmma
  wait. The first build with XP = S - 1 deadlocked locally and the bounded-spin trap caught it. (3) Before a DFL poll that may block, the x warps flush
  pending arrivals. (4) Role dispatch on a __shfl_sync'd warp index: descriptors in uniform registers, 4 HGMMA back to
  back, ~81 instructions per k64 step (~20 per code word). **Stage 2** DFL release warp (warp 3; per-thread done
  arrivals + dfree back-pressure; fence.acq_rel.gpu + red.relaxed.gpu per task). **Stage 3** wsk as K2 (GT 0; x warps
  griddepcontrol.wait or rdy acquire poll; weight producer streams W2 from the start). **Stage 4** fused persistent K1 +
  K2 launch (GT 2; phase B round robin continues phase A's so a CTA's total is ceil/floor((T1+T2)/G); W2 streams while
  K1 drains; no K2 launch). sm_90a: all variants 66-92 regs, 0 spill, STACK 0.
- Local gates (sm_120 emulation, S <= 3 locally): t_wsk ALL OK for K1-only (df 0 / 1), K1 + wsk K2 (df 0 / 1), fused
  (18 sizes 1-181 x normal / skewed, eager + graph x 3 fresh inputs); poison K1 -> board DFL K2: 0/52 (control 52/52);
  fused: 0/52 (control below); logs r20/logs/t_wsk_v3.log, t_wsk_k2.log, local_batch_f.log, poison_v3.log.
- **Superseded by the H200 session: Check 3 (first of 10-28) is now the exact candidate r20/cand_r20_fa.py (md5
  82ac212a).** Hypothesis: 5/5, no `[wsk] bucket ... keeps` lines, prepare ~110-120 s, bs128 ~2.24 (x1.068), bs256 ~2.36
  (x1.12), the other shapes unchanged, geomean ~1.98-2.0 (board 1.930). The r20d text below is kept as written:
- (was) Check 3 = r20d lab (r20/cand_r20d_lab.py = FC + wsk v3 +
  r20/r20d_post.py; timed = FC).** FULL at bs 16 / 32 / 8 / 128 / 64 / 12: B, B0, A* (wsk K1 + board K2, df 0 / 1), W* (wsk
  K1 + wsk K2), F* (fused), with K1 alone (B0's K1 vs wsk K1 + probes P1 / P6) and K2 alone (B0's K2 vs wsk K2).
  **Hypotheses:** (H8) the v3 probes reach >= 4.2 TB/s (W13 bytes) at bs16 / 32: one TMA instruction per stage, so the
  r20b roof applies; (H9) best wsk K1 alone <= 0.92 x K1b at bs16 / 32; (H10) F* beats B FULL by >= 5% at 8 / 16 / 32
  and >= 10% at 128; (H11) at bs256 HWc / HWk beat H (FC's hybrid) by >= 1%; (H12) the EP entries beat their EP 0
  twins at KS 4 / 2 by >= 3% (epilogue off the consumers); (H13, M7) R0 (launch + routing) <= empty + 3 us. Decision: a scored bucket with an entry >= 1% better than B (mean and median) -> freeze
  cand_r20_fa.py (per-bucket entries, board fallback) and run check 4 on the exact file; H8 refuted -> H200 ncu on
  the producer; H8 holds but H9 fails -> consumer diet (RW 2) and the H200 stall analysis.
- Sanitizers (local, r20/san_wsk.py + r20/gate_san_wsk.sh, written by a Sonnet subagent and reviewed; log
  r20/logs/gate_san_wsk.log). **memcheck 0 errors, synccheck 0 errors** (bs 8 / 16 / 33; df 0 / 1; K1 + wsk K2), results
  correct, rdy 0.
  **racecheck is not usable for this protocol:** on the exact build it reports RAW pairs (x-warp cp_async16 -> consumer
  lds32 on the emulation path). The chain is: writer wait_group, fence.proxy.async, __syncwarp, lane-0 mbarrier arrive
  (release); consumer try_wait (acquire). This is the known mbarrier blind spot (attention WV9 review). The tool
  does model cp.async completion: its "invalid memcpy_async synchronization" label appears only on the WSK_CTRL=2
  control (x arrives before wait_group).
  The launch failures under racecheck were the bounded spin trapping from the ~100x slowdown. WSK_SPIN (a macro,
  default 26) is now raised to 31 for sanitizer builds. Functional positive controls without a sanitizer (WSK_CTRL
  builds must give wrong results) are in r20/local_gate_final.sh. On Hopper the B operand is read by wgmma (async
  proxy), which racecheck does not see at all.
- **Final local gate on the current code (14:06-14:10 UTC, r20/local_gate_final.sh, log r20/logs/local_gate_final.log):**
  - t_wsk ALL OK for K1 + board K2 df 0 / 1, K1 + wsk K2 df 0 / 1, fused (14 sizes 1-181 x normal / skewed, eager + graph
    x 3 fresh inputs, vs r19 path <= 7e-4).
  - Poison 0/52 for every DFL edge (board DFL K2, wsk K2, fused); controls 52/52.
  - Functional positive controls without a sanitizer: WSK_CTRL=1 (early release) 4/4 wrong, WSK_CTRL=2 (early x arrival)
    3/4 wrong.
  - r20d lab smoke: every entry correct (eq <= 4.9e-4), including bs1. Local timings are meaningless (DRAM-bound card).
  - New in the code since r20c: division-free x mapping (thread = chunk cc of rows n0 + 8 m, cached row pointers); the
    fused phase-B rotation; WSK_SPIN / WSK_LOCAL_KPS test knobs; the rdy reset in _run_chunk on exceptions (Grok low 3).
  - r20/freeze_r20.py folds Grok's lows 1-2 into the copied FC text.
- **Frozen-file gate harness (Sonnet subagent, reviewed): r20/rev/gate_frozen.sh <twin>** (twin =
  `python3 r20/rev/mk_twin.py <frozen.py> <twin.py>`: frozen + MKW_LOCAL_S 4 / WSK_LOCAL_S 3 / WSK_LOCAL_KPS 1). Sections:
  - G1: t_wsk, 30 sizes x 2 dists; a vacuity check fails it if a table bucket falls back;
  - G2: judge-like replays via r18/rev/jl_rev.py, 20 shapes x 6;
  - G3: poison REAL + CONTROL;
  - G4: late failures via latefail_wsk.py (build 45 s / repack / selftest);
  - G5: memcheck + synccheck of every table entry via r20/rev/san_fused.py.
  Run: `OKC_MEM=10G ../../dev/gpurun bash r20/rev/gate_frozen.sh r20/rev/<x>_twin.py`.
  **It found a real bug:** the wsk self-test indexed sizes[1], so bucket 1 (sizes [1]) raised IndexError and silently
  kept the r19 path. Fixed (sizes[len // 2]). Rerun on the fixed trial file r20/cand_r20_try.py (fused at 1 / 8 / 16 /
  32 / 128; log r20/logs/gate_frozen_try2.log): **ALL SECTIONS OK** (G1 0 fallbacks; G2 20/20; G3 0/64, control
  58/64; G4 all 3; G5 memcheck 0, synccheck 0). RW 2 local (r20/logs/local_rw2.log): t_wsk ALL OK x 3 configs,
  fused poison 0/52, control 45/52.
- **SASS ordering audit (r20/rev/sass_wsk.py, Sonnet subagent, reviewed; log r20/logs/sass_wsk.log)**, sm_90a, all 11
  non-probe kernels of r20d:
  - (A) the DFL release: every REDG.E.ADD.S32.STRONG.GPU is preceded, on every path, by MEMBAR.ALL.GPU after the done
    try_wait;
  - (B) the inter stores (STG.E.U16) precede the done arrive on every path;
  - (C) wsk K2 / fused phase-B inter LDGSTS follow an acquire load (LDG.E.STRONG.GPU + CCTL.IVALL, df 1) or ACQBULK
    (df 0, pdl 1); the phase-A LDGSTS (hidden rows) need none;
  - verdict: ALL PASS, with 15 / 15 in-memory mutation controls detected (MEMBAR / done wait / arrive / CCTL / ACQBULK
    / strong loads removed, store after arrive);
  - 0 STACK / LOCAL everywhere. Assumption A1 (expert id never the -1 sentinel) holds: decode_task returns 0-31.
- **HW entry (bucket 256): r19's hot / cold split with the cold experts on fused wsk.** mkw_split, then wsk fused on the
  cold ids, then mkw K1 / K2 hot (W128, PDL with exit waits), then the combine (nrdy 32). It is a WS_TABLE entry, so
  it is self-tested after mkw and wsk are built. Local t_wsk at bucket 256 (bs 182-361, thr 32 / 24, RW 1 / 2): ALL OK
  (r20/logs/t_wsk_hw.log). In r20d as HWc / HWk against H (FC's own bucket-256 hybrid) and Fc / Fk (fused on every
  expert). r20d local smoke, all 8 sizes: every entry correct, lab done (r20/logs/t_lab_d_256.log).
- **EP (14:50 UTC): epilogue warp mode** (10th key element, default 0).
  - Why: in the sm_90a SASS, at KS 4 the ksi = 0 warpgroup ran the reduction + SwiGLU + stores (~300-500 instructions
    per warp per task, against ~1360 for its mainloop). It is the slowest consumer, and the shared ring paces all
    consumers to it.
  - EP 1: every consumer writes its accumulators to smem (red_full, one arrival per thread) and goes on. WG0 warp 3
    waits, sums the KS slices, stores (SwiGLU -> inter / y), arrives red_empty, then for a K1 task with dflow runs
    __syncwarp + lane-0 fence.acq_rel.gpu + red.relaxed. No done / dfree ring.
  - Registers drop: fused KS4 / NT16 90 -> 80, RW 2 74, K1 / K2 66.
  - Local (r20/logs/local_ep.log): t_wsk ALL OK for fused EP (buckets 1 / 8 / 16 / 32 / 128 incl. RW 2 and KS 1) and
    separate K1 + K2 EP (df 0 / 1); poison 0/52 (controls 52/52, 36/52).
- **Final r20d for check 3** (r20/cand_r20d_lab.py, 18 variants, judge build ~50 s, prepare ~225 s est.):
  - sizes in priority order 16, 1, 32, 8, 128, 256, 64, 12;
  - entries B, B0, A* (wsk K1 + board K2), W* (wsk K1 + wsk K2), F* (fused: Fa KS4 / NT16, Fc KS1 / NT32, Fe KS2,
    Fh KPS4, Fi 2 CTA/SM, Fj / Fk RW 2), F*E (EP: FaE, FcE, FeE, FjE), H / HWc / HWk at 256;
  - K1 / K2 alone, probes P1 / P6 (producer side) and R0 (launch + routing only: M7);
  - local smoke OK (r20/logs/t_lab_d_ep.log).
  - **SASS audit, EP build (r20/rev/sass_wsk.py updated by a Sonnet subagent for the 10-int layout + EP checks, reviewed;
    logs r20/logs/sass_wsk_ep.log, sass_wsk_ep2*.log):**
    - all 18 kernels parse; every EP 0 kernel keeps A / B / C PASS;
    - EP 1, first build: A-EP was WEAK. ptxas had lowered the epilogue warp's converged __syncwarp() to a bare
      BSYNC reconvergence, so the cross-lane order (stores < MEMBAR.GPU < REDG) rested on in-order issue. It is
      correct per the PTX model (the same pattern as the board's reviewed per-warp release), but not provable from SASS;
    - fixed by an explicit named barrier private to the epilogue warp (`bar.sync 1, 32`, BAR.SYNC 0x1, 0x20 in the
      SASS before MEMBAR.ALL.GPU and the REDG). A-EP is now **PASS** on all 4 EP kernels; B-EP and C PASS;
    - selftest 51 / 53 mutations detected. The 2 misses are an outdated selftest expectation ("remove the last warp
      sync": another sync remains), not a kernel issue;
    - wsk module hash is now 123774cdab2c (r20d + all three profiling candidates).
- **RW (14:12 UTC): rw adjacent 64-row tiles per consumer warpgroup** (9th key element, default 1). The RW tiles share
  the stage cursor, the B descriptor and the wgmma fence / commit / wait; the producer still issues ONE TMA instruction
  per stage (NC x RW lanes); tasks = RG x RW tiles. sm_90a: RW 2 at NC4 / NT16 78-88 regs, NC4 / NT32 96 (cap, 0 local),
  NC3 / NT32 128. In r20d as Fj (4,2,2,4,16,rw2) and Fk (4,1,2,4,32,rw2). r20d now has 15 variants (judge build ~40 s).
- Sanitizer subagent result reviewed (above). Frozen-file gate harness (r20/rev/gate_frozen.sh + mk_twin.py +
  latefail_wsk.py + san_fused.py) and the SASS ordering audit (r20/rev/sass_wsk.py) are being built by two Sonnet
  subagents.

**HANDOFF round 12 (agent 10:20 -> 17:00 UTC 10-27; board cand_r18_fb.py 1.912x scored 388ba81a).
Submit candidate = `cand_r19_fc.py` (md5 7e0bf974 = r19/cand_r19_fc.py = h200/candidates/moe_w4a16/round12/00_r19_fc.py):
exact-file check 5b993804feaf4d88 = 1.928x [1.899, 1.957], 5/5, prepare_s 105.2, okc_hash MATCH (dev/okc_hash.py); bs256 2.109
(board-era ~1.90).** What it is: cand_r18_fc.py (checked 72ff1b0b 1.896x; first 2687 lines byte-identical) + "mkw" = prefill
F4's ckw decode-once NVFP4 RS-wgmma pair ported to this problem (W128 = 2 warpgroups x 64 rows, <= 128 pairs per task,
8-stage cp.async ring) + a hot / cold hybrid: at buckets 256 / 512 / 1024 experts with > 32 pairs run on mkw W128, the
rest on the board's DFL kernels over masked ids (bucket 256: the bucket-128 a2 DFL3 kernels; 512 / 1024: their own a4
DFL3 kernels); bs 1025-2048 run W128 in one pass. Buckets 1-128 unchanged. Paired in-prepare gains (FULL us, mean /
median vs the board path): bs192 -14.8 / -13.8, **bs256 -33.7 / -35.0 (-11%)**, bs300 -25.3 / -22.4, bs384 -31.8 / -38.5,
bs512 -68.7 / -52.4, bs800 -130, **bs1024 -277 (-31%)**, bs1100 -305 (-32%, one pass), bs1536 -521 (-40%).
Checks today: 7 of 8 (r19a, r19b, FA 1a344e06 1.903, r19c, FB 956bb420 1.926 / 1.914, r19d, FC); 1 kept in reserve for a
fix-and-recheck after the pre-submit reviews. FB (md5 3b410ec7) is the fallback candidate (bucket 256 cold = a4).
Local gate ALL OK (see "Round 12 gates" below: SASS, PDL / DFL poison with controls, sanitizers with controls,
eager + graph 34 sizes, judge-like replays at every required size, late-failure prepare). Not submitted by this agent.

**r19 FC review guide (cand_r19_fc.py = cand_r18_fc.py + r19/mkw_post.py (lines 2689-3678) + r19/table_fc_post.py).**
- 2701 _MKW_CUDA: a second load_inline module (sm_90a on Hopper; local sm_120 = mma.sync emulation of each wgmma over
  the same smem tile). 2824 build_routing = the board's (same pairs, order, first-slot rule), + hthr (2850: experts with
  <= hthr distinct tokens get count 0 -> skipped by the hot kernels). 2947 mkw_pass = ckw_pass with pair rows from
  s_tok (K1 x row = pair >> 3, inter / y row = pair), L13 dequant13, a __syncthreads before each task (previous task's
  stages drained), wfirst (3001): K2's first task issues its first P stages' weights, then griddepcontrol.wait, then the
  inter tile (the extra P commit groups keep cp.async.wait_group<P-1> exact: at step k groups 0 .. P+k are complete,
  and stage k's inter is group P+k (k < P) or 2P+k-P = P+k (k >= P)). 3117 mkw_gemm: griddep_launch, routing in every
  CTA, static order t = b, b+G, ... (expert, 128-row group, 128-pair chunk; chunk fastest), 3157 every CTA waits
  (griddepcontrol.wait) before exit when launched under PDL (a.pdlx) - a board CTA without tasks exits without
  waiting, so with the mkw kernels last each wait implies the whole chain before it is complete. 3162 mkw_split (1 CTA):
  ids with hot experts' routes masked to -1, same count rule (distinct tokens). 3244 mkw_gemm host: pdl 0 plain / 1 PDL
  + pre-x wait + exit wait / 3 PDL + exit wait / 2 test-only control (no waits; never used by kernel_fn).
- 3382 _mkw_repack_one: lossless natural-k permutation of the given NVFP4 bytes (rows in the board's order, codes of
  zero-scale groups zeroed = their value; scales = the given E4M3 bytes permuted) -> a second copy (~0.9 GB).
- 3469 _kw_fused: plain (K1 spec, K2 spec) or hybrid ("H", thr, cold K1, cold K2, hot key, hot key, cold pdl field):
  split -> board K1 cold (plain launch; DFL release) -> board K2 cold (PDL; DFL poll) -> mkw K1 hot (pdl 3) -> mkw K2
  hot (pdl 1) -> the board's combine (PDL; resets the DFL counters when the cold pair ran DF).
- 3524 _mkw_prepare: build, occupancy per bs (1..2048), repack, then per entry: max runnable bs (shared memory), 3
  self-test sizes vs the fp32 torch path (< 1e-2), graph capture + 2 replays vs eager (< 1e-3); any failure -> that
  bucket keeps the board path (counters zeroed); any exception -> mkw off. 3643 _run_chunk / 3654 kernel_fn: kw entry
  of the bucket if present and KW_MINBS <= bs <= kw_mx, else the board's _fused; bs 1025..kw_mx[2048] one pass.
- Stale comment (no effect): 3320 "MKW_MAX_BS ... largest bucket" predates the KW_BIG pseudo-bucket (3323).
- Judge-only: the a4 cold kernels of buckets 512 / 1024 (sm_120 smem), W128 at S=8 (local twins use S=4) and the
  one-pass > 1024 on W128 (local: Wm64); covered locally by the twins listed in the gates, on the judge by the
  prepare self-tests + checks FA / FB / FC.

**Round 12 gates (FC; logs in r19/logs/):**
- sm_90a SASS of the mkw module (moe_mkw_3d7a23a2fbac = FA / FB / FC's): K2 wfirst = weight LDGSTS -> ACQBULK -> inter
  LDGSTS in all 4 NTC instantiations; both EXITs after the task loop, ACQBULK before EXIT under pdlx (r19/rev/sass_mkw.py).
  Board module source == cand_r18_fc.py's (sha1 d543598aca1c): its DFL SASS audit of round 11 holds.
- PDL poison: mkw K1 -> K2 (poison_a.log) 0/25 real, 22/25 control; hybrid HD chain (gate_hd.log) 0/40 real with rdy 0,
  board-K2-no-poll control 12/12, mkw-no-wait control 7/12.
- Local correctness on the emulation path (sm_120, S = 4): t_local1 (30 cases, every r19a variant shape), t_local_b
  (42: hybrids incl. thr 0 / 100000, W128 / Wm64 / W4c), t_local_c (34: HD hybrids + one-pass 1025-1300): ALL OK;
  jl_c_local (25 shapes x 8 judge-like replays, adversarial routings): ALL OK, rdy 0 after every replay.
- racecheck exact: gate_san_b.log (H4 bs40, H16 bs128 skewed, W128 bs200, W4c bs300) 0 hazards; gate_san2.log (HD4
  bs24, HD16 bs128 skewed, H0 bs40 all8, one-pass Wm64 bs1100 dup) 0 hazards, rdy 0.
- memcheck exact (gate_san2: those items + W128 bs300 skewed) 0 errors; synccheck exact 0 errors. Positive controls:
  per-k64-step barrier removed -> racecheck RAW hazards (invalid memcpy_async synchronization) on the ring; tiny tool
  controls synccheck 128 errors / memcheck 257 / racecheck 1024 hazards. The per-task-barrier control reports 0: that
  barrier is redundant (a task's prologue writes ring slots 0..P-1, last read at steps 64-S..64-S+P-1, before the barriers
  of the previous task's last two steps on both paths - lds on emulation, wgmma groups <= k-2 complete after step k-1's
  wait<1> on Hopper), kept as a margin.
- FC exact twin (r19/rev/fc_twin.py = cand_r19_fc.py + MKW_LOCAL_S 4 + inert review hooks; gate_fb.log): locally bucket
  256's hybrid (a2 cold + W128 hot) runs exactly (kw_mx 484); 512 / 1024 / 2048 keep the board path (a4 cold / W128 S8
  do not fit sm_120: judge-only, self-tested in FA / FB / FC prepare). G1 eager + graph (3 fresh inputs) + vs board, 34
  sizes 1-2048 x normal / skewed: ALL OK. G2 judge-like replays (jl_rev, 6 fresh inputs each, cold L2, reference every
  replay) at bs 1, 8, 16, 32, 33, 64, 128, 129, 256, 257, 384, 512, 700, 1024, 1100 + skewed 1 / 16 / 32 / 128 / 256 /
  1024 + all8 8 / 700, dup 33, hot1 128, nolocal 257: ALL OK, rdy 0 after every replay. G3 late failures: mkw build
  raising after 45 s -> prepare 47.6 s locally (judge: board ~57 s + ~45 s), board path everywhere; repack raising and
  self-test launches raising -> board path; outputs correct at bs 1 / 33 / 257 / 1100 in all three. Judge prepare_s:
  FA 102.8, FB 88.1, FC 105.2 (board build 46-57 s + mkw build 38-46 s).
- Inherited (unchanged from FC-r18): if the board build itself failed late, prepare falls back to SGLang Marlin, which
  JIT-compiles on a cold container (~217 s; decode finding): ~57 + 217 = ~274 s, under 300 s but close; mkw adds
  nothing on that path (it runs only in fused mode).
- **Next (needs Yannic's go for a new round):** (1) submit decision for FC (pre-submit Opus + Kimi reviews; 1 check kept
  for a fix); (2) r19/cand_r19e_lab.py prepared (timed = FC): a2-cold thresholds 24 / 40 / 48 at 256, a2 vs a4 cold
  split inside bucket 512 (384 / 600 / 700), very-hot-only hybrid at 128 / 160 (HD64a / HD96a); (3) the dedicated
  warp-specialized wgmma kernel (see "Why the plain ckw port loses" above) is the lever for bs 8-128.

**Round 12 (r19): port prefill F4's ckw (decode-once NVFP4 RS-wgmma pair) as "mkw" for the large buckets.**
- mkw = r19/mkw_post.py appended to cand_r18_fc.py (r19/make_r19.py): a second load_inline module (sm_90a; local sm_120 =
  mma.sync emulation over the same smem tiles), the board's build_routing in every CTA (same pairs / order / first-slot
  rule), inter / y = the board's pair-indexed buffers, K3 = the board's combine (PDL, nrdy 0: no DF counter on this
  path), static task order (task = expert, 64-row x NCW x RW row group, chunk of <= NTMAX pairs; chunk fastest), K2
  issues its first P stages' weights before griddepcontrol.wait and the inter tile after it (SASS: LDGSTS W, ACQBULK,
  LDGSTS x). Lossless natural-k repack (_mkw_repack_one, the board's L13 POS / dequant13), second copy ~0.9 GB.
  sm_90a ptxas (local nvcc 13.4): 0 spills; regs W64 104, W128 139, W2r (RW 2) 181-185, Wm2 (2 CTAs/SM) 80; build 27 s.
- Local (r19/t_mkw.py on r19/cand_r19_local.py, S capped at 4): 15 sizes 24-1100 x normal / skewed, every variant shape
  + both mixed orders: vs fp32 reference 2.5e-3 (= board), vs board <= 5.9e-4, graph replay with 3 fresh inputs: ALL OK.
- **Check 1 = r19a lab (r19/cand_r19a_lab.py; timed = FC's table = 2nd FC sample).** In prepare, bs 256 / 128 / 512 /
  1024 / 384 / 700 / 64 / 32, 5 routings x 3 rounds x 2 orders, graph + cold L2, every entry checked vs B and the fp32
  reference: B (board path, DFL), B0 (board kernels, DF off), W64 / W128 / W2r / W12 / Wm2 (mkw pairs (ncw, rw, ntmax, S,
  minb) = (2,1,64,8,1) / (2,1,128,8,1) / (2,2,64,6,1) / (2,1,64,12,1) / (2,1,32,8,2)), W64b (mkw K1 + board K2), bW64.
  **Hypothesis H1:** the best W pair beats B FULL by 5-15% at 512 / 700 / 1024 (16-64 pairs per expert: the MMA +
  B-fragment work mkw removes is largest there) and by 3-8% at 256; ties or loses at 128 (6-8 pairs per expert; B's DFL3
  overlap is worth ~6.7 us) and loses at 32 / 64 (no k-split -> fewer, longer tasks). K-alone splits the gain between
  K1 and K2. Decision: adopt per bucket only where the best entry beats B by >= 1% FULL in mean and median.
- **r19a 31f42241d52b4961 returned 10:45: timed (FC) 1.887x [1.859, 1.916], 5/5, prepare_s 138.7** (2nd FC sample: 1.896 /
  1.887; judge us bs1 33.2 | bs16 107.0 | bs32 135.4 | bs8 74.6 | bs128 220.3 | bs256 315.0). mkw build 49.7 s (10
  variants), judge regs W64 133, W128 187, W2r 243, W12 133, Wm2 96, 0 spill. Every entry eq <= 4.2e-4 vs B, ref <= 5.1e-4.
  FULL us (B mean; deltas mean / median vs B):
  | bs | B | B0 | W64 | W128 | W2r | W12 | Wm2 | W64b | bW64 |
  |---|---|---|---|---|---|---|---|---|---|
  | 32 | 142.0 | +5.9 | +122 | +108 | +85 | +145 | +67 | +84 | +44 |
  | 64 | 168.9 | +9.1 | +145 | +128 | +101 | +172 | +82 | +102 | +51 |
  | 128 | 230.7 | +5.8 | +184 | +164 | +119 | +222 | +87 | +133 | +64 |
  | 256 | 319.5 | +5.5 | +109 | +79 / +90 | +73 | +144 | +38 | +81 | +37 |
  | 384 | 385.0 | +7.6 | +93 | +61 | +48 | +131 | +30 | +75 | +30 |
  | 512 | 499.7 | +6.7 | +58 | +20 / +13 | +1 / +8 | +99 | +11 | +58 | +6 |
  | 700 | 593.7 | +0.2 | +16 | **-39.3 / -34.4** | -33 / -26 | +58 | +5 | +31 | -13 |
  | 1024 | 881.6 | +4.1 | -99 | **-224 / -217 (-25%)** | -158 | -52 | -28 | -27 | -68 |
  K-alone (K1 / K2 vs B0's kernels): bs256 K1 207.0: W128 +51, W2r +41, Wm2 +28, W12 +97; K2 119.0: W128 +22, Wm2 +15.
  bs1024 K1 541.9: W128 -123, K2 331.4: W128 -111. bs700 K1 W128 -10 / K2 -33; bs512 K1 W128 +21 / K2 -11.
  **H1 refuted for the scored shapes; confirmed for bs >= ~700.** Reading: mkw's per-k64-step structure (one CTA-wide
  barrier, 8 warps/SM, 4.5 KB of weights per stage) is latency-bound when the tiles are thin (bs256: W128 K1 ~1.8 TB/s);
  more stages make it worse (W12 > W64), more warps / rows per barrier better (Wm2, W2r) - so it is not memory-level
  parallelism. It wins where hot experts have hundreds of pairs: one decode per 128 pairs (the board's a4 tiles decode
  every 32) and wgmma N = 128. bs1024 B (881.6) is the board's weakest point (judge-like lead 1.21x in the rental).
- PDL poison gate of the mkw K1 -> K2 edge (r19/rev/poison_mkw.py on the hooked twin, MKW_REVSLOW=1: every 5th K1 CTA
  sleeps 40 us per task; inter / y NaN-filled per call): pdl 1 (real) 0/25 poisoned at bs 64-512; pdl 2 (PDL launch
  without the wait, negative control) 22/25 poisoned.
- **Hybrid "H<thr>" (r19/mkw_post.py):** mkw_split (1 CTA) masks the routes of experts with > thr distinct tokens to -1
  -> board K1 / K2 (DF off) run the cold experts on the masked ids; mkw K1 / K2 (W128, build_routing with hthr: only
  experts with > thr tokens) run the hot ones; same pair-indexed inter / y, combine on the original ids. Chain: split ->
  board K1 cold -> board K2 cold (PDL) -> mkw K1 hot (PDL, waits only before exit) -> mkw K2 hot (PDL, waits before its
  inter loads and before exit) -> combine (PDL). Every mkw CTA now executes griddepcontrol.wait before exit when
  launched under PDL (a.pdlx), because a board kernel CTA without tasks exits without waiting: with mkw kernels last,
  each wait implies the whole chain before it is complete. Also new: bs 1025-2048 run in one pass when the top bucket
  is all-mkw (MKW_MAX_BS 2048; the board splits into 1024-chunks, reading every weight twice at bs1100).
- **Check 2 = r19b lab (r19/cand_r19b_lab.py; timed = FC's table, 3rd FC sample).** Entries per size: B, B0, H16 / H32 /
  H64 (hybrid, hot = W128), W128, W4c (4 warpgroups, 256 rows / task, 96 regs) and Wm64 (NT64 at 2 CTAs/SM, 106 regs)
  as latency probes. Sizes 256, 128, 1024, 512, 700, 384, 600, 1100 (B = two 1024-chunks... = kernel_fn), 1536.
  **Hypotheses:** (H2) at bs256 the best hybrid beats B by >= 3% FULL (the hot expert's 45-234 pairs are decoded 2x by
  W128 instead of ~8x by the a4 tiles; split + 2 extra kernel boundaries cost ~6-8 us), at bs128 it ties (hot experts
  18-84 pairs); (H3) the W128 / board crossover lies between 512 and 700 (r19a: +20 at 512, -39 at 700) -> a kw
  threshold inside bucket 512; (H4) one-pass W128 at 1100 / 1536 beats the chunked board by >= 30%; (H5) W4c / Wm64
  (more warps per SM) beat W128 at bs256 K-alone (r19a: more warps per barrier helped) but not at 1024.
  Decision: hybrid adopted at a scored bucket only with >= 1% FULL mean and median win; W128 for bs >= the measured
  crossover; one pass above 1024 if H4 holds.
- **r19b 9584e67bcb84489b returned 10:57: timed (FC) 1.898x [1.870, 1.927], 5/5, prepare_s 121.3** (3rd FC sample:
  1.896 / 1.887 / 1.898; judge us 33.0 / 103.8 / 134.7 / 75.6 / 224.4 / 324.8). mkw build 47.8 s (6 variants); W4c 128
  regs, Wm64 128 regs + 8 B local (spill-ish), W128 187. FULL us, B mean, deltas mean / median:
  | bs | B | B0 | H16 | H32 | H64 | W128 | W4c | Wm64 |
  |---|---|---|---|---|---|---|---|---|
  | 128 | 229.6 | +5.7 | +26.9 | +21.2 / +20.3 | | | | |
  | 256 | 317.7 | +5.1 | -0.6 / +7.5 | **-13.3 / -11.1** | -3.3 / -11.5 | +90 | +82 | +53 |
  | 384 | 383.5 | | | **-21.3 / -25.4** | +6.3 | +72 | | |
  | 512 | 496.7 | +6.5 | | **-54.7 / -39.2** | -38.3 / -41.7 | +27 | | |
  | 600 | 549.6 | | | **-99.6 / -64.9** | | -26 / +20 | | |
  | 700 | 593.2 | | | **-96.6 / -90.2** | | -33 | | |
  | 1024 | 881.2 | +1.7 | | **-272.9 / -270.1** | -218 / -253 | -226 | -166 | -185 |
  | 1100 | 956.2 (2 chunks) | | | | | **-304.7 / -294.2 (one pass)** | | |
  | 1536 | 1304.0 (2 chunks) | | | | | **-520.7 / -529.2 (one pass)** | | |
  K-alone bs256 K1 (B0 204.7): W128 +59.5, W4c +50.5, Wm64 +33.9; K2 (118.5): +26.0 / +29.5 / +15.4. bs1024 K1 (538.7):
  W128 -123.7, W4c -80.4, Wm64 -93.6.
  **H2 confirmed at 256 (-4.2% / -3.5%), refuted at 128 (+9%: hot experts 18-84 pairs, split + 2 kernel boundaries + DF
  off cost more than the hot decode saves). H3: W128 alone crosses near 600; the hybrid wins from 256 up. H4 confirmed
  (-32% / -40%). H5 partly: more warps per SM (Wm64 2 CTAs/SM, W4c 16 warps) help mkw at 256 but not enough; at 1024 the
  wide N tile (W128) wins.**
- **FA = r19/cand_r19_fa.py (r19/freeze_r19.py + r19/table_fa_post.py): FC + mkw (W128 K1 / K2 only) + KW_TABLE {256,
  512, 1024: H32 (cold = the bucket's board kernels, DF off), KW_BIG 2048: W128 one pass for 1025-2048}.** Buckets 1-128
  unchanged (board, DFL). Every kw entry self-tests in prepare (3 sizes vs fp32, graph replay) and falls back to the
  board path on any failure. Local: the exact cold kernels of 256-1024 (a4 K1) do not fit sm_120 (as before: judge-only);
  the hybrid / one-pass code paths are covered by r19/cand_r19b_local.py (42 cases ALL OK, cold = locally fitting board
  kernels, thr 0 / 4 / 16 / 100000) and racecheck exact (r19/rev/gate_san.sh: 0 hazards on hybrid bs40 / bs128, W128 bs200,
  W4c bs300).
- **Check 3 = FA exact file.** Hypothesis: 5/5, no "[mkw] bucket ... keeps the board path" lines, prepare ~90-110 s,
  speedup ~FC x 1.006 (bs256 -3.5%, everything else = FC) ~ 1.90-1.91.
- **FA 1a344e0668fe40e4 returned 11:04: 1.903x [1.874, 1.931], 5/5, prepare_s 102.8, all 4 kw buckets passed their
  self-tests (256 / 512 / 1024 / 2048, worst 5.1e-4), mkw build 44.9 s (2 variants), content_hash 3b71e181.** Per shape
  vs the FC mean of 3 samples (1.896 / 1.887 / 1.898): bs1 2.343 (+1.1%), bs16 1.778 (-0.4%), bs32 1.519 (=), bs8 1.866
  (-1.3%, unchanged path: noise), bs128 2.062 (+0.8%), **bs256 1.949 (+2.6%)**; geo 1.903 vs 1.894 (+0.5%). H confirmed.
- sm_90a SASS (r19/rev/sass_mkw.py, local nvcc 13.4) of FA's W128 K1 / K2: 4 wfirst prologues each = weight LDGSTS
  (stage offset >= XB) -> ACQBULK -> inter LDGSTS (offset < XB); 2 EXITs, both after the task loop: @!P0 EXIT on
  pdlx == 0 (c[0x0][0x254] = Args.pdlx), else ACQBULK, EXIT. 139 regs, STACK 0, LOCAL 0 (judge nvcc: 187 regs, 0 spill).
- Deadlock freedom of the hybrid chain: a PDL dependent launches only after every CTA of its predecessor started, so a
  waiting mkw CTA (exit wait / first-task wait) never holds resources a still-unscheduled predecessor CTA needs.
- **Check 4 = r19c lab (r19/cand_r19c_lab.py = FA (current mkw_post, identical CUDA) + r19/r19c_post.py; timed = FA =
  2nd FA sample).** HD<thr> = hybrid with the cold pair's DFL dataflow (board K1 releases, K2 polls, combine resets;
  local r19/cand_r19c_local.py: 34 cases ALL OK incl. thr 0 / 100000 / one-pass). **Hypothesis H6:** HD32 beats H32 by
  ~5 us at 256 / 512 (B0 - B = 5-6 us: the cold pair loses its overlap without DF) and the best threshold at 256 lies in
  24-40. Decision: FB = FA with HD<best> where HD beats H32 by >= 1% FULL (mean and median) at the scored 256.
- **r19c 33ff24e0f1c4491b returned 11:15: timed (FA) 1.905x [1.876, 1.933], 5/5, prepare_s 115.4** (2nd FA sample:
  1.903 / 1.905; bs256 1.947 / 1.949). FULL us vs B (mean / median):
  | bs | B | H32 (FA) | HD32 | other |
  |---|---|---|---|---|
  | 128 | 230.2 | | +10.1 / +8.6 | HD48 +7.5 / +6.9 |
  | 192 | 283.0 | +6.7 / -0.7 | +2.1 / -1.7 | |
  | 256 | 317.0 | -13.4 / -10.9 | **-21.2 / -15.4** | HD24 -14.0 / +0.3, HD40 -17.8 / -15.3, HD48 -13.3 / -14.7 |
  | 300 | 335.2 | -6.5 / -11.9 | **-17.4 / -20.3** | |
  | 384 | 383.4 | -21.6 / -25.9 | **-32.2 / -37.8** | |
  | 512 | 496.7 | -54.8 / -39.5 | **-69.0 / -52.5** | HD24 -67.8 / -60.0 |
  | 800 | 603.5 | -124.8 / -123.9 | **-130.0 / -130.5** | |
  | 1024 | 884.8 | -276.2 / -273.9 | **-280.5 / -283.5** | HD24 -276.5 / -272.6 |
  **H6 confirmed: HD32 vs H32 at 256 -7.8 mean / -4.5 median (-2.5% / -1.4%); thr 32 best.**
- HD local gates: r19/cand_r19c_local.py (HD at 8 / 16 / 32 / 128 incl. thr 0 / 100000, one-pass Wm64 1025-1300): 34
  cases ALL OK; judge-like replays (jl_rev on r19/rev/c_local_hook.py, 25 shapes x 8 fresh inputs incl. all8 / dup /
  nolocal / hot1 / hot4 / sparse1, cold L2, reference every replay): ALL OK, rdy 0 after every replay.
- **FB = r19/cand_r19_fb.py (md5 3b410ec7; r19/freeze_r19.py + r19/table_fb_post.py) = FA with HD32 at 256 / 512 /
  1024 (cold pair with the bucket's DFL, pdl 227 = DF 17 / FL 3).** First 2687 lines byte-identical to cand_r18_fc.py;
  mkw CUDA identical to FA's (checked 1a344e06). **Check 5 = FB exact file.** Hypothesis: 5/5, all 4 kw buckets pass
  their self-tests, prepare ~105 s, ~1.91 (FA x 1.004: bs256 -2.5%).
- **FB 956bb4202f374090 returned 11:28: 1.926x [1.897, 1.955], 5/5, prepare_s 88.1, all 4 kw buckets passed their
  self-tests, mkw build 38.6 s, content_hash bbb80c97.** Per shape: bs1 2.352 | bs16 1.793 | bs32 1.531 | bs8 1.903 |
  bs128 2.085 | **bs256 1.994** (judge us 33.1 / 104.8 / 134.2 / 74.8 / 220.2 / 307.8). vs the FC mean of 3 samples
  (1.894): bs256 +4.9% (FA +2.6%); the unchanged shapes ran +0.5..+1.9% above their FC means in this run (favourable
  draw), so FB's level is ~1.91-1.92 (board 1.912 scored). **FB = the round-12 submit candidate.**
- HD poison gate (r19/rev/gate_hd.sh on r19/rev/c_local_hook2.py = c_local twin + board review hooks): slow board K1
  (MOE_REVSLOW) + slow mkw K1 (MKW_REVSLOW), real waits: 0/40 poisoned, rdy 0 after every call (bs 12-181, normal /
  skewed / all8 / dup / hot4, thr 0 / 2 / 4 / 16 / 32); negative controls: board K2 without its poll 12/12 poisoned; mkw
  kernels under PDL without any wait 7/12 poisoned.
- **Why the plain ckw port (mkw alone) loses at bs <= 512, and what a dedicated MoE wgmma kernel needs.** Evidence
  (r19a / r19b K-alone, us): bs256 K1 board a4 205-207 vs W64 283 / W128 258-264 / W2r 248 / W4c 255 / Wm2 235 /
  Wm64 239 / W12 304; bs128 K1 board a2 156 vs W128 261, Wm2 209. (1) Not memory-level parallelism: W12 (10 stages in
  flight) is slower than W64 (6), while more warps or more rows per barrier help (Wm2 / Wm64 2 CTAs/SM, W4c 16 warps,
  W2r) -> the per-k64-step chain (cp.async wait -> fence -> CTA-wide __syncthreads -> lds -> ~70-instr decode ->
  wgmma) is latency-bound at ~600 cycles per step with 8 warps/SM. (2) Thin tiles gain nothing from wgmma: with <= 16
  pairs per expert the decode (9 integer + 4 HMUL2 + scale prep per 8 codes, identical to the board's) dominates and
  the board hides its latency with 16-24 warps/SM, register rings and k-splits. (3) The ring restarts per task (P
  stages of prologue + drain per 128-row task, 12-16 tasks per CTA). mkw wins only where N is large: one decode per 128
  pairs + wgmma N = 128 (alone from bs ~600; inside the hybrid for experts with > 32 pairs).
  A dedicated design that could beat the board at 128 / 256 on its own needs: warp specialization (1 producer warp
  with TMA / cp.async.bulk + mbarrier full / empty per stage, 2-3 consumer warpgroups with setmaxnreg; no CTA-wide
  barrier per step); a ring that runs across task boundaries (epilogue of task i overlaps the loads of task i+1);
  decode / MMA ping-pong (two consumer warpgroups alternating decode and wgmma, or decode warps writing bf16 A tiles
  for SS-wgmma); N-adaptive tasks with k-split for cold experts (N = 8 / 16, enough tasks for 132 SMs) and N = 128-256
  for hot ones; a dynamic task queue whose counter K3 resets (the DFL counter pattern). The lever behind every win
  here is the same: decode each weight once per as many pairs as possible.
- **Check 6 = r19d lab (r19/cand_r19d_lab.py = FB + r19/r19d_post.py; timed = FB = 2nd FB sample; + Wm64 compiled).**
  **Hypothesis H7:** the cold side runs faster on the bucket-128 a2 DFL3 kernels (16-token adaptive tiles, 2 CTAs/SM,
  3.0 TB/s at bs128) than on the a4 dequant-once K1 (1 CTA/SM, 221 regs, 2.1 TB/s at bs256), once the hot experts are
  gone: HD32a beats HD32 by >= 1% at 256 (mean and median); HD16a / HD24a probe the threshold with a2 cold; HD32m (hot
  on Wm64) ties or loses. Decision: FC = FB with the winning cold kernels / threshold per bucket only if >= 1% at 256.
- **r19d 3233545940dc4b8d returned 11:33: timed (FB) 1.914x [1.885, 1.943], 5/5, prepare_s 116.0** (2nd FB sample:
  1.926 / 1.914; bs256 1.994 / 1.993). FULL us vs B (mean / median):
  | bs | B | HD32 (FB) | HD32a | HD24a | HD16a | HD32m |
  |---|---|---|---|---|---|---|
  | 192 | 283.2 | +2.4 / -1.2 | **-14.8 / -13.8** | -16.3 / -14.4 | | |
  | 256 | 317.1 | -21.0 / -16.1 | **-33.7 / -35.0** | -30.0 / -15.7 | -27.3 / -20.8 | +5.7 / +9.6 |
  | 300 | 334.9 | -16.9 / -20.4 | **-25.3 / -22.4** | -17.6 / -7.7 | | |
  | 384 | 383.0 | -31.8 / -38.5 | -40.8 / -46.3 | -39.8 / -44.4 | | |
  | 512 | 496.2 | -68.7 / -52.4 | -70.5 / -68.7 | -73.9 / -68.8 | | -30.8 / -22.5 |
  | 1024 | 880.1 | -277.3 / -279.6 | -277.6 / -278.2 | | | |
  **H7 confirmed at 256: a2 cold vs a4 cold -12.7 mean / -18.9 median (-4.0% / -6.0%)**; at 512 mean < 1% (bucket 512
  keeps a4 cold), 1024 tie; hot on Wm64 loses.
- **FC = r19/cand_r19_fc.py (md5 7e0bf974; r19/table_fc_post.py) = FB with bucket 256's cold pair = the bucket-128 a2
  DFL3 kernels (HD32a).** diff vs FB: the table post only. **Check 7 = FC exact file.** Hypothesis: 5/5, 4 kw buckets
  pass, bs256 ~2.06-2.10 (FB 1.993 x ~1.04), geo ~FB x 1.007.
- **FC 5b993804feaf4d88 returned 11:37: 1.928x [1.899, 1.957], 5/5, prepare_s 105.2, all 4 kw buckets passed their
  self-tests (worst 5.1e-4), content_hash 50a3a7f3.** Per shape: bs1 2.281 | bs16 1.776 | bs32 1.518 | bs8 1.887 | bs128
  2.098 | **bs256 2.109** (judge us 35.1 / 109.7 / 136.6 / 79.3 / 221.4 / 300.4); the unchanged shapes sat at their
  FC-board means this run. bs256: board-era ~1.90 -> FA 1.948 -> FB 1.994 -> **FC 2.109**. **FC = the round-12 submit
  candidate** (board 1.912 scored). Checks today: 7 of 8 used (r19a, r19b, FA, r19c, FB, r19d, FC); 1 kept in reserve.
- Module identity (r19 script above): board CUDA source of FA / FB / FC == cand_r18_fc.py's (sha1 d543598aca1c,
  SASS audited in round 11); mkw source == moe_mkw_3d7a23a2fbac, the build whose sm_90a SASS was audited above.

**Opus pre-submit r18_fb (2026-10-26 ~14:00 UTC): CLEAN, submit as is.** cand_r18_fb.py (md5 4b2445a9; check e5a844c5 1.900x, okc_hash MATCH). L13 is lossless: my own inverse and decoder agree on all 64 real matrices plus random bytes, the a0..a3 registers equal FE's bit for bit, and FA vs FB outputs are bit-identical 124/124. The sm_90 SASS keeps release order in all 5 DFL K1s and acquire order in all 4 DFL K2s; the new path-sensitive K2 audit fires on its NOPOLL/NOBAR control. Poison 0 poisoned with exact counters at bs 3-181, and the controls poisoned 45/45. 1,356 judge-like replays (bs 1-2049) all pass with rdy 0. racecheck, synccheck and memcheck are clean, and their positive controls fire. Judge-only: the a4 path at bs >= 35, i.e. buckets 256/512/1024. Only L1/L2 from r17 remain. See PRESUBMIT_opus_r18fb.md.

**HANDOFF round 11 (agent 11:40 UTC 10-26 -> 17:00; board cand_r17_fe.py 1.779x scored 578717773a3c42e0, rank 288/829).
Submit candidate = `cand_r18_fb.py` (md5 4b2445a9, = r18/cand_r18_fb.py): exact-file check e5a844c557104e52 = 1.900x
[1.871, 1.928], 5/5, prepare_s 56.0, content_hash 174e4928 (rank ~203 of 829 at 1.90; #200 is 1.907).** What it is: FE +
(1) **a2 = adaptive 16-token tiles** (an expert with > 8 tokens runs one 16-token tile, so its weights are dequantized
once per 16 tokens) at buckets 32 (DFL2) and 128 (DFL3); (2) bucket 8 = K1 with 2 k-slices, new bucket 4 = FE's bs8 entry;
(3) bucket 1024 = the dequant-once a4 K1 of 256 / 512; (4) **L13 code layout**: the same NVFP4 code bits re-placed in each
32-bit word so the dequant to the bf16 MMA fragment takes 9 integer ops instead of 11 (bit-identical values). Per shape
vs FE: bs16 +5.4%, bs32 +7.5%, bs8 +8%, bs128 +16%, bs256 +5%, bs1 = . Its predecessor FA (= FB without L13,
cand_r18_fa.py md5 c0030955) checked 1.830 / 1.839 / 1.840 (4483733c + 2 lab samples). Checks today: 7 of 8 used (r17f,
r18a, FA, r18b, r18c, FB, r18d); 1 kept in reserve, r18e lab ready. Local gate: FA fully gated (r18/rev/gate_fa.sh, see below); FB gate
(r18/rev/gate_fb_all.sh, 12:43-12:46, log r18/logs/gate_fb.log): **FA vs FB eager outputs bit-identical** (25 sizes x
normal / skewed x 3 seeds + hot1 / all8 / dup / nolocal; codes differ, scales equal), eager all x2 + graph all x2 ALL OK,
slow-producer poison 0 poisoned with exact counters at bs 3-181 (NOPOLL 20/20 and NOBAR 20/20 poisoned), 104 judge-like
replay sets ALL OK (rdy 0 after every replay), racecheck 0 hazards, synccheck 0, memcheck 0. Positive controls
(r18/rev/gate_ctrl3.sh, log r18/logs/gate_ctrl3.log; the unfiltered bs32 NOXBAR racecheck is OOM-killed at the 8 GB cap,
so CTA 3 only as in the FE review): racecheck on exact FB bs16 / bs32 0 hazards, with the x-ring barrier removed lds128
vs cp_async_x races reported at both (k4r2n1 and the new a2 K1); tiny-kernel controls fire (synccheck 128 errors,
memcheck 257 errors, racecheck 1 hazard).
sm_90 SASS (r18/logs/fb_sm90.sass): every DFL K1 STG < BAR.SYNC 0 < MEMBAR.ALL.GPU < REDG on every path; REG / STACK of
every table kernel = FA's (a4 K1 221 vs 219 regs, 0 spill); only the sfgen fallback kernels (non-fast scales, never on
these weights: sf_fast True in every run) went STACK 16 -> 32.
**Next (H200 rental, ncu; files r18/cand_r18_fb.py and r18/cand_r18b_lab.py probes):** (1) warp-stall breakdown of FB's
decode GEMMs (bs16 K1 k4r2n1, K2 k2r2n1; bs32 a2 K1 / K2; L13): long_scoreboard (weight LDG, DSS 1 ring) vs barrier (x-ring
named barrier per super-step) vs short_scoreboard (LDS) vs math_pipe_throttle (ALU) vs wait / not_selected, with
sm__pipe_{alu,fma,tensor}_cycles_active and issue_active -> decides between deeper weight prefetch, a barrier-free x path,
and further instruction diet (r18b: ~0.8% FULL per loop instruction per q-word, compute-only elasticity ~0.4, so ~60% of
the compute side is latency); (2) nsys of the bs16 FULL graph: K1 ramp (ids + routing + first weight bytes), K1 tail vs
K2 start under DFL, K2 tail, K3 -> the remaining ~6 us at bs16; (3) dram__throughput in the K1 steady state vs the flat
stream (3.6 TB/s); (4) why FA (bs1 K2 KS8xRB2) wins in prepare 5x but loses on the judge 2x.
(Local ncu on the sm_120 card is not possible: ERR_NVGPUCTRPERM, no perf-counter permission for the user.)

**bs16 / bs32 time budget (2026-10-26 11:50 UTC; judge-mean routing from reference.generate_input, 300 seeds; in-prepare
numbers from r16a/r17d (graph, cold L2, minus the 5.0 us empty-graph cost); probes from r16a LA (comp = compute-only, wonly
= weights-only).** Bytes: W13 18.87 MB + W2 9.44 MB per touched expert.
| | bs16 | bs32 |
|---|---|---|
| local experts / pairs (mean) | 11.73 / 25.9 (max expert 7.6 tokens) | 15.71 / 50.4 (max expert 14.9) |
| W13 / W2 bytes | 221.5 / 110.7 MB | 296.5 / 148.2 MB |
| DRAM floor @3.6 TB/s K1 + K2 | 61.5 + 30.8 = 92.3 us | 82.3 + 41.2 = 123.5 us |
| + unavoidable: K1 ramp (ids DRAM read + routing + first weight bytes) ~2.5, K3 tail ~2 | ~96.8 us | ~128 us |
| judge net (median_ns, 5 FC-FE runs) | 108.7-113.4 (~110.5) | 143.0-149.1 (~146) |
| **gap to floor+launch** | **~14 us (13%)** | **~18 us (12%)** |
| K1 tasks (KS4 RB2 / KS2 RB2) per CTA, ceil/avg | 1545 -> 5.85, 1.076 | 1102 -> 4.17, 1.120 |
| K2 tasks (KS2 RB2) per CTA, ceil/avg | **386 -> 1.46, 1.394** | 551 -> 2.09, 1.240 |
| tiles per expert (8-token tiles; a2 = adaptive 16) | 1.028 (a2 1.000) | **1.096 (a2 1.022)** |
| K1 probe net full / comp / wonly (220 / 283 MB) | 69.2 / 62.0 / 61.8 (wonly = 3.56 TB/s) | 95.9 / 84.4 / 80.4 |
| K2 probe net full / comp / wonly (110 / 142 MB) | 37.7 / 34.3 / 33.6 | 51.3 / 46.3 / - |
| K-alone net (r17d, 12.6 / 15.8 experts) K1 / K2 | 73.5 (3.24 TB/s) / 40.8 (2.92 TB/s) | 96.3 (3.10) / 51.1 (2.92) |
| FULL net R1 / DFL2 (r17d) = K1 + K2 - overlap | 112.3 / 111.5 (overlap 2.8) | 146.4 / 143.3 (overlap 4.1) |
Where the time goes: (1) **co-bound overlap loss in both GEMMs: full = 1.10-1.14 x max(comp, wonly)** (bs16 K1 +7.4, K2 +4.1;
bs32 K1 +11.5, K2 +5); the weight stream alone runs at the floor (K1 wonly 3.56 TB/s), the compute side alone is as long
(bs16) or longer (bs32: K1 comp 84.4 > wonly 80.4, K2 comp 46.3 vs floor 39.4) -> **bs32 is compute-bound**; at 21.6
instr per 32-lane q-word the stream needs IPC ~0.52 per SMSP, measured 0.55-0.6. (2) K2 wave quantization at bs16 (1.46
tasks/CTA: 122 CTAs run a 2nd task alone) - K2 wonly 33.6 vs floor 30.6 = +3; (3) multi-tile hot experts at bs32 re-dequant
W13/W2 per 8-token tile (+9.6% compute); (4) K1 ramp ~2.5 and K3 tail ~2 (K3 otherwise hidden by PDL). Levers ranked: K2
split finer at bs16 (quantization 1.39 -> 1.16), adaptive 16-token tiles at bs32 (compute -5..-7% on the hot expert),
K2 poll elision (DFX, poll +0.9..+2.3 us K2-alone), then K3 tail.
**Budget after round 11 (FB e5a844c5 judge net: bs16 102.96 us, bs32 135.05 us vs ~96.8 / ~128 floor + launch): gap
~6 us (6%) / ~7 us (5.5%), was ~14 / ~18.** Closed by: a2 (bs32 hot experts dequantized once per 16 tokens, -2.6%),
L13 (2 fewer FMA-pipe ops per q-word, -2.0% at bs16 / 32), plus noise. Refuted levers for this gap: K2 split-K / wave
quantization (KS4 +2.5, r12 stream-K neutral), DFX poll elision (+0.7..+1.3), K2 at 1 CTA/SM (+20.8), FL1 / FL3, K1 RB1
at 24 warps/SM (+7.6 / +9.9). Measured elasticity (r18b DQL / HS probes): ~0.8% FULL per removed loop instruction per
q-word; compute-only elasticity ~0.4 -> the rest of the co-bound loss is latency (stall reason unknown without ncu).

- **Check 1 = r17f lab (r17/cand_r17f_lab.py md5 eeba51fa, gated 10-25 05:54; timed = FE, 3rd FE sample).** Hypotheses:
  (H1) at bs16 a K2 with KS4 (772 tasks, ceil/avg 1.16) under DFL2 beats FE's KS2 K2 by >= 1.5 us FULL (mean and
  median); at bs32 K1 KS4 (quant 1.06) ties or wins; (H2) XL2 (DFX poll elision) beats FE by >= 0.5 us at 8/16/32/12/24;
  (H3) a2 (adaptive 16-token tiles) at 128/96 wins or ties -> carry a2 to bs32. Decision: freeze per bucket only where
  FULL mean and median both win by >= 1%.
- **r17f 84a9fa5032254469 returned 11:54: timed (FE) 1.787x [1.760, 1.814], 5/5** (3rd FE sample: 1.779 / 1.796 / 1.787).
  In prepare (us, paired vs FE, 7 routings x 3 rounds x 2 orders, eq diff <= 4.4e-4, rdy 0 after every graph):
  - **H1 refuted: K2 KS4 at bs16 loses** (k1k4k2k4L2 FULL +2.49/+2.64, K2-alone +2.29) although it cuts K2's task
    quantization 1.39 -> 1.16; with r12's neutral stream-K K2 this closes the K2-tail lever at decode. bs16 best
    k1k2k2k2L2 (K1 KS2) -1.51 mean / +0.08 median = tie. bs32: every other pair loses (+4..+33); FE stays.
  - **H2 refuted: XL2 (DFX poll elision) loses** at 8/16/32/12/24 (+0.7..+1.3).
  - **H3 confirmed, large: a2L3 at bucket 128 -16.93 / -17.18 us (-6.6%)** (K1-alone -11.4, K2-alone -6.6), bs96
    -17.65 / -17.41 (-7.9%); a2k1L3 (K1 only) -10.2.
  - bs8 k1k2k2k4L2 (K1 KS2) -0.99 / -1.20, k1k2k2k2L2 -0.91 / -0.42. bs1 FA -1.07 / -1.66 (in-prepare again; judge 2x
    slower, unexplained). bs256 a4k1L5 / a4XL3 / a4L3 lose (+0.9..+4.6). bs512 FE best. **bs800 / 1024 a4k1L3
    -58.6 / -60.4 (-8% / -6.3%), a4XL3 -87.3 / -113.8** (a4 K2 + DFX; not taken: new DF build).
- **Check 2 = r18a lab (r18/cand_r18a_lab.py = cand_r18a_lab.py, r17f build + r18/r18a_post.py; 18 variants; local
  sm_120: build + self-test + every AB entry eq diff <= 4.4e-4 vs FE + tests ALL OK). Timed = candidate table R18 =
  FE + bucket 128 a2L3 + bucket 1024 a4k1L3.** New variant K1 k4r2a2 DFL (sm_90 128 regs, STACK 16, no LDL/STL inside
  the HMMA loops; W=1 loop 531 instr = the n1 kernel's 532). Hypotheses: (H4) a2L2 (adaptive 16-token tiles at the
  decode buckets) beats FE at bs32 by >= 1.5% FULL (hot expert 9-27 tokens; compute-bound) and at nearby 48/64 by more;
  ties at bs16 (31% of routings have an expert > 8 tokens); (H5) bs8 K1 KS2 -1 us (2nd sample); (H6) K2 at 1 CTA/SM
  (k2c1) at bs16 loses; (H7) timed R18 ~ FE x 1.011 (bs128 -6.6%). Decision: freeze R18 + every decode entry whose
  FULL mean and median win by >= 1% here (and in r17f where measured).
- **r18a 5f3717691c5047e6 returned 12:05: timed (R18 = FE + 128 a2L3 + 1024 a4k1L3) 1.823x [1.795, 1.850], 5/5**
  (FE samples 1.779 / 1.796 / 1.787). In prepare (us, paired vs FE, 7 routings x 3 rounds x 2 orders, eq diff <= 4.2e-4):
  - **H4 confirmed at bs32: a2L2 -3.87 / -4.69 (-2.6%)** (a2k1L2 -3.29 / -4.45, a2k2L2 -0.69 / -0.24; K1-alone a2
    -2.35, K2-alone a2 +0.89); nearby **bs48 -9.41 / -7.68 (-5.8%), bs64 -8.40 / -5.57 (-4.5%)**, bs24 -0.67 / -0.10 (tie).
  - bs16: the new KS4 a2 K1 is slow (K1-alone +6.6; a2L2 +7.3, bs12 +6.6) -> not used; a2kk2L2 (KS2 a2 K1 + a2 K2)
    -0.86 / +0.35 = tie; k2c1 (K2 at 1 CTA/SM) +20.8 (H6 confirmed). **bs16 stays FE.**
  - **H5 confirmed: bs8 K1 KS2 (k1k2k2k4L2) -1.36 / -1.98** (2nd sample after r17f -0.99 / -1.20).
  - bs128 a2L3 -17.83 / -18.30 (2nd sample), bs160 -13.69 / -14.67; bs1024 a4k1L3 -65.3 / -67.2 (2nd sample).
- **Freeze FA = r18/cand_r18_fa.py (r18/freeze_r18.py on cand_r17_fe.py): 8 = K1 KS2 + K2 KS4 DFL2, 32 = a2L2, 128 =
  a2L3, 1024 = a4k1L3, new bucket 4 = FE's bs8 entry (keeps bs 3-5 exactly on FE's path: KS2 K1 is unmeasured there);
  self-test adds bs8; DEFAULTS_BOARD (r15 board, DF off) stays the per-bucket fallback.** Expected ~R18 x 1.007 (bs32
  -2.6%, bs8 -1.6%).
- **Check 3 = FA exact file (cand_r18_fa.py md5 c0030955), launched before the local gate (r18/rev/gate_fa.sh, queued on
  the GPU lock; every FA kernel already ran on the judge in r17f / r18a with eq diff <= 4.2e-4).** Hypothesis: 5/5,
  no fallback lines, ~1.83 (R18 1.823 x 1.007); per shape vs FE: bs128 -6.5%, bs32 -2.5%, bs8 -1.5%, rest equal.
- **FA 4483733cf9e841ee returned 12:10: 1.830x [1.803, 1.858], 5/5, prepare_s 57.4, no fallback lines** (content_hash
  d19aa204; bs1 2.270 | bs16 1.714 | bs32 **1.469** | bs8 **1.825** | bs128 **1.965** | bs256 1.833; judge us 34.09 /
  109.50 / 137.26 / 80.49 / 229.94 / 337.13). vs FE scored 1.779: bs32 +3.2%, bs8 +5%, bs128 +8%, bs16 = . **FA = the
  round-11 submit candidate** (pending the local gate r18/rev/gate_fa.sh).
- **Check 4 = r18b lab (r18/cand_r18b_lab.py; source moe_cuda_src_r18p.py = r17x + r18/make_src_r18p.py lab-only probes;
  26 variants, sm_90 probes 0 spill / STACK as their bases; not run locally: GPU lock queue). Timed = FA (2nd FA sample).**
  Probes (K-alone, no DF): DQL = cheap dequant (a2 = a0 ^ q, a3 = a1 ^ q: -6 of ~16.6 instr per q-word, ALU pipe),
  HS = half the scale HMUL2s (-2 per q-word, FMA pipe), comp = compute only, compdql. Hypotheses: (H8) if the decode
  GEMMs are issue/ALU-bound, DQL cuts K1-alone at bs16 / bs32 by >= 5% (36% fewer loop instructions); if DQL <= 2%
  the co-bound loss is latency / barrier, not instruction count (the rental's ncu then has to say which); (H9) FL1 / FL3
  vs FL2 at bs16 / 32 within +-1 us; (H10) a4a2L3 (a2 K2 behind the dequant-once K1) beats FA at 256 / 512 by >= 1%
  (bucket-128 a2 K2-alone -6.8 us); (H11) FA's bucket-4 split: at bs4 FA (= FE's bs8 entry) <= the new bs8 entry, at
  bs11 the new entry <= FE's.
- **r18b 2d362ba75b0f48ea returned 12:14: timed (FA) 1.839x [1.812, 1.867], 5/5** (2nd FA sample: 1.830 / 1.839).
  In prepare (us, K-alone probes incl. 4.6 us empty; FULL paired vs FA, 7 routings x 3 rounds x 2 orders):
  - **H8 (instruction cost) mostly confirmed:** DQL (-6 of ~16.6 loop instr per q-word: 2 LOP3 + 3 IMAD + 1 SHF) cuts
    K-alone bs16 K1 78.47 -> 75.07 (-4.6% net), bs16 K2 46.78 -> 44.13 (-6.3%), bs32 a2 K1 101.77 -> 96.87 (-5.0%),
    bs32 a2 K2 59.62 -> 56.37 (-5.9%); compute-only bs16 K1 69.64 -> 60.14 with DQL (-14.6%). HS (-2 HMUL2 per q-word):
    -1.3..-2.7%. => the decode GEMMs are partly issue-bound: ~0.8% FULL per removed loop instruction per q-word; the
    rest of the co-bound loss is latency. An exact dequant with 2 fewer ops would be worth ~1.5% at decode.
  - FL1 loses (+2.2 bs16, +4.3 bs32), FL3 = FL2 (+0.57 / -0.44) -> FL2 stays (H9).
  - a4a2L3 (a2 K2 behind the a4 K1): bs192 -3.66 / -3.14, bs256 -1.35 / -0.64, bs384 +0.24, bs512 +0.65 -> not adopted
    (< 1% at 256; H10 refuted).
  - **H11 confirmed:** bs4 FA (= FE's bs8 entry) 62.77 vs the new bs8 entry 63.09 (+0.32 / 0.00); bs11 new entry 101.97
    vs old 103.02 (+1.05 / +2.32) -> FA's bucket-4 split is right.
- **FA local gate (r18/rev/gate_fa.sh, 12:14-12:17; log /tmp/r18/gate_fa.log): eager all x2 ALL OK; graph all x2 ALL
  OK; slow-producer poison 0 poisoned with exact counters at bs 3-181 (normal / skewed / hot1 / all8; buckets 4, 8, 16,
  32, 128); negative controls NOPOLL 20/20 and NOBAR 20/20 poisoned; judge-like replays (fresh inputs, cold L2, ref check
  every replay, rdy 0 after each) 48 shapes x 10 (bs 1-1100 normal + skewed) + 8 x 30 + 48 adversarial x 3: ALL OK;
  racecheck 0 hazards, synccheck 0 errors (bs 8/32/33s/48/130), memcheck 0 errors (bs 4/8/33/48/130/1100).** SASS
  (sm_90, r18/rev/sass_audit.py): all 5 DFL K1s incl. the new a2 K1: STG < BAR.SYNC 0 < MEMBAR.ALL.GPU < REDG on every
  path; the a2 DFL K2 = two copies of the reviewed DFL K2 loop (LDG.E.STRONG.GPU 6 / CCTL.IVALL 6 / NANOSLEEP 3 = prologue
  poll + one per task_body instantiation; prologue: ACQBULK only on the pdl && !dflow path, else the acquire poll, then
  the first LDGSTS). (The audit's path-insensitive K2 pass flags every K2 incl. FE's because of the pdl == 0 && dflow
  == 0 path; ordering on the DF path is shown by the poison tests.) Caveat as before: bs >= 35 a4 buckets (256 / 512 /
  1024) run fallback3 locally (smem); the judge ran FA's a4 kernels at 256 / 257 / 489 / 1001 in prepare and timing.
- **L13 code layout (exact; r18/l13_patches.py, POS13 in r18/r18c_post.py):** the 8 E2M1 codes of a 32-bit word
  re-placed so the dequant to the bf16 m16n8k16 A fragment is a0 = (q << 2) & M, a1 = (q << 6) & M, a2 = rotl(q, 12) & M,
  a3 = (q & 0x81808180) | (rotl(q, 8) & 0x00400040) (M = 0x81C081C0) = 9 integer ops instead of L11's 11 (search
  /tmp/r18/dq_enum.py: 9 is the minimum for 'rotate + mask' extraction; every 9-op layout needs 2 wrapping rotations).
  Bit-identical fragments (/tmp/r18/l13_check.py, 20000 random words). sm_90 SASS of the bs32 K1 loop: 469 vs 532
  instructions per super-step (LOP3 162 vs 194, IMAD 67 vs 128, SHF 66 vs 37; ALU-pipe ops 228 vs 231), same REG /
  STACK / LDL / STL in every variant.
- **Check 5 = r18c lab (r18/cand_r18c_lab.py; source moe_cuda_src_r18c.py = r17x + L13 per variant (dss + 134217728);
  prepare builds an L13 copy of the codes before the A/B; 24 variants). Timed = FA (3rd sample).** Hypothesis (H12):
  L13 beats FA by >= 1% FULL (mean and median) at bs16 / 32 / 8 and at least ties elsewhere (HS probe: 2 fewer FMA-pipe
  ops per q-word = -1.3..-2.7% K-alone); eq diff 0 vs FA at every bucket. Decision: if H12 holds at >= 4 of the 6
  scored buckets and nowhere loses > 0.5%, freeze FB = FA with L13 replacing L11 everywhere (one code copy).
- **r18c 53c08796fe1747ee returned 12:41: timed (FA) 1.840x [1.813, 1.868], 5/5** (3rd FA sample: 1.830 / 1.839 /
  1.840). **H12 confirmed everywhere, eq diff 0.00 at every bucket (L13 bit-identical):** FULL (mean / median, us) bs16
  -2.35 / -2.29 (-2.0%), bs32 -3.00 / -2.75 (-2.0%), bs8 -1.36 / -1.54 (-1.7%), bs1 -0.93 / -0.80 (-2.7% of net), bs128
  -7.70 / -7.76 (-3.2%), bs256 -9.32 / -9.57 (-2.9%); nearby bs4 -0.89, bs12 -1.54, bs24 -3.16, bs48 -4.59, bs96 -6.23,
  bs192 -9.17, bs512 -14.27, bs1024 -29.4. K-alone K1 -0.6..-16.6, K2 -0.3..-12.3. Predicted FB ~1.835 x 1.024 ~ 1.88.
- **Check 6 = FB exact file (cand_r18_fb.py md5 4b2445a9 = FA + L13 everywhere via r18/freeze_r18_l13.py: dequant13 in
  task_body, POS13 in the repack; one code copy).** Launched with the local gate queued (r18/rev/gate_fb_all.sh: FA vs FB
  eager bit-exactness at 25 sizes x normal/skewed + adversarial, then the full gate_fa.sh set on FB). Hypothesis: 5/5,
  ~1.88 (FA x 1.024), prepare_s ~57.
- **FB e5a844c557104e52 returned 12:47: 1.900x [1.871, 1.928], 5/5, prepare_s 56.0, no fallback lines** (content_hash
  174e4928; bs1 2.258 | **bs16 1.799** | **bs32 1.530** | bs8 1.881 | bs128 2.109 | bs256 1.907; judge us 35.45 / 102.96 /
  135.05 / 80.12 / 225.26 / 323.83). vs FE scored 1.779: +6.8% (bs16 +5.4%, bs32 +7.5%, bs8 +8%, bs128 +16%, bs256
  +5%). **FB = the round-11 submit candidate** (pending its local gate r18/rev/gate_fb_all.sh).
- **Check 7 = r18d lab (r18/cand_r18d_lab.py; source moe_cuda_src_r18d.py = r17x + L13 everywhere, POS13 repack = FB's
  kernels; timed = FB's table = 2nd FB sample; 16 variants, new K1 RB1 x 3 CTAs/SM DFL builds 80 regs 0 spill).**
  Re-tune under L13: (H13) with the dequant cheaper, one of bs16 k1k2 / a2kk2 / k2k4 / k1r1m3, bs32 FL3 / a2k1 /
  k1r1m3, bs8 k2k2 / k1r1m3, bs128 / 256 a4a2 beats FB by >= 1% FULL (mean and median); else FB's table stays.
- **r18d a99a466f411b4e9a returned 12:46: timed (FB) 1.893x [1.864, 1.921], 5/5** (2nd FB sample: 1.900 / 1.893).
  In prepare (FULL us, mean / median vs FB; eq diff <= 4.5e-4): **H13 refuted, FB's table stays.** bs16 k1k2 -1.48 /
  -0.38 (2nd sample after r17f -1.51 / +0.08: mean wins, median ties; bs12 -4.54 / -2.93), a2kk2 -0.67 / +0.50, k2k4
  +2.53 / +2.70, k1r1m3 (K1 RB1 at 3 CTAs/SM) +7.62; bs32 FL3 -0.08, a2k1 +0.46, k1r1m3 +9.88; bs8 k2k2 +0.47 / -0.69,
  k1r1m3 +4.04; **bs256 a4a2 -2.64 / -2.34 (-0.8%; L11 sample -1.35 / -0.64), bs192 -3.90 / -3.89 (-1.4%)**; bs128 a4a2
  +16.4; bs24 / 48 ties. More warps (RB1 at 24 warps/SM) lose everywhere -> the latency side is not fixed by occupancy
  at the cost of RB1's doubled x-fragment work. Candidate small follow-ups (each < 1% at a scored shape): 256-bucket
  a4a2, bucket-16 K1 KS2.
- **r18e lab prepared, NOT launched (r18/cand_r18e_lab.py; FB's kernels, timed = FB = 3rd FB sample): 3rd samples of
  the two sub-1% follow-ups (bucket 256 a4a2 at 192 / 256 / 300, bucket 16 K1 KS2 at 12 / 16 / 20), AB_ROUNDS 4.** The 8th
  check of 10-26 is kept in reserve for a fix-and-recheck if FB's pre-submit review finds something.
**Opus pre-submit r17_fe (2026-10-26 ~10:20 UTC): CLEAN, submit as is.** cand_r17_fe.py (md5 a4dbc158; check 0c5cbce7 1.796x, okc_hash MATCH; board 1.741). Re-ran all gates, since the /tmp logs were lost to a reboot. The SASS CFG audit shows the release and acquire order holds on every path of all 7 DFL kernels. Slow-producer poison 0 poisoned with exact counters; NOPOLL / NOBAR controls 15/15 and 20/20 poisoned. 726 judge-like replays (bs 1-1100, skewed + adversarial) all pass with rdy = 0. racecheck / synccheck / memcheck clean, and their positive controls fire. Caveat: the a4 K1 fits sm_120 only at bs <= 34, so bs >= 35 a4 (incl. bs256) is judge-only. Minor items: L1 zero rdy in the validate except branch; L2 one counter buffer per state (upstream). See PRESUBMIT_opus_r17fe.md.

**HANDOFF (round 10 stage A, 2026-10-25 ~04:45 UTC; agent 03:15-10:30): submit candidate = `cand_r17_fe.py` (md5
a4dbc158, pin h200/candidates/moe_w4a16/round10/08_r17_fe.py): exact-file check 0c5cbce7f30d48c7 = 1.796x [1.769,
1.823], 5/5, prepare_s 45.9 (board 1.741; FD-kernel samples 1.787 / 1.781 / 1.796 -> ~1.79, rank ~182-185 of 700 vs
216 now).** What it is: board cand_r15_f1 + **DFL** (lean lazy-flush PDL dataflow: each K1 CTA releases per-expert
counters of its finished tasks in its last FL tasks; K2 acquire-polls its task's expert instead of
griddepcontrol.wait; K3 resets) at buckets 8/16/32 (FL 2) and 128 (FL 3), and **a4k1L3** (dequant-once K1: KS2 RB2,
<= 32-token adaptive tiles, 1 CTA/SM + board K2, DFL 3) at buckets 256 and 512; bs1 and 1024 = board. Key finding:
the r16 "release cost" was register-allocation spill from the DF code (DFk K1-alone +11 us at bs256 with DF OFF);
the DFL build keeps the board's sm_90 allocation (__syncthreads flush in phase_loop, counts precomputed).
Checks 10-25 used by this round: 7 of 8 (r17c lab, FB, FC, r17d lab, FD, r17e lab, FE) -> **1 left for stage B**.
Refuted (do not retry): FA (bs1 K2 KS8xRB2: in-prepare -0.5..-0.8 us four times, judge +2.4 us twice -> its 264-CTA
grid needs 2 waves at >= 3 local experts), CR co-resident pipelined K1/K2 (+4..+21 us: K1 at 1 CTA/SM costs 7-13 us),
eager per-task flush (RE), L1-allocating weight loads (W1/W3 +2..+11 us; they only help a pure stream), a4k1 at the
128 bucket (+4.5). Local gate of FE (05:18): eager all x2 ALL OK, graph all x2 ALL OK, judge-like replays 20 x 28 sizes +
100 x 7 risky sizes ALL OK (rdy 0 after every replay), DFL slow-producer poison 0/5 at 8 sizes with the NOPOLL negative
control 5/5 poisoned; **compute-sanitizer clean (05:29): racecheck 0 hazards + synccheck 0 errors on the DFL kernels
(bs 1/16/33/130), racecheck 0 hazards on FE (bs 8/256/400; locally 256/400 ran fallback3, see the a4 smem caveat below), memcheck 0 errors on
FE (bs 1/8/33/257/400)** (/tmp/r17_gate_san.log). FE is fully gated locally. Next for
stage B: r17/cand_r17f_lab.py (decode K1 x K2 re-tune under DFL2, bs1 over 7 routings, bucket 1024 a4k1L3).

**Round 10 stage A (agent 03:15 UTC 10-25 -> 10:30 UTC; checks <= 8 of 10-25 for both stages; board cand_r15_f1.py 1.741x). Work dir r17/.**
- r17a lab (r16c DFz + FA folded in, r17/cand_r17a_lab.py): local eager + graph all x2 ALL OK, **not launched** -
  superseded by r17c (below) after the sm_90 codegen finding.
- **Codegen finding (sm_90, CPU-only builds, r17/regprobe.py + /tmp/r17_loops.py):** every r16 DF K1 build (DF == 1;
  the kernels behind LA's DFg/DFw/DFd and r16c's DFz) at bs128/256 (k2r2n2, 128 regs, 2 CTAs/SM) spills inside the
  HMMA super-step loop: 7 LDL + 2 STL per super-step vs 1 LDL for the board; per task 26 LDL / 18 STL vs 7 / 3.
  Bisected: the REL2 test in the loop + any bar.sync / bar.warp.sync in task_body's tail cause it (the precompute and
  the fence do not). So LA's "+14.7 us release cost" at bs256 K1 is probably mostly this spill, not the MEMBAR.
- **DFL = lean DFz (r17/dfl_patches.py on top of r16 df_patches -> moe_cuda_src_r17.py; dss + 2 * 33554432 = template
  DF == 2):** no REL2 code; warp 0 precomputes before the task loop the per-expert task counts each flush releases
  (flush 0 = tasks 0 .. my_nt - FL, flush k = one task) into the K1-unused fused-combine flag area; in each of the
  CTA's last FL tasks (CTA-uniform), in phase_loop after task_body: __syncthreads, warp 0 fence.acq_rel.gpu + relaxed
  red.add of its counts. sm_90: K1 bs128/256 super-step loop 1 LDL / 0 STL (= board), task loop 9 / 4 (board 7 / 3);
  n1 kernels (bs8-32) no spill in any build. K2 DF == 2 SASS is byte-identical to K2 DF == 1 (r16 audit holds: no
  inter load before the acquire). K1 DFL release order in SASS: last STG < BAR.SYNC < MEMBAR.ALL.GPU < REDG. The 512
  bucket's DFL K1 (s2m2x4 CPA ring) does spill (4 LDL in the loop): nearby only, judged by the lab at 384/600.
- **r17c lab (r17/cand_r17c_lab.py = make_lab17 + r16a_post + r16c_post + r17c_post):** timed = FA at bs1 + DFL2
  elsewhere. In prepare per bucket (5 rounds x 2 orders x 3 routings, graph, cold L2): R1 / DFk (DF == 1 build, DF off)
  / DLk (DF == 2 build, DF off) / DFz2 / DFL1 / DFL2 / DFL3; bs1 R1 / k2k8 (FA) / DFL2 / k2k8L2; nearby
  4/12/24/48/96/192/384/600: R1 / DFL2 / DFL3; K-alone A/B of every entry.
  **Hypotheses:** (H1) DFk K1-alone at bs256/128 >= +8 us while DLk <= +1 us (codegen, not the MEMBAR, was LA's
  cost); (H2) DFL2 or DFL3 K1-alone <= +1% everywhere and FULL beats R1 by >= 1.5% at bs8 and nearby 12/24 and by
  >= 1% at bs128/256 (LA: overlap worth 4-10 us), not slower at 16/32; (H3) bs1 k2k8 FULL <= R1 - 0.5 us (3rd sample).
  Timed ~1.75-1.78 if H2 holds. Decision: freeze FA + DFL<best FL> per bucket where FULL mean and median both win.
  Riders added: bs256 a4both / a4L2 (dequant-once wide tiles + DFL, K1 a4 DF2 build 219 regs no spill), bs192 a4L2,
  DFL5 at bs128/256.
- **r17c be44f7e7ca1d4967 launched 03:56:40 UTC 10-25** (MoE check 2 of 10-25; mine 1 of 8): problems/moe_w4a16/
  cand_r17c_lab.py (= r17/cand_r17c_lab.py, md5 2d680b98). Launched before the local DFL runtime gate got the GPU
  lock (11 agents queued on it; judge queue empty): DFL reviewed by hand + SASS audit only. Local gate
  r17/gate_r17c.sh (eager/graph all x2, DFSLOW poison + NOPOLL control, racecheck/synccheck bs 1/16/33/130, tune path)
  queued -> /tmp/r17c_gate.log; it must pass before any freeze.
- **r17c be44f7e7ca1d4967 returned 04:03: timed (FA bs1 + DFL2 elsewhere) 1.751x [1.724, 1.777], 5/5, prepare_s 84.6**
  (bs1 2.076 | bs16 1.713 | bs32 1.437 | bs8 1.759 | bs128 1.829 | bs256 1.752). Log profiles/cand_r17c_lab.be44f7e7.log.
  In prepare (us, paired vs R1, 5 rounds x 2 orders x 3 routings; eq diff 0 everywhere, rdy back to 0 after every graph):
  - **H1 confirmed: LA's release cost was codegen.** K1-alone DFk (DF == 1 build, DF OFF) +11.0 bs256 / +8.05 bs128;
    DLk (DF == 2 build, off) +0.55 / +1.10; DFL1-5 (DF on) +0.75..+1.4. DFz2 (r16c) +11.0 / +9.9.
  - FULL DFL (mean / median): bs256 DFL2 -0.37/-0.32, DFL3 -0.89/-0.80, DFL5 -0.81/-0.85 | **bs128 DFL3 -6.72/-6.78**,
    DFL2 -6.12/-6.08 | **bs8 DFL2 -1.76/-1.38**, DFL3 -1.96/-0.82 | bs16 DFL2 +0.16/+0.53 | bs32 DFL2 -0.87/+1.47 |
    bs1 DFL2 +1.53 (no DF at bs1). Nearby: bs192 DFL2 -1.99/-0.08, **bs96 -5.89/-5.18, bs24 -6.75/-4.96, bs12
    -4.35/-4.86 (DFL3 -4.94/-5.33)**, bs4 -1.66/-0.67, bs48 +1.30/+1.09, bs384 +5.4 / bs600 +14.5 (512 bucket: its
    s2m2x4 DFL K1 spills -> 512/1024 stay DF-off). K2 poll cost +0.9..+2.3 us K2-alone.
  - **FA (bs1 k2k8) 3rd sample: -0.59 / -1.57.** a4both bs256 -3.25/-7.87, a4L2 -3.76/-5.28 (3rd consistent a4 sample at
    bs256), but bs192 a4L2 +2.46/+4.67 -> not adopted.
- **FB = r17/cand_r17_fb.py (= problems/moe_w4a16/cand_r17_fb.py, md5 ac997777):** freeze_r17 from cand_r16_fa.py with
  8/16/32 = DFL2 (pdl 163), 128/256 = DFL3 (pdl 227), 1 = FA, 512/1024 = board; DF-off fallback per bucket = the
  input table (board + FA). Patches = r17/dfl_patches_v1.py (the measured set; dfl_patches.py now also carries DFE).
  sm_90: every FB kernel's SASS byte-identical to the r17c lab's (r17 builddir diff), 22 variants, one load_inline.
  gemm binding arity checked (33 = 33). Predicted from the paired deltas: ~+1.2% geo (bs1 -1.6%, bs8 -2.1%, bs32 -0.6%,
  bs128 -2.5%, bs256 -0.3%, bs16 +0.1%) -> ~1.76.
- **FB a67144167c804b60 launched 04:04:50 UTC** (mine 2 of 8). Local gate r17/gate_fb.sh (FB eager/graph all x2, 20
  judge-like replays x 28 sizes, DFL DFSLOW poison + NOPOLL control, racecheck/synccheck) queued on the GPU lock ->
  /tmp/r17_gate_fb.log.
- **FB a67144167c804b60 returned 04:08: 1.752x [1.726, 1.778], 5/5, prepare_s 45.0, no fallback lines** (bs1 2.093 |
  bs16 1.700 | bs32 1.423 | bs8 1.742 | bs128 1.851 | bs256 1.773). Against the board's two samples (4faa57f1 /
  6d87ac45): bs16 +2.8%, bs32 +2.5%, bs8 +1%, bs128 +3.6%, bs256 +0.5%, **bs1 -6.5%**.
  **FA (bs1 K2 KS8xRB2) loses on the judge:** bs1 judge time 36.78 (FB) / 37.16 (r17c) vs 34.32 / 35.51 (board),
  34.82 / 34.34 (r14_fm), 35.06 (LA, board K2 + DFd); SGLang's bs1 time is stable (~77 us). In-prepare it won on
  synthetic routings with 2 / 2 / 3 local experts; likely cause: FA's grid is 264 CTAs (m2) vs the board K2's 396
  (m3), so with >= 3 local experts (384 tasks) FA needs 2 task waves where the board needs 1. Judge routings per
  run being decoded on the GPU (r17/judge_routing.py -> /tmp/judge_routing.txt). **FA dropped.**
- **FC = r17/cand_r17_fc.py (= problems/moe_w4a16/cand_r17_fc.py, md5 28aeaecd): FB with bs1 = the board entry**
  (freeze_r17 from cand_r15_f1.py, same modes). SASS: every kernel identical to FB's (DFL) or the board's (bs1, 512,
  1024). Expected ~1.77 (FB with the board's bs1). **FC e529cd5af89d406c launched 04:11:02 UTC** (mine 3 of 8).
- **FC e529cd5af89d406c returned 04:15: 1.785x [1.758, 1.812], 5/5, prepare_s 46.1, no fallback lines** (bs1 2.251 |
  bs16 1.721 | bs32 1.445 | bs8 1.737 | bs128 1.848 | bs256 1.801; judge us 34.35 / 108.66 / 142.96 / 87.26 / 251.00 /
  344.00). +2.5% over the board's 1.741 (board check 1.746). **FC = the stage-A submit candidate** (pinned
  h200/candidates/moe_w4a16/round10/10_r17_fc.py). Not yet locally runtime-gated (GPU lock queue of 17+ jobs);
  r17/gate_fb.sh queued on cand_r17_fb (same DFL kernels) -> rerun on FC once the lock frees.
- **r17d c88d86c5f6ef4382 launched 04:16:21 UTC** (mine 4 of 8; r17/cand_r17d_lab.py md5 659cf09f). Since prepared:
  DFE got a flush stride (a.dfl = FL + 256 * ST; flushes at t_first, +ST, ..., last task, each releasing the tasks
  since the previous one; DFE kernels no spill, DF == 2 SASS unchanged); CR entries use FL 255; + CRs2 (stride 2);
  timed = FC's table; 5 routings x 3 rounds x 2 orders; U2 rider moved to the last bucket (bs384).
- **r17d c88d86c5f6ef4382 returned 04:21: timed (FC table) 1.776x [1.749, 1.803], 5/5, prepare_s 74.4** (bs1 2.228 |
  bs16 1.711 | bs32 1.437 | bs8 1.738 | bs128 1.818 | bs256 1.813) = 2nd FC sample (FC 1.785). In prepare (us, paired
  vs R1, 5 routings x 3 rounds x 2 orders, eq diff 0 everywhere):
  - **H4 refuted: CR (K1 at 1 CTA/SM + co-resident K2) loses everywhere**: FULL bs16 +16.6, bs8 +6.2, bs32 +5.9,
    bs1 +3.6, nearby +3.5..+14.3; CR2 worse; CRs2 ~CR. K1 at 1 CTA/SM alone (M1) costs +7..+13 us and the eager
    per-task flush (RE, board grids) +0.5..+2 FULL vs DFL2's -0.7..-3. The lazy flush (DFL) stays.
  - DFL2 again: bs16 -0.72/-1.49, bs8 -0.82/-0.98, bs32 -3.15/+0.43, bs12 -3.83/-4.91, bs24 -5.25/-4.54,
    bs4 -1.22/-0.66, bs48 +0.29/+0.85; bs1 DFL2 +1.40 (bs1 stays DF-off). bs256 DFL3 -3.04/-2.05, bs192 -1.20/+0.05.
  - FA at bs1 in-prepare again -0.48/-1.38 (routings 3,2,2,3,2 experts) while the judge measured it 2 us slower twice.
  - **H5 confirmed: dequant-once K1 (a4: KS2 RB2, <= 32-token adaptive tiles, 1 CTA/SM) + board K2 + DFL3 =
    "a4k1L3"**: bs256 -11.68/-10.38 (a4L3 = a4 K1 and K2 -12.15/-15.78; a4k1 no DF -8.12/-11.17), **bs192
    -7.38/-5.60** (where the a4 K2 loses), **bs384 -21.96/-22.06 vs the 512 bucket's s2m2x4 config** (R256 config
    -2.45, R256L3 -6.57). K1-alone a4 -13..-21 us; the a4 K2 pays the DF poll at 1 CTA/SM (K2 +0.9 vs -4.4 alone).
  - **H6 (U2, bs384 routing, 369 / 470 MB of w13 codes, 22 / 28 experts):** slab (r15 lab_stream) 3.40 / 3.53 TB/s;
    block-ordered (CTA b reads 64-128 KB blocks b, b+G, ...) 3.80-3.85 / 3.91 TB/s; the same block read of a fresh
    contiguous buffer 3.80 / 3.91 (expert placement does not matter); **block-ordered with plain ld.global.v4 (no .nc,
    no L1::no_allocate) 4.02 / 4.10 TB/s (+5% over .nc.L1::no_allocate, the hint every weight load of ours uses).**
- **FD = r17/cand_r17_fd.py (= problems/moe_w4a16/cand_r17_fd.py, md5 0fedbddb): FC with bucket 256 = a4k1L3**
  (K1 (8,2,2,4,DFL build, adaptive, minb 1) c1 1 + board K2 DFL build c2 2, pdl 227). SASS: every kernel identical
  to FC's or to the r17d lab's a4 K1. Expected FC x ~1.005 (bs256 ~-3%). **FD 2b216b27c0224dca launched 04:24:18 UTC**
  (mine 5 of 8).
- **FD 2b216b27c0224dca returned 04:29: 1.787x [1.760, 1.814], 5/5, prepare_s 46.3, no fallback lines** (bs1 2.253 |
  bs16 1.705 | bs32 1.430 | bs8 1.758 | bs128 1.830 | bs256 **1.842** (FC 1.801, r17d 1.813)). **FD = best stage-A
  candidate** (pinned h200/candidates/moe_w4a16/round10/09_r17_fd.py).
- **r17e 10153f58b269408f launched 04:30:04 UTC** (mine 6 of 8; r17/cand_r17e_lab.py md5 74e82e54; source
  moe_cuda_src_r17w.py = r17 + stream2 + r17/wl_patches.py): WL = weight-load flavour of the GEMM rings (dss +
  134217728 * wl: 1 plain ld.global, 2 ld.global.L1::no_allocate, 3 ld.global.nc; 0 = board .nc.L1::no_allocate) on
  FD's table at 1/8/16/32 (W1-W3) and 128/256 (W1/W2), 12 and 300 (W1); a4k1L3 at 128 and 96; bucket-512 candidates at
  384/512/600 (board s2m2x4 vs a4k1L3 vs a4k1L3+W1); U2 v2 (bs600 routing): block stream in all 4 load flavours + slab.
  Timed = FD's table (2nd FD sample). WL builds: same REG/STACK as their bases (sm_90).
  **Hypotheses:** (H7) W1 beats FD by >= 1.5% FULL at the memory-bound decode buckets (bs8/16/32) (U2: plain loads
  +5% stream rate); (H8) a4k1L3 beats the board 512-bucket config at 384/512/600 by >= 3%; (H9) a4k1L3 at 128 loses
  or ties (LA a4both +5.0).
- **r17e 10153f58b269408f returned 04:34: timed (FD table) 1.781x [1.755, 1.808], 5/5, prepare_s 73.0** (bs1 2.230 |
  bs16 1.710 | bs32 1.413 | bs8 1.749 | bs128 1.838 | bs256 1.844) = 2nd FD sample (FD 1.787). In prepare (5 routings):
  - **H7 refuted (WL dead):** the L1-allocating weight loads lose in the GEMMs: W1 (plain ld.global) +2.1..+3.2
    FULL at decode, +10.7 bs128, +6.1 bs256; W3 (ld.global.nc) the same; W2 (weak L1::no_allocate) = FD
    (-0.07..-0.98). In the pure stream (U2 v2, bs600 routing, 419 / 520 MB) the opposite: L1-allocating f1/f3
    107.5-110 / 129.4-132 us vs .nc.L1::no_allocate f0 and weak no_allocate f2 114-115 / 138-139; slab 126 / 152. So
    the U2 "plain +5%" was the L1 allocation, which costs the GEMMs (x / smem pressure) more than it gains.
  - **H8 confirmed: bucket 512 -> a4k1L3**: bs384 -22.8/-22.3, **bs512 -38.3/-38.8 (-7%)**, bs600 -36.1/-38.5 vs the
    board's s2m2x4 config. bs300 (256 bucket): FD's a4k1L3 vs R1L3: R1L3 +18.1; bs256 R1L3 +8.6.
  - **H9 confirmed: a4k1L3 loses at the 128 bucket** (+4.5/+4.1 at bs128, +3.5/+3.0 at bs96) -> 128 stays DFL3.
- **FE = r17/cand_r17_fe.py (= problems/moe_w4a16/cand_r17_fe.py, md5 a4dbc158): FD with bucket 512 = a4k1L3**
  (DEFAULTS only; same build source as FD: identical VARIANTS and SASS, the board 512 kernels stay as the DF-off
  fallback). Scored shapes run FD's kernels; bs 362-724 (nearby) -6..-7%. **FE 0c5cbce7f30d48c7 launched 04:35:44
  UTC** (mine 7 of 8; leaves 1 for stage B).
- **FE 0c5cbce7f30d48c7 returned 04:39: 1.796x [1.769, 1.823], 5/5, prepare_s 45.9, no fallback lines** (bs1 2.253 |
  bs16 1.710 | bs32 1.450 | bs8 1.745 | bs128 1.835 | bs256 1.874). FD-kernel samples on the scored shapes: 1.787 (FD) /
  1.781 (r17e timed) / 1.796 (FE) -> ~1.788 vs board 1.741 (+2.7%; leaderboard now: 1.741 = rank 216/700, 1.79 ~ 182-185).
  **FE = the stage-A submit candidate** (h200/candidates/moe_w4a16/round10/08_r17_fe.py).
- **Judge routings decoded (r17/judge_routing.py on the shape seeds of 9 MoE runs, /tmp/judge_routing.txt):** bs1 had
  2 local experts in 7 runs (incl. both FA runs) and 3 in 2 -> routing does not explain FA's judge loss (it stays
  unexplained; in-prepare and judge disagree at bs1 for that K2 shape). Verify routings are very skewed: one hot
  expert takes 24-245 of 350-584 pairs at bs256 and 24-128 of 167-253 at bs128 (dequant-once tiles pay off there).
- **FE local gate (r17/gate_fb.sh -> /tmp/r17_gate_fc.log, 04:5x UTC):** eager all shapes x2 ALL OK; graph replay all
  shapes x2 ALL OK; DFL DFSLOW slow-producer poison test (lab-local r17c build, DFL everywhere incl. bs1) 0/5 poisoned
  at bs 1/2/3/8/16/33/130/257; (judge-like replay step crashed on a jl.py bug, fixed, re-queued as r17/gate_fe_jl.sh
  -> /tmp/r17_gate_fe_jl.log: 20 replays x 28 sizes + 100 x 7 risky sizes); **NOPOLL negative control 5/5 poisoned at
  bs16 / bs130** (the test sees a missing poll; with polls 0/5). The racecheck / synccheck steps printed the
  sanitizer's help (bad --kernel-name syntax, now kns=moe_gemm) -> re-queued as r17/gate_san.sh -> /tmp/r17_gate_san.log
  (racecheck + synccheck DFL bs 1/16/33/130, racecheck FE bs 8/256/400, memcheck FE bs 1/8/33/257/400).
  **FE judge-like replays (r17/gate_fe_jl.sh, 05:18 UTC; capture once, fresh inputs + 256 MB cold-L2 read + reference
  check every replay): 20/20 at all 28 sizes (1-5, 8, 12, 16, 24, 32, 33, 48, 64, 96, 128, 128-skewed, 129, 192, 256,
  256-skewed, 257, 300, 384, 512, 600, 1100, 16-skewed, 1-skewed) and 100/100 at bs 8/16/128/128-skewed/256/257/512;
  rdy back to 0 after every replay. ALL OK.** **Caveat: the a4 K1 needs 101-104 KB smem at bs >= 40 (x ring 64 KB + split-K
  buffers 32 KB), above sm_120's 99 KB opt-in, so locally buckets 256/512 ran the fallback3 config, not a4** (the judge
  ran a4 at bs256/257 timed + tests and bs489 self-test; labs r17d/e eq diff 0 at 192-600). Local a4 runtime coverage
  only at bs <= 38 (forced bucket entry): r17/gate_a4.sh.
  **Sanitizers (r17/gate_san.sh, 05:29): racecheck DFL 0 hazards, synccheck DFL 0 errors, racecheck FE 0 hazards,
  memcheck FE 0 errors.**
- **LB (verify engine) note, from the inner loop (moe_cuda_src task_body) and the r17 measurements:** per k16 step and
  16-row block a warp issues ~10 ALU ops (dequant 6 LOP/SHF + 4 HMUL2 scale) + W HMMA (W = 8-token tiles) + its x
  fragment loads. At W = 2 (16-token tiles, bs128/256 board) ALU dominates issue; RS-wgmma alone would only replace the
  HMMA issue and the x-fragment registers (B from smem), not the dequant. What it would buy is WIDE tiles at 2 CTAs/SM:
  B needs no registers, so N = 32-64 tokens per dequant fits (accumulators N/2 per row block per thread) where today
  W = 4 needs 219-240 regs (a4, 1 CTA/SM) - i.e. a4k1L3's dequant-once gain (-12 us bs256, -38 us bs512) without its
  occupancy loss (m1 control: 1 CTA/SM costs ~9%). Judge-proven RS-wgmma helpers exist (decode_layer cand_o10a_frozen.py
  wg_pv: m64n64k16 f16 RS, B K-major SWIZZLE_128B desc_sw128). The m16n8k16 A fragment = a warp's 16-row slice of the
  wgmma RS A operand, so our dequant output feeds it unchanged. Multi-day; needs an H200 to debug (sm_120 has no wgmma).
- **DFL correctness argument (for the pre-submit review):** (1) K2 is PDL-launched; griddepcontrol.launch_dependents is
  at K1's start, so when any K2 CTA runs, every K1 CTA has started -> K1 never waits on K2 (no co-residency
  assumption, deadlock-free). (2) K1: in each of a CTA's last FL tasks, after task_body, every warp executes
  __syncthreads (CTA-uniform condition: tl, my_nt), then warp 0 executes fence.acq_rel.gpu and lane e adds the number of
  this CTA's finished-but-unreleased tasks of local expert e with red.relaxed.gpu (release pattern; the barrier puts
  every warp's inter stores of tasks <= tl before the fence; the counts were precomputed by warp 0 into its own smem
  slots before the loop). Over all CTAs each expert's counter reaches exactly its K1 task count. (3) K2 skips
  griddepcontrol.wait; before the first inter load of a task whose expert differs from the previous task's, every lane
  acquire-loads (ld.acquire.gpu, spinning with ld.relaxed + nanosleep) until counter >= K1 task count of that expert
  (k1_need from K2's own routing with K1's tiling) -> synchronizes-with the release sequence (all updates are RMWs).
  x L1 prefetch is forced off in DF mode. (4) K3's griddepcontrol.wait (K2 complete => every counter was observed
  complete => every K1 red landed) precedes its reset of the counters; the next call's K1 has no PDL attribute.
  sm_90 SASS: K1 last STG < BAR.SYNC < MEMBAR.ALL.GPU < REDG; K2 first LDG.E.STRONG.GPU before the first inter
  LDGSTS (DF2 K2 SASS identical to the r16-audited DF1 K2). Scratch only: rdy[32] int32, zero between calls.
- **r17f lab prepared, NOT launched (r17/cand_r17f_lab.py md5 eeba51fa, pin round10/_lab_r17f.py; 29 variants, builds
  on sm_90; source moe_cuda_src_r17x.py = r17 + r17/dfx_patches.py):** timed = FE's table; 7 routings x 3 rounds x 2
  orders. Entries: (a) decode K1 x K2 split-K pairs re-tuned under DFL2 (3 x 3 at bs8/16/32); (b) **DFX** = DF == 3
  build: DFL + K2 poll elision (each K1 CTA's last flush adds 1 to rdy[32]; a K2 thread that once acquires rdy[32] >=
  K1's grid skips all later per-expert polls; per-thread flag in smem; K3 zeroes rdy[0..63]) as "XL2" at 8/16/32 (n1
  kernels: no spill) and "a4XL3" (a4 K1 + a4 K2, whose 1-CTA/SM K2 paid the poll most) at 256 / 800 / 1024; the
  k2r2n2 DFX build spills (K1 3 LDL, K2 9 LDL in the HMMA loop) -> not used; a noinline poll helper is worse (STACK
  72); (c) bucket 128: adaptive 16-token tiles a2L3 / a2k1L3 (experts with <= 8 tokens run 8-token tiles; no inner-loop
  spill) at 128 and 96; (d) bs1 pairs (FE / FA / K1 KS4 / K2 KS4xRB2); (e) bucket 1024 a4k1L3 / a4XL3 vs board at
  800 / 1024; (f) a4k1 flush window FL 5 / 8 at 256 / 512 (its K1 runs 1 CTA/SM = more tasks per CTA). Local gate r17/gate_r17f.sh queued (tune path, DFX eager all, 10 judge-like replays x 28 sizes, DFSLOW
  poison with k1grid passed (r17/df_poison_x.py), racecheck) -> /tmp/r17_gate_f.log. For stage B (1 check left) or
  the rental. **Local gate r17f (05:54): DFX eager all ALL OK; DFX judge-like 10 x 28 sizes ALL OK (rdy 0); DFX
  slow-producer poison 0/5 at bs 4/8/12/16/24/33/257 (k1grid passed); racecheck 0 hazards (bs 8/16/33); tune path ran
  bs16/1/12/128 (eq diff <= 2.8e-4 vs FE) and then raised IndexError at bs256 because locally every bs256 entry (a4)
  exceeds sm_120's 99 KB smem and is filtered out (empty entry list) - judge-irrelevant (227 KB), the exception is
  caught and the default (FE) table kept.** Ready to launch as the stage-B check (r17/cand_r17f_lab.py md5 eeba51fa
  -> copy to problems/moe_w4a16/cand_r17f_lab.py).
- **r17d lab prepared (r17/cand_r17d_lab.py, not launched):** CR = co-resident pipelined K1/K2 at decode: K1 at 1
  CTA/SM (grid = #SMs) leaves a slot per SM for the PDL-launched K2, K1 releases every task (DFE = DF == 3 build:
  flush window unbounded, flush 0 precomputed, later flushes decode their own task; sm_90 no spill; DF == 2 SASS
  unchanged by the DFE patch, diffed), so K2 streams W2 of finished experts while K1 streams W13. Entries per decode
  bucket: R1 / DFL2 / CR (c 1+1) / CR2 (c 1+2) / RE (board grids, eager flush) / M1 (K1 at 1 CTA/SM, no DF); nearby
  12/24/4/48 R1 / DFL2 / CR / CR2; bs256 R1 / DFL3 / a4L3 / a4k1 / a4k1L3 (dequant-once K1 only + board K2), bs192 and
  bs384 the same family; U2 rider (bs16/256): block-ordered (Triton-like) stream of the touched experts' codes vs the
  r15 slab stream vs the same block read of a fresh contiguous buffer (moe_cuda_src_r17u.py = r17 + r17/
  stream2_patches.py). Timed = the FB table (2nd sample of FB's kernels). Local gate r17/gate_r17d.sh queued.
  **Hypotheses:** (H4) CR beats DFL2 by >= 2 us at bs8/16/32 and >= 1 us at bs1 (one continuous weight stream); kill
  if CR's K1 at 1 CTA/SM loses more than the overlap gains (M1 shows the K1-only loss); (H5) a4k1L3 beats DFL3 at
  bs256 by >= 2% (K1 -11 us dequant-once without the a4 K2's poll cost) and is not slower at 192/384; (H6) U2: if the
  block-ordered read of our codes reaches >= 4.1 TB/s while slab stays ~3.6, the weight access order is a lever.

**Round 9 stage 1 (agent 22:39 UTC 10-24 -> 02:00 UTC 10-25; implements DESIGN_r9.md; checks: 0 left on 10-24, <= 8 of 10-25).** Work dir r16/.
- r16 source (r16/make_src_r16.py applies r16/df_patches.py to moe_cuda_src_r15.py -> moe_cuda_src_r16.py; + r16/dq_patches.py
  -> moe_cuda_src_r16q.py): **DF = S3-lite PDL dataflow.** Compiled only into DF-capable builds of a variant (dss +
  33554432, template DF of task_body/phase_loop): the board kernels stay byte-identical (sm_90 REG/STACK equal to
  cand_r15_f1). Runtime a.dflow: bit 0 on, bit 1 per-warp release, bit 3 (8) REL2 deferred release. K1 release at
  task_body's tail (after the epilogue stores): DFg = named barrier 14 of the ks0 warps + thread 0
  `red.release.gpu.add rdy[e],1`; DFw = lane 0 of each ks0 warp after __syncwarp (need x RBG); DFd = DFw deferred to
  super-step 1 of the next task (stage consumed, next not issued; stores acked by then) + after the loop. K2: no
  griddepcontrol.wait; every lane acquire-polls rdy[e] >= need[e] (K1 tiles x K1 NRBG from K1's NT8/adapt, passed in
  GemmArgs) before the first-task x prologue and before each cross-task x prefetch (expert recomputed from tl, no
  register held); x L1 prefetch forced off; K3 zeroes rdy[] after its PDL wait. Table pdl field: 1 board, 3 DFg, 7 DFw,
  23 DFd. sm_90 SASS: acquire = LDG.E.STRONG.GPU + CCTL.IVALL; release = MEMBAR.ALL.GPU + REDG.STRONG.GPU; no inter
  LDGSTS/LDG before the first acquire in any K2. DF K1 at bs128/256 (k2r2n2 m2) has STACK 40 vs board 16 (any release
  code adds it; 2 LDL in the HMMA loop); other DF kernels equal to board.
- Local (sm_120): eager all scored/test/nearby PASS with DF; slow-producer test (MOE_DFSLOW: every 5th K1 CTA sleeps
  40 us per task) judge-like replays 15 sizes x 30 PASS; poison test r16/df_poison.py: with polls 0/5 poisoned at
  bs 1/16/33/128/257, **negative control MOE_DFNOPOLL 5/5 poisoned at every bs** (K2 really overlaps K1; the polls are
  what keeps it correct; prepare's self-test also caught NOPOLL and fell back). Local K-alone: release costs ~+7 us on
  bs1 K1 (DFg = DFw; sm_120 MEMBAR), hence DFd.
- DQ (r16/dq_patches.py, not in LA): K2 dynamic task queue (task 0 static, later tasks from rdy[32] grabbed two ahead,
  one __syncthreads per task); for LB if DF works but leaves the K2 tail.
- LA lab = r16/cand_r16a_lab.py (r16/make_lab.py: posts r15b..e + r15_labstream + r16/r16a_post.py; 50 variants).
  **Timed = board R1 + DFd at every bucket** (judge tests exercise DF). In prepare per bucket (256, 128, 1, 16, 32, 8,
  nearby 192/384/96/48/24/12/4/600): equality of every entry vs R1 (eager, 3 routings), K1-alone R1 vs DF modes
  (= release cost R-rel, no consumer), K2-alone (counters pre-satisfied = poll cost), paired order-alternated FULL A/B
  (8 rounds x 3 routings, graph, cold L2) of R1 / DFg / DFw / DFd. bs128/256 also: m1 occupancy control, a4both (C5),
  r1a4 (RB1 x <=32 tokens, 2 CTAs/SM, xs ring) both / K1 only, a4both+DFg, r1a4+DFg; compute-only / weights-only probes.
  bs1: K2 KS8xRB2 (+DFg). Rider U: r15 lab_stream (flat read of the touched experts' codes) at bs16/256 next to wonly
  probes (bs16 K1/K2, bs256 K1). Tune path run end-to-end locally (r16/cand_r16a_tunetest.py).
  **Hypotheses:** (1) R-rel: some DF mode's K1-alone <= +1% (else the release is the cost); (2) best DF mode beats R1
  by >= 3% FULL at bs256 (central -12 us) and >= 1.5% at bs128, ~-1.5 us at decode; eq diff 0; (3) wide sweep: m1
  control separates occupancy from dequant in a4both; r1a4 ties/loses at bs128 (r8 A), < 3% at bs256; compute-only
  ratio r1a4/board at bs256 > 0.92 kills it; (4) U: flat stream rate at the bs256 K1 byte count vs wonly probe.
- Freeze: r16/freeze_r16.py <board> <out> <bucket>=<pdl>,... (board CUDA + DF patches without test hooks, DF-capable
  kernels added for DF buckets, DEFAULTS_BOARD kept as the per-bucket DF-off fallback in self-test / graph validation).
- Pre-launch local gate on the exact LA build (latest sources): DFd slow-producer judge-like replays 15 sizes x 20 PASS,
  poison test DFd 0/5 at bs 1/16/33/128/257 (table kept pdl 23), racecheck 0 hazards + synccheck 0 errors (bs 1/16/33/130
  DFd), tune path end-to-end PASS (local timings meaningless: sm_120 DF K1 bs256 +64..+74 us K1-alone, bs1 +8 us; bs12
  FULL DF -1.7..-2.5 us; equality diff 0 everywhere, rdy back to 0 after every graph).
- **LA 50673d2dfa7244b8 launched 00:00:12 UTC 10-25** (check 1/8 of 10-25): problems/moe_w4a16/cand_r16a_lab.py (= r16/cand_r16a_lab.py).
- **LA 50673d2dfa7244b8 returned 00:03: timed (board R1 + DFd everywhere) 1.754x [1.728, 1.781], 5/5** (bs1 2.201 | bs16
  1.711 | bs32 1.419 | bs8 1.762 | bs128 1.784 | bs256 1.733; R1 samples 1.736-1.754 -> same level; cross-run per-shape
  differences are routing-draw noise). Log profiles/cand_r16a_lab.50673d2dfa7244b8.log. In prepare (us, paired, vs R1):
  - **R-rel: the release costs 3-7% of K1 alone in every placement** (DFg/DFw/DFd within 0.5 us): bs256 +14.7 (+6.6%),
    bs128 +11.2 (+6.3%), bs16 +3.0, bs32 +2.4, bs8 +2.2, bs1 +0.8 = ~1.3-1.8 us per task at verify, 0.4-0.5 at decode
    (MEMBAR.ALL.GPU waits for the warp's in-flight ring loads; deferring to super-step 1 does not help). K2 poll cost
    (counters satisfied): +1.1 bs256, +0.6 bs1, +1.2 bs16, +1.5 bs32, +2.3 bs8. **Kill criterion 1 met for DF as built.**
  - FULL DFg: bs256 +11.5, bs128 +2.2, bs1 +1.5, bs16 +1.7, bs32 +0.7 (med +2.3), **bs8 -1.8 (med -0.8)**, nearby: bs192
    +8.2, bs384 +9.6, bs96 +2.5, bs48 +4.8, **bs24 -6.3, bs12 -4.5**, bs4 +2.2, bs600 +9.1. eq diff 0 everywhere (1.5e-5
    at bs1 = k2k8 rounding order), rdy back to 0 after every graph.
  - **The overlap itself is worth 4-10 us**: (dK1 + dK2) - dFULL = bs256 4.3, bs128 10.1, bs192 4.3, bs96 7.3, bs600 7.2,
    bs8 6.3, bs24 9.3, bs12 8.7, bs32 3.2, bs16 2.5, bs48 2.1, bs4 1.1, bs1 ~0 -> a release that costs ~nothing would win
    at almost every size. Next: lazy flush (DFz, below).
  - Wide sweep (kill criterion 3 met): r1a4 compute-only bs256 214.1 vs board 204.4 (ratio 1.05 > 0.92), FULL +26.7
    bs256, +0.04 bs128; m1 control (board at 1 CTA/SM) K1 +20.0 bs256 / +21.2 bs128 -> occupancy is worth ~9%;
    a4both = -10.7 K1 vs board (-30.7 vs the m1 control: dequant-once is real but 1 CTA/SM eats 2/3 of it), FULL bs256
    -2.1 (med -5.7; C5 -4.8 / -9.6), bs128 +5.0, bs192 +3.9 -> not adopted (< 3%, slower at nearby 192).
    Probes bs256 K1 board full 222 / comp 204 / wonly 139.7; a4both comp 194 / wonly 153; bs128 K1 177 / comp 165.
  - **U rider: flat read of exactly the touched experts' codes = 3.6-3.7 TB/s** (bs256 w13 453 MB in 124 us net, 386 MB
    / 107 us, 436 MB / 120 us; bs16 235 MB / 67 us = 3.5 TB/s); our weights-only probes reach ~95% of that (bs256 K1
    478 MB codes+scales 139.7 us). The H200 does not stream these bytes at 4.1+ TB/s with LDG -> **U is not ours**.
  - **bs1 K2 KS8xRB2 (k2k8): FULL -0.77 mean / -1.65 median (C5: -0.75 / -1.6) -> 2nd consistent lab** -> FA.

**Design r9 JUDGED (design judge, 2026-10-25 ~00:40 UTC, no checks): `DESIGN_r9.md` supersedes the two r9 studies below.** Plan: LA lab = S3-lite PDL dataflow (K1 per-expert release counters, K2 per-task acquire-poll instead of griddepcontrol.wait, K3 resets; fills the K1 tail at verify, deadlock-free via launch_dependents-at-start) + verify wide-pass sweep of existing template shapes with an m1 occupancy control and compute/weights-only probes + riders (per-task release cost R-rel, flat-stream U microbench, bs1 K2 KS8xRB2); FA freeze; LB = one verify engine (RS-wgmma or XP x path) picked by rental ncu / LA probes; PX persistent deferred. Predicted central 1.784 (S3-lite) -> 1.855 all stages [1.755, 2.057]. Struck: both designs S1 numbers (r8 A a4e2cc35 timed KS1xRB1xa4 m2 at bs128: +2.2% K1; C5 a4both realization ~0.25), RF 6 us fusion constant (FULL-(K1+K2-4.86) = -1.7..+0.3; stream-K null), PA lean loop (U2 null), PA SSQ finalize (<= +0.5%). Score arithmetic: r9judge/predict_r9.py.

**Design r9 roofline (design agent (roofline angle), 2026-10-24 ~21:45-22:20 UTC, no checks): `DESIGN_r9_roofline.md`.** Budget vs 4.3 TB/s (log-gap): weight stream 3.5 TB/s marginal = 38% | per-kernel constants (~6 us + B/3.45 TB/s for each of K1/K2) = 36% | verify re-dequant per 16-token tile (1.59/1.26 passes at bs256/128) = 29%. All shapes at 3.7 TB/s = 2.518x (= leader). Design PX: persistent K1+K2 with per-(expert, k-slice) release/acquire counters + W<=8 dequant-once verify tasks (+ RS-wgmma later); predicted 1.995x [1.92, 2.05]. Next: S1 lab check = verify W<=8 A/B + PX-lite probe + stream microbench. Scripts: r9roof/.

**~22:15 UTC 10-24 — design r9 (prior-art angle), no checks: DESIGN_r9_prior-art.md.** Gap shares to practical ceiling (2.76x): bs256 28.5%, bs1 19.3%, bs128 18.3%, bs16 12.4%, bs8 10.9%, bs32 10.7%. Design XP-flow (expert passes = all tokens of an expert per pass, dequant once, RB1 x <=64 tokens, CTA-wide x ring, hot-first; then MonoMoE-style per-expert dataflow K1+K2; then K2-SSQ one-pass K3). Predicted S1 1.90 / +S2 1.96 / +S3 2.07 / +S4 2.10x (range 1.94-2.24). Local sm_90 probe: RB1xW4 128 regs 0 spill, RB1xW8 88 B spill, RB2xW4 160 B spill. Tools: r9pa_tools/.

**18:43 UTC — MoE scored run 4faa57f1d8974d4a (cand_r15_f1.py): 1.741× [1.715, 1.767], passed → KEEP.**

**Round 11 / orchestrator round 6 (agent 16:25-17:35 UTC): submit candidate `cand_r15_f1.py` -- exact-file check 6d87ac45ffac4ea3 = 1.746x [1.720, 1.772], 5/5, fused path ok; same kernels timed 1.754 / 1.736 in labs (mean 1.745 vs cand_r14_fm 1.70, +2.8%). Change: 2 row blocks per warp (RB2) at bs1/8/16/32 halves the x-load work per weight byte (x path cost 15-20% at bs16/32). TMA weight rings (per-warp BK and producer-warp PT) measured and refuted. Checks 6/6 used, none pending. Details: section "Round 11"; h200/notes/moe_w4a16_round6.md.**

**16:38 UTC — MoE scored run bf19a46f12814788 (cand_r14_fm.py): 1.711× [1.686, 1.737], passed → KEEP; MoE rank 179.**

**Round 10 (agent 13:42-15:20 UTC): submit candidate `cand_r14_fm.py` -- exact-file check 3c73ea2804d64be1 = 1.694x [1.669, 1.720], 5/5, fused path ok; table M timed 1.699/1.694/1.698/1.694 vs board F3 1.677 (+1.1%). Fixes: K2 W2 prologue loads kept above griddepcontrol.wait (ptxas had sunk them on sm_90) + U2 ring unroll on the two d2 kernels. Checks 6/6 used, none pending. Details: section "Round 10"; rental plan h200/notes/moe_w4a16_round5.md.**

**08:45 UTC — moe_w4a16 scored run c1922c6d80554022 (cand_r8_f1cpa.py): 1.636× [1.612, 1.661], passed, ≥ board 1.578 → KEEP; MoE rank 162; overall 106.**

**Round 8 (agent 04:48-07:45 UTC) — ROOT CAUSE of the ~1.00x r5a/r6c8/r6_c3t checks found and fixed** (K3 y loads hoisted above griddepcontrol.wait in the sm_90 build -> self-test fail -> Marlin fallback; details in section "Round 8"). Lab check A a4e2cc35372e4944 (fixed r8 lean build, F1 table + cp.async ring at bs128/256): **1.642x [1.618, 1.667]** (bf16nw 1.578x). **Submit lead: cand_r8_f1cpa.py**, exact-file check B 22f682fdee9147f0 pending (launched 06:10). Every r5/r6/r7-source file (incl. h200/candidates/moe_w4a16/10_hyb_r6_c6big.py, 20_hyb_r7_c6big.py) has the K3 bug; use moe_cuda_src_r8*.py / r9.

**Orchestrator 04:40 UTC — WARNING:** a newer MoE source snapshot (used in decode_layer cand_f1b) again stores post_expert_norm/norm_w as FP32 `(w.float()+1)` and reads `const float* nw` in moe_combine and the mega path. The submitted MoE file (cand_tune3_frozen_bf16nw.py) is fine, but every newer MoE candidate/snapshot must use the BF16 combine (see REVIEW_KIMI.md).

**Orchestrator 04:25 UTC — returned checks (queue now empty):** cand_r6_c3t 3166ada878b8490c 1.001× (passed; fallback path).

**02:22 UTC — moe_w4a16 scored run 516a7e8d32e5412a (cand_tune3_frozen_bf16nw.py): 1.578× [1.555, 1.602], passed, ≥ 1.565 → KEEP; MoE board rank 160; overall board rank 158 (was 439).**

**Orchestrator 01:53 UTC — returned checks:** cand_r6c8_lab f868e0f2c7214bee 1.002× (passed; likely fallback path).

**Orchestrator 01:25 UTC — returned checks:** cand_r5a_lab 25c3397341174986 1.000× (passed; likely the fallback path — see the package notes on r5a's bs=40 self-test).

**Orchestrator 23:15 UTC — checks that returned after the agents were cut off by the session limit (~22:10 UTC):** cand_tune3_frozen_bf16nw 296cb7621caf47f3 **1.578×** (≥1.565 → its scored run 516a7e8d32e5412a stays) · cand_r2a_lab f9f17633f8aa4c82 1.548× · cand_r3a_lab c59ef1f562db4cb5 1.547× · cand_r4a_lab 1ec77642334349b1 **1.572×** (all passed). Still queued: cand_r5a_lab 25c3397341174986, cand_r6c8_lab f868e0f2c7214bee, cand_r6_c3t 3166ada878b8490c.

**ORCHESTRATOR 20:25 UTC — JUDGE THROUGHPUT (read before launching any check):** our whole team gets ONE judge slot every ~12 min (≈4.6 jobs/hour for all tracks together), strictly first-come-first-served by creation time, no cancel. ~26 of our jobs are queued now, so a check launched now starts around 02:00 UTC — after your stage deadlines — and every extra check also delays tomorrow's first results. From now on: launch a new check only if it is (a) the final verification of the exact frozen file you will propose for submission, or (b) one decisive experiment you cannot answer locally; at most ONE new check per track until the queue drains. Prefer folding experiments into checks you were going to run anyway. Record every pending job in NOTES.md so a later round can collect results; do not sit polling for hours — implement locally meanwhile, and return on time with pending job ids listed.**


**Orchestrator 19:45 UTC — research race results (read them before your next check):** `../../dev/research/moe_opus.md` and `../../dev/research/moe_kimi.md` (independent; both source-verified). Agreement: nothing in the image is a drop-in (flashinfer mm_bf16_fp4 = SM100/120 only; flashinfer SM90 W4A16 MoE = MXFP4, lossy for NVFP4; DeepGEMM FP4/mega_moe = SM100; hpc = FP8) → own kernel. Top items: (1) Opus S1 TMA/cp.async.bulk weight ring, 96–160 KB in flight/SM, feeding existing dequant+mma (projected 1.59→~2.08×; de-risk first with a lab bandwidth test); (2) S2 CTA-cooperative dequant-once units + cost-aware hot-expert split for bs≥32; (3) prefetch W2 before griddepcontrol.wait; (4) K3: Kimi found SGLang's in-image SM90 `FusedPostExpertNormWeightedSumTRTLLM` (clusters, PDL, vectorized) as a cheap K3 replacement to A/B, vs Opus's fold-K3-into-W2-epilogue; (5) SASS diet: bs256 K1 is 75 KB SASS (lab: 32 KB ≈ +2 µs, 128 KB ≈ +31 µs cold); (6) Kimi: port Chord's H200 schedules (wgmma wait<1>, 2–4 CTAs/SM windows, semi-static small-token scheduling, shape-aware stream-K) and Humming's exact-NVFP4 grouped machinery; humming-kernels 0.1.12 may be installed in the image — probe `import humming` in a lab slot.

**Submit candidate (orchestrator 19:07 UTC): `cand_tune3_frozen_bf16nw.py`, check 296cb7621caf47f3 pending — fixes Kimi's BF16-weight-stored-as-FP32 finding, see REVIEW_KIMI.md. All new candidates must keep BF16 weights BF16 in prepare.**


**Submit candidate: cand_tune3_frozen.py (== submission.py), check F1 b8e6315041e5495d = 1.589x [1.565, 1.613], 5/5 tests (passed).** Frozen from C3 304f643c1aef4ac6 (1.574x): TUNE=False, C3's printed [table] hard-coded as DEFAULTS, no mega path, 12 compiled gemm variants (was 62 + 6 mega). Starter backed up as submission_starter.py. Only the user submits.

Checks used today: 4 (C1-C3 + F1). Server quota 20/day; read `okc problems --json`.

## Results
| check | job | candidate | speedup (95% CI) | notes |
|---|---|---|---|---|
| C1 | 71d70249eb764712 | cand_tune1.py (fused 3-kernel CUDA + TUNE sweep) | **1.229x** [1.211, 1.248] | 5/5 tests; has the x-load serialization bug (found after submit) |
| C2 | 8a9a84f4e8104117 | cand_tune2.py: x-load fix, 3-op scale pair, adaptive tile width, cross-task x prefetch, 62-variant sweep, prologue cal | **1.571x** [1.547, 1.594] | 5/5 tests |
| C3 | 304f643c1aef4ac6 | cand_tune3.py (TUNE=True): + x L1 prefetch knob, + single-kernel cooperative path (never won) | **1.574x** [1.550, 1.598] | 5/5 tests; per shape below |
| F1 | b8e6315041e5495d | cand_tune3_frozen.py: C3 table frozen, TUNE=False | **1.589x** [1.565, 1.613] | 5/5; bs1 36.9 (2.10x) bs16 133.0 (1.44x) bs32 167.8 (1.22x) bs8 88.8 (1.60x) bs128 279.4 (1.65x) bs256 375.5 (1.65x) |

### C2 per shape (judge, us): sglang -> ours
bs1 76.5->39.0 (1.96x) | bs16 186.9->130.1 (1.44x) | bs32 204.8->167.0 (1.23x) | bs8 146.3->91.4 (1.60x) | bs128 458.5->278.3 (1.65x) | bs256 616.0->373.2 (1.65x)
- Sweep (graph incl. ~5 us fixed): K1 2.5-2.7 TB/s (bs8..128), 2.0 at bs256; K2 2.0-2.2 TB/s; bs1 K1 1.7, K2 1.2.
- prologue (launch+routing, no local pairs) = 6.9/7.3/7.9 us graph at bs1/32/256 vs empty 5.0 -> ~2-3 us.
- Winners: bs1 k4d2c2+k8d2c2; bs8 k4d1c3 both; bs16 k2d2c2+k1d2c2; bs32 k2d1c3+k1d2c2; bs128 adaptive k2a4 both; bs256 k2r2n2 both. PDL on everywhere.
- Diagnosis: ~40% issue utilisation, ~2.5 KB/warp in flight; x chunks (L2) only 1 chunk ahead -> each chunk stalls ~L2 latency.

| C3 detail | 304f643c1aef4ac6 | cand_tune3.py: + x L1 prefetch 1-2 k256 ahead (runtime knob, swept 0/1/2 per kernel), + single-kernel cooperative path (bs<=64: gemm1 -> grid barrier with W2 loads in flight -> gemm2 with z + sum z^2 atomics -> barrier -> parallel combine), defaults = C2 winners | 1.574x (row above) | |

### C1 per shape (judge, us): sglang -> ours
bs1 77.1->43.5 (1.77x) | bs16 186.5->150.3 (1.24x) | bs32 208.3->207.2 (1.00x) | bs8 141.7->106.4 (1.33x) | bs128 470.0->435.3 (1.08x) | bs256 626.1->575.9 (1.09x)
- Effective BW only 1.2-2.3 TB/s. Sweep winners: K1/K2 k4r1n1d1c3 (KS4, DSS1, 3 CTAs/SM) for bs8-32, k8 for bs1 K1, k1r1n2d1c3 for bs128/256: max occupancy wins -> latency bound.
- Cause found in SASS after submit: `xc = pred ? load : xc` made every x-chunk load wait on the previous outstanding load (MOV chain),
  8 serialized L1/L2 round trips per k256 super-step. Fixed (unconditional loads, zero row for padded slots). Local: bs256 -31%, bs128 -19%, bs32 -13%.
- H200 calibration: empty graph 4.96 us; torch sum of 537 MB = 140 us (3.84 TB/s), 250 MB 76 us, 74 MB 33.6 us.
- K3 standalone ~2.6 us (bs1) to ~6.3 us (bs256) beyond the graph fixed cost. Build 45 s on judge (36 variants), prepare 52 s total.

## Design (cand_fused / cand_tune1; source split into moe_cuda_src.py + driver_part.py, assembled by make_cand.py)
- K1 route-in-CTA + W13 GEMM (mma.sync m16n8k16, weights as A, tokens as B) + fused SwiGLU -> inter bf16 [pairs,4096].
- K2 route + W2 GEMM -> y fp32 [pairs,4096] (PDL: routing + first weight loads before griddepcontrol.wait).
- K3 per-token: z=y*(1+w), RMSNorm per slot, weighted sum -> bf16 (PDL).
- Lossless repack: per (expert, 16-row block, k64, lane) 16 B; word layout "L11" dequant = 5 shifts + 6 LOP3
  per 8 codes (searched: no tiling/XOR layout at <=10 ops exists). Exact: bf16 denormal * {sf*2^118} then gs*2^8 in fp32.
- Variants (template): KS (intra-CTA split-K), RB (row blocks/warp), NT8 (8-token tiles), DSS (k256 prefetch depth).
- Fallbacks: SGLang Marlin (if sglang imports) else torch fp32 path.

## Local status (sm_120, correctness only)
- harness_local --shapes all --seeds 3: 69/69 PASS, rel err ~2.5e-3 (bf16 inter rounding, like SGLang).
- dev_variants.py: all 34 gemm variants x PDL on/off x cps 1/3, generic-scale variants and bs1100 chunking PASS.

## Orchestrator note (agents stopped by a session limit 16:55 UTC; results that came back afterwards)
- C3 **304f643c1aef4ac6** (cand_tune3.py, TUNE=True at line 1600): **1.574× [1.550, 1.598]**, passed. Profiles: profiles/cand_tune3.304f643c1aef4ac6.{txt,log}. Not frozen yet.
- C2 8a9a84f4e8104117 (cand_tune2.py): 1.571× [1.547, 1.594], passed.

## F1 freeze (cand_tune3_frozen.py, from C3 304f643c1aef4ac6)
- Built with `python freeze.py profiles/cand_tune3.304f643c1aef4ac6.log cand_tune3_frozen.py`. freeze.py now compiles only the
  (shape, gated) pairs the table and fallback3 launch (`_USED` filter), plus the 2 generic-scale variants: 12 kernels, sm_90 build 24 s locally
  (C3: 62 + 6 mega, 69 s on the judge). The CUDA source is byte-identical to cand_tune3.py's. The driver is the current driver_part.py
  (= cand_tune3 + `_validate_table`: each bucket's choice is graph-captured and replayed on synthetic input in prepare, falling back to fallback3
  on failure; + `_graph_time` exception guard, used only when TUNE). There is no timing in prepare.
- Frozen table (C3 sweep winners; the C2 defaults stood except bs1 K2 and bs256 K1):
  bs1 k4d2m2c2 + k4d1m3c3 | bs8 k4d1m3c3 both | bs16 k2d2m2c2 + k1d2m2c2 | bs32 k2d1m3c3 + k1d2m2c2 | bs128 adaptive k2a4m2c2 both |
  bs256 k1r2a4m1c1 + k2r2n2m2c2. PDL is on everywhere and x-prefetch is 0 everywhere (C3: x1/x2 never beat 0 in FULL).
- C3 judge per shape (us, sglang -> ours): bs1 79.5->38.7 (2.05x) | bs16 176.1->123.3 (1.43x) | bs32 204.1->167.3 (1.22x) |
  bs8 142.7->89.4 (1.60x) | bs128 471.4->288.3 (1.64x) | bs256 619.0->380.3 (1.63x).
- Nearby sizes use the nearest bucket in log(bs), with ties going to the smaller bucket: 2->1, 3-5->8, 12->16, 24/48/64->32, 96/192->128/256, 300-1024->256.
  Above 1024 the batch runs as 1024-token chunks.
- Local (sm_120, correctness only): harness_local --shapes all --seeds 3 gives 69/69 PASS (rel err ~2.5e-3). dev_graphcheck.py (new: capture once,
  copy fresh inputs, replay, check) gives 46/46 PASS on tests + scored + nearby, plus bs 1100 (chunked), 48 and 640-skewed. sm_90 compile OK.
- SASS text per kernel (sm_90): combine 9 KB; gemm 26-35 KB (bs1-32 variants), 50/56 KB (bs128 adaptive K2/K1), **75 KB (bs256 K1 k1r2a4m1)**.
  The lab measured instruction fetch on a cold L2 at about 2 us for 32 KB and about 31 us for 128 KB straight-line. bs256's K1 may therefore pay
  several us of fetch, so shrinking it (fewer unrolled paths) is worth trying next, not in the freeze.

## Round 2 (agent restarted 18:50 UTC; check budget = 16 left at 18:46 minus 2 reserved = 14)
Efficiency vs practical ideal (distinct experts' weights once at 4.3 TB/s + 3 us), F1: bs1 54%, bs8 69%, bs16 61%, bs32 63%,
bs128 56%, bs256 43%. Ceiling ~2.8x geo; leader 2.33x.
Ranked plan (expected geo gain; check):
1. R2-A L2 prefetch knobs (own weights pfd 1-8 super-steps ahead via prefetch.global.L2 per lane or cp.async.bulk.prefetch.L2,
   evict_first/last hints, W2 -> L2 prefetch inside K1) swept per bs + LAB warm/cold-L2 K1/K2 on 1-2 experts
   (memory-latency vs issue bound). +5-15% if latency-bound. Check C4 (cand_r2a_lab.py).
2. R2-B fold K3 (combine) into K2 via a per-token last-arriver epilogue: one kernel less, no y re-read. +2-3% (bs1/8 most).
3. R2-C bs1/bs8 small-shape latency (deeper split, startup); depends on C4's warm/cold.
4. R2-D bs128/256 dequant-once (shared-memory bf16 weight tile reused by all token tiles) if C4 says issue-bound at n>=32. +5-10%.
Every check launched is logged below the moment it starts.

### Round-2 check log
- C4 **f9f17633f8aa4c82** launched 18:54 UTC: cand_r2a_lab.py (= make_r2.py TUNE=True --lab lab_moe.py). R2-A knob sweep (C3 top-4
  variants per bs x pfd/pm/evf coarse+fine, W2->L2 prefetch options in FULL) + LAB warmcold (K1/K2 on 1-2 experts, n=1/8/32/128 tokens
  per expert, cold vs warm L2). Decides: latency-bound (prefetch wins / warm << cold) vs issue-bound (warm ~ cold).
  **Result 20:03: 1.548x [1.525, 1.572]** (5/5; WORSE than F1 1.589x). Per shape: bs1 38.8 (2.01x) bs16 132.7 (1.40x) bs32 171.8
  (1.20x) bs8 91.3 (1.57x) bs128 281.3 (1.63x) bs256 390.5 (1.61x).
  - L2 own-weight prefetch (pfd 1-8, per-lane or bulk) is WORSE everywhere by 3-13% (e.g. bs16 K1 83.9 -> 93.5 with p1l).
    evict_first hint neutral-to-slightly-worse. W2->L2 prefetch in K1: neutral at best (16MB@2 ties), 8-48 MB@0 worse.
  - LAB warmcold (graph us incl. ~5 us fixed): e1 n1 K1 17.4 cold / 16.3 warm, K2 16.3/14.3; e2 n1 24.1/22.2, 18.1/16.4;
    e1 n32 38.8/34.0; e2 n128 107.8/102.6. Warm L2 is only 5-10% faster => NOT DRAM-latency-bound; in-SM bound (issue/dependency
    chains and probably cold instruction fetch: lab 32 KB SASS ~ +2 us, the r2 knob code made kernels 40-62 KB).
  - The same default config measured slower than in C3 (bs256 FULL dflt 389.9 vs C3 371-379), consistent with the bigger r2 code.
  Decision: drop pfd/evf/W2-prefetch; freeze with r6 lean builds (features compiled out); CPA verdict waits for C6/C7.
- C5 **c59ef1f562db4cb5** launched 19:17 UTC: cand_r3a_lab.py (= make_r2.py --src moe_cuda_src_r3.py --drv driver_r3.py TUNE=True
  --lab lab_moe.py --labexps smscale,xloc). Same knob sweep as C4 plus pfd=16, plus fz (combine folded into K2: per-CTA
  end-of-tasks arrival counters, last arriver combines; locally SLOWER: the last CTA serialises most tokens' combines) re-timed
  for the 4 best FULL combos. LAB smscale (K1/K2 with grid cut to 132/99/66/33 SMs: per-SM vs shared bound) and xloc
  (8 experts x same 8 tokens vs distinct tokens). **Result 21:06: 1.547x [1.524, 1.571]** (5/5; r3 code, bloated like C4).
  bs1 39.0 bs16 132.4 bs32 172.2 bs8 91.1 bs128 280.5 bs256 379.4.
  - fz (combine folded into K2, end-of-CTA arrivals): MUCH slower everywhere: bs1 40.7->44.5, bs8 93->109, bs16 127->158,
    bs32 172->221, bs128 295->485, bs256 380->590. Dropped for good (the last CTA serialises the combines).
  - LAB smscale (graph us incl ~5 fixed; grid cut to 132/99/66/33 SMs): bs8 K1 60.6/70.6/78.0/111.9, K2 40.9/45.2/53.1/81.1;
    bs32 K1 98.5/119.1/133.9/206.8, K2 62.6/73.8/88.1/151.0; bs256 K1 210.1/243.9/306.8/532.3, K2 123.7/146.4/180.8/302.6.
    Fits t_net = a + b/N_SM with a = bytes/(4.3-4.6 TB/s) (bs8 K1 a=38.5 b/132=17.1; bs32 a=57.3 +36.1; bs256 a=97.5 +107.5):
    DRAM time and SM time ADD instead of overlapping. At 33 SMs the SMs issue ~3.4 IPC (near peak: per-SM capacity ~ 6 TB/s
    machine-wide); at 132 SMs only ~1.6 IPC => under real memory load the per-warp prefetch depth (DSS 1-2 super-steps of
    2.3 KB) cannot cover the loaded latency. Points to deeper in-SM buffering (CPA ring, C6/C7/C8), not to L2 prefetch.
  - LAB xloc: 8 experts x 8 tokens, same tokens for all experts K1 59.8 K2 48.7 vs distinct tokens K1 67.5 K2 50.5
    (x from L2 instead of L1 costs K1 ~13%).
- Note: someone else launched muse_moe_w4a16 check 296cb7621caf47f3 at 19:07 UTC (not this agent); quota after C5: 13 left.
- R2-B finding (local): per-task fused-combine arrival (fence per task) stalls on in-flight ring loads; end-of-CTA arrival
  serialises combines in the last CTA. K3 costs only ~0.6-1 us in the PDL chain (C3: FULL ~= K1 + K2 - fixed), so the
  fusion's upside is <= ~1 us/shape (~0.5% geo). Deprioritised.
- C6 **1ec77642334349b1** launched 19:31 UTC: cand_r4a_lab.py (= make_r2.py --src moe_cuda_src_r4.py --drv driver_r4.py TUNE=True
  --lab lab_moe.py --labexps warmcold). NEW: cp.async shared-memory weight ring (variant dss = 16 + stages: per-warp ring of 2 or 4
  k256 stages x 2304 B in smem, cp.async.cg 16 B, one commit group per stage; frees the register ring), 8 CPA shapes added next to
  C3's top-4 per bs; per-(variant, bs) occupancy (smem grows with bs). K1/K2 lines print best reg-ring vs best CPA (coarse).
  post_norm_w kept BF16 (Kimi finding) in r3/r4. LAB warmcold on the tuned winners. Local: memcheck clean, all CPA variants PASS.
- Local finding 19:45: sm_90 SASS of the r4 CPA variants grows with stages (the super-step loop was unrolled DSS times):
  S=4 75 KB, S=8 108 KB. r5 (moe_cuda_src_r5.py) runs CPA with a runtime stage index (one super-step per iteration):
  S=4/S=8 now 39-51 KB, same as d1 register-ring variants. C6 still has the unrolled CPA; C7 will test the compact one.
- r4/r5 K3 combine and the fused path credit a repeated local expert's gate weights to its first slot (REVIEW_EARLY
  finding 1 fixed; locally PASS on duplicate-expert routings, eager and graph).
- C7 **25c3397341174986** launched 19:44 UTC: cand_r5a_lab.py (= make_r2.py --src moe_cuda_src_r5.py --drv driver_r5.py TUNE=True
  --lab lab_moe.py --labexps icache,warmcold). Compact CPA (runtime stage index) incl. 8-stage rings, 4-warp CTAs, KS=8; per-bs
  candidate list R5_CANDS (C3 reg-ring winners + 5-6 CPA shapes). LAB icache (same-kernel vs other-kernel warm-up in one graph:
  cold instruction fetch cost of our kernels) + warmcold on the winners. Quota after launch: 11 left.
- 19:52 UTC status: C4-C7 and the orchestrator's 296cb76 all still queued (queue > 55 min). Prepared: driver_r6/moe_cuda_src_r6
  (= r5 + compile-time feature switches MOE_PF/EVF/W2PF/XPF/FUSE; freeze_r6.py turns off what the table never uses:
  C3-table lean build = 25-34 KB SASS per gemm, back to the C3 sizes), merge_tables.py (per-bs best/dflt ratio across logs),
  parse_log.py. submission.py (== cand_tune3_frozen.py) backed up as submission_r1.py.
- C8 **f868e0f2c7214bee** launched 20:08 UTC: cand_r6c8_lab.py (= make_r2.py --src moe_cuda_src_r6.py --drv driver_r6.py TUNE=True
  --post c8_post.py --lab lab_moe.py --labexps nearby,icache). LEAN kernels (all optional features compiled out, as a freeze
  would build them), no knob grid, wider variant x CTAs/SM list (R8_CANDS: reg ring vs compact CPA). LAB nearby (bs 2-1024:
  our path with the lower and upper bucket config + SGLang Marlin EP-aware proxy) and icache. Its [table] is directly
  freezable with freeze_r6.py. Quota after launch: 10 left.
- (orchestrator's) 296cb7621caf47f3 cand_tune3_frozen_bf16nw.py returned 20:28: **1.578x [1.554, 1.601]**, 5/5; bs1 36.9 bs16 131.2
  bs32 169.3 bs8 94.2 bs128 281.8 bs256 378.4. = F1 within noise; current rules-clean verified candidate.
- 20:52 UTC queue: 31 team checks queued, FIFO, ~6-10 min each. Expected returns: C5 ~21:00, C6 ~22:00-22:10, C7 ~23:00,
  C8 ~00:00. A frozen check launched now returns after midnight, so no new frozen candidate can be verified before 22:45.
  Someone else's moe check 516a7e8d32e5412a is queued at 20:21.
- 20:54 UTC: submission.py <- cand_tune3_frozen_bf16nw.py (best verified rules-clean frozen file: 296cb7621caf47f3 1.578x).
  Previous submission.py (== cand_tune3_frozen.py, fp32 norm weight) backed up as submission_r1.py.
- HOW TO FREEZE a returned sweep (for whoever picks this up): `python3 merge_tables.py profiles/<a>.log profiles/<b>.log` (per-bs
  best/dflt ratio per run + merged [table]); then `python3 freeze_r6.py profiles/<log> cand_r6_<x>.py --noknobs`
  (or a log file holding the merged `[table] {...}` line; `--override BS='(...)'` replaces one bucket) -> lean r6 build
  (BF16 norm weight, duplicate-expert fix, per-(variant, bs) occupancy precomputed in prepare, optional features compiled out);
  `./final_gate.sh cand_r6_<x>.py` (eager + graph all shapes x2, duplicate experts, sm_90 build, SASS sizes); then okc check.
  cand_r6_c3t.py = this pipeline on the C3/F1 table (gate passed locally; no H200 check).
- r7 prepared (NOT checked on H200): moe_cuda_src_r7.py / driver_r7.py = r6 + deeper x-chunk register prefetch (XD chunks of
  k32 ahead instead of 1) for the CPA variants only (XD = 4 for 1-tile CPA at <=2 CTAs/SM, 2 otherwise; reg-ring variants keep
  XD=1, i.e. identical code). Motivation: C5 xloc (x from L2 costs K1 ~13%) and smscale (latency under load). Local: all CPA
  variants PASS at bs 1-1100 eager+graph; sm_90: S=4 CPA 90-96 regs, no spills. Next step: a lean C8-style sweep with r7.
- freeze_r6.py --strip: drops the in-prepare tuning harness (_graph_time*, _tune, sweep tables) from frozen files
  (REVIEW_EARLY finding 2). cand_r6_c3t.py regenerated with --noknobs --strip; final_gate.sh PASS.
- F2 **3166ada878b8490c** launched 21:33 UTC: cand_r6_c3t.py (= freeze_r6.py profiles/cand_tune3.304f643c1aef4ac6.log --noknobs
  --strip): the F1/C3 table on the lean r6 build (25-54 KB gemm SASS like C3; BF16 post_norm_w; duplicate-expert fix in K3;
  tuning harness stripped; occupancy precomputed in prepare). Purpose: verified, cleaner replacement for bf16nw (both review
  findings fixed); expected speed = F1/bf16nw. Queue ETA after midnight. Quota after launch: 9 left.

## Round 8 (agent 04:48 UTC; check budget 4 until 07:15 UTC)
**ROOT CAUSE of the r5a/r6c8/r6_c3t ~1.00x results (all three: `[prepare] fused path unavailable: self-test failed bs=40
normal: rel err ~0.5` -> SGLang Marlin fallback):** K3 `moe_combine` reads y through `const float* __restrict__ y` with plain
loads, which nvcc compiles to invariant `LDG.E.128.CONSTANT` loads that it may schedule ACROSS `griddepcontrol.wait`
(the asm "memory" clobber does not order invariant loads). The duplicate-expert change in K3 (r5+) changed the schedule and
the sm_90 SASS of `moe_combine<true>` has a y load ABOVE `ACQBULK` (r6_c3t: `@!P0 LDG.E.128.CONSTANT R24,[R82.64+0x10]` at
0x12e0, ACQBULK at 0x1300) -> with PDL, K3 read slot-0 y before K2 finished. r4a / bf16nw (the submitted file) have ACQBULK
first (verified in their sm_90 SASS), hence they pass. Not visible on sm_120 (different schedule/timing).
**Fix (moe_cuda_src_r8.py = r6 + fix, made by r8/make_src_r8.py):** y is read with an `asm volatile ld.global.cg.v4.f32`
(+ "memory"), all 16 loads issued first after the wait; sm_90 SASS checked by r8/sass_dep.py: 0 y loads before ACQBULK, 16
back-to-back `LDG.E.128.STRONG.GPU` after it. Same fix in the fused-combine tail. Also: cp.async rings with <= 2 stages are
unrolled again (r4 code, the variant C6 measured), deeper rings keep r5's compact loop. moe_cuda_src_r8x.py = r7 + same fix.
Local (sm_120): harness all shapes x2 PASS, graph all shapes PASS, duplicate experts PASS, in-prepare sweep runs.

- A **a4e2cc35372e4944** (launched 05:03 UTC, check 1/4): cand_r8a_lab.py (= make_r2.py --src moe_cuda_src_r8.py --drv driver_r8.py TUNE=True
  TUNE_KEEP_DEFAULTS=True --post c8_post.py --post r8/r8a_post.py). Timed table = F1/C3 (bs1-32) + C6's CPA winner
  k2r2n2s2m2c2 for K1+K2 at bs128/256; the C8 lean sweep (R8_CANDS: reg ring vs CPA, lean features) runs in prepare and only
  PRINTS its [table]. Hypothesis: self-test passes (fix works on H200); bs128 ~1.71x, bs256 ~1.70x (C6), others = bf16nw
  -> ~1.60x geo. >= 1.59 -> freeze (strip sweep) as the next submit candidate; the sweep picks the final per-bs table.
- Prepared (05:20): moe_cuda_src_r9.py (r8/make_src_r9.py) = r8x + the x-prefetch depth XD as an explicit per-variant
  choice encoded in the dss slot (dss + 64 -> XD 2, + 128 -> XD 4, + 192 -> XD 1; + 0 = r7 rule, byte-identical to
  r8x); driver_r9.py prints every coarse candidate ("bsN Kk all | ..."); freeze_r9.py. Lab file cand_r9b_lab.py =
  XD 1/2/4 on the top-2 register-ring shapes per bs and on the cp.async k2r2n2s2m2 at bs128/256 (r8/r9_xd_post.py);
  timed DEFAULTS = the r8x F1+CPA table. Local: eager all x2 / graph all x2 / dup PASS with XD4 everywhere
  (r8/cand_r9_localtest.py); XD4 on register-ring shapes spills (STACK up to 232 B), XD2 on m3 shapes 8-24 B.
  Hypothesis (C5 xloc: x from L2 costs K1 ~13%; x is fetched only one k32 chunk ahead): XD2 cuts K1 3-8% at bs8-32.
- Pinned for the H200 rental: h200/candidates/moe_w4a16/round3/ (10_r8_f1cpa, 20_r8_hyb_c6big = fixed twin of the
  broken ../10_hyb_r6_c6big, 30_r8x_f1cpa, 40_r8x_hyb_c6big, lab/r8a_lab.py, tools/sass_dep.py); notes
  h200/notes/moe_w4a16_round3.md. The previously pinned 10_hyb_r6/20_hyb_r7 files have the K3 bug (fall back on H200).
- A **a4e2cc35372e4944** returned 06:09 UTC: **1.642x [1.618, 1.667]**, passed 5/5, `[prepare] fused path ok, self-test worst
  rel err 3.43e-04` -> **the K3 fix works on the H200** (first r5+-source run that is not the Marlin fallback). Per shape
  (sglang -> ours us, x): bs1 77.6->36.7 2.114 | bs16 186.8->131.1 1.425 | bs32 203.3->158.1 **1.286** | bs8 142.2->85.9
  **1.654** | bs128 457.1->263.1 **1.737** | bs256 636.8->361.3 **1.762**. vs bf16nw 296cb762/516a7e8d (1.578): bs128 +7%,
  bs256 +9% (cp.async ring), bs8 +4%, bs32 +5% (same table: lean r6 build, knob code compiled out + new K3), bs1/bs16 equal.
  Log: profiles/cand_r8a_lab.a4e2cc35372e4944.log.
  In-prepare sweep (graph us, FULL incl. ~5 us; 3 synthetic seeds): FULL dflt -> best: bs1 38.6 -> 38.2 (k8d1m3c3 both),
  bs8 89.9 -> 88.4 (w4k4d1m6c6 + k4d1m3c3), bs16 123.6 -> 121.8 (k4d1m3c3 both), bs32 163.9 -> 163.4, bs128 276.5 = best
  (CPA), bs256 341.6 = best (CPA). All <= 1.7% = within sweep noise -> table kept. **Deeper cp.async rings (compact S4/S8,
  4-warp CTAs) lose 5-10% to the register ring at every bs <= 32** (e.g. bs16 K1 reg 80.8 vs best CPA 86.3, bs32 K2 64.6 vs
  69.0); CPA S2 r2n2 wins only at bs128/256 (K1 183.4 vs 187.5, bs256 K1 227.6 vs 241.8, K2 126.0 vs 146.0). So more bytes
  in flight per warp via deeper smem rings is NOT the lever at small bs; the register relief of r2n2 tiles is at big bs.
- B **22f682fdee9147f0** (launched 06:10 UTC, check 2/4): cand_r8_f1cpa.py = the exact frozen, stripped, lean r8 file with A's table
  (freeze_r8.py r8/tables/f1_cpa128_256.log --noknobs --strip; 12 compiled variants, no tuning code; local final_gate PASS,
  K3 SASS order OK). Hypothesis: = A within noise (~1.64x); >= 1.62 with 5/5 -> **next submit candidate** (replaces
  cand_tune3_frozen_bf16nw.py, 1.578x). Queue is ~7 jobs deep -> expected back ~07:30-07:50 UTC.
  - 06:40: the 12 kernels compiled in cand_r8_f1cpa.py have byte-identical sm_90 SASS (instruction text, local nvcc
    13.4) to the same 12 kernels of cand_r8a_lab.py (check A's file), and FEATURES/driver kernel_fn path are the same
    (B only drops the sweep harness and the 56 unused variants) -> A's 1.642x measures B's kernels; B confirms the exact file.
  - Also frozen (not checked): r8/cand_r8_sweepA.py = A's printed [table] (bs1 k8d1m3c3 both, bs8 w4k4d1m6c6+k4d1m3c3,
    bs16 k4d1m3c3 both; 128/256 unchanged), final_gate PASS. Each pick was <= 1.7% better in-sweep (noise level).
  - Queue at 06:35: B has 6 older team jobs ahead (~11 min each) -> expected ~07:50 UTC, after this round's return.
Next levers (not started): (1) x-chunk prefetch depth XD (lab ready: cand_r9b_lab.py); (2) task-tail balancing: at bs8
T/G = 5.2 (K1) / 2.6 (K2) tasks per CTA, the last partial wave runs with 17-60% of the CTAs (stream-K-style split of the
last wave's tasks along K, fp32 partials + last-arriver fixup); (3) x via a shared-memory tile per CTA at bs128/256 (x
L2->SM traffic ~1.5x the weight bytes at NT8=2 RBG=4). Deeper cp.async rings are ruled out at bs <= 32 by A's sweep.
- 06:55: driver_r8.py / driver_r9.py: a self-test failure of one bucket's choice now switches only that bucket to
  fallback3 (logged `[prepare] WARNING self-test failed ...`) instead of dropping the whole fused path to Marlin (the
  silent ~1.00x mode of r5a/r6c8/r6_c3t). Tested locally with a poisoned variant. Not in cand_r8_f1cpa.py (frozen
  before; check B runs the file as frozen); new freezes with freeze_r8.py/freeze_r9.py get it.
- **Round 8 end (07:10 UTC):** checks used 2/4 (A a4e2cc35372e4944 = 1.642x; B 22f682fdee9147f0 still queued, 3 older team
  jobs ahead -> result ~07:50-08:00; collect with `okc status 22f682fdee9147f0 --json`). Submit lead: **cand_r8_f1cpa.py**
  (if B >= 1.62 with 5/5 and `fused path ok` in its log_tail). Pinned for the H200 rental: h200/candidates/moe_w4a16/round3/.

## Round 9 (agent 08:20 UTC; check budget 6 until 14:00 UTC)
- B **22f682fdee9147f0** (cand_r8_f1cpa.py exact file) returned: **1.635x [1.610, 1.659]** 5/5, fused path ok (bs1 2.109 |
  bs16 1.435 | bs32 1.274 | bs8 1.654 | bs128 1.715 | bs256 1.744); orchestrator submitted it (run c1922c6d80554022).
- r10 = r9 (per-variant x prefetch depth XD) + per-variant K2 inter-load flavor (dss + 256*xld: 0 nc = r8, 1 cg, 2 plain
  L1-cached ld.global; K1 keeps nc for hidden_states) + MOE_TIM per-CTA globaltimer probe (lab only) (r10/make_src_r10.py).
  driver_r10: self-test adds bs16 (bucket 16 was untested) and max(BUCKETS)-23 when a >256 bucket exists; fallback3 /
  generic-scale K2 variants use the safe flavor (XLD2). r10/sass_dep10.py audits sm_90 SASS of K2 (no inter load above
  ACQBULK, no nc inter loads) and K3. Local: all shapes eager+graph PASS; sm_90: 0 hoisted loads.
- Local finding (sm_120, not decisive): K2 cg costs +1-7% vs nc at bs32-256 (L2 instead of L1 for the 8 warps sharing
  inter rows); plain ca = nc. Board file's bucket-256 cp.async shape runs 1 CTA/SM at large bs (smem grows with bs).
- C1 **d5f97824bc2948be** (check 1/6, launched 08:52 UTC) cand_r10a_lab.py: timed DEFAULTS = board table with K2 inter loads plain ld.global (hardening, expect
  = 1.635 within noise). In prepare: XD 1/2/4 sweep (+ 32-warp/SM minb4 / w4m8 shapes at bs8-32; K2 cands in ca flavor),
  LAB xld (nc/cg/ca K2 + FULL per bucket), LAB tail (per-CTA end-time distribution of K1/K2 per bucket = size of the
  task tail), LAB nearby (bs 2..2048; bs>=384: board bucket-256 cp.async vs register-ring r2n2 vs bf16nw shapes, occupancy).
  Hypotheses: XD2 cuts K1 3-8% at bs8-32 (x latency); ca = nc on H200; tail busy-fraction < 0.9 at bs16/32 K2
  (T/G ~ 1.6-2.3); cp.async bucket-256 shape >= 1.3x slower than r2n2 register ring at bs >= 896 (1 CTA/SM).
- C1 **d5f97824bc2948be** returned 09:39: timed (board table, K2 inter loads plain ld.global) **1.632x [1.607, 1.656]**
  = B within noise (bs1 2.131 | bs16 1.422 | bs32 1.285 | bs8 1.632 | bs128 1.723 | bs256 1.725) -> hardening is free.
  Log profiles/cand_r10a_lab.d5f97824bc2948be.log. In-prepare (graph us incl ~5 fixed):
  - xld (K2 alone / FULL): ca = nc everywhere; **cg +4..+19% K2** (bs16 62.8 vs 52.9, bs32 85.4 vs 71.2) -> use ca (XLD2=2).
  - XD (x chunks prefetched 2/4 ahead): small but consistent: FULL bs1 38.9->37.9, bs8 88.9->87.9, bs16 123.6->120.9,
    bs32 164.0->159.9, bs128 279.5->276.0 (cp.async x4), bs256 344.3->340.1 (x4) = 1-2.5%. -> x latency matters.
  - 32 warps/SM shapes (minb4 64 regs, spills 48-56 B; w4 m8) lose 10-20%.
  - tail (per-CTA globaltimer, K alone): K1 busy 0.92-0.98; **K2 busy 0.70-0.89 at bs16/32** (bs16 K2: 1-task CTAs end
    at 28 us, 2-task CTAs at 44 us), bs128 K2 0.88, bs256 0.91-0.93.
  - nearby: bs384-768 board cp.async best (473/513/660); **bs>=896 it drops to 1 CTA/SM (smem grows with bs) and is
    15-24% slower than the bf16nw shapes** (bs1024 1110.8 vs nw256 895.4, bs2048 2062 vs 1674) -> add a 1024 bucket
    (k1r2a4d1m1c1 + k2r2n2d1m2c2, picked for bs > 512). Small nearby bs: bucket choices within 4%.
- r11 (r11/make_src_r11*.py on r10): x staged a whole k256 super-step ahead in smem by cp.async (dss + 1024*xr):
  xr1 per-warp 2-slot ring (each lane copies exactly what it reads, no cross-lane sync); xr2/xr3 one ring per k-slice
  group shared by its RBG warps (warp r copies chunks j%RBG==r; wait_group + named barrier per super-step), 2/3 slots.
  Local: eager/graph/judge-like (30 fresh-input replays, cold L2, ref check each)/dup PASS, racecheck 0, synccheck 0,
  sm_90 audit 0 hoisted. Frees the x registers (reg22 spill 72 -> 16 B).
- C2 **2f27007a895f40e5** (check 2/6, 09:42 UTC) cand_r11a_lab.py: timed = xs3 on C1's best register shapes at bs1-32, cp.async x4 at 128/256, new
  1024 bucket (bs>512), K2 ca. In prepare: per shape base / XD2 / XD4 / xr1 / xs2 / xs3 (+ K2 xs3 cg) sweep with FULL
  combos; LAB tail (dflt + tuned table) and nearby. Hypothesis: xs3 cuts K1/K2 3-8% at bs1-32 beyond XD (lookahead 2
  super-steps instead of 2-4 chunks) -> timed >= 1.67x; xs2 on register r2n2 shapes may beat cp.async at 128/256.
- r12 (r12/make_src_r12.py on r11): **stream-K K2** (dss + 4096*sk): each K2 CTA takes an equal contiguous share of the
  flattened (task, super-step) range, partial tasks add into y with fp32 RED (y is linear before K3's norm), K1 zeroes
  the local pairs' y rows first (a.yz; K2 adds only after griddepcontrol.wait). Needs a 1-super-step loop (register
  ring DSS 1 or cp.async ring > 2 stages) and an x ring <= 2 slots. Local: all shapes eager/graph, judge-like 30x
  (bs 1..1100), dup experts PASS, racecheck 0, sm_90 audit 0 hoisted (sass_dep10 now counts LDGSTS as x only for xr).
- C2 **2f27007a895f40e5** returned 10:12: timed (xs3 guess table) **1.625x [1.600, 1.649]** (bs1 2.080 | bs16 1.436 |
  bs32 1.271 | bs8 1.611 | bs128 1.766 | bs256 1.703) = no gain: the 3-slot shared ring (xs3) loses to xs2 in-sweep
  (bs16 K1 xs3 82.2 vs xs2 76.7). In-prepare FULL (graph us incl ~5 fixed; tuned vs C1 board-table dflt 38.9/88.9/
  123.6/164.0/279.5/344.3): **bs1 37.1 (xs2 both) | bs8 87.5 (xs2 both) | bs16 118.4 (K1 xs2 + K2 XD4) | bs32 159.5
  (K1 XD2 + K2 XD4) | bs128 270.8 (register r2n2 + xs2 both, beats cp.async x4 276) | bs256 333.3 (same)** = -1.6..-4.6%.
  xr1 (per-warp ring) loses (smem 8 KB/warp). Tail lab: K2 busy still 0.69-0.87 at bs16/32 (x ring does not fix it).
  Nearby: bucket 1024 (bf16nw shapes) 895 vs cp.async 1057 at bs1024, 1671 vs 1956 at bs2048; cp.async x4 best at
  384-768 (474/509/661) -> F1 adds a 512 bucket with it.
  Note: judge per-run routing moves bs1/bs8 timed values by ~3% (bs1 36.3/37.7/38.4 across C1/B/C2).
- F1 cand_r11_f1.py = freeze_r11.py r11/tables/f1.log --noknobs --strip (C2 tuned table + 512 cp.async x4 + 1024
  bf16nw-shape buckets; K2 ca; fallback/generic K2 ca; set_tim stripped). Local gate (r11/final_gate11.sh): eager x2,
  graph x2, dup experts, judge-like 40 fresh-input cold-L2 replays at bs 1..1100 incl. 128-skewed, racecheck 0, sm_90
  0 hoisted / no nc inter loads; SASS 25-51 KB (bucket-1024 K1 73 KB, nearby only).
- C3 **ab40b4e47a574fa2** (check 3/6, 10:20 UTC) cand_r11_f1.py: hypothesis ~1.67-1.69x (in-sweep -3.5% geo vs board table); >= 1.655 with 5/5 ->
  submit candidate replacing cand_r8_f1cpa.py.
- C3 **ab40b4e47a574fa2** returned 10:44: **F1 cand_r11_f1.py = 1.672x [1.647, 1.697]**, 5/5, fused path ok (okc
  content_hash 342044593d99...; file sha256 c5a9641d1e2c...). Per shape (sglang -> ours us, x): bs1 79.7->36.2 2.203 |
  bs16 186.9->125.2 **1.493** | bs32 206.5->157.3 **1.313** | bs8 143.1->88.0 1.627 | bs128 471.7->264.9 1.781 |
  bs256 616.4->353.0 1.746. vs board B (1.635): +2.3% geo; bs16 +4%, bs32 +3%, bs1 +4%, bs128 +4%. **Submit candidate**
  (replaces cand_r8_f1cpa.py). Profile: bs16 K1 59.8 us span (was 91.9), bs32 K1 89.2 (was 99.1).
- r12 hybrid stream-K (see r12 line above, now: full waves round robin, only the last partial wave split): local
  balance 0.87-0.93 -> 0.96-0.98 busy but no faster (pure stream-K 5-17% slower). Only measured on H200 in C4.
- C4 **8b9b4b391c224eec** (check 4/6, 10:45 UTC) cand_r12b_lab.py: timed = F1 table on the r12 build (2nd sample of F1). In prepare: K2 d1m2 with XD4 /
  xs2 (local best at bs16/32), hybrid stream-K K2, adaptive-width (16-token tiles for experts with > 8 tokens) K1/K2
  at bs32 with xs2/XD2, K1 runner-ups; LAB tail + nearby. Hypothesis: one of d1m2-x4 / adaptive K1 gains >= 1.5% FULL
  at bs16/32; stream-K neutral on H200.
- r13 (r13/make_src_r13.py, local only): dynamic task fetching (dss + 8192: 2 static round-robin tasks per CTA, then a
  self-resetting atomic counter; ids fetched 3 tasks ahead into a 4-slot smem ring, published by the per-task barrier).
  Correct locally (eager/graph/judge-like 30x bs1..1100) after constraining NSS > DSS (the load cursor must not enter
  task tl+2 during task tl). **Local A/B negative**: the extra live state spills (STACK 0-16 -> 48-64 B at the 80/128-reg
  caps): K1 +1..+7% slower; same code path with the static fallback is as slow, dynamic order itself -2.6% at bs256.
  Not sent to the judge. A version without the spills (counter state in smem) could still pay off on the H200, where
  CTA end times spread 20-30% (C1/C2 tail labs).
- C4 **8b9b4b391c224eec** returned 11:18: timed (F1 table on the r12 build) **1.657x [1.632, 1.682]** = F1 within noise
  (2nd sample; F1 ~1.665 avg). In-prepare FULL (tuned vs F1 dflt): bs1 37.6 -> 36.3 (K1 xs2 d1m3c3 + K2 d1m2 XD4),
  bs16 119.3 -> 116.4 (K2 d1m2 XD4 641), **bs32 161.4 -> 155.5 (K1 adaptive 16-token tiles for experts > 8 tokens, xs2
  d2m2 + K2 d1m2 XD4)**, bs8/256 = F1, bs128 hybrid stream-K K2 -0.5% only (stream-K not taken; hurts at 256).
  Tail with d1m2 K2: still 0.68-0.86 busy at bs16/32 (granularity tail stays).
- F2 cand_r11_f2.py = freeze_r11.py r11/tables/f2.log --noknobs --strip (F1 + C4 picks at bs1/16/32; r11 build, no
  stream-K/dynamic code). Local gate: eager x2, graph x2, dup, judge-like 40x bs1..1100, racecheck 0, sm_90 audit 0
  hoisted / no nc; SASS <= 59 KB (bs32 adaptive K1 59 KB).
- C5 **7940a2c6efd34ac9** (check 5/6, 11:42 UTC) cand_r11_f2.py: hypothesis >= F1 + 1.5% (in-sweep bs1 -3.5%, bs16 -2.4%, bs32 -3.7%) -> ~1.69x;
  submit candidate if >= 1.68 with 5/5 (else F1 stays).
- C5 **7940a2c6efd34ac9** returned 11:52: **F2 = 1.660x [1.635, 1.685]** (content_hash 63b99eaf672e...). Per shape
  vs F1 (C3 / C4): bs1 38.17 us 2.061 (F1 36.19 / 35.15) -> F2's bs1 pick loses under judge routing; **bs16 121.3 us
  1.545 (F1 1.493 / 1.484) -> K2 d1m2 XD4 is a real +3.5%**; bs32 1.305 (F1 1.313 / 1.305) -> adaptive K1 no gain;
  bs8 1.647, bs128 1.750, bs256 1.749 (same configs as F1, noise).
- F3 cand_r11_f3.py = F1 with only bs16 K2 -> (8,1,1,1,641,0,2) c2 (freeze_r11.py r11/tables/f3.log --noknobs
  --strip; kernels byte-identical to the F1/F2 builds). Local gate: eager x2, graph x2, dup, judge-like 30x, sm_90
  audit 0. Expected F1 + ~0.6% geo (~1.675-1.68).
- C6 **1d9780b0f6f24c10** (check 6/6, 12:02 UTC) cand_r11_f3.py: final verification; submit candidate = whichever of F1 (1.672) / F3 is higher with
  the shared shapes consistent (bs16 should show ~1.54).
- C6 **1d9780b0f6f24c10** returned 12:13: **F3 cand_r11_f3.py = 1.677x [1.652, 1.702]**, 5/5, fused path ok (okc
  content_hash c92cd948387f...; file sha256 a55d3c879574...). Per shape: bs1 77.2->35.3 2.186 | bs16 187.2->121.6
  **1.539** | bs32 214.2->163.5 1.311 | bs8 142.1->87.5 1.623 | bs128 471.1->265.7 1.773 | bs256 619.6->353.6 1.752.
  **Submit candidate: cand_r11_f3.py** (board cand_r8_f1cpa 1.635 -> +2.6%; F1 1.672 / F2 1.660 runner-ups).
- **Round 9 end (12:15 UTC):** checks 6/6 used (C1 d5f97824 lab 1.632 | C2 2f27007a lab 1.625 | C3 ab40b4e4 F1 1.672 |
  C4 8b9b4b39 lab 1.657 | C5 7940a2c6 F2 1.660 | C6 1d9780b0 F3 1.677). Pinned: h200/candidates/moe_w4a16/round4/
  (15_r11_f3 = submit candidate, 10_r11_f1, 20_r11_f2, lab/r13b_dyn_adapt_lab.py unrun), notes
  h200/notes/moe_w4a16_round4.md. Next levers: K2 granularity tail at bs16/32 (busy 0.7-0.85; stream-K variants lose
  locally), CTA end-time spread 20-30% (dynamic tasks need a spill-free version), bs32 K1 (1.31x, weakest shape).
- **FIX stage (12:30 UTC)** after PRESUBMIT_opus_r4.md (verdict CLEAN): re-verified every finding, no blocker/major ->
  **no new file, no check**; submit **cand_r11_f3.py as is** (okc_hash 1d9780b0 MATCH, sha256 a55d3c87...). Confirmed
  minors, deferred to the next freeze (each would change the hash and need a new check for zero speed): (1) pin
  h200/.../15_r11_f3.py has an extra line-2 comment -> submit the problems/ original; (2) MOE_TIM lab timer code still
  in source but compiled out (MOE_TIM 0, no -D flag, g_tim const nullptr); (3) dead mega()/moe_mega path (FP32 `nw`
  pointer) unreachable: MVARIANTS = [], prepare skips it, nothing FP32 stored; (4) stale "C3 sweep" comments at the
  _K1_SHAPES/DEFAULTS tables; also unused TUNE/TUNE_BUDGET_S constants (lines 1523-1525, 2115) - dead, nothing reads
  them. sgl fallback's bf16 (1+w) matches baseline.py and is only reached if the fused build fails. H200-only gaps:
  (5) 512 bucket at real sizes bs 363-724 (local 99 KB smem forces fallback), (6) bs 257-362 timing vs board.

## Round 10 (agent 13:42 UTC; check budget 6 until 19:00 UTC; start = F3 cand_r11_f3.py, board 1.677x)
- **SASS finding 1 (sm_90, every K2 of F3):** ptxas sinks the K2 prologue weight loads (`ld.global.nc`, PTX order: before
  `griddepcontrol.wait`) BELOW ACQBULK, together with the first decode_task -> the "W2 loads before the PDL wait" never
  happened on the H200; K2's first weight fetch waits for K1's completion + 1 DRAM latency. Weak `ld.global.L1::no_allocate`
  (no .nc, memory clobber) for the prologue only stays above ACQBULK (r14 PW, audited: all PW variants 5*DSS*RB loads < ACQBULK).
- **SASS finding 2:** the register weight ring costs ~1.4-2.3 MOVs per HMMA in the main loop (bs16 K2: 23 MOVs / 16 HMMA /
  428 static instrs; the conditional ring issue creates a phi on the ring registers -> copies). r14 U2: loop unrolled 2x per
  stage + unconditional issue (past the last super-step the loads read a.wq/a.wsf) -> MOVs ~0 (e.g. 641: 23 -> 2 per 16 HMMA,
  2561 bs128: 44 -> 3 per 64 HMMA). Static loop instrs/HMMA -4..-9%; SASS +5..14 KB per kernel (1024-bucket K1 73 -> 104 KB).
  Issue model: K2 bs16 loop ~320 executed instrs per 2304 B super-step -> 4.3 TB/s needs ~76% issue utilisation, so the
  kernels are issue-limited; fewer instructions should show up directly. Local sm_120 (bandwidth-bound 0.9 TB/s): U2 +1..3%
  slower (not decisive), PW neutral.
- r14 = moe_cuda_src_r14.py / driver_r14.py (dss + 8192 U2, + 16384 PW). Local: eager all x2 PASS, judge-like 25 replays
  bs 1..1100 incl. 128-skewed PASS, sm_90 PDL audit 0 hoisted / no nc inter loads.
- C1 (lab) r14/cand_r14a_lab.py: timed = F3 table with U2 on every register-ring K1/K2 + PW on every register-ring K2
  (512 CPA unchanged). In prepare: paired order-alternated FULL A/B per bucket {F3, U2, PW, U2+PW} (3 seeds x 6 rounds) +
  K1/K2 alone F3 vs U2. Hypothesis: PW -0.5..-1.5 us FULL at every bucket (bs1 most); U2 -2..-5% K1/K2 if issue-bound
  (bs16/32/128/256) -> timed ~1.70-1.72x. U2 loses (icache/code size) -> drop U2, keep PW.
- C1 **4f7226a6f4204b68** launched 14:03 UTC (check 1/6).
- C1 **4f7226a6f4204b68** returned 14:14: timed (U2+PW everywhere) **1.645x [1.620, 1.670]** (bs1 2.051 | bs16 1.560 |
  bs32 1.314 | bs8 1.592 | bs128 1.732 | bs256 1.709) < F3 1.677. In-prepare paired FULL A/B (us, vs F3; 3 seeds x 6
  alternating rounds): **PW wins everywhere** (bs1 -0.42, bs8 -0.46, bs16 -0.24, bs32 -0.13, bs128 -1.83, bs256 -0.34);
  **U2 wins only on d2 kernels** (bs16 FULL -1.54 [K1 2050 d2 alone -0.66], bs32 FULL -3.83 [K2 642 d2 alone -1.47]) and
  loses on d1 kernels (+0.8 bs1/bs8, +2.7 bs128, +3.1 bs256; K alone +0.2..+1.4; bs32 K1 d1m3 +1.18: U2 spills 16 B at 80
  regs). Best: bs1/8/128/256 PW, bs16 U2PW -1.89 (-1.6%), bs32 U2PW -4.39 (-2.7%; K1 without U2 should add ~-1.2).
  -> mixed table M (U2 only on bs16 K1 and bs32 K2, PW on every register K2) projected ~-1.3% geo vs F3 (~1.70x).
  Issue-bound hypothesis only weakly supported: removing ~1.4 MOV/HMMA (~5% loop instrs) from d1 loops does not pay.
- r14 adds (dss bits): LH + 32768 (weight loads with `.L2::256B` prefetch-size hint = 256 B DRAM fetch granularity), PL2
  (K2 knob pf2 -> a.pfd while MOE_PF is compiled out: lane 0 of each warp `cp.async.bulk.prefetch.L2` of the next n
  super-steps of its first task before griddepcontrol.wait), lab probes PR + 65536 (loads only, no dequant/MMA) / + 131072
  (compute only, no weight loads after the prologue). freeze_r14.py (src/drv r14, PF forced 0, pf2 kept).
- C2 (lab) r14/cand_r14b_lab.py: timed = M. In prepare: paired FULL A/B (3 seeds x 8 alternating rounds) per bucket of
  M vs M+LH vs M+PL2 (3/4/15 super-steps) vs d2+U2 K2 (bs1/8 m2c2, bs16) / d2 K1 (bs8 m2c2, bs32 = bs16's xs d2 K1) /
  RB=2 K2 at bs16/32 (half the tasks: one K2 wave instead of 1.45-2.3); PROBE at bs16/32/256: K1/K2 alone full vs
  loads-only vs compute-only (decides memory-pattern-bound vs issue-bound). Hypotheses: timed M ~1.69-1.70x; LH -1..3% if
  DRAM fetch granularity limits (~3.5 TB/s ceiling seen in tails); PL2 -0.5..2 us at bs1/8/16 (K2 latency-bound start);
  r2 K2 -3..8 us at bs16 (tail wave removed, 2x bytes in flight per warp).
- C2 **d4c3ae0d21514051** launched 14:17 UTC (check 2/6).
- FM r14/cand_r14_fm.py = freeze_r14.py r14/tables/m.log --noknobs --strip (table M: F3 + PW on every register K2, U2 on
  bs16 K1 / bs32 K2). Local gate (r11/final_gate11.sh, 40 judge-like replays): eager x2, graph x2, dup, judge-like
  bs1..1100 incl. 128-skewed, racecheck 0 hazards, sm_90 0 hoisted / no nc inter loads: ALL PASS.
- r14 IL (dss + 262144): weights in a row-block-interleaved layout [e][rb/8][super-step][rb%8][2 KB] (+ scales
  [e][rb/8][ss][rb%8][256 B]), lossless permutation of the packed tensors (state w13_qi/w2_qi): a CTA's 4-8 row blocks
  are 8-16 KB contiguous per super-step instead of 2 KB pieces 32 KB apart. Hypothesis behind it: K1/K2 saturate at
  ~3.0-3.5 TB/s with ~3 us loaded latency (C4 tails, Little's law) while the lab's contiguous sweep reaches 4.4 TB/s ->
  DRAM page locality. Locally correct (all A/B entries, graph replays); loops +0-6 static instrs.
- C2 **d4c3ae0d21514051** returned 14:28: timed M **1.699x [1.673, 1.724]** (bs1 2.189 | bs16 1.552 | bs32 1.356 | bs8
  1.656 | bs128 1.772 | bs256 1.778) vs F3 1.677 -> +1.3% (bs32 +3.4%, bs8 +2%, bs256 +1.5%). In-prepare FULL A/B vs M
  (3 seeds x 8 rounds): **LH (.L2::256B) +0.1..+0.9 everywhere -> drop; PL2 worse everywhere (+0.5..+6.7) -> drop**;
  bs16 K2 d2U2PW -0.72; bs16 K2 RB=2 mean +1.5 / median -3.0 (routing-dependent); **bs32 K2 RB=2 -1.72 (med -2.45)**;
  bs32 K1 = bs16's xs d2 K1 +3.9; bs1 K2 d2m2 0.0; bs8 d2 variants worse.
  **PROBES (K alone, us; full / loads-only (no dequant/MMA) / compute-only (no weight loads)):** bs16 K1 76.6 / 77.4 /
  68.6; bs16 K2 45.1 / 47.4 / 41.7; bs32 K1 103.6 / 99.4 / 92.3; bs32 K2 60.8 / 58.0 / 54.2; bs256 K1 223 / 157.5 /
  206.4; bs256 K2 121 / 86.5 / 111. -> **bs16/32 are memory-side bound: the loads alone (same ring, no compute) take as
  long as the full kernel, ~3.0 TB/s at 74 KB in flight per SM (~3 us implied latency) = the DRAM side delivers only
  ~3 TB/s for this access pattern**; compute alone is only 8-12% below. bs256 is compute-bound (compute ~= full, loads
  30% faster). Next: IL layout (page locality) for bs<=32, instruction diet for bs128/256.
- r14 IL2 (dss + 524288): codes and scales of one (expert, 8-row-block group, super-step) in one 18 KB block
  [8 x 2 KB codes][8 x 256 B scales] (state w13_qj/w2_qj; wsf = same buffer + 16 KB): one DRAM stream per CTA.
- C3 (lab) r14/cand_r14c_lab.py: timed = M2 (= M + bs16 K2 d2U2PW + bs32 K2 RB=2). In prepare: FULL and K1/K2-alone
  paired A/B per bucket of M2 vs IL vs IL2 vs IL2-on-K1-only (bs32 IL entries on M's K2: RB=2 x RBG=8 > 8); loads-only
  probes base vs IL2 at bs16/256. Hypothesis: if the ~3 TB/s memory-side ceiling at bs<=32 is DRAM page locality, IL/IL2
  loads-only drops toward ~55 us (bs16 K1) and FULL bs16/32 gains 5-10%; if neutral, the limit is elsewhere (in-flight /
  L2 request rate) and the layout stays. Local sm_120: neutral (bandwidth-saturated anyway).
- C3 **05dc30c19f69414f** returned 14:40: timed M2 **1.696x [1.670, 1.721]** (bs1 2.239 | bs16 1.499 | bs32 1.350 |
  bs8 1.665 | bs128 1.792 | bs256 1.759) = M (C2 1.699) within noise; bs16 K2 d2 / bs32 K2 RB=2 give nothing under judge
  routing (bs16 1.499 vs 1.552, bs32 1.350 vs 1.356). In-prepare: **IL / IL2 layouts neutral or slightly worse at
  every bucket (-0.2..+2.2 us); loads-only probe unchanged with IL2 (bs16 K1 76.9 vs 77.4)** -> DRAM page locality is
  NOT what caps the memory side at ~3 TB/s. Layout work dropped. Frozen M2 (r14/cand_r14_fm2.py) gate PASS but no
  better than M -> submit lead stays FM (r14/cand_r14_fm.py, table M = C2's timed 1.699x).
- **SASS finding 3 (root-cause candidate for the ~3 TB/s memory-side ceiling at bs<=32):** in the register-ring
  kernels ptxas puts ALL weight-prefetch LDGs (every ring stage) and some x loads on the same dependency scoreboard
  (SB5). Any wait on SB5 waits for every outstanding load on it, so consuming stage s (or an x chunk on SB5) also waits
  for the prefetch of stage s+1 (and s+2): the d2 ring has an effective prefetch depth of ~1 super-step, d1 exactly 1.
  E.g. F3 bs32 K2 642 (d2): `HMMA ... wait SB5` for an x chunk at 0x5ee0 waits for both weight stages issued at 0x3cf0
  and 0x5640; bs16 K1 2050: the loop-top ring MOV waits SB5 = both stages. Little's law fits: 16 warps x ~1.2 stages x
  2.3 KB = 44 KB/SM in flight at ~2 us loaded latency = ~3 TB/s. The cp.async (CPA) ring has real depth (DEPBAR.LE SB0,
  S-1 = wait_group) but lost 5-10% at bs<=32 in earlier full-kernel sweeps.
- C4 (lab) r14/cand_r14d_lab.py: timed = M (2nd sample of the submit lead's table). In prepare at bs16/32/8: K1/K2-alone
  + FULL A/B of M vs cp.async weight rings with real depth (s2/s4, XD4 x, K1 and/or K2), and loads-only probes of M's
  register kernels vs CPA s4 / s8 at bs16/32. Hypothesis (finding 3): CPA s4 loads-only << register loads-only (e.g.
  bs16 K1 77 -> <=60 us); if CPA full still loses, its consumer side (LDS + x path) is the cost and the fix is the
  register ring with separated scoreboards / TMA ring next round; if CPA loads-only is not faster, depth is not the cap.
- C4 **152ae05396c34dd1** returned 14:53: timed M **1.694x [1.669, 1.720]** (bs1 2.241 | bs16 1.545 | bs32 1.332 |
  bs8 1.634 | bs128 1.775 | bs256 1.768) = 2nd sample of table M (C2 1.699). **The in-prepare A/B was lost**: `[tune]
  failed ... KeyError (8,2,1,1,152,...)` = a probe's base variant (CPA s8) was never registered for compilation (my bug;
  the tune exception is caught, timed defaults unaffected). Fixed in the r14e post (probe bases registered) and the
  whole tune path is now run locally end-to-end before launching.
- r14 CX (cp.async weight ring + shared x ring XR 2, ONE commit group per super-step holding weight stage s+DSS and x
  super-step s+DSS; x ring of DSS+1 slots; one wait_group<DSS-1> + named barrier per step; x ring placed after the weight
  rings in smem). sm_90 SASS (K2 2580): DEPBAR.LE SB0,3 (real depth 4), 76-80 regs, the 20 prologue weight LDGSTS
  (.BYPASS = cg) stay above ACQBULK, all inter LDGSTS (.ca) after it (r10/sass_dep10.py counts every LDGSTS of an XR
  variant as x and would false-flag CX K2s -- checked by hand). Local: all CX A/B entries pass graph replays, racecheck
  0 hazards (bs 5/12/16/33 with CX at buckets 8/16/32).
- C5 (lab) r14/cand_r14e_lab.py: timed = M (3rd sample). In prepare (tune path verified end-to-end locally): at
  bs16/32 K1/K2-alone + FULL A/B of M vs CX K1 (k1 s4 / k2 s2 / k1 s2) vs CPA K1 s4 (XD4) vs CX K2 (s4/s2) vs CPA K2 s4
  vs CX both; at bs8/bs1 M vs CX (KS4, s2) K1/K2/both; loads-only probes M vs CPA s4 vs CX s4 at bs16/32. Hypothesis:
  real prefetch depth (finding 3) lifts the loads-only rate well above the register ring's ~3 TB/s; CX keeps the x path
  of the xs ring -> CX beats M by >= 5% at bs16/32 if depth is the cap.
- C5 **90ec3827cfe348b8** returned 15:05: timed M **1.698x [1.672, 1.723]** (bs1 2.215 | bs16 1.542 | bs32 1.349 | bs8
  1.660 | bs128 1.772 | bs256 1.767) -> table M samples 1.699 / 1.694 / 1.698 (F3 board 1.677). In-prepare: **every
  cp.async weight ring loses badly** (bs16 K1 alone: M 76.7, CPA s4 85.9, CX k1s4 97.0, CX k2s2 83.8; K2: M 45.3, CPA s4
  53.0, CX s4 55.1; bs32 K1 +14..+28; FULL +8..+42 us; bs8/bs1 CX +1..+8). **Loads-only probes: CPA s4 86.7 / CX s4 83.0
  vs register 77.4 (bs16 K1)** -> real prefetch depth via cp.async does NOT lift the memory-side rate: finding 3 is not
  the cap. Remaining explanation: per-SM outstanding-miss capacity of the LSU/L1 path (LDG and LDGSTS both go through it;
  ~3 TB/s at our ~1.5-2 us loaded latency); only TMA (cp.async.bulk, bypasses the L1 miss tracking) would test that ->
  next round / rental (not implemented today).
- C6 = exact frozen file **cand_r14_fm.py** (= r14/cand_r14_fm.py, sha256 fcd6ff0d...; its 19 kernels are byte-identical
  in sm_90 SASS to the timed kernels of C2/C4/C5). Hypothesis: ~1.69-1.70x, fused path ok -> submit candidate.
- C6 **3c73ea2804d64be1** returned 15:14: exact frozen **cand_r14_fm.py = 1.694x [1.669, 1.720]**, 5/5, fused path ok,
  17 variants, okc content_hash 1693ece93fdc..., file sha256 fcd6ff0d... Per shape: bs1 2.234 | bs16 1.550 | bs32
  1.345 | bs8 1.642 | bs128 1.771 | bs256 1.746. Table M samples: 1.699 / 1.694 / 1.698 / 1.694 (mean 1.696) vs F3
  1.677 / F1 1.672 / 1.657 -> **+1.1% over the board file, consistent across 4 runs** (bs32 1.311 -> 1.345, bs1 2.19 ->
  2.23, bs8 1.62 -> 1.64-1.66; bs128/256 equal). **Submit candidate: problems/moe_w4a16/cand_r14_fm.py** (only the user
  submits). What it changes vs F3: K2 prologue weight loads kept above griddepcontrol.wait on sm_90 (PW, a real PDL-overlap
  fix: ptxas had sunk them) + U2 on the two d2 kernels (bs16 K1, bs32 K2: no ring MOVs).
- r14 BK (dss + 1048576, needs the CPA stage ring): per-warp TMA ring -- lane 0 `fence.proxy.async` +
  `mbarrier.arrive.expect_tx` + 2 x `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx` (2 KB codes + 256 B
  scales per row block) per stage, all lanes `mbarrier.try_wait.parity` (parity = use/DSS & 1); works with the xs x ring
  (x keeps its cp.async groups; CX disabled for BK). sm_90 SASS: UBLKCP + SYNCS.ARRIVE.TRANS64, prologue bulk copies above
  ACQBULK, inter LDGSTS below. Local: all BK A/B entries pass graph replays (bs128/256 BK entries exceed the local 99 KB
  smem -> H200 only), racecheck 0 hazards, memcheck 0 errors (bs 1/5/16/33). NOT run on the judge (no checks left):
  lab r14/cand_r14f_lab.py (pinned h200/candidates/moe_w4a16/round5/lab/r14f_bk_lab.py) = the decisive rental test of
  "TMA bypasses the LSU/L1 miss-tracking cap": loads-only probe BK vs register at bs16/32/256 + FULL A/B at all buckets.
- **Round 10 end (15:20 UTC):** checks 6/6 used (C1 4f7226a6 lab 1.645 | C2 d4c3ae0d lab/M 1.699 | C3 05dc30c1 lab/M2
  1.696 | C4 152ae053 lab/M 1.694 (A/B lost: tune KeyError) | C5 90ec3827 lab/M 1.698 | C6 3c73ea28 FM exact 1.694).
  No pending jobs.

## Round 11 (= orchestrator round 6; agent 16:25 UTC; check budget 6 until 22:30 UTC; start = cand_r14_fm.py 1.694x)
Goal: TMA/bulk weight streaming for bs16/bs32 (round-5 diagnosis: loads-only = full kernel at ~3 TB/s; cp.async rings
slower -> suspected per-SM LSU/L1 outstanding-miss cap that TMA bypasses). Work dir r15/.
- C1 (lab) r15/cand_r15a_lab.py = r14f BK lab unchanged except incremental result printing (a late crash keeps the
  lines): timed = M; in prepare BK (per-warp cp.async.bulk ring, 2 KB + 256 B copies per row block per stage, mbarrier
  per stage) A/B vs M at bs16/32/8/1/128/256 + loads-only probes BK vs register at bs16/32/256. Hypothesis: if the
  LSU miss cap is real, BK loads-only at bs16 K1 drops from ~77 to <= 65 us (>= 3.5 TB/s) and BK K1/K2 alone beat M at
  bs16/32; if BK loads-only stays ~77-87 us, TMA alone is refuted and the cap is downstream (L2/fabric/DRAM pattern).
- C1 **fd2bb6ded2fb4b42** launched 16:31 UTC (check 1/6).
- C1 **fd2bb6ded2fb4b42** returned ~16:46: timed M **1.696x [1.670, 1.721]** (6th M sample). **BK (per-warp TMA ring) loses
  everywhere and does NOT lift the memory side**: loads-only bs16 K1 BK s4 81.4 / s8 98.7 vs register 77.5 us; bs32 K1
  112.4 / 137.5 vs 99.2; bs256 K1 192.0 vs 157.3. FULL: bs16 +10..+43, bs32 +14..+68, bs8 +5..+12, bs128 +28..+80, bs256
  +32..+88 us. -> "per-SM LSU miss cap" refuted (TMA bypasses the LSU and is no faster). Log r15/profiles_c1.log.
- r15 source (r15/make_src_r15.py -> moe_cuda_src_r15.py; non-new variants compile as r14):
  PT (dss + 2097152): CTA-wide stage ring, one producer warp (lane 0) issuing cp.async.bulk from the IL2 layout (18 KB
  per stage; 1 copy per k-slice when a task covers 8 row blocks, else codes + scales copies), full/empty mbarrier per
  stage (empty count = NW*32 per-thread arrivals), consumers = existing dequant + mma.sync (wait full, 5 LDS.128, arrive).
  BO (dss + 4194304): blocked task order (x tile reuse in L1 across a CTA's consecutive tasks). PR 3 probe: weights only.
  Local: every PT/BO A/B entry passes graph replays (incl. DSS 3/5, KS 4, RB 2 NT8 2), racecheck 0 hazards, memcheck 0
  errors, sm_90 PDL audit clean. Local sm_120: BO +5..+30% slower (DRAM-bound box), PT +1..+10%.
- C2 (lab) r15/cand_r15b_lab.py: timed = M with PT both (pk1s4xs + pk2s4x4) at bs16/32. In prepare: FULL/K-alone A/B of
  M vs BO (K1/K2/both) at every bucket, PT K1 (s4 xs / s8 xs 1 CTA / s4 x4), PT K2 (s4 x4 / s4 xs / s8 x4), PT+BO at
  bs16/32, PT KS4 at bs1/8, PT RB2 at bs128/256; probes full / loads (w + x) / weights-only for M, M+BO, PT, PT+BO.
  Hypotheses: (a) TMA with 18 KB CTA stages + no issue work in consumers still does not beat M (BK refuted the miss
  cap) -> PT ~= BK, loses 5-15%; (b) if weights-only << loads-only (e.g. bs16 K1 < 65 vs 77 us), x traffic from L2 is the
  cap and x reuse (BO or a tile-resident x) is the next lever; if weights-only ~= loads-only, the weight stream itself
  is capped at ~3 TB/s for this pattern.
- C2 **15b994d9e6e44d48** launched 16:55 UTC (check 2/6).
- C2 **15b994d9e6e44d48** returned ~17:04: timed (PT both at bs16/32) **1.668x [1.643, 1.693]** (bs1 2.225 | bs16 1.500 |
  bs32 1.239 | bs8 1.666 | bs128 1.767 | bs256 1.767) -> PT loses under judge routing too (bs16 -3%, bs32 -8% vs M).
  In prepare (us, vs M): **PT loses everywhere** (bs16 K1 s4 +8.1 / s8 +27.5, K2 s4 +7.6; bs32 K1 +14, K2 +6; bs8/bs1
  +6..+10 FULL; bs128/256 +10..+39 FULL); PT+BO worse still. **BO (blocked task order) loses or ties everywhere**
  (bs32 K1 +5.2, bs256 K1 +8.8; FULL +0.2..+12.7). **PROBES (K alone: full / loads = w + x / weights-only):** bs16 K1
  76.6 / 77.5 / **66.0**; bs16 K2 45.0 / 48.0 / **39.1**; bs32 K1 103.2 / 98.9 / **85.4**; bs32 K2 61.0 / 58.3 / **47.5**;
  bs256 K1 222.7 / 157.3 / 139.7. PT weights-only 74.5 (bs16 K1) / 43.7 (K2) / 91.4 (bs32 K1) = slower than the register
  ring. -> **the weight stream alone reaches ~3.5-3.75 TB/s; the x path costs 9-14 us (15-20%) on top**, and BO (x tile
  re-read from L1) does not reduce that cost (loads - wonly: M 11.5, BO 11.2 us) -> it is x-load instructions /
  per-super-step sync (xs named barrier), not L2 traffic. Compute-only (r14 C2) 68.6 us at bs16 K1 ~= weights-only:
  both halves are ~equal and overlap imperfectly. TMA/BK/PT and task-order work dropped for this kernel family.
- C3 (lab) r15/cand_r15c_lab.py (r15 src + r15b post + r15c post): timed = M. In prepare A/B of x-amortizing shapes:
  bs16/32 K1 RB2 (KS2 x RBG4 x RB2 = 8 rb per task, xs / x2; KS4 x RBG2 x RB2 m2 / m3), 16-warp CTAs (KS2 x RBG8 xs,
  + d2 U2, KS4 x RBG4), K2 RB2 (KS2 x RBG4 x RB2 x4 / xs; KS1 RB2), 16-warp K2 (KS2 x RBG8 x4 / d2 U2 / xs); bs8/1 RB2
  at KS4 / KS8 and 16-warp KS8; bs128/256 16-warp (16,2,2,2) K1/K2; probes full / loads / weights-only for the main
  ones. All locally correct (131 entry x bs graph replays), sm_90 PDL audit clean, no spills except k1k4rb2m3 (144 B,
  expected loser). Hypothesis (C2: x costs 9-14 us at bs16/32, not via L2 traffic): halving x-load instructions per
  weight byte cuts K1/K2 alone 5-10% and FULL bs16/32 4-8%; loads - wonly gap shrinks from ~11 to ~5 us.
- C3 **d696de23d1694c28** launched 17:08 UTC (check 3/6).
- C3 **d696de23d1694c28** returned 17:13: timed M **1.709x [1.684, 1.735]** (bs1 2.247 | bs16 1.567 | bs32 1.350 | bs8
  1.660 | bs128 1.785 | bs256 1.772; 7th M sample, high side). **x-path hypothesis confirmed: RB2 (2 row blocks per
  warp per x chunk) removes most of the x cost in loads-only** (bs16 K1 loads 77.2 -> 67.1 vs wonly 65.9; bs16 K2 48.0
  -> 39.4; bs32 K1 99.2 -> 85.9; bs32 K2 57.8 -> 50.0) -> the full kernels are now compute-side bound (bs16 K1 RB2
  full 75.5 vs loads 67.1). FULL A/B vs M (us): bs16 K1 KS4xRBG2xRB2 -2.49 / KS2xRBG4xRB2 xs -1.52, K2 KS2xRB2 xs
  -1.77 / x4 -1.60; bs32 K1 KS2xRB2 xs -2.98, K2 KS1xRB2 -2.36 (alone +0.7), KS2xRB2 xs -1.78 (alone -4.8); bs8 K1
  KS4xRB2 -2.43, K2 KS4xRB2 -1.97; bs1 K1 KS8xRB2 -0.89. 16-warp CTAs lose everywhere (+2..+21). K1 KS4xRB2 m3 spills.
- C4 (lab) r15/cand_r15d_lab.py (posts r15b + r15c + r15d): **timed = R1** = M with RB2 kernels at bs1 (K1 KS8xRBG1xRB2
  xs), bs8 (K1 KS4xRB2 xs, K2 KS4xRB2 caxs pw), bs16 (K1 KS4xRB2 xs, K2 KS2xRBG4xRB2 caxs pw), bs32 (K1 KS2xRBG4xRB2 xs,
  K2 KS2xRBG4xRB2 caxs pw); bs128+ = M. In prepare FULL / K-alone A/B of M vs R1 vs other RB2 combinations at bs16/32/8/1
  + compute-only probes (R1 vs M kernels at bs16/32). Hypothesis: R1 judge-timed ~1.72-1.73x (bs16 +3%, bs32 +3%, bs8
  +4%, bs1 +1% vs M), the combos rank as the single-kernel C3 deltas suggest (roughly additive).
- C4 **03c7029594ad4d3b** launched 17:16 UTC (check 4/6).
- C4 **03c7029594ad4d3b** returned 17:20: **timed R1 = 1.754x [1.728, 1.780]** (bs1 2.277 | bs16 1.664 | bs32 1.400 |
  bs8 1.721 | bs128 1.789 | bs256 1.780) vs M samples 1.694-1.709 (mean ~1.70): **+3.3%** (bs16 +7%, bs32 +4%, bs8 +4%,
  bs1 +2%; bs128/256 unchanged kernels). In prepare FULL vs M: R1 bs16 -3.97, bs32 -3.89 (k1rb2+k2x4 -4.06 = tie), bs8
  -2.79, bs1 -1.09 us (R1 best at bs16/8/1). Compute-only probes (K alone): bs16 K1 R1 67.0 (full 74.5) vs M 69.1 (77.0);
  bs16 K2 39.3 (42.6) vs 42.2 (45.8); bs32 K1 89.4 (100.9) vs 92.5 (104.0); bs32 K2 51.3 (56.3) vs 54.8 (61.3).
  Frozen: r15/cand_r15_f1.py (r15/freeze_r15.py r15/tables/r1.log; lab-only MOE_LAB code stripped).
- Frozen **cand_r15_f1.py** (= r15/cand_r15_f1.py, sha256 e673cf1f...): table R1 on the r15 source, lab code stripped.
  Gate (r11/final_gate11.sh, 40 judge-like replays): eager x2, graph x2, dup experts, judge-like bs 1..1100 incl.
  128-skewed, racecheck 0 hazards, sm_90 PDL audit 0 hoisted / no nc inter loads: ALL PASS. Its 18 kernels are
  byte-identical (sm_90 SASS) to C4's timed kernels (1.754x). Not yet run as the exact file on the judge.
- C5 (lab) r15/cand_r15e_lab.py (posts r15b..r15e): timed = R1 (2nd sample). In prepare FULL / K-alone A/B around R1:
  bs16/32 K1 KS8xRB2, RB4 m1 (230 regs, 1 CTA/SM), RB2 d2 U2 m1; K2 KS8xRB2, RB4 m1, RB2 x4 d2 U2 m1; bs32 K2 x4 (C4
  tie); bs8 KS8xRB2 K1/K2, M's K2; bs1 KS8xRB2 / 16-warp K2; bs128 KS4xRB2xNT2 K1/K2, RB2xNT4 m1 K1; bs256 RB2xNT4 m1
  (fixed / adaptive) K1/K2. Locally correct (wide tiles forced at bs 1-33; bs >= 64 exceeds the local 99 KB smem).
  Hypothesis: R1 repeats ~1.74-1.76x; at most small (<= 2 us) extra FULL wins (RB4 m1 / U2 m1 at bs16/32, wide tiles at
  bs256 if the dequant amortisation beats the 1-CTA/SM occupancy and the 75-87 KB SASS).
- C5 **bacfd5e7d1dc4d0b** launched 17:26 UTC (check 5/6).
- C5 **bacfd5e7d1dc4d0b** returned 17:29: **timed R1 2nd sample 1.736x [1.710, 1.762]** (bs1 2.255 | bs16 1.677 | bs32
  1.379 | bs8 1.704 | bs128 1.780 | bs256 1.733) -> R1 samples 1.754 / 1.736 (mean 1.745 vs M mean ~1.70: +2.8%).
  In prepare (FULL vs R1, us): every bs16/32 alternative loses (K1 KS8xRB2 +9/+16, RB4 m1 +4/+4.5, RB2 U2 m1 +9/+13;
  K2 KS8xRB2 +7/+10, RB4 m1 +2.6/+2.1, RB2 x4 U2 m1 +5/+6; bs32 K2 x4 +0.6); bs8 alternatives +0.4..+1.4; bs1 K2
  KS8xRB2 -0.75 (med -1.6; K2 alone +0.3 -> noise); bs128 all lose (+14..+70). **bs256 RB2 x adaptive NT8 4 at 1 CTA/SM
  both kernels (a4both): FULL -4.76 (median -9.63), K1 alone -11.0, K2 alone -4.5** -> next-round candidate (needs a
  large-bs correctness run on an H200: > 99 KB smem, untestable locally at bs >= 64).
- C6 = exact frozen **cand_r15_f1.py** (submit-candidate verification; 18 kernels SASS-identical to C4/C5's timed R1).
  Hypothesis: ~1.74-1.75x, 5/5, fused path ok.
- C6 **6d87ac45ffac4ea3** launched 17:30 UTC (check 6/6): exact cand_r15_f1.py.
- C6 **6d87ac45ffac4ea3** returned 17:33: **exact frozen cand_r15_f1.py = 1.746x [1.720, 1.772]**, 5/5 tests, fused path
  ok, okc content_hash 2d17436d2e4d..., file sha256 e673cf1f... Per shape: bs1 2.231 | bs16 1.655 | bs32 1.392 | bs8
  1.732 | bs128 1.787 | bs256 1.779. Table R1 samples 1.754 / 1.736 / 1.746 (mean 1.745) vs M 1.694-1.709 (mean 1.70)
  and board F3 1.677. **Submit candidate: problems/moe_w4a16/cand_r15_f1.py** (only the user submits).
- **Round 11 end (17:35 UTC):** checks 6/6 used (C1 fd2bb6de BK lab 1.696 | C2 15b994d9 PT/BO/probes lab 1.668 | C3
  d696de23 RB2/16-warp lab 1.709 | C4 03c70295 R1 lab 1.754 | C5 bacfd5e7 R1 refine lab 1.736 | C6 6d87ac45 exact
  cand_r15_f1 1.746). No pending jobs. Next: r15/cand_r15_f2.py (R1 + bs256 a4both, H200 correctness at bs >= 64 first).
- r15/cand_r15_f2.py (R1 + bs256 a4both, sha256 cd31175e...) local gate PASS (20 judge-like replays; NOTE its bs256 kernels exceed the local 99 KB smem at bs >= 64 and fall back locally, so large-bs correctness is unverified until an H200 run). Pinned h200/candidates/moe_w4a16/round6/20_r15_f2_bs256a4.py.
- 10:07 UTC (orchestrator): Opus + Kimi CLEAN -> cand_r17_fe.py SUBMITTED 578717773a3c42e0 (check 1.796x, board 1.741).
- 10:10 UTC: scored 578717773a3c42e0 cand_r17_fe.py 1.779x [1.752, 1.806] passed -> KEEP; MoE rank 285.
- 15:18 UTC (orchestrator): Opus + Kimi CLEAN, Yannic approved -> cand_r18_fb.py SUBMITTED 388ba81ab5f941aa (check 1.900x, board 1.779).
- 15:21 UTC: scored 388ba81ab5f941aa cand_r18_fb.py 1.912x [1.883, 1.940] passed -> KEEP; MoE rank 200.
- 10:55 UTC (orchestrator): Kimi + Sonnet CLEAN, approved -> cand_r18_fc.py SUBMITTED c03d2023784f4176 (check 1.896x; board=0, swap decision to Yannic if below 1.912).
- 11:09 UTC: c03d2023784f4176 cand_r18_fc.py 1.898x; withdrew old row 388ba81a (Yannic: swap) -> fixed file is the row (rank 243).
