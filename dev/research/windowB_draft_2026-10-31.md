# Window B draft: everything agreed with KernelLab on 2026-10-30 (T3). The base for the spec on the morning of 10-31

Status: DRAFT (desk). Nothing is built or queued from this file. Every box minute needs Yannic's GO with the price, after KernelLab's review of the final spec.
Order (KernelLab 2137): the two direct A/Bs first, then the stack10 W blocks, then the rest. It's realistically two windows: B1 = items 1-3, B2 = 4-10.

## B1: submit-critical + the full timing run (Yannic 21:32 hold, 21:36 / 21:37 asks)
1. **Direct A/Bs on the stack10 submit hold** (abstat v2.1, 6 blocks, renamed-copy A/A, all 12 shapes):
   - stack10 (md5 1c7a451e) vs the **board file v2bw4** (7e60888d; pin h200/candidates/decode_layer/board1029_v2bw4/). It has never run directly; only the chain (≈ −1.7 %). Watch d32 full (judge check b51f1ab5: +3 % on one draw; the box bounds it ≤ +0.1 % via the chain).
   - stack10 vs stack9 repeat: Yannic named it in the hold. KernelLab 30zc says it isn't needed: window A 0710's third arm = 0.9986 NOISE, no loss shape. **Ask Yannic whether to drop it.**
2. **stack10 W blocks** (queue #HOLD opus-s10-* lines ~350-356): gate on / off, judge-like soak on / off (1000), b2b v1f (3000), synccheck on / off. Plus **the skew stress** (Kimi's runtime ask, KernelLab 30zf):
   - routes at the exact split edges T8 / T9 / T16, every token on the same top-k set, plus an uneven 15-route case;
   - bits vs the reference AND stack8d in BOTH O1 states;
   - memcheck at T9 / T16;
   - log `cudaFuncGetAttributes` smem for both moe_fused instantiations (expect 147,328 B). **Smem mismatch = STOP** (no further stack10 jobs; report). (KernelLab 30zg)
   - Compare the router ids AND the routing-weight bits too, not only the outputs (KernelLab 30zg).
3. **FT-1, the full timing run** (Yannic: "full timing run ... exactly where we lose time and why" + "all the NVIDIA tools ... I want to know everything"). Files: decode board v2bw4 + stack10, MoE c1b, attention hard3 (pins: h200/BOARD.json, all 5 live since 10-30).
   - P0: a ~2 min capability probe: nsys `--gpu-metrics-devices` and ncu `--set full` on one kernel inside the container. Fail fast.
   - P1: clean timing, CUDA-graph events, read-only flush, A/A second process, **plus an A/A with the nvidia-smi poller OFF**, plus in-graph globaltimer / smid stamps where builds exist (decode s8d / s9 stamp builds, an s10 variant to build; MoE STP). Attention: totals only. The ONLY numbers that count as time.
   - P2: nsys `--cuda-graph-trace=node` ≥ 20 replays per shape + `--gpu-metrics-devices`; SGLang per-kernel for decode + MoE.
   - P3: ncu `--set full --import-source yes`, `--cache-control all`, `--clock-control none` (plus a base-clock subset). Capped top-N kernels by excess, 4 shapes per problem, resumable per problem, plus 1 graph-mode run per problem if C7 says it works; otherwise label the rows "standalone (node replay)". Durations are not timing.
   - P4: nvidia-smi clock / power / throttle at 100 ms during every pass.
   - Gates: per-kernel floors sum to the judge's `speed_of_light_ns` within 1 % (unit test; the MoE uses SOL's own lower bounds, with the actual-routing floor in a separate column); the nsys total within 3 % of P1, else "split distorted".
   - Output per problem, one CSV: shape, item, kind (busy / PDL-wait / gap; "not measured" where there are no stamps), clean_us, nsys_us, floor_sol_us, floor_actual_us, excess_us, sglang_us, score_%_per_us, **time-shift column stack10 vs board**, why-hypothesis, falsifier test. Plus the reports and a per-kernel "why" line (labelled "mechanism, not cause" until a counterfactual confirms it).
   - Est. ~65 box-min (P1 ~15, P2 ~20, P3 ~30).

## B2: causal tests and new levers
4. **C1 causal arms (decode):** (a) whole-layer SOL stream at the box clock; (b) null-compute per sk2 kernel + all-four-null-in-place vs Σ singles (the standalone chain is optional); (c) moe compute-only; (c') moe barrier-removed (wrong output, timed); (d) experts-touched knob (lab only, fixed T, residuals); (e) nsys on the current base; K2 glue removed-ideal re-run; per-phase stamps on every arm. C6 gate: A-MEGA only if chain loss ≥ A-OVL recovery + 5 µs AND ≥ 15 µs at T1.
5. **Carveout** (KernelLab 30zb / 30zc):
   - (a) nsys spans s9 vs s10 at T8 / T16.
   - (b') per-CTA smid + globaltimer stamps of the same-SM gap, kernel k end → k+1 start.
   - c1: s10 + moe carveout = 100 (expect ≈ s10).
   - c3: s10 + moe carveout 71 % (read back the config; 72 % may round to 196 KB) → (L1 gain − switch) in-graph.
   - c2: a uniform carveout on all kernels; counts only on a gain.
   - No µs-per-switch number in any plan until it's measured.
6. **C5 tail fill** (Yannic's "move the time" idea): ceiling arm only, T1 / T8 (the un slice is 8.39 MB; T16 is out because un is at its 67 MB floor).
   - No warm kernel in front of un.
   - Stamp un's wait-return → exit, warm vs cold, plus moe pass → un exit.
   - Gates: CEIL ≥ 1.0 µs at T1 and T8; IDLE window ≥ 1.75 µs from the issue point (after ~all CTAs reach S4); NO-MOVE moe exit_max ≤ +0.2 µs. Stop if un warm vs cold < 1.0 µs.
7. **MoE module A/A** (the ~0.4 µs bs16 module-identity effect seen in 0703): 4 renamed byte-identical c1b copies, Latin square over ≥ 3 processes (rotate load order and slot), bs8 + bs16, the max pairwise spread reported. Then make a module A/A arm mandatory in round3 / r3_run.py.
8. **FT-2:** bf16 r13 hybrid + prefill hard2b, the same passes (~30-35 min).
9. (Later, serving) the rehearsal shard variant with top-1 local routing (or top-8 over 256 with 224 experts dropped), to falsify the EP8-rescaled MoE estimate (KernelLab 30zj). Desk rescale first: dev/research/serving_ep8_rescale_2026-10-30.md.
10. C10 gate 2 (speculative early-router prefetch) only if C1 shows a real MoE ramp; C8 bf16 small-m bytes sweep.

## Q-arms for Yannic's 5 questions (KernelLab 2026-10-30 22:05 CET; Yannic agreed to all draft items; evidence: dev/research/GROKBOT_answer_2026-10-30zi_yannic_questions.md)
| id | question | arm | core / optional | box min |
|---|---|---|---|---|
| A1 | Q1 sliding attention 5-7 µs over SOL | per-step globaltimer stamps inside one KV tile (Q·K, softmax, P·V, partial store) + the finalize / merge chain, sd1 + sv1, standalone, on the 0276 phase-probe infra; 2 processes | core | 8 |
| M1 | Q2 MoE math | ncu (`--clock-control none`) on c1b WGS at bs32 + bs256 (judge seed, read-only flush): SASS instruction mix of the consumer loop (LOP3 / PRMT / SHF / IMAD vs HMUL2 vs HGMMA / HMMA vs LDS) + stall reasons; reuse the probe_h5 alu / mma arms if they build unchanged | core | 6 |
| F1 | Q6 boundary fold | rerun `bash problems/decode_layer/rebase/lab/np2d_jobs.sh spans` with np2f added (np2d 6fd09bea = F2 v2, np2f 4ddaab89 = F1+F2, base np2c); per kernel: o-proj, unpooler (+fold), _boundary1 / 2 at T1 / T8 / T16 / T32 sliding | core | 6 |
| A2 | Q1 | sd1 / sv1 minimal-work arm (one tile, no merge) = the floor of the chain | optional (build) | 5 |
| U1 | Q4 U01 slow CTAs | add %smid to the V3s stamps (0704 probe, bs8 + bs16, 2 processes): are the reproducible slow CTAs (98, 131, 17, 114, 124 / 5, 98, 82, 32, 4, 131) on fixed SMs? | optional (small build; new md5) | 5 |
| F1s | Q6 | phase stamps inside the np2d v2 fused epilogue (GEMM end, cross-warp reduce, atomic, grid barrier, apply), T8 + T16 | optional (build) | 8 |
- **Q5 (V1z at T8): no new arm.** Item 5 (a) runs at T8 on **v1 full AND v1 sliding** and reports the **moe span, the pr→moe gap and the moe→un gap separately** (where the 0.4-0.8 µs went). Q2 also uses item 4 (c) (moe compute-only, in-layer).
- Totals: core ≈ 20 min, optional ≈ 18 min; cut optional first.
- U01 note (KernelLab zi, MEASURED on the 0704 npz): the per-CTA MEAN busy is reproducible (split-half r 0.94-0.98), and the same slow CTAs appear in both processes (static excess ~1 µs bs8, ~2 µs bs16) under per-replay jitter (sd 1.1 / 2.3 µs). That's consistent with M-U01-STATIC's low per-replay Spearman. Park unless U1 shows fixed SMs.

## Desk items (no box)
- U01 static-steal check on `h200/results/v3p_2026-10-30/v3p_cta_h200_p{1,2}.npz`, pre-registered in `dev/probes/v3p_2026-10-30/STATIC_STEAL_CHECK.md`.
- FT desk v0 CSVs from the judge profiles of each board run (+ stack10 b51f1ab5); the generic analyzer from d0_chain.py; floor modules per problem.
- release_batch stale-job cancel (KernelLab 30v, 4 changes); version-keyed TORCH_EXTENSIONS_DIR in the harness commons (after the md5-pinned jobs are done).
- Window A results into the KB (decode_layer.md / moe_w4a16.md rows): s9 / s10 A/Bs, V1z pad (bs8 CARVEOUT, bs16 INVALID by module A/A), U01 FAIL + V3P_MOVED, module-identity effect.
- 2026-10-30 22:0x, KernelLab zk caveats for serving_ep8_rescale_2026-10-30.md (check they are in the delivered report, else add them): (1) R = LOCAL routes (= tokens only if ~1 of the top-k lands per shard; in general tokens × k / 8); (2) uniform E(R) is an UPPER bound on bytes at small / mid c with a skewed router.
