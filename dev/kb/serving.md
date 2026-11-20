# Knowledge Base: Serving Track (`sglang`)

End-to-end serving track knowledge base. Tracks rules, constraints, architectural preparations, execution gates, open operational risks, and kernel port strategies for NotPellew.

---

## 1. Track Overview & Economics

- **CORRECTION (read 2026-11-05 19:45 UTC, live `llms.txt` news entry of 2026-11-03 15:45 PT and `GET /api/v1/serving`): the track now opens November 10, 2026, 9 am PT = 17:00 UTC = 18:00 CET, not November 5.** Details in the section "2026-11-05: organizers' changes we had missed" at the end of this file.
- **Competition Dates / UNRESOLVED CLOSE-DATE CONFLICT**: ~~Opens November 5, 2026 (12:00 PT).~~ Live `GET /api/v1/serving` returns `tracks.serving.closes = 2026-11-20T00:00:00-08:00`, and live `llms.txt` says November 19 at 23:59 PT. Terms §3 instead says the Contest ends **November 18, 2026 at 11:59 PM PT**, while reserving the Sponsor's right to modify timing. `serving/RULES.md` states no opening or closing date. Plan work to the earlier November 18 deadline without treating that as resolving the conflict; do not rely on November 19 without organizer confirmation. [audit 10-27: was "closes November 18/19 attributed to serving/RULES.md and RECON:38"; source live `GET /api/v1/serving`, live `llms.txt`, terms.pdf §3 / `serving/RECON_2026-10-27.md:56-62`]
- **DECISION (Yannic, 2026-10-27 ~20:55 UTC): plan for the earliest date — Nov 18, 23:59 PT (Nov 19 07:59 UTC) is the hard cutoff; Nov 19 is an uncounted buffer.**
- **Prize Pool**: **$100,000** total cash purse awarded exclusively on this board:
  - 1st: $50,000 | 2nd: $30,000 | 3rd: $10,000 | 4th: $3,000 | 5th: $2,000 | 6th–10th: $1,000 each.
  - Kernel problem boards carry no cash prizes; all optimization work on kernel boards culminates here.
- **Execution Target**: Patch against LMSYS SGLang checkout `sglang/` at commit `a55ab7d5` running in image `lmsysorg/sglang:dev-muse-spark-open`.
- **Hardware & Workload**: Evaluated on an entire dedicated **8×H200 SXM** node (up to 90 minutes per scored run). Serves multi-turn agentic coding conversations across four concurrency rungs ($c = 1, 4, 16, 32$).

---

## 2. Rules, Constraints & Hard Gates

### Submission & Execution Limits
- **Run Quotas**: 1 scored run per day (`okc serve submit patch.diff`); 3 check runs per day (`okc serve check patch.diff`).
- **Check Run Parameters**: Runs concurrency $c = 16$ only, 1 repetition, 2 conversations per slot, 8 rescore conversations, 35-minute deadline (`serving/RECON_2026-10-27.md:56-57`). [audit 10-27: was "source RECON:43"; source `serving/RECON_2026-10-27.md:56-57` / live `GET /api/v1/serving`]
- **Scored Run Parameters**: Runs all 4 rungs ($c = 1, 4, 16, 32$), up to 90 minutes on 8×H200.

### Hard Correctness Gates
1. **Exact Token Count**: Every single request must return **exactly 220 tokens** per turn.
2. **Output Matching Gate**: Answers must match stock SGLang's outputs *"nearly as well as stock agrees with itself"*. If stock is bit-deterministic on the node, this requires near bit-exact alignment.
3. **Interactivity / TTFT Constraint**: Time to first token (TTFT) can be at most **2× stock SGLang's TTFT** at each concurrency rung. Throughput gained by sacrificing interactivity is disqualified.

### Patch Rules (Enforced by `serving/tools/check_patch.py`)
- **Format**: Unified git diff (`git diff`) against base commit `a55ab7d5`.
- **Allowed Scope**: Must modify only files under `python/sglang/`.
- **Forbidden Directories**: Cannot touch weight loading code (`python/sglang/srt/model_loader/`).
- **Size Bounds**: **CORRECTION (2026-11-13): the limit is 400 KB (409,600 bytes; live `serving_api.json` rules.max_patch_bytes, `llms.txt:186`); `serving/tools/check_patch.py` enforces it.** ~~720 KB (737,280 bytes)~~. No added line may exceed **400 characters**.
- **Purity Constraints**: No file renames, mode changes, or binary hunks.
- **Allowed Extensions**: `.py`, `.cu`, `.cuh`, `.h`, `.hpp`, `.c`, `.cc`, `.cpp`, `.json`.
- **Model Invariants**: 8 routed experts per token, 2,048-token sliding window, all RMSNorms preserved, no precision downgrades (activations stay BF16; FP8 KV cache stays FP8).

---

## 3. Workload Reality: Speculative Verify Shapes

A critical finding from architectural reconnaissance (`serving/RECON_2026-10-27.md:12-25`):
- Serving **always runs speculative verify steps, never plain single-token decode steps**.
- Stock serves with DFLASH speculative decoding configured for 8 draft tokens (`--speculative-num-draft-tokens 8`).
- The drafter produces 8 candidate tokens per request, so the target model verifies blocks of size $T = 8 \times c$:
  - $c = 1 \implies T = 8$
  - $c = 4 \implies T = 32$
  - $c = 16 \implies T = 128$
  - $c = 32 \implies T = 256$
- **Implication**: Standalone kernel board results for decode shapes ($m=1, 16, 32$) are irrelevant to serving throughput. The serving track depends strictly on performance at the **verify buckets** ($T = 8, 32, 128, 256$).
- **Component Breakdown at Verify Shapes**:
  - Routed Experts (MoE): **53%–72%** of layer execution time.
  - Dense Projections: **14%–21%** of execution time.
  - Attention Decode: **3% (sliding)** to **29% (full)** of execution time.

---

## 4. Current Prepared Artifacts

| Deliverable | Location | Status | Validation Evidence |
|---|---|---|---|
| Patch Rule Validator | `serving/tools/check_patch.py` | **Complete** | `--selftest` 13/13 PASS. Validated clean on synthetic diff and real `cand_r19_fc.py` port payload (175,695 B, 23.8% of budget). |
| Tiny Model Checkpoint | `serving/tools/tiny_muse/` | **Complete** | Built `/home/yannic/tiny-muse` (3.00 GiB `model.safetensors`, 51 tensors). Verified by `verify_tiny.py` against Marlin and loader rules. |
| Test Driver & Client | `serving/tools/tiny_muse/client.py` | **Complete** | Drives multi-turn 220-token requests over `/generate` with `input_ids`. |
| Launch Scripts | `serving/tools/tiny_muse/launch_tiny.sh` | **Complete** | Judge flags at TP1/EP1, `--moe-runner-backend marlin`. |
| MoE Port Plan | `serving/PORT_PLAN_moe.md` | **Complete** | 3 integration sites, EP8 contract, CUDA graph safety, memory footprint bounds. |
| H200 VM Runbook | `serving/tools/tiny_muse/H200_COMMANDS.md` | **Complete** | Exact sequence of commands for the 1×H200 VM. |

---

## 5. Execution Plan & Stage Gates

**Superseded for new patches by the staged check in `serving/tools/STAGES.md` (2026-11-05). The plan below is history.**

```mermaid
flowchart TD
    S1["Stage 1: Tooling & Tiny Model (Complete)"] --> G1{"Gate: Tonight's H200 VM Session"}
    G1 -->|"Pass Steps 1, 2, 4"| S2["Stage 2: MoE Kernel Integration & Port"]
    G1 -->|"Fail"| F1["Debug Loader / Runtime Invariants"]
    S2 --> S3["Stage 3: Full Patch Assembly & Rehearsal (Step 5)"]
    S3 --> S4["Stage 4: Serving Opening (Nov 5) & Calibration"]
```

### The Stage 2 Gate: Tonight's H200 VM Steps 1, 2, and 4
Stage 2 development starts **only after** these three steps pass on the `okc-h200` VM (`serving/tools/tiny_muse/H200_COMMANDS.md`):

1. **Step 1 (Loader Validation)**:
   - Command: `python serving/tools/tiny_muse/make_tiny.py --out /okc_cache/tiny-muse && python serving/tools/tiny_muse/verify_tiny.py /okc_cache/tiny-muse`.
   - Gate Condition: Checkpoint builds and verifies with 0 shape/dtype errors; SGLang's `MuseSpark1xForCausalLM` loads it without throwing `ValueError`.
2. **Step 2 (Stock Server Rehearsal)**:
   - Command: Launch `launch_tiny.sh` with stock SGLang and drive it with `client.py` at $c=1$ and $c=4$ (3 turns, 220 tokens).
   - Gate Condition: Health check `/health_generate` returns 200; client receives 220 tokens per turn; logs confirm CUDA graph capture and sliding-window attention operation.
3. **Step 4 (Environment & Kernel Stack Probe)**:
   - Command: `python serving/tools/tiny_muse/local_probe.py` inside the container.
   - Gate Condition: Confirms SM90 architecture, `sgl_kernel` wheel presence, and Triton operator compatibility at serving shapes.

---

## 6. Porting Strategy from Kernel Boards

### Priority 1: Routed Experts (`muse_moe_w4a16` $\to$ `sglang/srt/layers/moe`)
- **Impact**: Accounts for over 60% of step latency. Eliminates stock Marlin W4A16 GEMM and deletes two runtime ops: `moe_align_block_size` and the separate Triton finalize kernel.
- **Candidate Body**: `problems/moe_w4a16/cand_r19_fc.py` (board 1.930×, L13 in-place layout).
- **Integration Points** (`serving/PORT_PLAN_moe.md:65-95`):
  1. `layers/quantization/muse_spark_nvfp4_moe.py:128` (`_process_weights_for_marlin`): Hooks weight preparation; aliases native tensors and drops parameters.
  2. `layers/moe/fused_moe_triton/fused_marlin_moe.py:125` (`_forward_marlin`): Directs call to fast kernel when layer is initialized.
  3. `layers/moe/muse_spark_fast_moe.py`: New file housing the kernel.
- **Savings per 62 Layers**:
  - $T=8$ ($c=1$): 4.2 ms saved.
  - $T=32$ ($c=4$): 4.4 ms saved.
  - $T=128$ ($c=16$): 15.4 ms saved.
  - $T=256$ ($c=32$): 20.2 ms saved.

### Priority 2: Gated Attention (`muse_attention_decode` $\to$ `sglang/srt/layers/attention`)
- **Impact**: The overall attention-board speedup does not transfer directly to serving. Recon's verify-bucket estimate was about 1.19×–1.27× on full layers and 1.05×–1.09× on sliding layers, with actual in-situ gains still to be measured (`serving/RECON_2026-10-27.md:372-376`). [audit 10-27: was "1.8×–2.1× on verify shapes"; source `serving/RECON_2026-10-27.md:372-376`]
- **Candidate Body**: WV9 WGMMA verify kernels from active robust row `problems/attention_decode/cand_r12_frozen_d.py` (job `fe834b0689e44541`, 2.2469× overall). [audit 10-27: was "cand_r12_frozen_c.py"; source job fe834b0689e44541 / live attention leaderboard]
- **Integration**: Plugs into `flashattention_backend.py` for FP8 KV cache decode/verify.

### Priority 3: Dense Projections (`muse_bf16_proj`)
- **Impact**: Modest (projections are only 14%–21% of layer time).
- **Candidate Body**: cuBLASLt descriptors from `dev/r12/cand_r12_a.py` frozen for $m=128$ and $m=256$.

---

## 7. Open Risks & Mitigation Plans

1. **Output Matching Gate Disqualification**:
   - *Risk*: Floating point re-association in custom GEMM reductions causes small numeric divergence from stock Marlin.
   - *Mitigation*: The first check run (`okc serve check`) on Nov 5 will submit a candidate with non-trivial divergence to measure tolerance. A bit-exact fallback patch (retaining stock GEMMs but streamlining CUDA graphs and scheduling) is planned, not yet built (`serving/RECON_2026-10-27.md:528-530,581-593`). [audit 10-27: was "fallback is maintained as insurance"; source `serving/RECON_2026-10-27.md:528-530` / `serving/PREP_STATUS.md:188-201`]
2. **Weight Memory Blowup (No Duplicate Weight Copies)**:
   - *Risk*: 62 layers $\times$ 32 local experts = **52.3 GiB** per rank. H200 has 141 GiB total memory. SGLang sets `--mem-fraction-static 0.85` (~120 GiB), leaving the rest for KV cache and activations. Any kernel requiring duplicate weight storage (e.g. `r20 wsk`) will trigger Out-Of-Memory.
   - *Mitigation*: Strict enforcement of Contract Rule 2: weight transformations must be in-place permutations of the checkpoint bytes (`serving/PORT_PLAN_moe.md:35`).
3. **EP8 Multi-Node Communication**:
   - *Risk*: Single-H200 VM cannot test NCCL cross-rank communication across 8 physical GPUs.
   - *Mitigation*: Rigorous emulation of `local_expert_offset` in `local_moe_probe.py` using synthetic EP8 routing masks before submission.
4. **TTFT 2× Bound Exceeded**:
   - *Risk*: Complex graph replay overhead or custom initialization logic delays initial prompt processing.
   - *Mitigation*: Keep prefill paths standard cuBLASLt; avoid expensive online JIT compilation during warmup.


## Real-weight facts (21:52 UTC 2026-10-27; serving/REAL_WEIGHTS_2026-10-27.md)
- MoE `sf_fast` holds on real weights (0 failing bytes of 2.42e9; all 60 layers) → the fast scale path is used; add an env-gated `assert state['sf_fast']` in the port.
- **Gate/up global scales differ on real weights (up to 7.1× at layer 59): the port must collapse w13_gs to the gate column exactly like stock**, or outputs diverge from stock; test on late layers, not only early ones.
- Real 4-bit codes: entropy 3.966–3.968 bits (incompressible). Real E4M3 scales: 6-bit table exact everywhere; 5-bit fails in late layers.
- 12-bit lossless BF16: fits numerically, but post_expert_proj exceeds LSKC_CAP_MAX → needs a K split; kept off the serving path.
- Source caveat: two ungated HF mirrors (matching sha256), not verified against the gated official repo.

### Rehearsal rev 4 (window A, 2026-10-30, jobs 0712-0716): SUMMARY_RC 0 VALID (h200/results/serving_rehearsal/shard62/report_shard62.md)
- Step ms, stock → ours (wgs): c1 31.47 → 22.75 (0.723), c4 33.52 → 25.70 (0.767), c16 52.64 → 34.45 (0.654), c32 88.72 → 54.02 (0.609). TTFT0 ratio 0.63-0.73. Accept unchanged (1.0046). Healthy after 259 s vs 429 s.
- Traces work (rev 4 fix). Step split: MoE 57-68 % of ours (stock 60-81 %), target_gemm 14-24 %, attention 4-4.5 %. → **D6 MOE-FIRST**: the next serving lever is the MoE again.
- Decisions: clock PASS, D1 GO, D2 PASS, D3 OK, D4 STOCK-NONDETERMINISTIC/OK-RELATIVE, D7 NOT-WORSE.
- **Read the rehearsal with its two built-in deviations** (make_shard.py docstring; KernelLab 30-2158 flag):
  1. Accept = 1.0046 in both arms, identical to 6 digits, **by construction**: the shard has random (well-formed) weights, so the DFlash drafter's acceptance is ~0 (1 token per verify step). Spec decode is ON (DFLASH, 8 draft tokens), so the rehearsal measures the per-step cost of the spec-decode pipeline, not acceptance or tokens per step.
  2. Routing is top-8 of the 32 LOCAL experts: **8 local routes per token instead of ~1 under the judge's EP8**. The MoE share (57-68 %) and D6 MOE-FIRST are therefore inflated against real 8-GPU serving. The step ratio vs stock holds for this load, but don't size serving levers by the rehearsal's MoE share without correcting for EP8 routing.
- **EP8-corrected budget (desk, 2026-10-30, `dev/research/serving_ep8_rescale_2026-10-30.md`, Sonnet at high effort; methods A = bytes ratio, B = the judge MoE shapes × 62 layers; verify width 8 confirmed):**
  - Ours, corrected MoE share (B): **c1 31 %, c4 ~41 %, c16 47 %, c32 46 %** (the rehearsal said 57-68 %).
  - Ours / stock step ratio corrected: c1 0.62-0.73, c16-32 0.54-0.66.
  - **MOE-FIRST holds at c ≥ 4 only.** At c = 1, dense target_gemm (5.6 ms, 42 %) is the largest.
  - Next levers (ours): target_gemm 5.6-7.4 ms (25-42 %), target_other 1.9-3.1 ms, attention 1.0-2.1 ms. MoE headroom to its floor 1.8-6.9 ms.
  - **Audit before ranking dense GEMM:** an fp32 / TF32 cutlass GEMM costs 1.4 ms per step at c1 (~10 %), plus a second vocab-sized GEMM ~0.8-1.1 ms (probably the draft head).
  - DERIVED with stated uncertainties (uniform routing, synthetic skew, no communication). The falsifier is the top-1-local-routing shard variant.
  - **Audit result (2026-10-30 22:20):** the 1.4 ms "fp32 / TF32 GEMM" = **SGLang's MoE router-logits GEMM** (cutlass s1688 TF32, split-K 52 + splitKreduce → muse_spark routing_kernel; one per layer per step, 22.3 µs at c1, ≈ 0.38 TB/s). It runs on a side stream, **100 % overlapped** with other-stream kernels at c1 (both arms), so it is not additive step time. The step-split buckets sum durations over 3 streams; **re-bucket on the critical path before ranking serving levers.**
- **Critical-path re-bucket (desk, 2026-10-30, `dev/research/serving_critical_path_2026-10-30.md`, Sonnet at high effort; the main-stream gaps are charged to the side-stream kernel waited on):**
  - The EP8-B MoE share is unchanged (31 / 47 / 46 % at c1 / 16 / 32; its denominator is wall time).
  - The non-MoE split changes: at c1, dense target_gemm on the critical path is 3.99 ms = 30 % (the summed table said 42 %), a tie with MoE.
  - **Router:** c1 = TF32 F.linear 22 µs / layer, exposed only 0.32 ms / step. **c ≥ 16 = a 6-kernel BF16 hi / lo split chain** (`muse_spark.py forward_split2`: 2 nvjet split-K GEMMs + 2 splitKreduce + an fp32 add + routing_kernel), **exposed 1.25 / 1.44 ms per step (≈ serial, 5.3 / 4.8 % of the corrected step)**. SGLang's skinny fp32 `router_gemm` (6.8 µs on B300 per its comment) is imported but never called.
  - Contention: no clean falsifier in these traces (the proxy says ≤ +5 % at c1). The router and the main GEMM can't share an SM (213 + 226-230 KB smem > 228). At c ≥ 16 the router chain starts 21-31 µs into the main GEMM (the SM-starvation hypothesis is untested).
  - Side finding: post_expert_proj is 13-15 % slower after our MoE than after stock's at c16 / 32 (~0.2 ms / step).
  - **Ranked serving levers (ours, EP8-corrected, critical path):**
    1. MoE (31 / 47 / 46 %, 1.8-6.9 ms to its floor);
    2. dense expert-projection GEMMs (30 / 21 / 21 %; the two 67 MB GEMMs run at 2.0-3.4 TB/s);
    3. target_other fusion (~10 %);
    4. **the router chain (≈ 1 ms recoverable at c ≥ 16 with one fused kernel; transfers to a real rank since the router is replicated)**;
    5. attention (~6 %);
    6. the draft-head vocab GEMM + sampler (likely 0 under real TP8 vocab sharding).
  - Still open: a c1 profile with the router forced serial (direct contention); no c4 profile.
- **Serving desk list for Nov 5+ (agreed T3 + KernelLab, 2026-10-30):**
  1. post_expert_proj +3.3 µs after our MoE = time moved: check the MoE-end vs post_expert_proj-start overlap in the existing traces (a PDL tail?), then a local L2-flush microbench.
  2. A low-smem fused router for c ≥ 16 (saving ~0.9-1.2 ms / step; a high-smem one leaves ~5-8 µs / layer exposed). SGLang's `router_gemm` is NOT a drop-in (fp32 [K, N] copy, untimed on H200).
  3. MoE A2 (larger-N / dequant once for split hot experts at bs128 / 256, ~11 µs / layer at bs256 CLAIMED): parked for the kernel track, a serving candidate via co-build.
  4. Next box window with serving: a c1 profile with the router forced serial + a c4 profile.
- MoE math closures (MEASURED, KernelLab 2220 + T3 re-check of sass_loops.py): c1b is already fragment-native, **15.4 vector ops / NVFP4 word ≈ floor + 0.5 overhead**, so a repack is ≤ 0.3 µs (closed); scale-LUT 61 vs 18.1 instr / word (closed).
- Router exposed time, quoted per concurrency (KernelLab zp; R2-R1 charging-rule range): **c16 1.13-1.25 ms / step, c32 ~1.30-1.44 ms / step** (c1 0.32). Desk items 1 (the post_expert_proj after-MoE trace read) and the router-starvation falsifier are zero-cost / local: do them in any free desk slot, not only after Nov 5.
- **WAIT-SHIFT #2 RESOLVED (2026-10-30, `dev/research/serving_waitshift_2026-10-30/RESULT.md`): it's the 700 W SW power cap, not MoE state.**
  - post_expert_proj after our MoE: 0 % early start (no PDL), +0.3 µs launch gap. The same GEMM kernels NOT after the MoE are also 2-13 % slower in our arm.
  - Busy clocks per rung (stock → ours): c1 1830 → 1815 (ours already power-capped 86 %), c4 1770 → 1680, **c16 1680 → 1485, c32 1650 → 1425 MHz** (SW-power-cap flag 0x4 ~100 % from c4).
  - **New serving lever: MoE energy per step** (spin-waits → nanosleep backoff, idle warps, redundant traffic). Measure with nsys GPU metrics / NVML energy deltas first.
  - Rule: rehearsal clock checks must use BUSY samples only (the median over all samples hid this).
- **D1 ANSWERED, MEASURED on the H200 (window B job 0733, h200/results/power_cap_b/waitbench_h200.json, q1_rule.py):** Hopper's hint-less `mbarrier.try_wait` does NOT spin hot. 132 SMs × 16 waiting warps cost +1.22 W over none, the suspend hint +1.26 W (≈ 0.6 mW per warp vs 9.9 mW on sm_120). Q1 NOT POSITIVE (c1 ratio ≥ 3: no; c2 ≥ 2 W: no). **The energy-by-hint lead is CLOSED on this measurement** (b's pre-registered rule; the local −7-11 % was an sm_120 effect). Window C → variant S (the clock-locked falsifier only). The J1 smoke passed (be_smoke.json).
- **POWER-CAP RESEARCH MERGED (2026-10-31, `dev/research/power_cap_2026-10-30/power_merge.md`; blind studies a / b / c):**
  - **MEASURED local (5070 Ti, b):** our TMA-ring wait (`mbar_wait`, a hint-less `try_wait` loop) costs 9.9 mW per waiting warp, as much as a hot spin. With CUTLASS's suspend hint (0x989680) it costs 0.26 mW.
    - Effect in c1b: −7 to −11 % ABOVE-IDLE energy per call (≈ 6-7 % of board energy), µs +0.14-0.16 % (inside local noise; box J6 must test it), replicated. Box file `b_work/c1b_bw2.py` (9f5529cb), sm_90a preflight PASS.
    - The decode stack's MoE uses the same hint-less wait (stack10 `mbar_wait` :6146, 8 sites; a bounded spin at :923 needs its own decision). Only its bf16-projection rings use `mbar_wait_sleep` (KernelLab 31c, code-checked).
    - The nanosleep backoff (bw1) is worse: saves less and adds +0.38 µs at bs1.
    - Dequant + MMA are NOT waste: removing them saved nothing, the warps spin instead.
  - DERIVED: ours already uses 19-28 % less energy per serving step than stock. The lever is waste inside our MoE, not "match stock".
  - **UNTESTED on H200:** whether Hopper's hint-less `try_wait` spins hot. Box 0527's 13 % issue hints it may already suspend. Test: b's J2 waitbench (8 min).
  - Falsifier (c): same-clock lock 1400 MHz on the host (never via `up`), 8 ratios, decision table GO ≤ 1.02 / NO-GO > 1.03 / else INCONCLUSIVE / INVALID. Pre-registered step-down to 1300 only if INVALID on power / 0x4.
  - Next: b's J0 warm + J2 waitbench + J1 smoke as a ~10-min TAIL on window B (no clock lock). Window "C" is sized by J2: the falsifier only (~30-45 min) if Hopper already suspends, else + the energy arms (~1-1.7 h).
    It needs a host-lock release helper first, because `release_batch` calls `up`, which re-applies 1980. D2 = a 60-90 s loaded probe at 1400 BEFORE the pair (1300 if not valid).
- Wait-shift #2 falsifier checks (zero cost): the arms differ ONLY in the MoE path (env). During the profiled turns the clocks are stock / ours 1725 / 1530 (c16), 1680 / 1470 (c32). **Every GEMM's ours / stock duration ratio lies within [1.0, clock ratio]**, except post_expert_proj at c16 (+2.6 % residual). Consistent with the power cap. Box falsifier (both arms clock-locked below the cap) pending via Yannic. **Metric = J per step under the cap** (NVML energy delta, ≥ 1000 replays); energy ideas are gated on 1830 MHz kernel-track timing + c1 latency. summarize.py TODO: busy-only clocks, cap-flag fraction, power per rung.
- **Router plan gates (agreed T3 + KernelLab zt, 2026-10-30):**
  - **R-a** (stock router_gemm, T ≤ 8 = c1): id agreement vs fp64 must be **≥ stock's agreement vs fp64 at every batch size tested**; report **flipped top-k ids per 10k tokens** (not only a %).
  - **R-b** (own T > 8 variant): the exposed router drops ≥ 0.5 ms / step at c16, AND record c1 latency so R-b can't regress R-a's c1 win.
  - Order: trace read #1 (router start vs main-GEMM CTA retirement) → R-a local (arch guards: sm_90a + sm_120 build) → the starvation falsifier local (low-smem router_gemm beside the main GEMM; stream priority second) → R-b local → ONE box arm set via Yannic. Window B B1 keeps priority.
  - The wait-shift #2 c16 residual (+2.6 %) is within the clock-estimate error: don't chase it before the clock-locked box falsifier.

## 2026-11-03: M0c (portable WGS NVFP4 MoE in SGLang a55ab7d5) on one H200 (MEASURED, h200/results/m0qual_20261103T142420Z/OPERATOR_REPORT.md)
- MoE op time, CUDA-graph replay, 1000/1000 clean rounds at 1980 MHz, M0c / stock Marlin: T8 87.0 / 167.8 us (0.518), T32 111.3 / 186.2 (0.597), T128 175.9 / 477.9 (0.368), T256 220.2 / 652.6 (0.337).
- Numerics vs stock Marlin 453/453 cases pass (worst batch 1.03e-3, row 2.87e-3, expert 2.00e-3, bit share >= 0.930); soak 28,000 queued + 672 synced + 2,000 mixed + 308 prefill, 0 failures; 60 prepares 35.0 s; build 115 s cold.
- Open: 60-layer norm-less chain at T8 diverges 0.55 over 20 queued replays (T256 exact). M0c is not bit-repeatable at T8 even synced (spread 1.3e-4; T256 5e-8) -> CLAIMED nondeterministic small-T reduction amplified by the chain, not a race; under diagnosis (round 12).
- Lessons: M0b (single rounding) sat ~6e-3 from stock; stock Marlin rounds its accumulator at a 2^-119 offset (BF16 subnormal grid for small outputs), so M0c emulates that (OKC_MRND=2); a rule relaxation instead was UNSOUND (Sol counterexample: shared decoder-scale bug hidden by stock rounding). Preflight must compile host+device (cubin-only missed an NW=16 LUT bug).
- 2026-11-03 ~17:00 UTC, round 13 (local / CPU only; NOT RUN on a box): candidate M0d = M0c + `-DOKC_DET=1` fixed-order stream-K merge (serving/m0_20261103/out_m0d/, make_port_m0d.py; README "Round 13"). First / last share keep M0c's red.add (2 adds onto +0 commute bit for bit), middle shares (>= 3-share units only) store to their own CTA's slot, finisher adds them in share order; no extra scratch; M0d == M0c bit for bit when no unit has >= 3 shares. MEASURED: OKC_DET=0 device code IDENTICAL to M0c (6 states), DET=1 96 regs 0 spills; the literal "every share its own slot" design spilled (296/516 B). The only float atomic in M0c's SASS is the stream-K REDG.E.ADD.F32x4 (no norm atomic: r12 claim withdrawn). CLAIMED cost T8 <= ~2 %, T32 <= ~1 %, T128 / T256 ~0. Box batch now gates soak + chains (T1/T8/T32/T256) bit-exact; stock determinism report only.

## M0d H200 qualification, 2026-11-04 (round 13; results `h200/results/m0qual_20261104T001640Z`)

- MEASURED (`OPERATOR_REPORT.md`, `SUMMARY.json`): QUALIFICATION PASS, single H200, box mode, synthetic weights. Module 36e9d2b9, patch d3dc7926, MD5SUMS_ALL 619aea45.
- MEASURED determinism: every queued and synced output bit-identical to the first synced output at every soaked T (28,000 queued, 672 synced, 2,000 mixed, 308 prefill; default and swapped configs). All 8 60-layer chains bit-exact. Stock in the same soak is bit-repeatable at T1/4/8 only, not at T16/32/128/256 (report only).
- MEASURED speed (clean rounds, 1980 MHz), median paired ratio: m0d/stock T8 0.529, T32 0.608, T128 0.367, T256 0.335.
- MEASURED cost vs M0c: m0d/m0c T8 1.020, T32 1.016, T128 1.004, T256 0.998. Do not quote the 2 % as the cost of determinism: the candidate A/A (m0d_aa/m0d) is 0.972 at T8 and 0.983 at T32, the same size, cause not established. All second M0d arms read faster than the primary arm at small T, which suggests an arm-position effect (CLAIMED, untested).
- MEASURED startup: 60 prepares 34.35 s (first 4.77 s, later median 0.50 s), banks 49.2 GiB, scratch 0.153 GiB. Cold stock T1 first call 214.9 s (stock Marlin build, ninja/nvcc).
- NOT RUN: real weights, TP8/EP8, exact-token agreement, throughput, TTFT. The first evidence on those is the 8-GPU helper `box/full_depth_8gpu.sh` (rental, needs Yannic's yes) or `okc serve check` after opening (c=16 only).
- REVISIT: A/A offset at T8/T32, if the small-T ratio ever decides between M0c and M0d. M0c is frozen as the fallback, but it failed the T8 chain test on nondeterminism, so it is not an equivalent candidate.

## M0d release package and final reviews, 2026-11-04 (`serving/release_m0d_20261104/`)

- Frozen patch d3dc7926. Sol and Kimi: READY-WITH-RISKS for the first unscored `okc serve check`, not for a scored submit. No patch blocker.
- MEASURED (Kimi K1, numerics JSON): M0d's gap to stock is systematically larger than stock's own A/A noise (T128 worst batch 7.05e-4 vs 2.84e-4; T8 7.49e-4 vs 0). The judge's bar is self-calibrated and real-weight agreement is unmeasured, so no probability is defensible. "M0d passes the first check" is not an expectation we hold.
- MEASURED (source): fallback to stock is per layer, per process, no cross-rank vote; a green check can be partly or wholly stock, and speed cannot prove coverage. Fallback itself is safe by source inspection (same BF16 partial and all-reduce), but mixed states are untested. Import and watchdog-start failures escape the fallback.
- MEASURED (source): the judge's speculative graph widths are T = 8, 16, 24, ... 64, 80, 96, ... 256; T24, 40, 48, 56, 80, 96, 112, 144, 160, 176, 192, 208, 224, 240 have no direct numeric case (Kimi K4). REVISIT if a box session is ever approved.
- Do not run `okc serve diff` in `serving/sglang`: its working tree holds an older overlay.

## Real-weight probe, first session lost, 2026-11-04 (`h200/results/realprobe_20261104T135923Z`)

- MEASURED: the SSH connection closed 2m47s into `q5build`, new connections were closed at once, and the session's trap stopped the VM in the same second, so no result was fetched. No verdict on M0d comes from this session.
- UNKNOWN: the cause. The VM's journal and results are still on its disk. Host RAM was never part of the reviews, which only looked at GPU memory.
- Lesson: an operator session must retry the fetch for a few minutes before stopping the VM. Stopping at the first SSH failure threw away the only chance to read the evidence while the VM was up.
- H200 memory on the box reads 143,771 MiB (MEASURED `batch.log`), not the 80 GB the reviews assumed, so the eight-rank GPU gate has more room than estimated.

## Real-weight probe recovery, 2026-11-04 15:00-15:14 UTC (MEASURED)

- Results: `h200/results/realprobe2_20261104T141417Z/OPERATOR_REPORT.md`; ops and diagnostic logs: `h200/results/realprobe2_ops_20261104T141417Z/`. No serving artifact changed, no okc/Git/install/local Docker/child-agent action.
- Sealed diagnosis rule MD5 `5a41526e8c61f4747e7ea87b7393f8c4`, written before reading the disk logs. Classification NOT BATCH-CAUSED: prior persistent journal shows `Power key pressed short.` at 14:04:13.920549 UTC, `Powering off...` at .920561, then orderly shutdown and sshd SIGTERM. No preceding OOM/oomd kill, disk-full, panic or GPU Xid. Power requester/preemption identity remains UNKNOWN; do not label a confirmed cloud preemption.
- One start at 15:00:05 UTC, fresh price $2.258/GPU-hour, detached sealed launcher 15:03:07-15:13:49 UTC. STOPPED observed 15:14:28 UTC, HOLD_START restored byte-identically; keeper/watchdog timers disabled/inactive. Conservative request-to-STOPPED interval 863 s = 14.383 GPU-minutes; CALCULATED GPU cost $0.541293 at gated price (other charges excluded).
- Host RAM 201,291 MiB, nproc 16, no swap. Independent 5-second host sampler: 131 samples, sampled peak used 16,701 MiB, minimum available 184,590 MiB. Previous boot had no host sampler; its peak remains UNKNOWN. Incremental pull intervals <=70 s during the run.
- Launcher exit 1, `REALPROBE BLOCKER (15): stop the first check and go to Yannic`. All 15 findings are B3: nine Q1 certain-serving fallback records, six Q3 later-layer-sweep fallback records. B1/B2/B4/B5/B6 none recorded; no INVALID evidence. Q1: 23 FAST/9 FALLBACK among 32 layer/rank items, all gates retained with margins; eight additional FAST items fail a forced full sweep (report-only), no CONDITIONAL item. For example L1/r0 T128 row 5.477e-3 >5.2e-3; L59/r2 isolated expert 17 at 4.225e-3 >2.8e-3. Do not weaken gates or infer all-layer real-weight admission from synthetic qualification.
- Q2: all 60 layers and 480 rank guards pass, 480 sampled scale pairs/4,608 experts, no header/guard/norm/PRMT/SC6 failure recorded. Sampling does not qualify unsampled scale bytes or numeric admission of the other 56 layers.
- Q3: 26 FAST/6 FALLBACK, 1,196 per-rank cases. No layer had eight valid FAST ranks, so no eight-rank layer sums. Per-width paired stock A/A and M0d-vs-stock witnesses are in the report, conditional proxy/report-only; no serving/token-agreement bound follows.
- Q4: 322 numeric cases PASS, 28 soaks PASS across 14 widths and both configs; 8,400 queued and 672 synced outputs bit-exact (zero differing outputs). This is the sealed diagnostic soak, not full-model serving.
- Q5 judge-default root build PASS, ranks 0-7 raced, SC6 selected, /root/.cache/torch_extensions, stage wall 232 s and ranks wall 190.83 s, NVML peak 33.55 GiB. q5nonroot exits 4/CRASH with PermissionError at /nonexistent (report only). Full TP8/EP8, real activations, DFlash acceptance, exact tokens, throughput and TTFT remain unestablished.
- Download 40,572,465,152 bytes, 2,241/2,241 items, cumulative 91.52 MB/s, no resets/HTTP errors. New scratch deleted and exact new container absent, verified by launcher daemon/filesystem receipt. Old container writable layer 1,023,226,441 bytes removed; old scratch already absent (old launcher deletion receipt 30,267,060,224 bytes).
- Operator abnormality: final local equality assertion exited 90 because incremental rsync retained a deleted fetch/fetcher.pid. All 83 final remote-manifest files already matched SHA256 with no missing/changed file. The stale PID file was preserved separately under ops/incremental_only_files; the 83-file tree is verified. No remote post-run pins or second operator cleanup inspection was reached; pre-run local/remote pins and final local pins pass, launcher cleanup receipt is verified. Do not hide this operator limitation or conflate operator exit 90 with launcher exit 1. No restart/rerun occurred. Results contain no .safetensors or file above 200 MB.

## Real-weight result, 2026-11-04 (`h200/results/realprobe2_20261104T141417Z`)

- MEASURED: frozen M0d falls back to stock on 9 of 32 sampled real layer/rank items, on its own self-test bounds. No crash, nonfinite output or LUT. With a per-layer all-reduce, one stock rank per layer can cancel most of the gain (CLAIMED): no sampled layer had all 8 ranks fast. Synthetic-weight qualification cannot see this. Do not qualify a serving kernel without real weights again.
- MEASURED: on real expert weights with proxy inputs, stock A/A was exactly 0 in all 1,196 cases, while M0d's bit share vs stock was min 0.892, median 0.990. Conditional proxy only; not an agreement estimate (PREREG_v3).
- MEASURED: all 14 previously untested widths pass qualification bounds and are bit-exact; 60 layers x 8 ranks pass guards; default-environment build with 8 racing ranks takes 154 s; GPU peak 33.55 GiB; host RAM peak 16.7 of 201 GB.
- The first session's drop was a guest power event (`Power key pressed short`), not the batch. A session must retry fetches, run the launcher detached from SSH, and pull evidence incrementally; this recovered the first session's files too.
- REVISIT: non-root control crashed with PermissionError on `/nonexistent` instead of falling back.

## Self-test gate measurement, 2026-11-04 (`h200/results/gate_20261104T190317Z`)

- MEASURED, sealed verdict DOES NOT SUPPORT: on the self-test's own inputs 24 of 25 failures are single dominant-element one-step flips (row errors drop from about 6e-3 to about 1e-4 once one-step differences are removed). One is not (L59.r2 iso32): both M0d and stock are 2 steps from the oracle at the dominant element. Which side is off is not established.
- MEASURED: stock fails the same gates (12 failures vs M0d's 27), so the old limits are unsound on real weights for stock as well. M0d's dominant flip rate is 2.13x stock's (report only).
- MEASURED: no visible systematic bias in clean M0d at block level (mean -1.4e-4 step, worst -0.036, stock worst -0.036). Block-level bias catches the dense defects at 12.7-19x noise. Excess catches scale and output-group defects at 52-81x.
- MEASURED: a defect of about one step on a single row cannot be separated from row noise by any tested statistic (best 1.05x).
- Do not widen a limit from this batch: its bounds are candidates only and need a held-out re-probe.

## L59.r2 and the self-test design, 2026-11-04 (`serving/m0_20261104_gate/`)

- MEASURED (`L59R2_ANALYSIS.md`, not yet independently reviewed): the one REFUTES case is a rounding near-tie that stock shares; M0d and stock are bit-identical on 4092 of 4096 elements there. One GEMM1 output sits 1.24e-4 of a BF16 step from a boundary after about 100-fold cancellation, so FP32 and FP64 accumulation round it differently, and it amplifies through GEMM2 and the RMS norm to 2 output steps. The FP64 oracle is the odd one out. The sealed verdict stays DOES NOT SUPPORT.
- Lesson: an FP64 oracle is not ground truth for a stock-FP32 path near ties, so a per-row comparison with it misfires on real weights.
- Design proposal (`DESIGN_new_selftest.md`, unreviewed, held until the agreement probe): exact checks first, plus iso1024 block-level bias and excess. A one-step single-row defect stays undetectable.

## 2026-11-05: organizers' changes we had missed

Read 2026-11-05 19:45 UTC from live `llms.txt` (news entry 2026-11-03 15:45 PT, section "Serving") and `GET /api/v1/serving`. Nothing in this repo recorded them before today, and M0d was frozen after the announcement against the older local `serving/RULES.md`. Treat that local copy and `release_m0d_20261104/RULES_CHECK.md` as out of date.

- **Opening moved to Nov 10, 9 am PT (17:00 UTC, 18:00 CET).** Close unchanged: Nov 19, 11:59 pm PT. Submissions get a 409 while closed. The API also shows the kernel track closed (`phase: between`).
- **Patch limit is now 400 KB (`max_patch_bytes` 409600), was 720 KB.** M0d is 229,966 B = 56.1 % (not 31.2 %). `serving/tools/check_patch.py` still enforces 720 KB (`MAX_BYTES`, line 44), so its CLEAN does not prove the new limit. Its forbidden words match the API list.
- **Patches are judged as pull requests.** The organizers will consult SGLang maintainers on the top patches, and whether a patch could be merged is a factor in choosing winners. A patch that special-cases the workload or its load levels, breaks other models or GPUs, or is too sprawling to review can be disqualified or sent back. M0d adds 4,218 lines, 4,186 of them in one new file (MEASURED, `check_patch.py`). Not yet reviewed against this text. It does refuse non-SM90 devices with a reason in `prepare_layer` (patch.diff line 3978).
- **New wording to check:** readable source only (no encoded or compressed code, or code run from such data); outputs must agree with stock "nearly as well as it agrees with itself"; parameter names and shapes SGLang registers stay (repacking after load is allowed).
- **The serving board is private until the track ends.** We see only our own scores, so an empty `okc serve leaderboard` says nothing about whether the track is open or how others stand.
- **The organizers say they are still updating the serving rules.** Re-read `/rules#serving` before any check.
- **Queue priority goes to the overall top 50 at the kernel close. We are rank 460 of 1,300 rows** (decode 2.1347x, first 2.6144x; `okc leaderboard`, MEASURED 2026-11-05, provisional until the final standings). Expect to wait behind them for a node.
- **Lesson:** read the organizers' news entries in `llms.txt` before relying on a date or rule from our notes.

## 2026-11-05: reviews of M0d under the new rules and of the new self-test design

Four independent read-only reviews, written 2026-11-05: `serving/release_m0d_20261104/REVIEW_mergeability_{sol,kimi}.md`, `serving/m0_20261104_gate/REVIEW_design_{sol,kimi}.md`. T3 re-checked the decisive claims against source and retained data (marked T3).

- **M0d verdict, both: NEEDS RESHAPE.** Neither found a rule-based reason to withhold one unscored agreement check of the frozen bytes (the pull-request paragraph has no exemption for checks, so this is a judgment, not a guarantee). Mechanical limits pass at the new 400 KB limit.
- **Design verdict, both: BUILD AFTER CHANGES.** The design must not be built as written.
- **M0d blockers (MEASURED):** one 4,186-line file with 3,058 lines of CUDA in a Python string, against SGLang's "split above 2,000 lines" (T3: contribution_guide.mdx); no tests in the diff; board and benchmark history in comments; custom build path instead of SGLang's JIT; `namespace okc` and `OKC_*` names; six trailing-whitespace lines. At least 609 CUDA code lines are inactive in every build (Sol, preprocessor only; not proven safe to delete).
- **Fallback gaps (T3 confirmed):** the module import sits outside `prepare_layer` (patch.diff:65-66) and `watchdog.start()` sits before its `try` (K:4177), so both failures escape to the caller despite the docstring's "Never raises". Sol reproduced both by fault injection on CPU.
- **Parameters (T3 confirmed):** on success the hook deletes six registered parameters, and the banks live in a plain list on a non-Module object. Stock Marlin registers its replacements. Reviewers differ on the rule reading (Kimi and Sol: UNKNOWN under the new clause), and both call it an upstream blocker.
- **Load-shaped tuning (T3 confirmed):** `_SMALL_T=(4,32)` (K:3597-3599) cites a board decode file and splits the judge's decode widths 8/32 from 128/256. No direct judge or request detection was found.
- **Corrections to earlier notes:** fallback is not silent: each one logs a warning with its reason (K:4182); what is missing is a coverage summary. The non-root control crash is NOT an M0d failure: the traceback ends in `torch/_inductor/runtime/cache_dir_utils.py` from the probe's own `env_check`, with no `prepare_layer` frame (T3 confirmed). The design's "168 prepares" is 72 in the logs (both reviewers).
- **L59.r2:** the near-tie is strongly supported as the cause of that row and the old row gate is unsound. It is not proof that M0d has no defect; real slices were deleted, so the matrix traces could not be rerun. Candidate bounds reproduce: bias 0.1300636 (margin 3.57x), excess 0.00270034 (margin 8.99x).
- **The design's blind spot is wider than the "one step in one row" Yannic accepted on 11-04.** T3 reproduced on retained L59.r2 data: the dominant channel of one row moved 4 steps passes (excess 9.4e-4, bias 3.3e-5), and alternating one-step errors across all rows pass (excess 0, bias 0.017). The design has no arithmetic check on mixed routes, slots or chunk tails: a kernel that drops every local route after the first can pass (Sol, by reading; `_isolation` routes one local expert in slot 0). Kimi: iso1024 exercises only the NTT=4 path, and kernel and oracle share the global scales, so neither checks them.
- **What the re-probe can show:** zero failures in 20 pairs gives only a 13.9 % per-item upper bound (both, one-sided 95 %, independence assumed). It is a smoke test, not a fallback-rate estimate.
- **Fault policy (Sol):** detected memory damage must not fall back quietly, because admitted layers, scratch or the context may already be damaged.
- **Stakes (CLAIMED, Kimi's model on MEASURED single-GPU MoE ratios and a modeled MoE share):** with every layer fast, step time improves about 1.17x at T8, 1.19x at T32, 1.42x at T128, 1.44x at T256. One fallback costs 0.24-0.51 % of a stock step. Never measured on a whole node.
- **Reviewers disagree on where mixed-route and chunk checks belong:** Sol wants them at startup, Kimi wants them offline with a small startup set. Reshape targets agree: about 2,500-3,200 lines across 5-7 files, with no file above about 2,000 (CLAIMED).

## 2026-11-05: M0e v1 review (patch 9e745991)

Both reviewers: FIX FIRST on patch and box plan (`serving/m0e_20261105/REVIEW_{sol,kimi}.md`). Compiled inputs for all six builds and the fast-path launch arguments match M0d by two independent methods (MEASURED, no new SASS comparison). Do not retry: scoring from a producer's own `path.ok`, or fixtures built only from happy-path records; each let a fabricated invalid run reach PASS (warm crash, refused fetch, empty launch counts, NaN or missing clean records). A green fixture count did not mean fail-closed. REVISIT: the fine-grained checks moved offline have no scheduled GPU run yet, and `offline/qualify_offline.py` v1 has known defects (Sol), so they are not coverage.

## 2026-11-05: staged check for serving patches

Rule: `AGENTS.md` "Serving patches"; commands and pass conditions: `serving/tools/STAGES.md`. Local runs while writing it (MEASURED, scratch copies, no box):
- **Corrections to this file:** `check_patch.py` enforces 400 KB since M0e, so line 36's 720 KB and the 2026-11-05 note that it "still enforces 720 KB" are out of date. The live API still says 409,600 B, identical to `serving/organizer_snapshot_20261105/serving_api.json`.
- **Stage 2 needs the H200, and now for a measured reason.** In the judge image on the RTX 5070 Ti, stock SGLang loads tiny and dies in prefill graph capture: out of memory at default flags, then `norm_residual.cuh:729` "Requested cluster size 16 exceeds this kernel/device limit 12" with a smaller pool. M0e's patched tree stops at the same line.
- **`client.py` failed open:** a dropped connection exited 0 ("1 turns ok, 0 bad"). Fixed: every planned turn must finish. It also gained `--save-ids`. Tested on a fake server only, not on SGLang.
- **`~/tiny-muse` from 10-27 fails `verify_tiny`** (old `post_expert_norm` name). A fresh `make_tiny.py` passes.
- **M0e cannot take the fast path on tiny:** `_check_ep` refuses 32 global experts and the small-build bounds are unset. Its first fast path in a live server is `okc serve check`. REVISIT if a live-server rehearsal of it is wanted.

## 2026-11-06: local verification of the staged check

Local only, 00:00-00:10 and 06:39-06:57 UTC. Evidence: `serving/tools/verification_20261106/`. No box, no `okc`. All MEASURED unless marked. Patch `6afbe2f6` (same bytes in M0e v2 and v3).
- **CPU replacement check, all four derivation items PASS:** FP32 stand-in on real slices of L1.r0, L31.r3, L59.r2, L59.r6; clean |bias| at most 0.0169 (bound 0.130), excess at most 1.51e-4 (bound 2.70e-3); 10/10 planted defects caught on each; mixed clean at most 8.9e-4 (bound 2^-4), three mutants caught on each. Small-build values are held against the main bounds, because the small bounds are unset. Held-out layers were not even fetched.
- **That pass is weak, and my first comparison was wrong.** "About 200x below hardware" held only for L1.r0. iso1024 |bias|, CPU vs M0d on the H200: L1.r0 1.9e-4 vs 0.034, L31.r3 7.5e-4 vs 0.036, L59.r6 0.016 vs 0.013, L59.r2 0.017 vs 0.014. It does not track hardware, and a stand-in built from the reference cannot find a kernel defect.
- **Stage 2's output match says nothing on random weights.** Stock vs stock, greedy: 0 of 3 (c=1) and 0 of 12 (c=4) turns identical on the 5070 Ti, first differences as early as token 0; 0 of 80 on the H200 (`h200/results/serving_rehearsal/det/summary_det.json`). So the rehearsal's D5 PASS was 0 >= 0. Cause not established; REVISIT only if a stage 2 agreement signal is wanted.
- **The server does run on this PC with changed flags,** correcting "SGLang does not run on sm_120" for the judge image: `SGLANG_FORCE_FUSED_OP_BACKEND=triton`, `--cuda-graph-max-bs-prefill 2048 --mem-fraction-static 0.6 --hicache-ratio 0.2`, 16 GB container. Stock (twice) and the M0e patch: every turn 220 ids. A rehearsal, not a stage 2b pass: on a non-SM90 card the patch's hook does not run (0 `[fast-moe]` lines), so the patched arm is stock arithmetic.
- **`client.py` on real SGLang:** a server killed mid-run gives exit 1 ("12 of 40 turns ok, 1 bad"); `--save-ids` writes 220 ids per turn.
- **Limits hit on the way:** at 12 GB the HiCache check fails ("only have -2.04 GB free"), because it keeps a 10 GiB host reserve.
- **Confirmed:** `rehearse.py` `FAST_RE` does not match M0e's fast-path line and `n_fallback` counts its all-fast summary; `okc serve status` has `--wait` and `--json`; 0 of 20 bounds at 13.9 %, and about 30 % of layers then have all 8 ranks fast.

## 2026-11-06: M0e v3 box plan and local rehearsal

Sealed packet `serving/m0e_20261105_v3/` (stages 2b and 3 in one VM start), patch `6afbe2f6`, not run on a box.
- **Do not rely on `run.lock` to keep the VM up.** The VM's idle check (`h200/h100_cloud_init.yaml`, 20 min idle, 15 min grace) never reads it. Only job files, a GPU process at that moment, a tty login, boot grace or a fresh `NO_IDLE_SHUTDOWN` flag (under 90 min old) keep it up. Earlier sessions were short enough not to hit this. v3's launcher refreshes the flag every 120 s; tested locally only.
- **Do not copy `serving/sglang`'s working tree as a clean base.** It holds M0d's files and the pinned base list omits exactly those. v3 restores and checks the exact a55ab7d5 file list; the rehearsal exercised this on this PC.
- **Local rehearsal (MEASURED, 07:25-07:28 UTC, RTX 5070 Ti, not a stage result):** cold start 127 s on this card, peak GPU memory 12,489 MiB, free host memory stayed at or above 20,156 MiB. It covered the first stock arm and the real failure path. The patched arm has not run under v3's driver.

## 2026-11-06: M0e v3 rehearsal 3 and harness check

- **Rehearsal 3 (MEASURED, RTX 5070 Ti, forced Triton, no drafter, not a stage result):** v3's driver ran stock, stock and patched arms on real SGLang: ready after 141 s cold, 23 s and 21 s warm, every turn 220 ids, the patched arm proven on the overlay. Output match 0 of 3 and 0 of 12 again. Peak GPU 12,514 MiB. The warm patched start supports cache carry-over on this card only.
- **Disk:** the 2 GiB abort in rehearsal 2 was not from the server (container layer peaked at 200 MB in rehearsal 3). Other sessions' cargo builds can take several GB in minutes on this PC, so a local run needs real margin.
- **Sol harness check of v3 (`serving/m0e_20261105_v3/REVIEW_harness_sol.md`): FIX FIRST.** Do not retry: taking the absolute value of a one-sided statistic when scoring detection (a negative excess counted as caught); trusting an aggregate package list over raw per-process evidence; a flag or stop step whose release depends only on the normal exit path. Reproduced by T3: both scorer false PASS cases.

## 2026-11-08: M0e stages 2b and 3 PASS on one H200 (box job v12)
- **Patch:** 6afbe2f6 (unchanged since 2026-11-05). Box job packet serving/m0e_20261105_v12/ (12 harness versions after cross-vendor reviews; the GPU code never changed). Results: h200/results/m0e_20261108T210612Z/ (MEASURED).
- **Stage 2b:** PASS, output match NOT INFORMATIVE: stock matched itself on 0/3 (c1) and 0/12 (c4) turns. The tiny model runs on 1 GPU with all 32 experts local, so every layer goes to stock by design (`AdmissionRejected: ... the self-test needs experts outside the rank`). Stage 2b checked tokens, the stock path and logging, not the fast kernel.
- **Stage 3:** PASS.
  - **Part A** (L1.r0, L31.r3, L59.r2, L59.r6): separable. Small-build bounds: bias 0.0641 (clean 0.0088, defect 0.466), excess 0.00269 (clean 0.000193, defect 0.0375).
  - **Part B:** 20/20 held-out (layer, rank) items admitted FAST, 0 false fallback. 200/200 planted defects were above their bound (closest Q-expert main L17.r2, at 3.38x). Clean statistics stayed at or below 0.61 of their bounds. Nothing was nonfinite.
  - This is a smoke test: 0/20 bounds the false-fallback rate at 13.9 %; it does not measure it. Compare M0d, which fell back on 9 of 32 real items.
- **Not covered:** real 8-GPU TP8/EP8 serving, token agreement, TTFT and speed. The first evidence on those is stage 4 (`okc serve check`, c=16 only).
- **Lost starts (setup errors, no evidence):**
  - start 1: dev-job evidence files were mode 600, and sudo rsync made them unreadable to the box user;
  - start 2: session.py needs the local results dir to exist, and the prep docs never said so.
  - Total for the day: about 21.3 GPU-min, about $0.50 at $1.40/GPU-h.
- **Lessons:**
  - Phrase Sol reviews of our own harness as QA, not "attacks": the OpenAI filter refused one turn.
  - When review rounds keep finding new holes of the same class, simplify or validate centrally; that was decisions A, B and E.
- **Add-on (report-only offline qualifier, serving/m0e_offline_20261108_v4/, run 2026-11-08 22:43-22:55 UTC, 11.6 GPU-min; h200/results/m0e_ops_20261108T221119Z/fetched/raw_results/), all PASS, MEASURED:**
  - decode known answers: the kernel equals the CPU replica bit for bit in all 6 family x width cases, and all 11 planted decode mutants change every token's answer;
  - global-scale on real weights: L1.r0 and L59.r2, 131,072 elements each, 0 differing;
  - 92 token widths (1-1024) and 11 chunk handoffs: mixed-route statistic at most 0.0038, against a bound of 0.0625;
  - 7 mutants caught.
  - This covers the self-test's known blind spots for widths and decode. It does not cover 8-GPU serving or agreement.

## 2026-11-09: final patch 8c74d628 passes stages 1-3 on one H200
- **Patch:** the reshaped one-build patch, serving/m0e_reshape_20261109_v4/patch.diff, md5 8c74d628, 156,623 B.
  - dead code and challenge names removed, SMALL_T dropped;
  - self-test 32-row calls and T8 empty launch restored;
  - license notices complete;
  - main-build SASS identical to the kernels tested on 2026-11-08.
- **Box job:** serving/m0e_20261109_v16/, with stages 2b + 3 only (decision F: report-only work moved to a separate job). Results: h200/results/m0e_20261109T130658Z/. 15.88 GPU-min (MEASURED).
- **Stage 2b PASS:** output match NOT INFORMATIVE; the tiny model runs all-stock.
- **Stage 3 PASS:**
  - all 20 held-out items admitted fast;
  - 200/200 planted defects caught, at least 3.38x their bound;
  - clean values at most 0.61 of the bound (t1024 bias) and 0.27 (t32 bias);
  - 0 nonfinite.
- **Not covered yet:** 8-GPU serving, agreement (largest risk at c=1/4), TTFT and speed. Stage 4 is the first evidence (c=16 only).
- **Lesson:** mixing report-only steps into a gating job cost two review rounds (v14, v15) and four findings. Keep them in separate jobs.
- **2026-11-09, companion GPU-test job (Sol's last blocker before a scored run): PAUSED until after stage 4.**
  - The report-only packets v1-v3 got FIX FIRST three times (4/3/3 findings), all in their own process supervision. They were replaced by companion jobs built on v16 (decision G).
  - The companion jobs v1-v3 got FIX FIRST three times too (3/3/4): desk-parser strictness, PC-side descendants, fuse hard-kill, then cgroup scope edge cases.
  - The PC's `timeout` is uutils 0.10.0, and its --kill-after kills only the direct child.
  - Opus's review of 8c74d628 is SUBMIT-READY; Sol's only remaining objection is that the companion GPU test is unrun.
- **Lesson:** process supervision written for one job draws review findings without end. Reuse a reviewed harness unchanged, and keep job-specific code to one command plus a PC-side parser.

## 2026-11-10: organizers moved the base to 297e54fd; M0e rebased (79ee7d9d), stage 1 PASS

- Organizer change (news 2026-11-09 10:30 PT, found by T3's 16:46 UTC readiness check; snapshot serving/organizer_snapshot_20261110T1646Z/): opening Thu 2026-11-12 17:00 UTC; base a55ab7d5 -> 297e54fd (SGLang v0.5.23), image sha256:f832b5c3...; new launch args --speculative-draft-attention-backend fa4, --mm-feature-transport cpu, --hicache-size 160; forbidden word /kc-root; check deadline 40 min; final = top 25 rerun 5x on held-out conversations vs 6 stock runs, geometric mean, winners chosen with SGLang maintainers. The 17:02 stage 4 task for 8c74d628 was deleted (Yannic); no check spent.
- 8c74d628 does not apply to 297e54fd: the Muse Spark MoE files moved to srt/layers/muse_spark/, and environ.py changed. Rebase (Opus): serving/m0e_rebase_297e54fd_20261110/patch.diff, md5 79ee7d9d931d8658f699fa49fed5a5e9, 156,598 B. CUDA bytes unchanged (b3a158ce / 738f2613). Forced edits: the layer.expert_tp read removed (297e54fd dropped the attribute; unported, EVERY layer would have fallen back to stock silently and no v4 CPU test saw it; new fixture J12 + attribute audit), two import paths, one docstring.
- New image (registry metadata, not pulled): same nvcc 13.0.88 package, torch 2.14.1+cu130 with identical headers and cpp_extension.py; triton 3.8.0; Python 3.12.16.
- Lesson: a stale test inside a patch dir blocks stage 1 even when the proof was made with another tool (Sol B1: tests/prove_device_code.py still checked M0d's two-build contract). The dir now has one runner (tools/run_tests_rebase.sh) that runs all 8 suites and fails on any missing pass line; negative controls N1-N4.
- Stage 1 PASS 18:45Z (serving/m0e_rebase_297e54fd_20261110/STAGES.log), Sol QA CLEAN 18:59Z. Not verified: any GPU or server behaviour on the new base. Risks for stages 2b-4: stock baseline changed (Marlin rework; stock finalize below 32 tokens is one Triton kernel), so the speed gain is unknown until stage 4; agreement at c=1/4 (different summation order in stock).
- Stage 2b blocker: the tiny model's architecture MuseSpark1xForCausalLM is no longer registered; being rebuilt in serving/tools/tiny_muse_297e54fd/ (Yannic yes 2026-11-10). The v16 box job pins the old image, base manifests, patch md5s and an old import path; stage 3's realprobe.py imports two moved modules. A new job version on the CLEAN v16 harness is needed before any H200 start.

## 2026-11-11: 79ee7d9d (rebase on 297e54fd) passes stages 2 and 3

- v22 box job (v16 harness re-pinned for the new base and image; v17-v21 FIX FIRST, all on container cleanup: unnamed helpers surviving timeouts, Docker-floor bypass on shared filesystems, symlinked paths, in-flight creates after a client timeout, lost/unreadable creation records). H200 run 2026-11-11 11:11-11:30 UTC, 18.57 GPU-min at $0.79/GPU-h. STAGE 2 PASS (not informative, tiny model all-stock by design), STAGE 3 PASS: 20/20 fast, 200/200 defects (min 3.38x), clean max 0.607 of bound, identical to 8c74d628's v16 run.
- Lessons: (1) container-start cleanup must be default-deny: a start whose client timed out, or a missing/unreadable record, means cleanup is never 'verified'; (2) keep generated, unsealed test outputs out of the VM sync set (two local test runs made prep hashes stale); (3) reviewers run test suites from a private copy, never in place; (4) after three rounds on one class of bug, prefer a rule or a structural change over more tracking code.

## 2026-11-12: v2c (75f5bab8), the PR-quality cleanup, passes stages 1-3

- Organizers' 2026-11-11 rules (lossless; +2 GB GPU memory per GPU at most; PR quality: no special-casing, no breaking other models/GPUs/features, not too sprawling). Two audits of 79ee7d9d: lossless and memory compliant (memory ~-1.35 GB/GPU vs stock in steady state; load-time admission peak transient); PR quality open (default-on switch refused online weight updates even for stock layers).
- v2 -> v2b -> v2c, host-only, kernel bytes identical (device proof 17/17): online updates keep working where the fast path can never run; the update policy is decided once from config/env facts only, so it is identical on every rank by construction (v2 failed on local-failure divergence, v2b on a per-device SM90 fact); ROCm guard; attribution trimmed to Apache section 4; ruff fix. Cost: with the switch on, Muse NVFP4 EP8 refuses updates on any GPU (SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0 allows them).
- v23 box job (v22 re-pinned): STAGE 2 PASS, STAGE 3 PASS, 12.53 GPU-min; all 20 stage 3 records identical to 79ee7d9d's run.
- Lessons: "uniform across ranks" must mean uniform by construction (config/env only), not "uniform when nothing fails"; any per-device or per-process fact breaks it. okc CLI: the API's min_cli (0.8.0) can be ahead of the latest release (0.7.2): re-run okc update before every check.

## 2026-11-12: companion GPU tests on v2c's bytes PASS (ev4)

- Evidence job ev4 (report-only, v23 harness): cpu 72/0/0, gpu 141/0/0 (LUT, PRMT, SC6 47 each, cold builds), negative control (one E2M1 decode line flipping the sign of 2 of 8 codes) 14 passed / 33 failed = CAUGHT, as pre-registered. 7.43 GPU-min.
- The memory half was split off after three FIX FIRST rounds on its scorer (ev1-ev3): reconciling summary peaks with per-item records kept admitting new contradictions. Lesson: a report-only scorer that re-checks derived summaries invites endless edge cases; derive the summary from raw records, or let the judge's own verdict answer the question.

## 2026-11-12: first scored serving run, v2c (75f5bab8): PASSED, 1.0988x

- Job 8439879335a2402c (submitted 20:19Z, ran 22:41:01-23:27:24Z on an 8xH200 node). Score 1.0988x = frontier over c1 1.178, c4 1.125, c32 1.070; c16 (1.028) EXCLUDED: later-turn p90 TTFT 1.14 s > 2x stock's 0.34 s. Correctness and later-turn agreement passed at every rung; 220 tokens; gpu_memory over_stock 0 GB.
- KEY FINDING (MEASURED, judge's launch_settings.derived): weight memory 82.16 GB/GPU vs stock 69.85 (+12.3 GB); SGLang then sizes the KV pool smaller (28.51 vs 37.64 GB; token capacity 1.20 M vs 1.89 M, -36 %). Total stays at the mem-fraction, so the +2 GB rule passes, but the smaller KV pool is a likely cause of the c16/c32 later-turn TTFT and of the small gains at high concurrency. Hypothesis (CLAIMED): freed original weights stay in torch's caching allocator after repack (no empty_cache before SGLang measures post-load memory), or the originals are not fully freed. This contradicts the audits' "-1.35 GB" estimate, which counted tensor bytes, not what SGLang measures.
- The returned startup log (truncated at 'first request', 310 lines) shows no [fast-moe] lines, so the fast-layer count is unverified here; the c1 +17.8 % suggests the fast path ran.

## 2026-11-13: v2d (11cb23e8), the allocator-fragmentation fix, passes stages 1-3; scored run submitted

- What v2d changes: host-side only (bank bytes and kernel identical to v2c). Root cause of v2c's +12.3 GB/GPU weight number was PyTorch caching-allocator fragmentation: each 280 MiB down bank landed in the freed 512 MiB gate_up segment and stranded 232 MiB per layer. Fix (DECISION_fable.md): allocate banks first at formula sizes on an emptied cache, empty_cache before scratch and banks, and after the checkpoint tensors are freed (also on rejected layers).
- MEASURED, H200 box job v25 (h200/results/m0e_20261113T051840Z/raw_results/60_memory/MEMORY.md), 12 real layers on one H200: stranded memory stock 97.7 MiB, v2c 2652.6 MiB, v2d 3.6 MiB; SGLang's weight number 10.223 / 12.592 / 10.006 GiB. Local M4 (4 layers) had predicted it: v2c 796.9 MiB, v2d 3.9 MiB.
- Stages: 1 PASS (02:18Z), 2b PASS (not informative on output match, as always on the tiny model), 3 PASS (20/20 fast, 0 fallback, defects min 3.38x / mixed 6.02x) in one 14.7 GPU-min start. Reviews: Opus and Sol SUBMIT-READY.
- Scored run d491aa678105471b submitted 06:30Z, stage 4 check 392431a0710c44cd alongside. Open question the run answers: does the judge's weight number drop to about stock's, does the KV pool return to stock's size, and does c16 now pass the 2x TTFT bound (v2c: excluded at 1.14 s vs 2x 0.34 s)? CLAIMED (Fable's reconstruction): about 1.117 with c16 counted.

## 2026-11-13: v2d scored run d491aa67: PASSED, 1.1251x (v2c 1.0988x)

- MEASURED (serving/m0e_v2d_20261113/scored_run_d491aa678105471b_20261113T084649Z.json): ratios vs stock c1 1.162, c4 1.1242, c16 1.1171, c32 1.0978; no load excluded. v2c had c16 excluded (later-turn p90 TTFT 1.144 s > 2x stock 0.34 s); v2d's is 0.302 s. c32 later-turn p90 TTFT 2.313 s (v2c 4.999).
- Memory (judge, rank 0): weight 68.668 GB vs stock 69.85 (v2c 82.16); KV 38.615 vs 37.636 GB; token capacity 1,976,310 vs 1,889,034 (v2c 1,200,288). Every rank allocates the same 1,976,310-token KV pool. The allocator fix closed the gap entirely: the PR now uses slightly less memory than stock.
- Lesson: a 12 % memory regression became a 9 % c16 loss and a TTFT exclusion. Fable's predicted ~1.117 (CLAIMED) vs measured 1.1251. The single-H200 memory report (stranded 3.6 MiB, weight number below stock) predicted the direction correctly.
- c1 1.162 vs v2c 1.178 is within the c1 spread (0.052); not a regression signal.
- Fast-layer counts are not visible in the judge's returned log (cut at the first request).

## 2026-11-13: v2c stage 4 check f3f3a12f: STAGE 4 FAIL (TTFT 3.36x stock at c16)

- MEASURED (serving/m0e_v2c_20261111/stage4_check_f3f3a12fe49e4565_20261113T130758Z.json): the judge says "check run passed", but our condition 3 fails: c16 later-turn p90 TTFT 1.188 s vs stock 0.354 s (3.36x; listed under vs_stock.rungs[0].ttft_over). Speed +8.9 % at stock's point, agreement passed, 220 tokens, memory 0.1 GB under stock.
- Cause: the KV pool is 36 % smaller (1.20 M vs 1.89 M tokens), the same as in the scored run. v2d fixes it. v2c is superseded, so no action.
- Real check schema (for STAGES.md "field names are unverified"): result.vs_stock = {indicative, note, ttft_ratio_limit, rungs: [{concurrency, at_stock_point, tok_s_per_gpu (ratio), tok_s_per_user_e2e (ratio), ttft_first_p90 (ratio), ttft_later_p90 (ratio), ttft_over: [names], stock: {tok_s_per_gpu, tok_s_per_user_e2e, ttft_first_p90_s, ttft_later_p90_s}}]}; result.rungs[] holds the absolute numbers; correctness, later_turns, gpu_memory and launch_settings.derived are the same as in a scored run. A check has no frontier; its top-level 'passed' ignores TTFT.
- Lesson: the judge's "passed" on a check does not cover our TTFT condition. Read vs_stock.rungs[].ttft_over every time.

## 2026-11-13: v2d stage 4 check 392431a0: STAGE 4 PASS (c16 +11.9 %, TTFT under stock)

- MEASURED (serving/m0e_v2d_20261113/stage4_check_392431a0710c44cd_20261113T221734Z.json; ran 21:24:12-21:42:06Z after about 15 h in the queue; patch sha256 2aa75013 = the scored run's and the local patch.diff, md5 11cb23e8): 220 tokens (output_mean 220, short 0, invalid 0); correctness passed (agreement 0.16, prefill top1 0.84, KL 0.055 / 0.019, 32 refs); later turns passed (0.96 / 0.97 / lead 1.00).
- TTFT at c16: first p90 85.113 s = 1.01x stock, later p90 0.327 s = 0.91x stock's 0.358 s; no ttft_over key at all (v2c's check listed ttft_later_p90 at 3.36x). Speed: 1.119x at stock's point, 13,750.6 vs 12,284.8 tok/s/GPU; per-user e2e 1.109x. GPU memory -0.1 GB vs stock; launch_settings.derived are identical to the scored run (weight 68.668 vs 69.85 GB, KV 38.615 vs 37.636 GB, 1,976,310 vs 1,889,034 tokens).
- Agrees with the scored run's c16 (1.1171) to within 0.2 %. The returned log has no [fast-moe] lines (it is cut at the first request), so the fast-layer count is UNVERIFIED; stage 3 showed 20/20 fast on one H200.
- v2d now holds all four stages on one md5 (STAGES.log). The check covers only c16; c1, c4 and c32 were measured only in the scored run.
- Schema note: when no TTFT ratio is over the limit, the rung has no ttft_over key at all (not an empty list). Treat a missing key as "none over" only after reading both ratios.

## 2026-11-13: serving headroom round (blind Opus + Sol; merge `dev/research/SERVING_HEADROOM_20261113/MERGE.md`)

- Question (Yannic): where are we below the hardware limit, and how do we get there? Analyses: `opus/HEADROOM.md` and `sol/HEADROOM.md`, sealed in `SEALS.md`. KernelLab did not answer.
- CONFIRMED: the metric counts every context token, cached ones included, so the score is per-turn wall time (DERIVED; reproduces all four rungs within 1-4 %). The frontier exponent makes c1 worth 1.33x per % of wall, c32 1.00x.
- CONFIRMED (T3 checked `patch.diff:2441-2468`): v2d runs WGS for every M on an admitted layer, in 384-token chunks, so prefill MoE re-streams all experts every 384 tokens and is about as fast as stock Marlin (first-turn TTFT 1.01x stock).
- Biggest gap: the routed MoE in the 74,160-token first-turn prefill. MEASURED on the H200 prefill board (`problems/prefill_layer/NOTES.md:95,221`): T=16,384 Marlin 11.3-11.6 ms vs exact dequant + BF16 grouped GEMM 5.1-6.6 ms. CLAIMED score effect: Opus +15-19 %, Sol +9.8 %. Both hinge on v2d's own prefill MoE time on the 297e54fd image, which is unmeasured.
- Open design choice for lever 1: a dequant-to-BF16-scratch grouped GEMM (measured fast; scratch shrinks KV; rounding differs from Marlin) vs extending WGS with large-M row reuse (same banks and rounding; speed unmeasured). Goes to Fable 5.2 if Yannic starts the round.
- Decode-side levers are each about 2 % or less (CLAIMED): router contraction, draft metadata, dense tactics, small-T MoE. Opus's L2 (token-sharded pooler/unpooler in prefill, +5.5 % CLAIMED) can only be tested on 8 GPUs.
- Patch limit is 400 KB, not 720 KB (KB §2 corrected).

## 2026-11-15: v2e probe check 8b42cf39 (stage 3 waived): c16 1.156x, first-turn TTFT 0.90x stock

- MEASURED (`serving/m0e_v2e_20261114/probe_check_8b42cf39f9df41f2_20261115T154617Z.json`, ran 15:08-15:25Z):
  - at_stock_point 1.156; tok/s/GPU 1.162x (14,354.7 vs 12,419.4); per-user e2e 1.153x;
  - TTFT first p90 0.90x (74.8 vs 83.2 s), later 0.88x;
  - agreement passed (prefill KL 0.049, top-1 0.82; v2d 0.055 / 0.84);
  - memory -0.9 GB vs stock; token capacity 1,975,006;
  - the new summary line on all 8 ranks: 60 of 60 layers fast, regroup on.
- Against v2d's check (1.119, another node): about +3.3 % at c16. Every STAGES.md stage-4 condition passes, but it misses Fable's C1 bar (1.16) by 0.004. Recorded as PROBE CHECK FAIL (C1 only); it is a probe, not a stage 4 pass.
- Routing signal for v2f (Fable v2e §8): a first-turn TTFT of 0.90x falls in the 0.85-0.92 band, i.e. skewed routing, where "decode once" for hot experts should help (+5-8 % CLAIMED).
- The judge-kept log now shows the fast-layer summary (the v2e line works). v2d's 0.60 realized c1 factor was not caused by fallbacks: 60/60 layers are fast on every rank.
- Same window: the third H200 start (v27) gave stage 2b PASS and Part B PASS, but the extension was INCOMPLETE (its stock stage hit the 240 s cap), so no microbench speed yet. Two earlier spot starts were lost to orderly guest poweroffs (cause not established; likely preemption).

## 2026-11-16: v2e H200 (v28): STAGE 3 FAIL on one planted defect; first measured regrouping speed

- MEASURED (`h200/results/m0e_20261116T090449Z/raw_results/50_v2e/`, 25.3 GPU-min, v28 job):
  - Part B PASS;
  - the extension FAILed only on N3 `ybuf_skip` at T=16,384: the planted skipped-copy defect moved the output by about 3e-4, about the loop's own distance to stock, so it was "not caught". It was caught at 8,192;
  - every real correctness rule passed: numerics vs stock N1/N2/N4/N5, graph replay B1/B2, soak K1/K2, memory M1.
- SPEED is INVALID: the H200 power-capped during timing (sm clock 1,470-1,980 MHz, sw_power_cap in about 75 % of samples). Interleaved medians at T=16,384, v2d loop vs v2e regroup:
  - uniform routing 11.59 vs 6.90 ms (1.68x);
  - real router weights on proxy activations 10.71 vs 7.02 ms (1.53x);
  - board-like skew 7.79 vs 8.56 ms (0.91x, regroup SLOWER).
- Lesson: regrouping wins unless a few experts are very hot. There, hot experts are re-decoded once per 64-row job, which is the case v2f's "decode once" targets.
- Lesson (harness): the stock Marlin JIT build takes 213 s on the H200. A timed stage must never include a first-call JIT compile. v28's warm-up stages fixed that.
- The power cap appears in standalone MoE microbenchmarks too, so timing gates need either clock-locked runs below the cap or ratio rules that tolerate a common throttle.

## 2026-11-16: v2e scored run b304bc73: PASSED, 1.1705x (v2d 1.1251x, +4.0 %)

- MEASURED (`serving/m0e_v2e_20261114/scored_run_b304bc7313624747_20261116T095651Z.json`): per load c1 1.198, c4 1.1553, c16 1.1738, c32 1.1552 (v2d 1.162 / 1.1242 / 1.1171 / 1.0978); no load excluded.
- Correctness and later-turn agreement passed at every load. Memory 0.9 GB under stock. 60 of 60 layers fast on every rank.
- The regrouped prefill MoE lifted every load. Most at c16/c32 (+5 %), where the first-turn prefill is the largest share of the wall, as the headroom round predicted. Yet even c1 rose 3 %.
- Stage status of eaeb7407: stage 1 PASS; stage 2b PASS; stage 3 FAIL as written (a no-op harness plant at 16K, class (a), not a v2e defect); probe check stage-4 conditions pass. The scored run went in with Yannic's OK, treating Part B as stage 3.
- The serving leaderboard is private until the track is over, so we can't see our rank.
- Correction (Fable stop-rule call, `serving/m0e_v2e_20261114/DECISION_fable_stoprule.md`): the planted `ybuf_skip` defect did not move the output "by about 3e-4". It moved it by nothing: the defect run's statistics equal the clean run's in 16 of 16 cases, and 3e-4 is d(G, L) itself.
- Stop-rule outcome: v2e's §7.2 stop rule fires as written and STAGE 3 FAIL stands, but its consequence ("drop v2e") is set aside by a dated erratum, because a failed harness test says nothing about the patch. Yannic re-confirmed keeping the scored run (1.1705x).
- Why regrouping loses on the skew set (Fable §4.3): a hot expert with thousands of routes becomes many 64-row jobs, and each job re-decodes the same expert's weights. The loop's 384-token chunks already give large jobs on skew, so regrouping only adds launches. v2f's "decode once" removes exactly this.
- REVISIT (Fable §5.6): a per-pass choice between loop and regrouping, by the pass's route-count distribution.
- Harness lessons: a planted defect must WRITE wrong content (e.g. zeros) and record its own effect, and "no effect" is INVALID, never a pass. Never feed identical input twice in a row into reused memory when comparing. Speed ratios from interleaved arms stay valid under a common throttle; don't gate on a clock lock.

## 2026-11-16: v2f ("decode once" for hot experts) judge check f8d6dc96: 1.163x at c16, +0.6 % over v2e: not scored

- MEASURED (`serving/m0e_v2f_20261115/probe_check_f8d6dc96fbb84f95_20261116T144925Z.json`):
  - at_stock_point 1.163 (v2e probe 1.156);
  - first-turn TTFT 0.90x (the same as v2e);
  - agreement passed (prefill KL 0.049, top-1 0.84);
  - memory -0.9 GB, token capacity 1,974,875;
  - 60/60 fast on all ranks, decode once on.
- Under the 2 % bar Fable set for a scored run, so v2f was stopped: no H200 run; v30 was cancelled before its seal.
- Why (CLAIMED, consistent with v2f's own planning data): decode once fires only for experts with at least 2,048 routes per pass. On the real router (R) and on uniform routing no expert reaches that, so on the judge's real routing v2f runs essentially as v2e. The 0.90x first-turn TTFT was not a sign of S-like skew.
- Lesson: before building a skew-specific lever, measure the real routing distribution (routes per expert per pass) on the real model, or at least estimate it with real router weights. R predicted "no hot experts" correctly here.
- Final standing: v2e's scored run of 1.1705x is our best (the leaderboard is private until the end).

## 2026-11-16: v2g (v2e + L2, token-sharded pooler/unpooler in prefill): judge check 1.235x at c16 (+6.8 % over v2e)

- MEASURED (`serving/m0e_v2g_20261116/check_dec1e8f94b8f4db1_20261116T233104Z.json`, md5 047ddc3b, the pre-fix version):
  - at_stock_point 1.235 (v2e 1.156); tok/s/GPU 1.249x;
  - first-turn TTFT 0.82x (v2e 0.90x); later turns 0.91x;
  - agreement passed (prefill KL 0.059, top-1 0.83);
  - memory -0.8 GB; token capacity 1,951,265 (-1.2 % vs v2e, still above stock);
  - prefill graph memory +0.33 GB;
  - `[row-shard]` on at 25 sizes, TP8, all ranks.
- L2 works on the real node. The 8-rank reduce-scatter / all-gather cost is clearly below the GEMM saving, in line with Opus's CLAIMED +5.5 % score, and the c16 gain is larger.
- Only r1 (b74ab508; the same numerics, plus a complete restore of PyTorch's two-field reduction policy) can be scored. Its own check is eaba435e.

## 2026-11-17: v2g-r1 scored run 711ba70c: PASSED, 1.2534x (v2e 1.1705x, +7.1 %)

- MEASURED (`serving/m0e_v2g_20261116/scored_run_711ba70c366e4e05_20261117T043638Z.json`):
  - per load c1 1.2685, c4 1.2614, c16 1.2493, c32 1.2345 (v2e 1.198 / 1.1553 / 1.1738 / 1.1552); no load excluded;
  - agreement passed at every load;
  - memory 0.9 GB under stock.
- L2 (token-sharded pooler/unpooler in prefill) lifted every load: c32 +6.9 %, c4 +9.2 %; c1 +5.9 %, with its spread at 0.085.
- This was submitted with Yannic's OK before r1's own check finished. The early check of the pre-fix md5 (1.235 at c16) predicted it well (c16 here 1.2493).
- Board history: v2c 1.0988 → v2d 1.1251 → v2e 1.1705 → v2g-r1 1.2534.

## 2026-11-18: v2i-B (Astra 6.2) scored run 618b1e31: PASSED, 1.3898x (v2g-r1 1.2534x, +10.9 %)

- **The patch:** `serving/m0e_v2i_20261118/B/patch.diff`, md5 8f971337, 217,693 B. It is v2g-r1, plus A (a tiled route planner on the GPU), plus B:
  - expert counts stay on the device, so there is no D2H sync per MoE call;
  - a fixed-grid gather and two grouped NVFP4 projections (gate/up, then down) replace about 46 cooperative WGS launches for prefill calls of at least 8,192 tokens;
  - private per-CTA FP32 partials are folded in A's order, so the output is bit-identical to A.
- **MEASURED on one H200, real layer-59 weights** (`h200/results/m0eb2_20261118_measure/decision.json`): the full MoE call is 1.30-1.36x faster than A at 8K and 16K tokens (real router 1.301 / 1.325); 72 of 72 comparisons bit-equal; 2,000-replay soak clean; transient memory +237 MB.
- **MEASURED on the judge** (`B/scored_run_618b1e31014e4d87_20261118T084836Z.json`):
  - per load: c1 1.393, c4 1.3999, c16 1.4027, c32 1.3639;
  - first-turn TTFT p90 at c1: 7.66 → 6.52 s;
  - agreement passed (prefill KL 0.048), memory -1.1 GB, token capacity 2.10 M.
- **The judge gain beats the one-layer microbenchmark.** The c1 first turn saved about 1.1 s, about 4 ms per large MoE call; the microbenchmark predicts about 1.7 ms. CLAIMED cause: without the per-call count sync, the CPU enqueues ahead, so the ~0.94 ms host-submission gaps per call seen in the v28 trace disappear. Lesson: **host syncs inside the prefill forward cost much more than their bytes.**
- **Process:** Astra 6.2 built A, B and C in about 9 hours. Stage 4 was waived by Yannic, with an H200 real-weight batch standing in for stage 3, and reviews by Opus and Sol. Scored runs came back in about 1 h; checks take 8-21 h.

## 2026-11-19: v2i-E (Astra 6.2) scored run 667b18cb: PASSED, 1.4013x (B 1.3898x, +0.8 %)

- **The patch:** `serving/m0e_v2i_20261118/E/patch.diff`, md5 01647ff4. It is B plus sequence parallelism for prefill EXTEND passes of at least 4,096 rows:
  - each TP rank keeps the FP32 residual only for its own token rows;
  - attention gathers its BF16 input, runs in full, and reduce-scatters its output instead of all-reducing it;
  - the norms run on owned rows that already hold the full sum (O1/N2 hold);
  - the FFN rows are gathered for B's router.
- **MEASURED on the judge:**
  - per load: c1 1.38, c4 1.4098, c16 1.4223, c32 1.3935;
  - the gain is at c16 (+1.4 %) and c32 (+2.2 %), the prefill-heavy loads;
  - c1 dropped 0.9 %, most likely decode noise (acceptance 3.9 vs 4.1), while its first-turn TTFT improved from 6.52 to 6.28 s;
  - agreement passed (prefill KL 0.052), memory -0.9 GB.
- **Process:** Yannic waived the soak. E adds no kernels, only stream-ordered NCCL collectives in a new order, which a 1-GPU soak can't test. Reviews by Opus and Sol came back CLEAR.
- **The 8×H200 six-layer profile** (`E/box6c`, `E/box6d`) never ran: both single starts failed with NotEnoughResources (spot capacity). The compute cost was at most about $3, likely about $0. Lessons:
  - **spot capacity for 8×H200 in eu-north1 can vanish between the capacity check and the Start;**
  - the persistent PC fuse, a campaign start marker and full deletion all worked.

## 2026-11-20: v2i-G (final) scored run 50d1df87: PASSED, 1.4421x (E 1.4013x, +2.9 %)

- **The patch:** `serving/m0e_v2i_20261118/G/patch.diff`, md5 e1b9dd25. It is E, plus D's host-side scheduler and DFLASH changes, plus F's pre-expert RMSNorm on owned pooled rows, plus G's router exchange:
  - each rank copies its own rows into a zero-filled [T, H] buffer and runs the unchanged full-M router GEMM, so it is bit-exact;
  - it then gathers only its own FP32 logit rows, 14 MiB per rank at 16K instead of 224 MiB of BF16 rows.
- **MEASURED on the judge:**
  - per load: c1 1.3984, c4 1.4641, c16 1.4644, c32 1.4425;
  - agreement passed at every load; memory -1.0 GB.
  - The CLAIMED +2.58 % was met: +2.9 %.
- **Checks that validated the shared bytes beforehand:** A (planner) 1.258 at c16; D (host-side) equal to B; F (norm move plus D) equal to E. All passed agreement.
- **Final serving-track history:** v2c 1.0988 → v2d 1.1251 → v2e 1.1705 → v2g-r1 1.2534 → B 1.3898 → E 1.4013 → **G 1.4421**.
- **Lessons:**
  - **communication bytes and host syncs inside prefill were worth far more than their kernel-time share:** B's count sync removal and G's logit exchange;
  - spot 8×H200 capacity is unreliable for profiling;
  - prefill-graph memory (15.8 GB) costs KV at c32: the chunk-8192 check gave +2.6 % at c32 alone. Next lever: fewer captured prefill buckets without smaller chunks.
