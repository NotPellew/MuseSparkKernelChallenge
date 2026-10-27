# Agent Context Snapshot: Claude Opus (`opus_attention`)

Context snapshot for the Claude Opus attention decode lane across Rounds 3 through 12, culminating in the 2.1942× board row.

---

## 1. Goal
Maximize speedup on `muse_attention_decode` across all 12 evaluation shapes (sliding window and full attention decode/verify across batches 1, 16, 32) on NVIDIA H200 SXM, beating SGLang's FlashAttention-3 baseline through custom SM90 WGMMA and TMA warp-specialized kernels.

---

## 2. What Was Done
- **Round 3–4**: Designed compact sliding kernel `SL` (v1/v2) with grid-dependency controls and initial SM90 WGMMA full verify kernel `WV`.
- **Round 8–9**: Architected `WV9`—a warp-specialized asynchronous TMA engine separating dedicated TMA load warps from WGMMA math warps.
- **Round 10–11**: Reduced SASS instruction footprints across softmax reductions (6944/6656/4864 instructions) and eliminated register spills.
- **Round 12**: Attacked the small-shape time budget:
  - Implemented push-b1 merge at sliding/full d1 (sd1 ×1.056, fd1 ×1.024).
  - Designed `PIPE` per-tile `cp.async` mbarriers for full decode B1 (17.90 → 17.03 µs).
  - Developed `PW` (PDL pre-kernel into WV9), achieving ×1.062 on full v1.
  - Squeezed `SW` (swap-AB decode tile) inner loops from 371 to 252 SASS instructions.
- Delivered `cand_r12_frozen_c.py` (MD5 `c7ad99607c04789f5803cfa6b0616158`), which became the official board row (2.1942×, job `3d9daafa0ba446ba`).

---

## 3. Decisions & Why
- **Adopted Push-B1 Merge**: Allowed producer CTAs to push results directly into L2/smem buffers, bypassing serialized global memory synchronizations (`problems/attention_decode/NOTES.md:528`).
- **Adopted PIPE on Full d1**: Enabled double-buffered asynchronous pipelines using SM90 mbarriers for single-batch full attention, dropping latency by 0.87 µs (`problems/attention_decode/NOTES.md:574`).
- **Deferred NOFC (Fence Removal) Pending Better Evidence**: Retained `fence_async_smem` conservatively. Astra found the formal removal question AMBIGUOUS and explicitly no demonstrated race; diagnostics had measured a small win, so this is not a proven dead end (`dev/research/ASTRA_wv9_fence.md:5-7`). [audit 10-27: was "Astra proved removal is racy"; source `dev/research/ASTRA_wv9_fence.md:5-7` / `problems/attention_decode/NOTES.md:875-891`]
- **Rejected PW on Sliding Verify**: Kept pre-kernel separate on `sv16`/`sv32` because the blocked pre-kernel was 12% slower in H200 lab tests (`problems/attention_decode/NOTES.md:370-374`). [audit 10-27: was "source NOTES:179"; source `problems/attention_decode/NOTES.md:370-374`]

---

## 4. Dead Ends
- **1-D Bulk TMA Row Loads (`cp.async.bulk`)**: Benchmarked at 2.1× slower on H200 (`r7` lab `4bb66d03`); DRAM gather granularity bound.
- **Packed `ex2.approx.f16x2`**: Compiler decomposed to 2× `MUFU.EX2.F16` + `PRMT`, yielding zero speedup.
- **No-Max FP16 Softmax**: Logits bounded at 43.8 caused numerical overflow beyond 65,504.
- **Warp-Per-Row Split Counts < 33**: Caused 0.69×–0.83× slowdown due to merge overhead.

---

## 5. Final Numbers & Evidence
- **Lane Board Submission (Later Superseded by F-d)**: Scored run `3d9daafa0ba446ba` = **2.1942×** speedup (`score_us`: 1716.47 µs, CI [2.161, 2.227]). Active robust F-d later scored 2.2469× as `fe834b0689e44541`. [audit 10-27: was "Board Submission" without current successor; source job fe834b0689e44541 / live leaderboard]
- **Paired Judge Lab (R12-9 `aab4f7013cd44245`)**: Evaluated against F-b12 routes on a single node: all 7 changed shapes were faster with CIs > 1.00 (`sd1` 1.030, `fd1` 1.013, `sd16` 1.019, `sd32` 1.062, `fv1` 1.056, `sv16` 1.074, `sv32` 1.039), estimated score **×1.0153**.
- **Prior Scored Run (`c33f3be0d3f74437`)**: 2.1836× speedup (1724.82 µs).

---

## 6. Decisive Handoff Passages (Verbatim)

From `problems/attention_decode/NOTES.md:44-63`:
> "## HANDOFF (round-12 agent, end of session 2026-10-27 ~19:00 UTC)
> 
> **Board:** `cand_r12_frozen_b.py`, 2.184x (c33f3be0).
> 
> **Best frozen: `cand_r12_frozen_c.py` (F-c12, md5 c7ad9960).**
> - Exact check bd62bb2d: 2.157x (a slow-node draw).
> - Judge paired lab R12-9 aab4f701, against F-b12's routes on ONE node: all 7 changed shapes are faster, with CIs above 1.00 (sd1 1.030, fd1 1.013, sd16 1.019, sd32 1.062, fv1 1.056, sv16 1.074, sv32 1.039). The controls came in at 1.00 and the score estimate is **x1.0153**. The lab file's own score was 2.180x.
> - Real sm_90a gate passed (0071) and the local gate passed.
> - **Submit status:** not submitted. The Kimi and Grok reviews are running; the coordinator handles the swap question with Yannic. No trim is needed.
> 
> **Decode port:** problems/decode_layer/o15/make_o12_att.py.
> - The decode lab 1aeb0cf4 adopted **t32s, t256s**. They go to the integrator as `--freeze --adopt t32s,t256s`, about +0.13 % decode.
> - Rejected: t1f and t16s (faster standalone, not faster in the layer) and t1s (SL2 is not faster than the r3 SL fork).
> 
> **Open items:**
> 1. The cheap-model work items W1 (full v16 / v32 role budget), W2 (sliding v1 chain) and W3 (decode t1f / t16s in-layer diagnosis). They are in the section below, each self-contained.
> 2. The F-c12 reviews, then Yannic's decision.
> 3. H200 agenda items 7-8 (full d1 sweep with SW + PIPE; fv1 merge_tw). These are low value.
> 4. Real sm_90a sanitizers of the decode SL2 port. The VM is stopped; the same transforms passed them in attention job 0071."

---

## 7. Open Next Steps & Resume Protocol
1. **Execute W1 Step 1**: Run `bash h200/remote_dev.sh queue okc-h200 --timeout 1200 --label att-w1-prof -- python3 problems/attention_decode/r13/w1/cand_w1_lab.py` to fill the role budget table in `problems/attention_decode/NOTES.md:140`.
2. **Do Not Rerun the W2 Page-Table Hoist**: Check `b9674da031cd44ee` already measured it slower on every shape (sv1 ×1.0773, sv2 ×1.0813, sv1p64 ×1.0766, sv1kv ×1.1047). Only a materially different drain/merge design remains open (`problems/attention_decode/NOTES.md:278-299`). [audit 10-27: was "benchmark cand_w2_lab.py"; source `problems/attention_decode/NOTES.md:288-299`]
3. **Diagnose W3 In-Layer Gap**: Analyze why standalone wins at `t1f` / `t16s` regressed inside `decode_layer`.
