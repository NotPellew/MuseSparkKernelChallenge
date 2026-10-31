# LUT floor, cutting the 18.1 dequant path, SGLang alternatives (Grok Bot, 2026-10-30 ~22:40 CET)

Files: `idea3b_lut_tight.cu` (variants + exactness test), `idea3b.sass` (cuobjdump, sm_90a, nvcc 13.4). Counter: `../moe_math_2026-10-30/sass_loops.py`. Nothing built into a candidate, no box, no okc, no git.

## Q1a: can the scale table (LUT) go below 18.1 instr/word? No.

Static SASS per 32-bit word (8 weights), same harness as idea3 (loop body / 64 words, includes ~1.8/word harness overhead: IADD3, LDG, VIADD):

| variant | instr/word | notes |
|---|---|---|
| cur (board DQ7 + PRMT/IMAD scale + 4 HMUL2) | 18.8 | LOP3 5.5, IMAD 4.5, HMUL2 4, SHF 2, PRMT 1 |
| curK (board, K-permuted so one scale pair serves 4 words) | 17.3 | scale build 2 -> 0.5 /word |
| lut (idea3, table rebuilt per word) | 61.8 | LOP3 20.5, PRMT 19, IMAD 9.5, HMUL2 4 + HFMA2 4, SHF 3 |
| lutK (tables built once per 4 words, K-permuted) | 46.8 | table cost amortized, lookups dominate |
| lutK0 (lower bound: free selectors, would need 8 bits/weight = illegal storage) | 43.6 | |

Exactness: the table entries (HMUL2 of the 8 e2m1 patterns by the scale, sign OR-ed in) are bit-identical to the board product for all 119 legal scale bytes x 16 codes, including -0 (`exact` kernel, 0/1904 mismatches, run on the local 5070 Ti via dev/gpurun). So the LUT is lossless, just slow.

Why it cannot win (floor argument):
- In the mma/wgmma A fragment a lane holds only 4 weights per row per k16 step = 2 output regs per scale. A scaled table costs >= 4 HMUL2 + 4 PRMT to build; spread over 2 regs that is >= 4 instr/reg before any lookup.
- A lookup needs >= 2 PRMT + 1 merge LOP3 per output reg (a PRMT pool is 8 bytes; 8 bf16 entries are 16 bytes), plus selector prep and a sign LOP3: ~6-7/reg = 24-28/word for lookups alone. The board path does decode + scale in ~3.75/reg (15/word).
- Even with K permutation (16 weights per scale per lane) lookups alone stay >= 3/reg = 12/word + selector prep (>= 1/reg) = >= 16/word, above the board's 15 core instructions.
- Post-MMA scaling (accumulate each k16 step separately, then FFMA by scale): >= 4*NT FFMA per word and it breaks wgmma accumulation chaining. Dead.
- Folding the scale into x is impossible: scales vary per weight row.
- Blackwell's `cvt.e2m1x2` does not exist on sm_90.
Verdict: dead, now with a floor proof, not only a measurement.

## Q1b: can the board's 18.1 path be cut?

Real kernel (c1b_wgs.sass, moe_fused<true> stage loop): 324 instr per 16 words = 20.3/word including HGMMA/fences/uniform ops.
Per word: LOP3 5.0, HMUL2 4.0, IMAD 3.3, SHF 2.1, PRMT 1.0, HGMMA + WARPGROUP 2.0, LDS 0.5, uniform ops 1.6, misc 0.8.
Dequant core = 15.0/word: decode 9 (5 LOP3, 2 IMAD.SHL, 2 SHF), scale build 2 (PRMT + IMAD), 4 HMUL2.

Theoretical floor with legal storage (4 bits/weight, E4M3 scale per 16):
- HMUL2: 4/word, mandatory (one per output bf16x2; nothing cheaper applies a non-power-of-2 scale).
- Decode: >= 8/word. 7 would need the bf16 field mask {sign, 2 exp bits, 1 mantissa bit} to tile the word by 4 rotations; exhaustive search: no tiling exists. Whether 8 is reachable is unbuilt; the earlier T3/KernelLab recount found ~0.5 recoverable.
- Scale build: 0.5/word only with K permutation (needs x permuted the same way; wgmma reads x from smem by descriptor, so x would need a permute pass or a permuting producer).
- Floor ~12.5-13 core vs 15 now: at most ~2.5 instr/word, ~12% of the loop.

Time (upper bounds, assuming the loop is issue-bound, which only holds from batch ~32 up):
- bs 1-16: ~0 µs (not ALU-bound; time goes to smem reads and handoffs, per the earlier MoE math answer).
- bs 32-128: <= ~1-2 µs.
- bs 256: <= ~1.2-1.5 µs of the ~10 µs unpack.
- The K-permute part (~1.5 of the 2.5) also costs an x permutation, so net is likely <= 0.5 µs at bs 256 and negative at small batch. The decode 9->8 part (<= 1/word, ~0.5 realistic) is worth <= ~0.3-0.6 µs at bs 256.
Verdict: not worth building before Nov 4; matches the closed MoE-math plan.

Rule-boundary note (Yannic asked to hear about bigger wins outside the rules): FP8 weights x FP8 activations wgmma would drop the HMUL2 and halve decode, but needs FP8 activations (rule: activations stay BF16). Power-of-two scales (E8M0) would let the scale fold into an integer exponent add, but that rounds the E4M3 scales and is lossy beyond prepare's lossless rule. Neither is legal; no in-rules trick recovers them.

## Q2: SGLang version and alternatives

Our version: `serving/sglang` at `a55ab7d5` (2026-10-15 10:44 PDT, "Support Muse Spark Open"), the commit the judge image `lmsysorg/sglang:dev-muse-spark-open` (sha256:8cfc5a72...) serves. Image libs: flashinfer 0.7.0.post1, sgl_kernel 0.4.9, deep_gemm 0.2.1.post1+muse. Upstream since: v0.5.22 (2026-10-19) plus ~1200 commits on main. Muse work moved into split PRs #44664-#44668 and follow-ups.
Patch rules limit us to files under python/sglang/ (.py/.cu/.cuh/.h/.cpp/.json): newer sgl-kernel/flashinfer wheels cannot be pulled in; only source that can be vendored as a JIT kernel or Python.

Judge path on H200 (RULES.md flags): TP8/EP8, modelopt_fp4, Marlin W4A16 MoE, FA3 over FP8 KV, DFLASH 8 draft tokens, graphs up to bs 32.

Ranked top 5:
1. **Router GEMM.** In our version, unused: `kernels/ops/muse_spark_v12/router_gemm.py` skinny fp32 kernel (T <= 8; only its MAX_TOKENS constant is imported). Newer: #45508 "Run the one-token router GEMV on CuTe DSL" (KDA team, merged per the roadmap issue #44678). Stock T<=8 path is fp32 F.linear (cuBLAS TF32, ~22 µs/call) vs ~6.8 µs for the skinny kernel (its own B300 comment), per MoE layer per step. Legal (precision fp32 >= stock). Cost: low (in-tree) to medium (port the CuTe DSL kernel; CUTLASS DSL 4.8.0 is in the image). Already approved by Yannic; T3 is wiring it.
2. **Fused all-reduce + norm / MoE finalize + all-reduce.** Newer only, open PRs: #47174 "muse-spark-open: Fuse all-reduce + Norm" (2026-10-29), #46724 "Fuse MoE finalize with the 2shot_push all-reduce" (2026-10-27), #46622 "fused RMSNorm for FP32 residuals" (2026-10-26). Our checkout has CustomAllReduceV2 (push/multicast) but these fusions are not in it. Relevance: unknown but possibly large. Our serving rehearsal was single-GPU, so TP8 all-reduce time was never measured (RECON had o-proj + all-reduce at 3-4 % in a different setup). Hopper support of each PR unverified (GitHub pages timed out). Legal if the reduction order keeps tokens identical to stock (the 220-token match rule is the risk). Cost: medium. First step: measure all-reduce share on the 8-GPU run before porting.
3. **Small-M BF16 dense GEMMs (warp split-K + PDL).** Newer: the LMSYS Muse blog (2026-10-15) lists "tune BF16 projection dispatch / warp split-K" and "PDL trigger after last input load". Dense projections are a large share at c=1. The upstream PR numbers were not verified this run. Check which of these the Muse path already uses on SM90 before porting. Legal. Cost: low-medium.
4. **DFlash verify path.** In our version: Helion spec-verify megakernels (`muse_spark_v12/helion_megakernels`, #44668); whether they run on H200 is unverified. Newer: #46739 compact CUDA graph buckets for dflash (closed draft). Not usable: `--speculative-use-block-verification` (newer, and flags are fixed; under greedy it accepts the same tokens). Legal (drafter weights unchanged). Cost: low to check, medium to port.
5. **MoE backend alternatives.** Newer: FlashInfer SM90 cutlass mixed-input MoE (#24816, `flashinfer_mxfp4`). It is MXFP4-only (E8M0 group-32 scales, not our NVFP4 E4M3 group-16) and 12-15 % slower than Marlin at M <= 64. Not usable. Our own c1b kernel port stays the MoE lever.
Skipped: two-batch overlap (needs DeepEP-style EP and larger batches), FA3 alternatives (trtllm_mha/FA4 are SM100), FlashInfer 0.7.2.post1 bump (#46926; image deps are fixed), MegaMoE / prefill SP (SM100 only per the cookbook).

Housekeeping: dev/gpurun printed "Permission denied" removing stale torch-extension locks under /tmp owned by another user; harmless, test ran.
