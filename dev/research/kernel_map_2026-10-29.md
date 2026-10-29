# Muse Spark kernel map (decode_layer + muse_moe_w4a16), 2026-10-29

Written for Yannic: plain math per kernel, where its output goes, what it costs at the roof, and where work could move.
Read-only analysis. No GPU, okc or git use. Every number is either cited (file:line or profile id) or derived in the
open (bytes/4.8 TB/s, FLOPs/989 TFLOP/s). **MEASURED** = from a repo file. **DERIVED** = arithmetic shown here.
**ESTIMATED** = my judgement, not measured.

Sources
- Decode code: `problems/decode_layer/gemm_largeT/cand_gld_hw2.py` (md5 408fee1e…, 15679 lines), the decode freeze candidate.
- Decode measurements: `problems/decode_layer/gemm_largeT/profiles/cand_gld_h.95fec00015464680.json` (okc run 95fec000…, 2.096×).
  **Caveat:** that profile is `cand_gld_h` (built on np2b). gld_hw2 is the same diff regenerated on np2w
  (`mailbox/done/20261028-2119_gld_hw_ready.md`, `…2150_gld_hw2_confirm.md`). Device code may differ slightly, so
  per-kernel µs for gld_hw2 are **pending timeline**. The gld_h numbers below are the closest measurement in the repo.
- Reference math: `problems/decode_layer/reference.py` (`ref_front` 447, `ref_back` 462, `speed_of_light_ns` 681).
- MoE candidate: `problems/moe_w4a16/rebase/cand_vj_hard5.py` (md5 b5569bc7…; `prepare` 4415, `kernel_fn` 4482),
  judge profile 5c409ff9 (2.3197×).
- Prior results cited: ROOFLINE_moe_attn_2026-10-28.md, EXPLAIN_pooler_fold.md, GROKBOT_answer_2026-10-28l.md,
  mailbox/done/20261028-2105_np2rr_v1_result.md, mailbox/done/20261028-2121_b1px3_nogo.md,
  VERIFY_bundling_grok_2026-10-27.md (M10), mailbox/to_kernellab/20261029-0344_moe_push_plan.md.

## 0. Constants and the one-line model

| symbol | value | source |
|---|---|---|
| HIDDEN | 8192 | reference.py |
| HQ, HKV, HEAD_DIM | 16, 2, 64 → Q_SIZE 1024, KV_SIZE 128 | reference.py:32 |
| QKV_SIZE | 2·1024 + 2·128 = **2304** (q, k, v, gate) | reference.py:33. The 28l note's "3328" is wrong. |
| D_EXPERT | 4096 (pooler output, expert width) | reference.py |
| experts | 256 total, 32 local (this GPU), top-8 | reference.py |
| SLIDING_WINDOW / ctx | 2048 / 80000 | TASK.md:39-50 |
| UNPOOL_SLICE | 1024 rows when T ≤ 8 (SLICED_MAX_TOKENS) | reference.py:57-58 |
| eps | RMS 1e-5; post-norms 1e-8 | reference.py:38, 24 |
| roof | 4.8 TB/s HBM, 989 TFLOP/s BF16 dense | task brief |
| shapes | weights 46 (sliding) / 16 (full) per load; score = geomean over 6 loads | TASK.md:37-52 |

Weight storage, from `bfp_COMPRESS` (gld_hw2:11238) and `bfp_prepare` (12110):
- At T ≤ 32 (BFP_MAX_T, :12713), qkv, o, pooler and unpooler are stored as **lossless 12-bit**: an 8×64 tile is 512 B of low bytes plus 256 B of 4-bit codes = **1.5 B/value**, with escapes ≤ n·k/200.
- Router: FP32 run as BF16 hi + lo, so **4 B/value**.
- Experts: NVFP4, 0.5 B/value + 1/16 B of E4M3 scale per value (0.5625 B/value), so **28.31 MB per touched expert** (3·4096·4096 values).
- At T ≥ 33 the dense layers go through cuBLAS / v18 on plain BF16 (2 B/value).

Gate coefficients (reference.py `residual_coefficients`): β = sigmoid(g/0.3) and α = sqrt(max(sigmoid(−g/0.3)·(1+β), 1e-3)). Both are per channel [8192], computed from a weight, so they are constants for the whole run.

**The whole layer in maths** (reference.py 447-477). x is the bf16 attention input, s the fp32 stream, ρ(v) = sqrt(mean(v²)+eps).

```
qkv   = x · Wqkvᵀ                                      [T,2304]
q,k   = rms_head(q), rms_head(k); RoPE; k,v → FP8 cache
o_in  = rms_head(softmax(q·Kᵀ·sm)·V) ⊙ sigmoid(gate)    [T,1024]
a     = o_in · Woᵀ                                     [T,8192]
s1    = α1⊙s + β1⊙(a/ρ₈(a))                            fp32 [T,8192]
h     = s1/ρ₅(s1) ⊙ (1+w_preffn)                       [T,8192]
logit = h · Rᵀ (fp32 router) ; sc = sigmoid(0.17678·logit)  [T,256]
ids   = top8(sc + bias) ; wts = sc[ids]/Σ sc[ids]
p     = h · Pᵀ ; xm = p/ρ₅(p) ⊙ (1+w_preexp)            [T,4096]
y_s   = (SiLU(xm·W1ᵀ) ⊙ (xm·W3ᵀ)) · W2ᵀ   per (token, local expert) pair
m     = Σ_s wts_s · (y_s⊙(1+w_post))/ρ₈(y_s⊙(1+w_post))   [T,4096]
f     = (m · Uᵀ) ⊙ (1+w_postffn)       (only the first 1024 cols at T ≤ 8)
s2    = α2⊙s1 + β2⊙(f/ρ₈(f))                           fp32 out
hid   = s2/ρ₅(s2) ⊙ (1+w_next)                         bf16 out
```

Five of the eight norms are over a **GEMV's input**: q/k/head norms, ρ(s1) before the pooler and router, and ρ(p) before the experts. Three are over a **GEMV's output**: ρ(a), ρ(y_s) and ρ(f). This split drives every fusion question below:
- An input norm can be deferred by linearity. W·(v/ρ) = (W·v)/ρ, so the scalar 1/ρ moves to the epilogue, and ρ's sum of squares can be accumulated while the K dimension streams. The split-K reduction already combines the partial sums.
- An output norm needs every N-tile of the producer to finish. That is a grid-wide reduction, so it costs either a launch boundary or a barrier, and the b1px measurements show the barrier is not cheaper.

## 0b. Glossary

Every symbol on this map, in data-flow order, then operators, constants, loads, kernels and performance terms. Line numbers: `reference.py` = problems/decode_layer/reference.py; `gld_hw2` = problems/decode_layer/gemm_largeT/cand_gld_hw2.py. Items marked ASSUMED, inferred or not determined are uncertain.

| Symbol | Meaning | Shape / dtype | Produced by / defined at |
|---|---|---|---|
| T | Tokens in this step = batch × q_len (B × L). Every activation has T rows. T=1/16/32 at decode, 8/128/256 at verify. | integer | TASK.md:31; config['tokens'] |
| s (stream) | Residual stream entering the layer. Carried in full precision; the layer adds two branches to it. | [T,8192] fp32 | input data['stream'] (reference.py:291) |
| x (attn_input) | Attention input: s RMS-normalized (ε 1e-5), no learned weight, in bf16. Feeds K1. | [T,8192] bf16 | input; reference.py:293 = _rms(stream) |
| Wqkv (qkv_gate) | Fused q/k/v/gate projection weight. Stored 12-bit lossless at T≤32, plain bf16 above. | [2304,8192] bf16 (1.5 B/value stored) | reference.py:107; 2304 = 1024+128+128+1024 |
| qkv | x·Wqkvᵀ, split along columns into q \| k \| v \| gate. | [T,2304] bf16 (fp32 in the reference) | K1 (sk2 qkv / torch.mm); reference.py:361-362 |
| q | Queries: 16 heads × 64. RMS-normed per head (ε 1e-5), RoPE on sliding layers, × qk_scale_factor 5.473; may be rounded to FP8. | [T,16,64] bf16 or FP8 | inside K2; reference.py:364-372 |
| k | New keys: 2 heads × 64, RMS-normed per head, RoPE on sliding layers, stored to the FP8 cache. A returned output. | [T,2,64] → FP8 E4M3 | inside K2; reference.py:365, 374 |
| v | New values: 2 heads × 64, no norm, stored to the FP8 cache. A returned output. | [T,2,64] → FP8 E4M3 | inside K2; reference.py:375 |
| gate | Output gate of attention: o_in = rms(attn_out) ⊙ σ(gate). Not the residual gate g. | [T,1024] bf16 | part of qkv; reference.py:362, 409 |
| o_in | Gated attention output: per-head RMS (ε 1e-5) of softmax·V, times σ(gate). Input of the o projection. | [T,1024] bf16 | K2 attn_kernel; reference.py:409 |
| Wo (o) | Attention output projection weight. | [8192,1024] bf16 (12-bit stored at T≤32) | reference.py:105 |
| a | Attention branch: o_in·Woᵀ. Gets an output norm ρ8 before it joins the stream. | [T,8192] bf16 (T≤32) / fp32 (T>32) | K3 (sk2 o / torch.mm); reference.py:451 |
| g (gate weights) | Learned residual-gate vector, one per boundary (attn_residual_gate, ffn_residual_gate). Turned into α, β per channel. | [8192] bf16 | reference.py:109, 123 |
| α1, β1 / α2, β2 | Norm-preserving residual mix per channel: w = g/0.3, β = σ(w), α = √max(σ(−w)·(1+β), 1e-3). new = α⊙old + β⊙branch. Index 1 = attention boundary, 2 = FFN boundary. | [8192] fp32, computed at use | residual_coefficients reference.py:339-344; _gate_ab gld_hw2:13197 |
| s1 | Stream after the attention branch: α1⊙s + β1⊙a/ρ8(a). | [T,8192] fp32 | K4 _boundary1; reference.py:453 |
| w_preffn (pre_ffn_norm) | RMSNorm weight before the FFN; used as (1+w). | [8192] bf16 | reference.py:110 |
| h | FFN input: s1/ρ5(s1) ⊙ (1+w_preffn). Kernels round it to bf16; the reference keeps fp32. | [T,8192] bf16 (fp32 ref) | K4 _boundary1; reference.py:454 |
| P (pooler) | Pooler weight: shrinks 8192 → 4096 (the MoE width). | [4096,8192] bf16 (12-bit stored at T≤32) | reference.py:112 |
| p | Pooled FFN input h·Pᵀ, before its norm. | [T,4096] bf16 (T≤32) / fp32 inside the [T,4608] concat (T>32) | K5; reference.py:464 |
| R (router) | Router weight, FP32 in the checkpoint. Kernels run it as hi + lo bf16 halves (allowed). | [256,8192] fp32 | reference.py:140-148 |
| hi / lo | hi = bf16(R), lo = bf16(R − hi). h·Rᵀ ≈ h·hiᵀ + h·loᵀ with fp32 accumulation. 4 B per weight in total. | 2 × [256,8192] bf16 | prepare(); gld_hw2:9259-9261 |
| logit | Router logits h·Rᵀ (fp64 in the reference). | [T,256] fp32 | K5 (sk2f / sk2 router / concat GEMM); reference.py:422 |
| 0.17678 (ROUTER_MULTIPLIER) | Scale on logits before the sigmoid: 1/√32 = 0.1767766953. | scalar | reference.py:51 |
| sc | Unbiased router score σ(0.17678·logit). Gives the mixing weights. | [T,256] fp32 | K6 (_route_split / _route); reference.py:423; gld_hw2:13247 |
| bias (router_bias) | Per-expert bias added only for choosing experts: sel = sc + bias. Not used for weights. | [256] fp32 | reference.py:147, 424 |
| top8 | Pick the 8 experts with the largest sc + bias per token (8 rounds of argmax in the kernel). | op | K6; route() reference.py:419-424 |
| ids | Chosen global expert ids, 0..255. A returned output (checked with tolerances). | [T,8] int32 | K6; route() reference.py:419-424 |
| local_start | First of this GPU's 32 experts; the judge sets it to the 32-block the routing uses most. | [1] int32 | reference.py:481-486 |
| lids | Local expert index (ids − local_start) mod 256 if < 32, else −1 (another GPU's expert, skipped). | [T,8] int32 | K6; gld_hw2:13261; reference.py:466 |
| wts | Mixing weights: the 8 chosen sc renormalized, sc/(Σsc + 1e-15). ROUTE_SCALE = 1. | [T,8] fp32 | K6; reference.py:462-463 |
| w_preexp (pre_expert_norm) | RMSNorm weight before the experts; used as (1+w). | [4096] bf16 | reference.py:113 |
| xm | Expert input: p/ρ5(p) ⊙ (1+w_preexp), bf16, stored as fp16 bits in the MoE kernel's fragment order. | [T,4096] bf16 | K6; reference.py:465; gld_hw2:13273-13279 |
| W1, W3 (w13) | Expert up projections, stored together: first 4096 rows W1 (gate), last 4096 W3 (up). NVFP4. | [32, 8192, 4096] NVFP4 (18.87 MB per expert) | reference.py:100, 440-441 |
| SiLU | SiLU(z) = z·σ(z). Expert activation: SiLU(xm·W1ᵀ) ⊙ (xm·W3ᵀ) (SwiGLU). | op | reference.py:441 |
| W2 | Expert down projection. | [32, 4096, 4096] NVFP4 (9.44 MB per expert) | reference.py:101, 442 |
| y | Raw expert output: (SiLU(xW1ᵀ)⊙xW3ᵀ)·W2ᵀ, one per (token, chosen local expert). | [pairs,4096] fp32 | K7 moe_fused; reference.py:442 |
| y_s / ŷ | Scaled expert output y ⊙ (1+w_post), before its norm. The page writes ŷ for it. ASSUMED: y_s in your op-sequence means the same thing (I did not see that sequence's text). | [pairs,4096] fp32 | K7; reference.py:429 |
| w_post (post_expert_norm) | Norm weight after each expert; used as (1+w), then RMS with ε 1e-8. | [4096] bf16 | reference.py:120, 427-430 |
| m | MoE output: Σ over the token's local experts of wts·ŷ/ρ8(ŷ). Other GPUs' experts arrive in an all-reduce (identity here). | [T,4096] fp32 ref; fed to the unpooler as bf16 (inferred) | K7 moe_fused; reference.py:443, 467 |
| U (unpooler) | Unpooler weight: 4096 → 8192. At T≤8 only rows 0..1023 are computed (UNPOOL_SLICE). | [8192,4096] bf16 (12-bit stored at T≤32) | reference.py:121, 468-472 |
| f | FFN branch: m·Uᵀ (zeros outside the slice at T≤8), then ⊙(1+w_postffn). | [T,8192] fp32 | K8 unpooler (+ the (1+w) inside K9); reference.py:470-473 |
| w_postffn (post_ffn_norm) | Weight applied to f as (1+w) before f's ρ8 norm. | [8192] bf16 | reference.py:122, 473 |
| s2 | Stream after the FFN branch: α2⊙s1 + β2⊙f/ρ8(f). A returned output. | [T,8192] fp32 | K9 _boundary2; reference.py:475 |
| w_next (next_pre_attn_norm) | Next layer's pre-attention norm weight; used as (1+w). | [8192] bf16 | reference.py:124, 476 |
| hid | Next layer's attention input: s2/ρ5(s2) ⊙ (1+w_next). A returned output. | [T,8192] bf16 | K9 _boundary2; reference.py:476 |
| ρ(v), ρ5, ρ8 | RMS of a row: ρ(v) = √(mean(v²) + ε). ρ5 uses ε = 1e-5 (RMS_EPS: input norms of q, k, attention out, h, p, hid). ρ8 uses ε = 1e-8 (POST_NORM_EPS: output norms of a, ŷ, f). Normalizing = v/ρ(v). | scalar per row | reference.py:38-39, 189-191 |
| eps (ε) | The small constant inside ρ so it never divides by 0. 1e-5 or 1e-8 as above. Other epsilons: 1e-15 for wts, 1e-3 clamp in α. | scalar | reference.py:38-39, 53, 55 |
| input norm vs output norm | An input norm normalizes what goes into a matmul (x/ρ then ·W). By linearity it can be applied after the matmul: (x·W)/ρ, so it can move later into a consumer. An output norm normalizes what comes out (y/ρ(y)); it needs the whole row of y first, which forces a wait across the whole grid. | concept | this map, §5 |
| RoPE | Rotary position encoding: rotates pairs (2i, 2i+1) of q and k by angle pos·500000^(−2i/64). Sliding layers only; full layers skip it. | op on [T,heads,64] | reference.py:329-336 |
| qk_scale_factor 5.473 | Multiplies the normed queries (QK_SCALE_FACTOR). | scalar | reference.py:36, 370-372 |
| sm_scale | Softmax scale 1/√64 = 0.125 on q·k. | scalar | reference.py:37 |
| sigmoid σ | σ(z) = 1/(1+e^(−z)). Used for the attention gate, router scores and α, β. | op | - |
| HIDDEN | Model width on this GPU: 8192. | const | reference.py:29 |
| HQ / HKV | Query heads 16, key/value heads 2 on this GPU (8 query heads share each KV head). | const | reference.py:31 |
| HEAD_DIM | 64 values per head. | const | reference.py:30 |
| Q_SIZE / KV_SIZE | Q_SIZE = 16·64 = 1024; KV_SIZE = 2·64 = 128. | const | reference.py:32 |
| QKV_SIZE | 2·Q_SIZE + 2·KV_SIZE = 2304 (q, k, v, gate). (An earlier note of 3328 was wrong.) | const | reference.py:33 |
| D_EXPERT | MoE width and each expert's hidden size: 4096. | const | reference.py:45 |
| local vs total experts | 256 experts in total; this GPU holds 32 (local). Top-8 picks from all 256; only picks that land in the local 32 cost this GPU work. | const | reference.py:46-48 |
| touched experts | Distinct local experts used in one step. Each is read from HBM once, so expert bytes = touched × 28.31 MB. Judge averages: 2.56 / 8.54 / 12.05 / 16.17 / 22.58 / 24.79 at T 1/8/16/32/128/256. | count | ROOFLINE_moe_attn §3.3 |
| SLIDING_WINDOW | Sliding layers attend to the last 2048 tokens. | const | reference.py:34 |
| ctx | Tokens already in the cache per request; 80000 in every scored load (agentic spread ±7.5% at batch 16/32). | const | TASK.md:31, 39-50 |
| UNPOOL_SLICE | HIDDEN/8 = 1024: at T ≤ 8 this GPU computes only unpooler rows 0..1023. | const | reference.py:56-58 |
| page_table | Per request, the list of cache pages holding its tokens. Scored loads use page size 1, so it is a token → cache-row map. | [B, max_pages] int32 | reference.py:262-266 |
| seq_lens | Tokens already cached per request (positions of the new tokens start here). | [B] int32 | reference.py:254, 306 |
| FP8 cache (k_cache, v_cache) | K/V cache in FP8 E4M3 with fp32 k_scale/v_scale: 2 heads × 64 × 2 (K+V) = 256 B per token. | [pages, page, 2, 64] FP8 | reference.py:270-272, 301-304 |
| d1 / d16 / d32 | Decode loads: batch 1/16/32, q_len 1, ctx 80000 (T = 1/16/32). | load | TASK.md:39-44 |
| v1 / v16 / v32 | Verify loads: batch 1/16/32, q_len 8 (an 8-token speculative draft), so T = 8/128/256. | load | TASK.md:45-50 |
| s / f (in a µs pair) | Sliding-window layer / full-attention layer. Each load is timed on both; score weights 46 (sliding) and 16 (full). | label | TASK.md:31, 39-50 |
| K1..K9 | Kernel numbers in launch order at T≤16: K1 qkv, K2 attention, K3 o, K4 _boundary1, K5 pooler+router, K6 route, K7 moe_fused, K8 unpooler, K9 _boundary2. At T=32, K5 is two launches (pooler, router). | label | this map §2 |
| sk2 | Custom GEMV/skinny-GEMM kernel for T ≤ 32 ("bfp" module): streams 12-bit weights straight to registers, tensor cores, fp32 accumulate. Each CTA owns R output rows over the whole K: no cross-CTA reduction. | kernel | gld_hw2:10208-10250 |
| sk2f | sk2 fused for pooler + router in one launch (T ≤ 16). Has a partials buffer + counter for the router part (exact split: not determined). | kernel | gld_hw2:~11937 (dispatch; inferred) |
| template <1,8,3,1,4,2,6,…> | launch_sk2 parameters: MT (16-token m-tiles: 1 below T=32, 2 at 32), TOKR (token bucket 8/16/32), NT (n8 row tiles per warp), NWR (warps across rows), WSK (warps splitting K inside the CTA), UPW (64-k units per warp per stage), NSTAGE (pipeline stages), then COMP (12-bit), HL (router hi+lo), NACC, CL, OutT. So <1,8,3,1,4,2,6> = qkv8_r176 at T≤8: 24 rows/CTA, 4-way intra-CTA K split, 6 stages. NACC (accumulator sets) and CL (cluster ranks sharing K; router CL=3) meanings inferred from names. | template | gld_hw2:10251, 11850-11938 |
| bfp_SK2_CONFIGS | Table of sk2 configs per layer/token bucket: (name, layer, rows, R rows/CTA, NT, NWR, WSK, UPW, NACC, CL). R = NWR·NT·8. | config | gld_hw2:11850-11880 |
| split-K / S partials | Splitting the K (input) dimension across workers, each producing a partial sum that must be added. In the Triton/torch path the glue kernels sum S partial slabs (loop `for s in range(S)`). In sk2 the split is across warps inside a CTA (WSK), reduced in shared memory. | concept | gld_hw2:9257, 13217 |
| moe_fused | Persistent MoE kernel (ext.okc_run): routing table, gather, W13 + SwiGLU, W2, grid barrier, final weighted norm-sum, one launch. | kernel | gld_hw2:14418 |
| _boundary1 | Triton glue, one program per token: sums a, ρ8(a), s1, ρ5(s1), h. | kernel | gld_hw2:13206-13227 |
| _route_split / _route | Triton glue, one program per token: sc, top-8, wts, lids, ρ5(p), xm. _route_split reads p and logits as two tensors (T ≤ 32); _route reads one [T,4608] fp32 concat (T > 32). | kernel | gld_hw2:13230-13320 |
| _boundary2 | Triton glue: f⊙(1+w_postffn), ρ8(f), s2, ρ5(s2), hid. | kernel | gld_hw2:13476-13496 |
| torch.mm / cuBLAS / cuBLASLt | Library matmuls used above T=32 (BFP_MAX_T). cuBLASLt = the descriptor-level API, pinned for some shapes. | kernel | gld_hw2:12713, 14453 |
| nvjet | Name prefix of cuBLAS's internal Hopper GEMM kernels in profiles. Which nvjet row is which matmul at T=128/256: not determined. | kernel | profiles |
| DISC variant | GLD_DISC: above T=32 the glue kernels tell L2 to drop (discard.global.L2) the input rows they just read for the last time, so dead data is never written back. | flag | gld_hw2:13181-13194 |
| PDL / griddepcontrol.wait | Programmatic dependent launch (T ≤ 32): the next kernel starts and preloads weights while the previous one drains, then waits at griddepcontrol.wait before reading its output. | mechanism | gld_hw2:271-274, 297 |
| BFP / 12-bit lossless | Weights stored as raw low byte + 4-bit code of the high byte (sign + exponent in an 8-value window per matrix). Rare out-of-window weights are corrected exactly. 1.5 B instead of 2 B per value; bit-exact. | storage | gld_hw2:9249-9256 |
| NVFP4 | 4-bit expert weights: E2M1 values, blocks of 16 sharing an E4M3 scale, plus one fp32 scale per tensor. 0.5625 B/value. | storage | nvfp4.py:1-20 |
| E4M3 | 8-bit float: 1 sign, 4 exponent, 3 mantissa bits, max 448. Used for the KV cache, FP8 queries and NVFP4 block scales. | dtype | nvfp4.py; reference.py:43 |
| HBM | The GPU's main memory (H200: 141 GB at about 4.8 TB/s). Weights and the cache live here. | hardware | - |
| L2 | On-chip cache in front of HBM (50 MB on H200). Data read twice may hit here. | hardware | - |
| GEMV | Matrix × vector (T small): every weight read once and used for only T tokens, so it is limited by bytes, not math. | concept | - |
| floor | Lowest possible time on this map: max(bytes/4.8 TB/s, FLOPs/989 TFLOPS). | µs | /workspace/kmap/calc.py |
| SOL | The official speed-of-light time per load from the reference (speed_of_light_ns), shown in TASK.md. It uses slightly different byte counts from my floor. | µs | reference.py:681-697; TASK.md:39-50 |
| memory-bound | Time set by bytes moved, not arithmetic. True of every decode kernel at T ≤ 33. | concept | - |
| launch-bound | Time set by fixed per-launch overhead (start-up, waiting on the previous kernel), not by work: the ~4.5 µs glue kernels moving 0.15 MB. | concept | - |
| O1..O10 | Opportunity ids, see Opportunities. O1 delete _boundary1; O2 delete _route_split; O3 _boundary2 into unpooler; O4 pack router lo; O5 sub-12-bit dense; O6 expert stream during pooler; O7 MoE final pass into unpooler; O8 M10 scale index; O9 extend T≤32 paths; O10 megakernel. | label | this map §5 |
| CTA / warp | A CTA (thread block) is one group of threads on one SM; a warp is 32 threads inside it. Grid = all CTAs of a launch. | concept | - |
| prepare() | Setup step run once before timing: packs weights (12-bit, hi/lo), tunes kernels. Lossless repacking is allowed only here. | function | gld_hw2:13787 |

Note found while writing this: sk2 does not split K across CTAs (each CTA reads all of K for its rows, gld_hw2:10248-10250). That resolves the open 'sk2f split-K factor' for O1's pooler part: each CTA can form the norm scalars itself from the x tiles it already loads, with no cross-CTA sum. The router part of sk2f still has a partials buffer whose split is not determined.
## 1. Decode launch order (gld_hw2), by T

`_plan7` / `_launch7` (gld_hw2:13948) decide this. PDL is on at T ≤ 32 (`_pdl`, :302, PDL_MAX_T=32). Every kernel issues its weight stages before `griddepcontrol.wait` (:297, :10240).

| # | T ≤ 16 (9 launches) | T = 32 (10 launches) | T = 33…64 (bucket 64) | T = 128 / 256 (profile names) |
|---|---|---|---|---|
| 1 | sk2 qkv `<1,8,3,1,4,2,6>` / `<1,16,3,…>` | sk2 qkv32 `<2,32,3,1,4,2,4>` | cuBLAS `torch.mm` qkv (bf16) | `qb_kernel` (T=128) / nvjet (T=256)* |
| 2 | `attn_kernel` | `attn_kernel` | `attn_kernel` | `attn_kernel<8,…>` |
| 3 | sk2 o `<1,8,4,1,4,1,4>` | sk2 o32h `<2,32,2,2,2,2,3>` | `torch.mm` o, FP32 out | `ol_projection` (T=128) / `rl_early_projection` (T=256)* |
| 4 | `_boundary1` | `_boundary1` | `_boundary1` (DISC) | `_boundary1` |
| 5 | sk2f fused pooler+router `<1,8,4,1,8,1,6>` / `<1,16,4,1,8,1,5>` | sk2 pooler32 `<2,32,2,2,2,2,5>` | one GEMM over [pooler; hi; lo] = 4608 rows (gld_lt cuBLASLt plan or `torch.mm`) | nvjet* |
| 6 | `_route_split` | sk2 router `<2,32,1,1,8,1,4,false,true,4,3>` | `_route` (S partials, DISC) | `_route` |
| 7 | `moe_fused<false>` | `_route_split` | `moe_fused` | `moe_fused<true>` |
| 8 | sk2 unpooler: slice8 `<1,8,1,1,8,2,4>` at T ≤ 8, unpooler16h `<1,16,4,1,4,1,5>` at T=16 | `moe_fused<false>` | `torch.mm` unpooler, FP32 out | nvjet* |
| 9 | `_boundary2` | sk2 unpooler32 `<2,32,4,2,2,2,3>` | `_boundary2` (DISC) | `_boundary2` |
| 10 | | `_boundary2` | | |

\* At T=128/256 the profile shows nvjet (cuBLAS), `qb_kernel`, `ol_projection` and `rl_early_projection` kernels. Which nvjet row is pooler+router and which is the unpooler is **not determined** from names alone.

Template-to-layer mapping comes from `bfp_SK2_CONFIGS` / `bfp_SK2_PICK` (gld_hw2:11850-11864) and matches the profile rows by template. At T=32 the split comes from `NP_MM_PICK[(32,"pr")]="bfp"` (PIN_PICK, ~:315-330). `NP_GLUEV2` is False at every T (:331), so the gluev2 path is dead code.

## 2. Per-kernel map, decode step

Bytes are HBM bytes, with weights at the stored width. The floor is max(bytes/4.8 TB/s, FLOPs/989 TF), and every decode kernel at T ≤ 33 is **memory-bound** by that test. KV: 256 B/token/request (FP8 K+V, 2 heads × 64). Sliding layers read 2048 tokens; full layers read up to 80000 (I use 80000; the reference SOL uses 0.925×80000 for "spread agentic", so full-layer floors here are ≈ 8 % high). Experts: average touched experts from the judge (ROOFLINE §3.3: 2.56 / 8.54 / 12.05 / 16.17 / 22.58 / 24.79 at bs 1/8/16/32/128/256). For T=33 I reuse 16.17, which is **ESTIMATED**. Script: box `/workspace/kmap/calc.py`.

### K1 qkv projection, `sk2_kernel` (T ≤ 32) / `torch.mm` (T > 32)
- **Math:** qkv[T,2304] = x[T,8192] · Wqkvᵀ[8192→2304].
- **In:** x bf16 (attn_input); W 12-bit lossless (T ≤ 32) or bf16. **Out:** qkv bf16 [T,2304], consumed by K2 only.
- **Flags:** bfp when T ≤ BFP_MAX_T=32, else cuBLAS.

| T | HBM MB | GFLOP | floor µs | bound | measured µs (gld_h) |
|---|---|---|---|---|---|
| 1 | 28.3 | 0.04 | 5.90 | mem | 10.7 (d1s), 10.6 (d1f) |
| 16 | 28.7 | 0.60 | 5.97 | mem | 10.6 / 10.1 |
| 32 | 29.0 | 1.21 | 6.04 | mem | 11.9 / 11.6 |
| 33 | 38.4 | 1.25 | 8.01 | mem | pending timeline |

### K2 attention, `attn_kernel<q_len, ·, variant>` (one launch)
- **Math:** q, k ← rms over each 64-wide head, then interleaved RoPE. New k, v are quantized to FP8 and written to the paged cache. Then o_in = rms_head(softmax(q·Kᵀ·sm_scale)·V) ⊙ sigmoid(gate), using split-KV with an in-kernel merge.
- **In:** qkv bf16, the FP8 K/V cache, page_table, seq_lens. **Out:** o_in bf16 [T,1024], consumed by K3. The FP8 cache rows are a returned output.
- **Rules:** Q may be FP8 E4M3 (allowed); every key in the window or context must be read.

| T (layer) | HBM MB | GFLOP | floor µs | bound | measured µs |
|---|---|---|---|---|---|
| 1 sliding | 0.53 | 0.01 | 0.11 | mem (latency in practice) | 4.8 |
| 1 full | 20.5 | 0.33 | 4.27 | mem | 11.1 |
| 16 sliding | 8.5 | 0.13 | 1.77 | mem | 7.8 |
| 16 full | 328 | 5.2 | 68.3 | mem | 89.3 |
| 32 sliding | 17.0 | 0.27 | 3.54 | mem | 9.1 |
| 32 full | 656 | 10.5 | 136.6 | mem | 172.7 |
| 33 s / f | 17.5 / 676 | 0.28 / 10.8 | 3.65 / 140.9 | mem | pending timeline |

### K3 o projection, `sk2_kernel` / `torch.mm`
- **Math:** a[T,8192] = o_in[T,1024] · Woᵀ.
- **In:** o_in bf16; W 12-bit (T ≤ 32). **Out:** a, bf16 at T ≤ 32 or FP32 at T > 32 (`dense`, :12779), consumed by K4.
- **Flags:** v18 path only at T=65-256 (NP2_V18_T); T=33-64 runs `torch.mm`.

| T | MB | GFLOP | floor µs | measured µs |
|---|---|---|---|---|
| 1 | 12.6 | 0.02 | 2.63 | 6.5 / 6.0 |
| 16 | 12.9 | 0.27 | 2.68 | 6.1 / 7.4 |
| 32 | 13.2 | 0.54 | 2.74 | 7.2 / 8.5 |
| 33 | 17.4 | 0.55 | 3.62 | pending timeline |

### K4 `_boundary1` (Triton, one program per token, gld_hw2:13186-13330)
- **Math:** a = Σ_S partials (S=1 on the sk2 path). Then n = a/ρ₈(a), s1 = α1⊙s + β1⊙n, h = s1/ρ₅(s1) ⊙ (1+w_preffn).
- **In:** a, stream s fp32, and the gate and norm weights. α and β are recomputed from g in every program.
- **Out:** s1 fp32, consumed by K9 (`_boundary2`) and returned. h bf16, consumed by K5 (pooler and router).
- **Flags:** DISC variant at T > 32.
- **Cost:** about T·96 KB + 48 KB, which is 0.03 µs floor at T=1 and 0.67 µs at T=32. It is **launch- and latency-bound**.
- **Measured:** 4.6 / 4.4 (d1), 4.3 / 4.5 (d16), 4.4 / 4.9 (d32) µs. Under PDL these durations include waiting for the previous kernel, so **they are upper bounds on what removing the kernel saves.**

### K5 pooler + router, `sk2f` fused (T ≤ 16), two sk2 launches (T = 32), concat GEMM (T ≥ 33)
- **Math:** p[T,4096] = h·Pᵀ, and logit[T,256] = h·hiᵀ + h·loᵀ in FP32 accumulation.
- **In:** h bf16; P 12-bit; router hi/lo bf16. **Out:** p bf16 and logits fp32, both consumed by K6. Neither is returned.
- **Flags:** (32,"pr")="bfp" splits the kernel at T=32. At T > 32, `st["pr"] = cat[pooler, hi, lo]` (prepare, :13787) produces 4608 output rows in FP32.

| T | MB | GFLOP | floor µs | measured µs |
|---|---|---|---|---|
| 1 | 58.7 | 0.08 | 12.24 | 18.6 / 17.9 |
| 16 | 59.1 | 1.21 | 12.32 | 18.7 / 17.6 |
| 32 pooler | 51.1 | 2.15 | 10.65 | 16.4 / 17.3 |
| 32 router | 9.0 | 0.27 | 1.86 | 5.7 / 6.1, latency-bound: 9 MB in 5.7 µs = 1.6 TB/s |
| 33 concat | 76.7 | 2.49 | 15.97 | pending timeline |

### K6 `_route_split` (T ≤ 32) / `_route` (T > 32)
- **Math:** sc = sigmoid(0.17678·logit). ids = top8(sc + bias); wts = sc[ids]/Σsc[ids]; lids = local id or −1. xm = p/ρ₅(p) ⊙ (1+w_preexp), cast bf16→fp16 and stored in the MoE's fragment-permuted layout.
- **In:** p, logits. **Out:** ids int32 [T,8] and wts fp32 (both returned), plus lids and xm, consumed by K7.
- **Cost:** ≤ 0.6 MB, floor ≤ 0.12 µs, so it is launch-bound.
- **Measured:** 4.4 / 4.3 (d1), 4.1 / 4.8 (d16), 4.1 / 4.3 (d32), 3.9 / 3.9 (v1). At T=128/256, `_route` is 4.8-6.3 µs.

### K7 `moe_fused` (vjeux-lineage persistent kernel, `ext.okc_run`; one launch at M ≤ 384, _MA_MMAX :12511)
- **Math:** for each (token, local expert) pair, y = (SiLU(xm·W1ᵀ) ⊙ xm·W3ᵀ)·W2ᵀ. Then m[t] = Σ_s wts_s·ŷ_s/ρ₈(ŷ_s), where ŷ = y⊙(1+w_post). Section 4 has the internals.
- **In:** xm fp16, ids/wts, NVFP4 experts. **Out:** m [T,4096], consumed by K8.

| T | touched | MB | GFLOP | floor µs | measured µs |
|---|---|---|---|---|---|
| 1 | 2.56 | 72.5 | 0.2 | 15.1 | 22.9 / 29.1 |
| 8 (v1) | 8.54 | 242 | 1.6 | 50.4 | 80.5 / 44.6 |
| 16 | 12.05 | 342 | 3.0 | 71.2 | 83.3 / 68.4 |
| 32 | 16.17 | 459 | 5.1 | 95.5 | 84.7 / 84.7 |

The decode routing comes from the router seed the judge picks for each run, so touched experts per shape vary (v1 sliding 80.5 µs vs full 44.6 µs). The judge-average touched counts are an approximation for decode. **Flag:** the per-shape touched count in the decode profile is not recorded.

### K8 unpooler, `sk2` / `torch.mm`
- **Math:** f = m·Uᵀ, using rows 0..1023 only at T ≤ 8 (`unpool_slice`, prepare) and all 8192 rows at T > 8.
- **In:** m; U 12-bit (T ≤ 32). **Out:** f (bf16 or FP32 partials), consumed by K9.

| T | MB | floor µs | measured µs |
|---|---|---|---|
| 1 | 6.3 | 1.31 | 4.6 / 4.9 |
| 16 | 50.9 | 10.59 | 15.3 / 14.8 |
| 32 | 51.4 | 10.70 | 19.3 / 18.8 |
| 33 | 68.2 | 14.21 | pending timeline |

### K9 `_boundary2` (gld_hw2:13476)
- **Math:** f ← Σ partials ⊙ (1+w_postffn). Then s2 = α2⊙s1 + β2⊙f/ρ₈(f), and hid = s2/ρ₅(s2) ⊙ (1+w_next).
- **Out:** hid bf16 and s2 fp32. Both are kernel_fn outputs.
- **Cost:** launch-bound. **Measured:** 4.5 / 4.4, 4.4 / 4.7, 4.8 / 4.7 µs.

### Totals (DERIVED floors vs MEASURED gld_h)

| load | floor sum (12-bit) µs, s / f | official SOL µs (bf16 dense, lower-bound experts) | measured µs, s / f |
|---|---|---|---|
| d1 | 37.4 / 41.5 | 40.0 / 44.2 | 76.15 / 84.03 |
| v1 (T=8) | 73.1 / 77.3 | 62.3 / 66.4 | 115.68 / 122.86 |
| d16 | 105.2 / 171.7 | 76.7 / 137.5 | 133.22 / 213.81 |
| d32 | 132.5 / 265.6 | 84.5 / 208.1 | 152.26 / 311.51 |
| v16 (T=128) | 185.4 / 251.9 (bf16 assumed) | 126.6 / 188.7 | 255.89 / 337.76 |
| v32 (T=256) | 214.0 / 347.0 (pr, qkv, un compute-bound) | 143.8 / 267.2 | 326.32 / 492.26 |

The d1 gap is ≈ 39 µs above the byte floor. Where it goes:
- the three glue launches (4.4-4.6 µs each, ≈ 13.5 µs);
- each weight GEMV running ≈ 3-6 µs above its byte floor (≈ 18 µs over 4 GEMVs);
- the MoE's fixed ≈ 8.6 µs ramp (ROOFLINE §3.3).

So **at small T the layer is a latency problem, not a bandwidth problem.** At T ≥ 16 the MoE and the full-layer attention dominate. My floors use the judge-average touched counts, which are higher than the SOL's lower bound, so they can exceed the official SOL.

## 2b. Decode judge shares (judge profile 95fec000)

MEASURED from `dev/research/kernelmap/judge/kernels_decode_judge_95fec00015464680.csv`: 12 decode/verify shapes, summed kernel GPU time 2778.5 µs.

| kernel | µs | share |
|---|---|---|
| moe_fused | 1270.9 | 45.7% |
| attn_kernel | 630.3 | 22.7% |
| sk2_kernel | 384.6 | 13.8% |
| nvjet (cuBLAS GEMMs) | 248.3 | 8.9% |
| _boundary1 | 64.8 | 2.3% |
| _boundary2 | 63.2 | 2.3% |
| _route_split | 33.8 | 1.2% |
| qb_kernel | 27.8 | 1.0% |
| _route | 22.3 | 0.8% |
| rl_early_projection | 18.0 | 0.6% |
| ol_projection | 14.5 | 0.5% |

**Caveat:** this is one profile pass with its own routing draw, not the timed event median. Summed event medians are 2675.7 µs vs 2778.5 µs summed kernel time (+3.8%). Some shapes overlap through PDL, and verify bs1 full profiles below its median (112.4 vs 127.9 µs). Use the shares to rank kernels, not as µs.

## 3. Data-flow (decode, T ≤ 16)

```
x ─K1 qkv─▶ qkv ─K2 attn─▶ o_in ─K3 o─▶ a ─┐
s (stream) ──────────────────────────────▶ K4 b1 ─▶ s1 ──────────────────────────────┐
                                              └──▶ h ─K5 pooler+router─▶ p, logits │
                                                        └─K6 route─▶ ids,wts (out), xm ─K7 MoE─▶ m ─K8 unpool─▶ f ─K9 b2─▶ hid, s2 (out)
                                                                                                            ▲ s1 ┘
```

## 4. MoE problem: `cand_vj_hard5` (picked)

**Why this one:**
- The MoE push plan (0344) names it as the measured baseline (judge 2.3197×).
- The chunked and alternative variants measured worse.
- It is the same vjeux-lineage `moe_fused` design the decode layer embeds.

**Flag:** the decode build of `moe_fused` lives inside gld_hw2 with its own macros. I did **not** verify that it is byte-identical to hard5.

One launch, a grid of 132 persistent CTAs. The stages run in order inside the kernel:

| stage | math | bytes (per call) | depends on |
|---|---|---|---|
| S0 route / job table | count routes per local expert; positions; publish touched mask | T·8·(4+4) B | ids |
| S1 x gather | copy each job's xm rows (fragment layout) | T·8 KB | S0 |
| S2 phase A (W13 8192×4096, 32 units/job, 16 stages × 256 K) | g,u = x·W1ᵀ, x·W3ᵀ ; inter = SiLU(g)⊙u | touched·18.87 MB | S1 |
| S3 phase B (W2 4096×4096, 16 units/job) | y = inter·W2ᵀ ; ŷ = y⊙(1+w_post) | touched·9.44 MB | the K-slice of inter it needs (readiness) |
| S4 grid barrier | all y rows complete | — | all of S3 |
| S5 final pass | ss_s = Σŷ² ; out[t] = Σ_s wts_s·ŷ_s·rsqrt(ss_s/4096 + 1e-8) | ≈ pairs·16 KB (from L2) | S4 |

| bs | touched (judge avg) | expert MB | floor µs (4.8 TB/s) | official SOL µs | measured µs (profile 5c409ff9) | scored ours / SGLang µs |
|---|---|---|---|---|---|---|
| 1 | 2.56 | 72.5 | 15.1 | 11.42 | 30.3 | 25.59 / 78.48 |
| 8 | 8.54 | 241.8 | 50.4 | 37.32 | 45.0 | 68.35 / 150.43 |
| 16 | 12.05 | 341.1 | 71.1 | 52.52 | 114.5 | 99.82 / 195.63 |
| 32 | 16.17 | 457.8 | 95.4 | 70.76 | 110.8 | 125.51 / 203.87 |
| 128 | 22.58 | 639.2 | 133.2 | 101.34 | 162.2 | 182.56 / 467.68 |
| 256 | 24.79 | 701.8 | 146.2 | 108.94 | 200.9 | 222.46 / 629.70 |

FLOPs = 2·pairs·50.3 M. Pairs back-solved from the ROOFLINE flops column (dev seeds) are ≈ 2/16/30/51/160/343, so FLOPs are 0.2-34.5 GFLOP and every shape is memory-bound by the roof test.

ROOFLINE fit for bs 1-128: **t ≈ 8.6 µs + bytes/4.08 TB/s**. bs256 sits above that line because dequant and MMA become visible.

## 5. Opportunities

The gain is an **upper bound**. "Score %" is the change in the decode geomean if every listed shape saves the stated µs (script `/workspace/kmap/score.py`, weights 46/16, measured gld_h times). "Step %" is the share of the d1 sliding step (76.15 µs).

Legality checks: CUDA-graph capturable; lossless repack only in prepare(); router BF16 hi+lo allowed; FP8 Q allowed; no sparse or top-k attention; no harness gaming.

| # | idea | the math | launches / bytes saved | upper-bound gain | legal? | tag |
|---|---|---|---|---|---|---|
| O1 | **Delete `_boundary1` by deferring its two norms into the pooler+router K-loop** | Expand h = r1·(1+w)⊙(α⊙s + β⊙a/ρa), where r1 = 1/ρ(s1). Then p = r1·(Aₛ + Aₐ/ρa) with Aₛ = (α(1+w)⊙s)·Pᵀ and Aₐ = (β(1+w)⊙a)·Pᵀ: two accumulators, i.e. 2T virtual rows (free at T ≤ 4, where MMA rows are padded to 8). ρa² = mean(a²) and ‖s1‖² = Σα²s² + 2Σαβsa/ρa + Σβ²a²/ρa² are four scalar sums per token, accumulated while K streams and combined in the split-K reduction that already exists. The router uses the same epilogue scalars. `_boundary2` recomputes s1 from s and a, since it reads whole rows anyway. **No new barrier anywhere.** | −1 launch; s1 and h never round-trip (≈ T·96 KB) | b1px measured the "removed-ideal" as **+2.10 % score**; 4.4-4.9 µs per shape, ≈ 6 % of the d1 step | Yes. The reference keeps h in FP32, so bf16 rounding of the un-normalized parts is within the same tolerance class as today's bf16(h). Flag: needs an `okc check` on routing ties. | **math** (implementation is engineering-heavy: sk2f epilogue) |
| O2 | **Delete `_route_split` by moving top-8 and ρ(p) into the MoE (consumer) prologue** | Every MoE CTA reads all T·256 logits (1 KB/token) and computes top-8 redundantly, so no cross-CTA wait is needed. CTA 0 writes ids and wts. ρ(p) is an input norm of phase A, so phase A uses xm' = p⊙(1+w_preexp) and multiplies by 1/ρ(p) in its epilogue before SiLU (linear up to that point). ‖p‖² is accumulated from the x rows the unit already streams. np2rr v1 failed because it did this on the **producer** tail (the pooler grew 6-10 µs). | −1 launch | measured removal 3.65-4.51 µs per shape (np2rr v1) ⇒ ≤ **+2.3 %** (T ≤ 32), ≤ 2.75 % incl. T=128/256; ≈ 5 % of the d1 step. The 28l estimate after costs is +1-1.5 %. | Yes (graph-safe, same math). Top-8 tie order must match the reference rule. | **math/logic** + MoE engineering |
| O3 | Fuse `_boundary2` into the unpooler tail (last-CTA-done) | ρ(f) is an **output** norm, so a grid-wide reduction is unavoidable | −1 launch | ideal ≤ 4.5 µs/shape ⇒ ≤ +2.6 %; b1px showed flag/counter barriers cost 5.8 µs (T=1) to 47-51 µs (T=32) | Yes | engineering; **likely no-go** (same lesson as b1px) |
| O4 | **Pack the router's lo half** | hi = bf16(w), lo = bf16(w − hi), and \|lo\| ≤ ½ulp(hi), so lo's exponent ≈ e_hi − 9…−16. Store lo as sign + 7 mantissa bits + a 3-bit offset (with escapes), ≈ 11 bits, and hi in the existing 12-bit code: ≈ 23 bits instead of 32. | 8.4 → ≈ 6.0 MB (−2.4 MB) | ≤ 0.5 µs at T ≤ 16 (fused kernel is byte-streaming); 0 at T=32 (router latency-bound) ⇒ ≤ **+0.23 %** | Probably: lossless relative to the allowed hi+lo pair, not to FP32. **Check the rule wording.** | **math** |
| O5 | Sub-12-bit lossless dense (≈ 10.7 bits, in progress per EXPLAIN_pooler_fold §6) | exponent-window entropy coding | −10.8 % dense bytes: −10.6 MB (T ≤ 8), −15.3 MB (T 16/32) | ≤ 2.2 / 3.2 µs ⇒ ≤ **+1.4 %**. M10 lesson: bytes are real, but GEMVs sit 3-6 µs above the byte floor, so time may not follow. | Yes (lossless, prepare) | math |
| O6 | **Start the expert weight stream during the pooler** (dependency insight) | ids depend only on h·Rᵀ, not on p. If the router rows finish first, the MoE (PDL-launched early) can L2-prefetch the touched experts' first stages while the pooler's 50 MB still streams. That hides the MoE's ramp. ROOFLINE fix #1 is the speculative cousin: prefetch all 32 experts' first stage. | 0 bytes, overlaps ≈ 8.6 µs of ramp | ceiling 8.6 µs at T ≤ 8 ⇒ ≤ +3.3 %; ESTIMATED realistic ~3 µs ⇒ ~+1.1 % | Yes (within one step; no cross-replay caching) | logic + engineering |
| O7 | Move the MoE's final pass (S4+S5) into the unpooler prologue, decode only, T ≤ 8 | Unpooler CTAs read whole m rows anyway, so each can form m[t] = Σ_s (wts_s/ρ_s)·ŷ_s itself from ŷ rows plus atomically summed ss_s. The kernel boundary replaces the MoE's grid barrier. At T ≥ 16 the extra L2 reads (pairs·16 KB per CTA) make this a loss. | −1 grid barrier | **pending timeline** (no stage split of the 8.6 µs exists); guess ≤ 2 µs ⇒ ≤ +0.7 % | Yes | logic + engineering |
| O8 | MoE M10 lossless scale index | 5-bit index into ≤ 32 distinct E4M3 scales per matrix | −4.17 % expert bytes | VERIFY_bundling: ceiling ~+1.9 % MoE, ≈ 3 µs on d32s; dropped because dequant+MMA is co-bound | Yes | math (dropped) |
| O9 | Extend the T ≤ 32 paths (12-bit sk2, PDL) to T ≤ 64 | — | 33-64 back on 12-bit: −25 % dense bytes | T=33 is **not a scored shape** (correctness and nearby shapes only), so score gain 0 | Yes | engineering |
| O10 | Megakernel (whole layer persistent) | — | −8 launches | ceiling ≈ the 13.5 µs glue + per-launch ramps at d1 | Yes | engineering |

**Already ruled out (do not redo):**
- Folding the pooler into the router or vice versa: 4× bytes and wider precision (EXPLAIN_pooler_fold).
- Folding (1+w) into NVFP4: changes the stored weights.
- The pooler early-exit path: it never fires (pigeonhole).
- np2rr v1, producer-side routing: −2.10 %.
- b1px, a flag-polled o→pooler chain: NO-GO.
- O3-style output-norm fusion, by the same argument.
- Splitting s1 linearly *without* the deferred-scalar trick: it reads P twice, so it doubles the 50 MB pooler stream.

**The rule of thumb for Yannic:** a norm can move **later** (into its consumer's K-loop and epilogue) for free, because of linearity and scale invariance. It can never move **earlier** without a grid-wide wait. O1 and O2 apply that rule to the two glue kernels where it holds. O3 is the one where it doesn't.

## 6. Not determined
- Per-kernel µs for gld_hw2 itself; the closest are gld_h (95fec000).
- T=33 per-kernel times.
- Which nvjet row is which at T=128/256.
- Split-K factor of the sk2f fused kernel, which O1 relies on (`splits>1` code exists, :9591; the per-config value is not checked).
- Stage-level breakdown of the MoE's 8.6 µs.
- Whether decode's embedded `moe_fused` equals hard5.
- Per-shape touched experts in decode.
- O4's legality reading.
