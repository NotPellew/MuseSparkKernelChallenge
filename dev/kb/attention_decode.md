# Knowledge Base: `muse_attention_decode`

Gated attention decode problem knowledge base. Tracks all experiments, measured results, architectural decisions, and agent contexts across NotPellew's campaign.

---

## 1. Current State

### Active Board Row
- **File**: `problems/attention_decode/cand_r12_frozen_c.py` (`problems/attention_decode/submission.py` link)
- **MD5**: `c7ad99607c04789f5803cfa6b0616158`
- **Job ID**: `3d9daafa0ba446ba` (Scored run, 2026-10-27 18:34 UTC)
- **Score**: **2.1942×** speedup (`score_us`: 1716.47 µs, printed CI: [2.161, 2.227], rank 111)
- **Source**: `NOTES.md:659`, `problems/attention_decode/NOTES.md:48-55`

### Best Candidates
| Candidate File | MD5 | Check / Run ID | Score / Speedup | Review Status | Notes |
|---|---|---|---|---|---|
| `problems/attention_decode/cand_r12_frozen_d.py` | `94581c47df3299fac5728c75ef339f17` | `9f588870fd924da1` | 2.1771× (1729.90 µs) | DeepSeek CLEAN, Kimi K3.1 pending | F-d robustness candidate: prepare self-tests, ctx extended to 141k, sliding verify to b64 (`NOTES.md:670`) |
| `problems/attention_decode/cand_r12_frozen_c.py` | `c7ad99607c04789f5803cfa6b0616158` | `3d9daafa0ba446ba` | 2.1942× (1716.47 µs) | Kimi CLEAN | Active board row. Paired lab R12-9: `aab4f701` (2.1796×) |
| `problems/attention_decode/cand_r12_frozen_b.py` | `8b7445a0829234ed52af3668608b255f` | `c33f3be0d3f74437` | 2.1836× (1724.82 µs) | Kimi + Grok double-clean | Prior board row. Push-b1 + PIPE full d1 (`NOTES.md:589`) |
| `problems/attention_decode/cand_r11_frozen_b.py` | `bdb24acdedeb3338` | `6a40ca411b9549c4` | 2.1278× (1770.04 µs) | Clean | WV9 softmax instruction diet base (`problems/attention_decode/NOTES.md:899`) |
| `problems/attention_decode/cand_r10_frozen_e.py` | `ebc0f6f28695029e` | `5ac71a4903ea4d8e` | 2.1023× (check) / 2.089× (`89cbcc51`) | Opus + Kimi CLEAN | Round 10 stage B base (`problems/attention_decode/NOTES.md:2110`) |

### In-Flight Lanes
- **Grok 4.7 Robustness Lane**: Completed `cand_r12_frozen_d.py` (check `9f588870`, 2.177×, 16/16). Awaiting Kimi K3.1 review. Yannic decision pending on whether to swap/withdraw c12 so d becomes the scored row for final review evaluation (`NOTES.md:670`).
- **Opus Attention Agent**: Concluded session on 2026-10-27. Left prepared work items W1 (WV9 TU role budget cut), W2 (sliding verify B1 chain reduction), and W3 (decode-layer in-layer diagnosis) (`problems/attention_decode/NOTES.md:44-63`).

---

## 2. TRIED Ledger

Grouped by architectural theme.

### Theme A: Early Baselines & C1 Inline CUDA Kernels
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-01 | Baseline Triton implementation | Python / Triton starter | Check `cbdc008da7f841b5` | 1.310× (2875 µs) | ADOPTED | Initial working baseline across all 12 test shapes | Never | `problems/attention_decode/NOTES.md:1040` |
| A-02 | First C1 inline CUDA kernel | C1 CUDA load_inline | Check `ae957740b3a744d3` | 1.469× (2564 µs) | ADOPTED | Inline CUDA outpaces Triton dispatch and compilation | Never | `problems/attention_decode/NOTES.md:1045` |
| A-03 | Freeze C1 baseline | `cand_c1_frozen.py` | Check `9b50b8b9e0a14aef` | 1.473× [1.451, 1.500] | ADOPTED | Pinned static configurations, eliminating runtime autotuning | Superseded by R2 | `problems/attention_decode/NOTES.md:1030` |

### Theme B: Round 2 & Round 3 Sliding Attention (SL Kernels)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-04 | R2 tuning & chunk sweep | `cand_r2a.py` | Check `b1c44eac8f354d78` | 1.550× [1.527, 1.573] | ADOPTED | Best chunk size and threadblock mapping found for decode | Superseded by R3 | `problems/attention_decode/NOTES.md:1015` |
| A-05 | Freeze R2 table | `cand_r2a_frozen.py` | Check `8eb3f8034dbb426f` | 1.5622× | ADOPTED | Stable frozen table | Superseded by R3 | `problems/attention_decode/NOTES.md:1010` |
| A-06 | Compact sliding kernel SL v1 | `cand_r3a.py` (TUNE_SL) | Check `2e0dda1dd5fd4c01` | 1.718× | ADOPTED | Specialized compact kernel for sliding window cases | Superseded by SL v2 | `problems/attention_decode/NOTES.md:990` |
| A-07 | SL v2 frozen dispatch | `cand_r3_frozen.py` | Check `916f5b4ea1d14e69` | 1.7374× | ADOPTED | Fixed barrier hazards and streamlined sliding fetch | Superseded by R4 | `problems/attention_decode/NOTES.md:998` |

### Theme C: Round 4 & Round 8 WGMMA Full Verify (WV Kernels)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-08 | B32 sliding waves + barrier fix | `cand_r4_lab.py` | Check `b3dde664e8a7471f` | 1.796× | ADOPTED | Restructured sliding waves to maximize warp occupancy | Superseded | `problems/attention_decode/NOTES.md:1092` |
| A-09 | WGMMA full verify prototype | `cand_r4b_lab.py` | Check `a653b762ad924f83` | 1.815× | ADOPTED | Replaces CUDA core GEMM with SM90 WGMMA for verify | Superseded | `problems/attention_decode/NOTES.md:1115` |
| A-10 | R4 frozen baseline | `cand_r4_frozen_d.py` | Check `1c880d5cb59844ba` | 1.8639× | ADOPTED | Combined SL v2 + WV v1 frozen routing | Superseded by R8 | `problems/attention_decode/NOTES.md:1049` |
| A-11 | WV8 WGMMA vs FA3 h128 | `cand_r8_frozen_a.py` | Check `4f2b53078a224cf9` | 1.8586× | ADOPTED | Beat FlashAttention-3 baseline on full v1 (21.23 µs vs 22.0 µs) | Superseded by WV9 | `problems/attention_decode/NOTES.md:1632` |

### Theme D: Round 9 & 10 Warp-Specialized TMA Engine (WV9)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-12 | WV9 TMA async producer/consumer | `cand_r9_frozen_a.py` | Check F1 (`24a9dd62`) | ~2.02× | ADOPTED | Dedicated TMA load warps feeding WGMMA compute warps | Base for R10 | `problems/attention_decode/NOTES.md:1757` |
| A-13 | Full v1 on WV9 | `cand_r9_frozen_b.py` | Check F2 (`4a8212c5`) | ~2.04× | ADOPTED | Extended WV9 warp-specialization to batch-1 full verify | Base for R10 | `problems/attention_decode/NOTES.md:1765` |
| A-14 | WV9 nearby robustness & merge tail | `cand_r10_frozen_e.py` | Scored `89cbcc512f12446b` | 2.089× (check 2.1023×) | ADOPTED | Tuned chunk sizes and tail cleanup for WV9 | Base for R11 | `problems/attention_decode/NOTES.md:2128` |
| A-15 | C1 decode-query tail fix | `cand_r10_frozen_fp.py` | Check `14b598ee5af748d9` | 2.0681× | ADOPTED | Guarded against block-diagonal A row tail bounds in C1 | Kept in all baselines | `problems/attention_decode/NOTES.md:965` |

### Theme E: Round 11 & 12 Instruction Diet, Push Merges, & PIPE
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-16 | WV9 softmax instruction diet | `cand_r11_frozen_a.py` | Check F-a (`3e2ad1a0`) | 2.12× | ADOPTED | Squeezed 6944/6656/4864 SASS instruction footprints | Base for F-b | `problems/attention_decode/NOTES.md:832` |
| A-17 | Freeze R11 configuration | `cand_r11_frozen_b.py` | Scored `6a40ca411b9549c4` | 2.1278× [2.122, 2.128] | ADOPTED | Clean frozen table with reduced register pressure | Base for R12 | `problems/attention_decode/NOTES.md:899` |
| A-18 | Push-b1 merge at sd1 and fd1 | `cand_r12_frozen_a.py` | Check `277abe033f46425b` | 2.1337× | ADOPTED | Push merge at sliding/full d1 (sd1 ×1.056, fd1 ×1.024) | Base for F-b12 | `problems/attention_decode/NOTES.md:528` |
| A-19 | SL decode PIPE (cp.async mbarriers) | `cand_r12_frozen_b.py` | Scored `c33f3be0d3f74437` | 2.1836× [2.151, 2.216] | ADOPTED | Full d1 PIPE: 17.90 → 17.03 µs; board row swap | Base for F-c12 | `problems/attention_decode/NOTES.md:363` |
| A-20 | PDL pre-kernel into WV9 (PW) | `cand_r12_frozen_c.py` | Scored `3d9daafa0ba446ba` | 2.1942× [2.161, 2.227] | ADOPTED | PW win on full v1 (×1.062); paired lab R12-9 `aab4f701` confirmed | Active board row | `problems/attention_decode/NOTES.md:464` |
| A-21 | Swap-AB decode tile (SW) | `cand_r12_lab4.py` (H200) | H200 lab 4 | SASS 371 → 252 instrs | NEUTRAL | Loop instruction reduction offset by dispatch jitter | Low | `problems/attention_decode/NOTES.md:179` |
| A-22 | PW on sliding v16 / v32 | `cand_r12_lab4.py` (H200) | H200 lab 4 | 0.94×–0.95× loss | REJECTED | Blocked pre-kernel ~12% slower on sliding paths | Never for sliding | `problems/attention_decode/NOTES.md:179` |
| A-23 | Sliding v1 warp-per-row merge | `cand_r12_lab6.py` (H200) | H200 lab 6 | MT33 ×1.003; splits ×0.69–0.83 | REJECTED | Smaller splits (17, 9) heavily regress; MT33 remains best | Never for splits < 33 | `problems/attention_decode/NOTES.md:184` |

### Theme F: Robustness, Fences, & Disproved Hypotheses
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-24 | F-d robustness & ctx scaling | `cand_r12_frozen_d.py` | Check `9f588870fd924da1` | 2.1771× (16/16 pass) | ADOPTED | Robust nearby shapes (ctx 110k/130k ×1.17, sv48 ×1.714) | Swap for final review | `problems/attention_decode/NOTES.md:17` |
| A-25 | Remove WV9 consumer fence (NOFC) | `fence_async_smem` cut | Static analysis / lab | Data race risk, 0% win | REFUTED | PTX async model requires fence; removing creates race | Never | `dev/research/ASTRA_wv9_fence.md` |
| A-26 | Packed `ex2.approx.f16x2` | Softmax exp vectorization | SASS compilation dump | 2× MUFU + PRMT | REFUTED | Hardware has no native fp16x2 exp instruction on sm_90a | sm_100+ hardware | `problems/attention_decode/NOTES.md:113` |
| A-27 | No-max fp16 softmax | Skip running max tracking | Mathematical bound check | Overflow ($e^{43.8} > 65504$) | REFUTED | Attention logit bound reaches ~43.8; overflows fp16 max | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:115` |
| A-28 | Per-row 1-D bulk TMA loads | `cp.async.bulk` row gather | H200 lab `4bb66d03` | 2.1× slower | REJECTED | Sparse KV gather is DRAM latency bound, not issue bound | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:120` |
| A-29 | FA3 softmax/PV ping-pong | Two WV9 consumer WGs | H200 microbench | 133.8–142.5 µs vs 132.8 µs | REJECTED | Phase offset overhead exceeds overlap benefit | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:118` |
| A-30 | Sliding d1 row-split + L2 window | Replicate window across CTAs | Analytical model | 8× byte traffic (+1.6 µs) | REFUTED | Memory traffic increase exceeds latency savings | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:119` |

---

## 3. Do Not Retry (Structural Measured Losses)

- **Removing WV9 consumer fence (`fence_async_smem` / NOFC)** (`dev/research/ASTRA_wv9_fence.md`): PTX memory consistency requires an explicit fence between TMA mbarrier arrival and consumer shared memory access. Omitting it creates an architectural data race with no measurable cycle improvement.
- **Packed `ex2.approx.f16x2` on SM90** (`problems/attention_decode/NOTES.md:113-115`): sm_90a lacks a dual-issue half2 exponentiation instruction; nvcc lowers it to two scalar `MUFU.EX2.F16` instructions and a `PRMT` byte permutation, worsening register pressure.
- **Unscaled/No-Max FP16 Softmax** (`dev/research/ideas/BACKLOG_2026-10-27.md:115`): Logits in the judge distribution reach ~43.8; $e^{43.8} \approx 1.05 \times 10^{19}$, causing immediate overflow beyond the fp16 limit (65,504) and producing NaNs.
- **Per-row bulk TMA loads (`cp.async.bulk`)** (`r7` lab `4bb66d03`, `problems/attention_decode/NOTES.md:115`): Benchmarked at 2.1× slower on H200. Gather across non-contiguous KV pages cannot saturate bulk TMA pipelines.
- **Pre-kernel folding into WV9 for sliding verify (`sv16`/`sv32`)** (H200 lab 4 `cand_r12_lab4.py`): The blocked pre-kernel executes ~12% slower; measured overall speedup regressed to 0.94×–0.95×.
- **Warp-per-row split counts below 33 on sliding v1** (H200 lab 6 `cand_r12_lab6.py`): Split counts of 17 and 9 lose 0.69×–0.83× due to excessive merge latency.

---

## 4. REVISIT (Ranked Priorities)

1. **W1: WV9 TU Role Budget Cut on Full Verify (`fv16` / `fv32`)**:
   - **Why promising**: Full verify at v16 and v32 consumes 105–198 µs (62%–93% of the shape time). Profiling shows clear producer vs consumer warp stall imbalances.
   - **Expected gain**: +2.0% to +4.0% overall score.
   - **Trigger condition**: Analysis of H200 `att-w1-prof` and `att-w1-nsys16/32` logs.
   - **Cheapest next measurement**: Profile `problems/attention_decode/r13/w1/cand_w1_lab.py` via `h200/remote_dev.sh queue okc-h200` (`problems/attention_decode/NOTES.md:79-88`).
2. **W2: Sliding Verify B1 Dependent Chain Reduction (`sv1`)**:
   - **Why promising**: Evaluates `wv_kernel<DEFER, FUSE>` with s33 + `wv_merge` taking ~8.6 µs (weight 46). Shortening the drain and dependent chain directly attacks this latency.
   - **Expected gain**: +0.4% to +0.9% overall score.
   - **Trigger condition**: Isolate drain latency in `wv_merge`.
   - **Cheapest next measurement**: OKC check of `problems/attention_decode/r13/cand_w2_lab.py` (prior check `b9674da0` ran 2.1566×).
3. **SW (Swap-AB decode tile) on SL Decode**:
   - **Why promising**: Drops inner loop instruction count from 371 to 252 SASS instructions with zero register spills.
   - **Expected gain**: +0.5% to +1.0% on sliding decode shapes (`sd1`, `sd16`, `sd32`).
   - **Trigger condition**: Paired A/B test on a single node against `cand_r12_frozen_c.py`.
   - **Cheapest next measurement**: OKC check of `cand_r12_lab4.py` (`R12-3`).
4. **W3: Decode In-Layer Attention Port (`t1f` / `t16s`)**:
   - **Why promising**: Standalone attention kernel improved by 4.0% (13.66 → 13.15 µs), but regressed by 1.1% when embedded in `decode_layer` due to graph launch placement.
   - **Expected gain**: +1.0% to +1.5% decode layer score.
   - **Trigger condition**: Run timeline O3 on decode layer.
   - **Cheapest next measurement**: Diagnostic run of `problems/decode_layer/o15/make_o12_att.py`.
5. **A3: Batch-1 Full Decode Gap Investigation**:
   - **Why promising**: A 4.6 µs unexplained gap exists between scored time (17.83 µs) and raw kernel time (13.2 µs).
   - **Expected gain**: +0.5% to +1.0% if driver launch overhead can be recovered.
   - **Trigger condition**: H200 timeline trace O4.
   - **Cheapest next measurement**: Trace CUDA graph replay boundaries with nsys on H200.

---

## 5. Lessons & Rules Learned

- **Judge Noise Dynamics** (`dev/research/NOISE_LEDGER_2026-10-27.md:79-99`):
  - Attention decode exhibits a median pairwise run delta of **1.1%** and a p90 of **2.6%** (max 2.91%).
  - **Decision Threshold $X = 2.0\%$**: Never swap board rows on margins under 2.0% without at least $N = 2$ duplicate checks or an in-process paired A/B lab.
  - SGLang's FlashAttention-3 runtime is essentially invariant (CV ~0.35%), while our C1/WV9 kernels vary by ~1.45% CV due to graph replay placement and L2 alignment. Thus, noise does **not** cancel in the speedup ratio; our score moves 1:1 with kernel runtime.
- **Context Window Edge Effects** (`problems/attention_decode/NOTES.md:7-15`):
  - Heuristics frozen at ctx 80,000 collapse when evaluated at ctx 120k–140k (e.g., full d1 ctx 120k dropped to 1.509×). Dynamic clamping based on sequence length is mandatory for final review compliance.
- **PTX Memory Model Compliance** (`dev/research/ASTRA_wv9_fence.md`):
  - SM90 asynchronous memory operations require strict fences. Microbenchmarks without data hazards under synthetic timing will fail under concurrent system contention.

---

## 6. Agent Context & Handoffs

### Opus Attention Agent
- **Active Window**: 2026-10-23 through 2026-10-27 (~19:00 UTC).
- **Working Tree**: `problems/attention_decode/`, `problems/attention_decode/r11/`, `r12/`, `r13/`.
- **Primary Handoff File**: `problems/attention_decode/NOTES.md:44-63`.
- **Final Delivered State**: Shipped `cand_r12_frozen_c.py` (scored 2.1942× as `3d9daafa0ba446ba`). Formulated work items W1, W2, and W3.
- **Resume-From-Here**:
  Start with W1 on the H200 dev session. Execute `bash h200/remote_dev.sh queue okc-h200 --timeout 1200 --label att-w1-prof -- python3 problems/attention_decode/r13/w1/cand_w1_lab.py`. Fill the per-role execution budget table in `problems/attention_decode/NOTES.md:140` to determine whether producer TMA or consumer WGMMA binds full verify, then apply the role-specific optimization.

### Grok 4.7 Attention Robustness Lane
- **Active Window**: 2026-10-27 (19:30–21:00 UTC).
- **Working Tree**: `problems/attention_decode/r13/`.
- **Primary Handoff File**: `problems/attention_decode/NOTES.md:1-43`, `dev/research/deepseek_presubmit_attention_r12d.md`.
- **Final Delivered State**: Produced `cand_r12_frozen_d.py` (MD5 `94581c47df3299fac5728c75ef339f17`, check `9f588870` = 2.1771×). Implemented prepare-time self-tests and expanded ctx/batch limits for held-out evaluation.
- **Resume-From-Here**:
  Wait for Kimi K3.1 review report on `cand_r12_frozen_d.py`. If clean, advise human (Yannic) whether to withdraw `3d9daafa0ba446ba` so `9f588870` represents the official submission for final review.
