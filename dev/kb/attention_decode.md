# Knowledge Base: `muse_attention_decode`

Gated attention decode problem knowledge base. Tracks all experiments, measured results, architectural decisions, and agent contexts across NotPellew's campaign.

---

## 1. Current State

### Active Board Row
- **File**: `problems/attention_decode/cand_r12_frozen_d.py` (`problems/attention_decode/submission.py` link) [audit 10-27: was "cand_r12_frozen_c.py"; source job fe834b0689e44541]
- **MD5**: `94581c47df3299fac5728c75ef339f17` [audit 10-27: was "c7ad99607c04789f5803cfa6b0616158"; source job fe834b0689e44541 / `NOTES.md:670`]
- **Job ID**: `fe834b0689e44541` (Scored run, 2026-10-27 21:08 UTC) [audit 10-27: was "3d9daafa0ba446ba"; source job fe834b0689e44541]
- **Score**: **2.2469×** speedup (`score_us`: 1676.25 µs, printed CI: [2.213, 2.281], rank 98) [audit 10-27: was "2.1942×, 1716.47 µs, rank 111"; source job fe834b0689e44541 / live leaderboard]
- **Source**: `NOTES.md:670`, job `fe834b0689e44541`, live leaderboard checked 2026-10-27. F-d became the row by itself; Yannic submitted with no withdraw. [audit 10-27: was "F-c12 active and swap/withdraw pending"; source `NOTES.md:670` / job fe834b0689e44541]

### Best Candidates
| Candidate File | MD5 | Check / Run ID | Score / Speedup | Review Status | Notes |
|---|---|---|---|---|---|
| `problems/attention_decode/cand_r12_frozen_d.py` | `94581c47df3299fac5728c75ef339f17` | `fe834b0689e44541` (run) / `9f588870fd924da1` (check) | **2.2469×** (1676.25 µs) / 2.1771× | DeepSeek + Kimi K3.1 double-clean | Active robust board row: prepare self-tests, ctx extended to 141k, sliding verify to b64 [audit 10-27: was "check only 2.1771×, Kimi pending"; source job fe834b0689e44541 / `NOTES.md:670`] |
| `problems/attention_decode/cand_r12_frozen_c.py` | `c7ad99607c04789f5803cfa6b0616158` | `3d9daafa0ba446ba` | 2.1942× (1716.47 µs) | Kimi + Grok double-clean | Prior board row; remains a fallback. Paired lab R12-9: `aab4f701` (2.1796×) [audit 10-27: was "Active board row, Kimi CLEAN"; source `NOTES.md:658-659,670` / live leaderboard] |
| `problems/attention_decode/cand_r12_frozen_b.py` | `8b7445a0829234ed52af3668608b255f` | `c33f3be0d3f74437` | 2.1836× (1724.82 µs) | Kimi + Grok double-clean | Prior board row. Push-b1 + PIPE full d1 (`NOTES.md:589`) |
| `problems/attention_decode/cand_r11_frozen_b.py` | `bdb24acdedeb3338` | `6a40ca411b9549c4` | 2.1278× (1770.04 µs) | Clean | WV9 softmax instruction diet base (`problems/attention_decode/NOTES.md:899`) |
| `problems/attention_decode/cand_r10_frozen_e.py` | `ebc0f6f28695029e` | `5ac71a4903ea4d8e` | 2.1023× (check) / 2.089× (`89cbcc51`) | Opus + Kimi CLEAN | Round 10 stage B base (`problems/attention_decode/NOTES.md:2110`) |

### In-Flight Lanes
- **Grok 4.7 Robustness Lane**: Complete and submitted. F-d is the active board row at 2.2469× (`fe834b0689e44541`); the c12-versus-d swap question is moot and no withdraw occurred. [audit 10-27: was "awaiting Kimi review and Yannic swap/withdraw decision"; source job fe834b0689e44541 / `NOTES.md:670`]
- **Opus Attention Agent**: Concluded session on 2026-10-27. W1 and W3 remain prepared; W2's page-table prefetch was measured slower and is closed, so only a materially different sliding-v1 redesign remains (`problems/attention_decode/NOTES.md:241-340`). [audit 10-27: was "W2 chain reduction open without qualification"; source `problems/attention_decode/NOTES.md:278-299`]

---

## 2. TRIED Ledger

Grouped by architectural theme.

### Theme A: Early Baselines & C1 Inline CUDA Kernels
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-01 | Baseline Triton implementation | Python / Triton starter | Check `cbdc008da7f841b5` | 1.310× (2875 µs) | ADOPTED | Initial working baseline across all 12 test shapes | Never | `problems/attention_decode/NOTES.md:1467-1469` [audit 10-27: was "source NOTES:1040"; source `problems/attention_decode/NOTES.md:1467-1469`] |
| A-02 | First C1 inline CUDA kernel | C1 CUDA load_inline | Check `ae957740b3a744d3` | 1.469× (2564 µs) | ADOPTED | Inline CUDA outpaces Triton dispatch and compilation | Never | `problems/attention_decode/NOTES.md:1516-1520` [audit 10-27: was "source NOTES:1045"; source `problems/attention_decode/NOTES.md:1516-1520`] |
| A-03 | Freeze C1 baseline | `cand_c1_frozen.py` | Check `9b50b8b9e0a14aef` | 1.473× [1.451, 1.500] | ADOPTED | Pinned static configurations, eliminating runtime autotuning | Superseded by R2 | `problems/attention_decode/NOTES.md:1321,1424-1430` [audit 10-27: was "source NOTES:1030"; source `problems/attention_decode/NOTES.md:1321,1424-1430`] |

### Theme B: Round 2 & Round 3 Sliding Attention (SL Kernels)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-04 | R2 tuning & chunk sweep | `cand_r2a.py` | Check `b1c44eac8f354d78` | 1.550× [1.527, 1.573] | ADOPTED | Best chunk size and threadblock mapping found for decode | Superseded by R3 | `problems/attention_decode/NOTES.md:1374-1376` [audit 10-27: was "source NOTES:1015"; source `problems/attention_decode/NOTES.md:1374-1376`] |
| A-05 | Freeze R2 table | `cand_r2a_frozen.py` | Check `8eb3f8034dbb426f` | 1.5622× | ADOPTED | Stable frozen table | Superseded by R3 | `problems/attention_decode/NOTES.md:1310` [audit 10-27: was "source NOTES:1010"; source `problems/attention_decode/NOTES.md:1310`] |
| A-06 | Compact sliding kernel SL v1 | `cand_r3a.py` (TUNE_SL) | Check `2e0dda1dd5fd4c01` | 1.718× | ADOPTED | Specialized compact kernel for sliding window cases | Superseded by SL v2 | `problems/attention_decode/NOTES.md:1246-1249` [audit 10-27: was "source NOTES:990"; source `problems/attention_decode/NOTES.md:1246-1249`] |
| A-07 | SL v2 frozen dispatch | `cand_r3_frozen.py` | Check `916f5b4ea1d14e69` | 1.739× | ADOPTED | Pre-barrier-fix frozen file; the sync twin separately measured 1.747× | Superseded by R4 | `problems/attention_decode/NOTES.md:1086-1089` [audit 10-27: was "1.7374× and barrier-fixed file"; source `problems/attention_decode/NOTES.md:1086-1089`] |

### Theme C: Round 4 & Round 8 WGMMA Full Verify (WV Kernels)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-08 | B32 sliding waves + barrier fix | `cand_r4_lab.py` | Check `b3dde664e8a7471f` | 1.7915× | ADOPTED | Restructured sliding waves to maximize warp occupancy | Superseded | `problems/attention_decode/NOTES.md:1092-1093` [audit 10-27: was "1.796×"; source job b3dde664e8a7471f] |
| A-09 | WGMMA full verify prototype | `cand_r4b_lab.py` | Check `a653b762ad924f83` | 1.8142× | ADOPTED | Replaces CUDA core GEMM with SM90 WGMMA for verify | Superseded | `problems/attention_decode/NOTES.md:1141-1143` [audit 10-27: was "1.815×"; source job a653b762ad924f83] |
| A-10 | R4 frozen baseline | `cand_r4_frozen_d.py` | Check `1c880d5cb59844ba` | 1.8639× | ADOPTED | Combined SL v2 + WV v1 frozen routing | Superseded by R8 | `problems/attention_decode/NOTES.md:1049` |
| A-11 | WV8 WGMMA vs FA3 h128 | `cand_r8_frozen_a.py` | Check `4f2b53078a224cf9` | 1.8586× | ADOPTED | Beat FlashAttention-3 baseline on full v1 (20.99 µs vs 22.0 µs) | Superseded by WV9 | `problems/attention_decode/NOTES.md:1632-1635` [audit 10-27: was "21.23 µs for this check"; source `problems/attention_decode/NOTES.md:1632-1635`] |

### Theme D: Round 9 & 10 Warp-Specialized TMA Engine (WV9)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-12 | WV9 TMA async producer/consumer | `cand_r9_frozen_a.py` | Check F1 `bfec3e8ce5f444aa` (MD5 `24a9dd62`) | 1.9431× | ADOPTED | Dedicated TMA load warps feeding WGMMA compute warps | Base for R10 | `problems/attention_decode/NOTES.md:1801-1824` [audit 10-27: was "Check 24a9dd62, ~2.02×"; source job bfec3e8ce5f444aa] |
| A-13 | Full v1 on WV9 | `cand_r9_frozen_b.py` | Check F2 `c94d30f8ae544244` (MD5 `4a8212c5`) | 1.9850× | ADOPTED | Extended WV9 warp-specialization to batch-1 full verify | Base for R10 | `problems/attention_decode/NOTES.md:1826-1842` [audit 10-27: was "Check 4a8212c5, ~2.04×"; source job c94d30f8ae544244] |
| A-14 | WV9 nearby robustness & merge tail | `cand_r10_frozen_e.py` | Scored `89cbcc512f12446b` | 2.089× (check 2.1023×) | ADOPTED | Tuned chunk sizes and tail cleanup for WV9 | Base for R11 | `problems/attention_decode/NOTES.md:2128` |
| A-15 | C1 decode-query tail fix | `cand_r10_frozen_fp.py` | Check `14b598ee5af748d9` | 2.0681× | ADOPTED | Guarded against block-diagonal A row tail bounds in C1 | Kept in all baselines | `problems/attention_decode/NOTES.md:965` |

### Theme E: Round 11 & 12 Instruction Diet, Push Merges, & PIPE
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-16 | WV9 softmax instruction diet | `cand_r11_frozen_a.py` | Check F-a `fb6a462aa5a0408a` (MD5 `3e2ad1a0`) | 2.1082× | ADOPTED | Squeezed 6944/6656/4864 SASS instruction footprints | Base for F-b | `problems/attention_decode/NOTES.md:832-847` [audit 10-27: was "Check 3e2ad1a0, 2.12×"; source job fb6a462aa5a0408a] |
| A-17 | Freeze R11 configuration | `cand_r11_frozen_b.py` | Scored `6a40ca411b9549c4` | 2.1278× [2.096, 2.160] | ADOPTED | Clean frozen table with reduced register pressure | Base for R12 | `problems/attention_decode/NOTES.md:899` [audit 10-27: was "CI [2.122, 2.128]"; source job 6a40ca411b9549c4] |
| A-18 | Push-b1 merge at sd1 and fd1 | `cand_r12_frozen_a.py` | Check `277abe033f46425b` | 2.1337× | ADOPTED | Push merge at sliding/full d1 (sd1 ×1.056, fd1 ×1.024) | Base for F-b12 | `problems/attention_decode/NOTES.md:528` |
| A-19 | SL decode PIPE (cp.async mbarriers) | `cand_r12_frozen_b.py` | Scored `c33f3be0d3f74437` | 2.1836× [2.151, 2.216] | ADOPTED | Full d1 PIPE: 17.90 → 17.03 µs; board row swap | Base for F-c12 | `problems/attention_decode/NOTES.md:363` |
| A-20 | PDL pre-kernel into WV9 (PW) | `cand_r12_frozen_c.py` | Scored `3d9daafa0ba446ba` | 2.1942× [2.161, 2.227] | ADOPTED | PW win on full v1 (×1.062); paired lab R12-9 `aab4f701` confirmed | Superseded by F-d | `problems/attention_decode/NOTES.md:464` [audit 10-27: was "Active board row"; source job fe834b0689e44541 / live leaderboard] |
| A-21 | Swap-AB decode tile (SW) | `cand_r12_lab4.py` → F-c12/F-d | H200 lab 4; paired R12-9 `aab4f701` | SASS 371 → 252; adopted on sd1/sd16/sd32/full d1 | ADOPTED | Measured wins shipped in F-c12 and inherited by F-d | Shipped | `problems/attention_decode/NOTES.md:370-376,419-424,464-471` [audit 10-27: was "NEUTRAL, offset by dispatch jitter"; source `problems/attention_decode/NOTES.md:419-424,464-471`] |
| A-22 | PW on sliding v16 / v32 | `cand_r12_lab4.py` (H200) | H200 lab 4 | 0.94×–0.95× loss | REJECTED | Blocked pre-kernel ~12% slower on sliding paths | Never for sliding | `problems/attention_decode/NOTES.md:370-374` [audit 10-27: was "source NOTES:179"; source `problems/attention_decode/NOTES.md:370-374`] |
| A-23 | Sliding v1 warp-per-row merge | `cand_r12_lab6.py` (H200) | H200 lab 6 | MT33 ×1.003; splits ×0.69–0.83 | REJECTED | Smaller splits (17, 9) heavily regress; MT33 remains best | Never for splits < 33 | `problems/attention_decode/NOTES.md:377-380` [audit 10-27: was "source NOTES:184"; source `problems/attention_decode/NOTES.md:377-380`] |

### Theme F: Robustness, Fences, & Disproved Hypotheses
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| A-24 | F-d robustness & ctx scaling | `cand_r12_frozen_d.py` | Scored `fe834b0689e44541`; check `9f588870fd924da1` | **2.2469×** run / 2.1771× check | ADOPTED | Active robust board row; nearby ctx 110k/130k ×1.17, sv48 ×1.714 | Active board row | `NOTES.md:670` [audit 10-27: was "check only, swap for final review"; source job fe834b0689e44541 / live leaderboard] |
| A-25 | Remove WV9 consumer fence (NOFC) | `fence_async_smem` cut | R11-3 diagnostics + Astra specification review | Full v16/v32 ×1.014/×1.010 faster; formal safety AMBIGUOUS | DISPUTED | No demonstrated race, but no unconditional proof of safe removal; keep fence pending new evidence | New formal/memory-model evidence, then paired A/B | `dev/research/ASTRA_wv9_fence.md:5-7,122-135`; `problems/attention_decode/NOTES.md:875-891` [audit 10-27: was "REFUTED, data race, 0% win"; source `dev/research/ASTRA_wv9_fence.md:5-7` / `problems/attention_decode/NOTES.md:875-891`] |
| A-26 | Packed `ex2.approx.f16x2` | Softmax exp vectorization | SASS compilation dump | 2× MUFU + PRMT | REFUTED | Hardware has no native fp16x2 exp instruction on sm_90a | Only with new SASS evidence on other hardware | `problems/attention_decode/NOTES.md:736-737` [audit 10-27: was "revisit on sm_100+"; source `problems/attention_decode/NOTES.md:736-737`] |
| A-27 | No-max fp16 softmax | Skip running max tracking | Mathematical bound check | Overflow ($e^{43.8} > 65504$) | REFUTED | Attention logit bound reaches ~43.8; overflows fp16 max | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:79` [audit 10-27: was "source BACKLOG:115"; source `dev/research/ideas/BACKLOG_2026-10-27.md:79`] |
| A-28 | Per-row 1-D bulk TMA loads | `cp.async.bulk` row gather | H200 lab `4bb66d03` | 2.1× slower | REJECTED | Sparse KV gather is DRAM latency bound, not issue bound | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:89,97` [audit 10-27: was "source BACKLOG:120"; source `dev/research/ideas/BACKLOG_2026-10-27.md:89,97`] |
| A-29 | FA3 softmax/PV ping-pong | Two WV9 consumer WGs | H200 microbench | 133.8–142.5 µs vs 132.8 µs | REJECTED | Phase offset overhead exceeds overlap benefit | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:60` [audit 10-27: was "source BACKLOG:118"; source `dev/research/ideas/BACKLOG_2026-10-27.md:60`] |
| A-30 | Sliding d1 row-split + L2 window | Replicate window across CTAs | Analytical model | 8× byte traffic (+1.6 µs) | REFUTED | Memory traffic increase exceeds latency savings | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:34` [audit 10-27: was "source BACKLOG:119"; source `dev/research/ideas/BACKLOG_2026-10-27.md:34`] |

---

## 3. Do Not Retry (Structural Measured Losses)

- **W2 page-table prefetch before the FUSE q prologue** (`problems/attention_decode/r13/cand_w2_lab.py`, check `b9674da031cd44ee`): bitwise-identical but slower on every measured shape: sv1 ×1.0773, sv2 ×1.0813, sv1p64 ×1.0766, sv1kv ×1.1047. Do not rerun this check or the same hoist; only a materially different chain/drain design is open. [audit: added] Source `problems/attention_decode/NOTES.md:278-299`]
- **SL with cluster size NS=1 while push/DSMEM is active**: real-sm_90a memcheck reported invalid shared writes (“Cluster needs to have at least 2 blocks”). Correct outputs without the tool do not make this route valid. [audit: added] Source `problems/attention_decode/NOTES.md:381-387`]
- **Packed `ex2.approx.f16x2` on SM90** (`problems/attention_decode/NOTES.md:736-737`): sm_90a lacks a dual-issue half2 exponentiation instruction; nvcc lowers it to two scalar `MUFU.EX2.F16` instructions and a `PRMT` byte permutation, worsening register pressure.
- **Unscaled/No-Max FP16 Softmax** (`dev/research/ideas/BACKLOG_2026-10-27.md:79`): Logits in the judge distribution reach ~43.8; $e^{43.8} \approx 1.05 \times 10^{19}$, causing immediate overflow beyond the fp16 limit (65,504) and producing NaNs.
- **Per-row bulk TMA loads (`cp.async.bulk`)** (`r7` lab `4bb66d03`, `problems/attention_decode/NOTES.md:1533-1534`): Benchmarked at 2.1× slower on H200. Gather across non-contiguous KV pages cannot saturate bulk TMA pipelines.
- **Pre-kernel folding into WV9 for sliding verify (`sv16`/`sv32`)** (H200 lab 4 `cand_r12_lab4.py`): The blocked pre-kernel executes ~12% slower; measured overall speedup regressed to 0.94×–0.95×.
- **Warp-per-row split counts below 33 on sliding v1** (H200 lab 6 `cand_r12_lab6.py`): Split counts of 17 and 9 lose 0.69×–0.83× due to excessive merge latency.

---

## 4. REVISIT (Ranked Priorities)

1. **W1: WV9 TU Role Budget Cut on Full Verify (`fv16` / `fv32`)**:
   - **Why promising**: Full verify runs about 61%–65% above its DRAM floor; LOADONLY diagnostics reach 3.87–3.93 TB/s versus about 2.9 TB/s for the kernel. The role budget must identify the binder before editing (`problems/attention_decode/NOTES.md:241-257`). [audit 10-27: was "62%–93% of shape time and clear warp imbalance"; source `problems/attention_decode/NOTES.md:241-243`]
   - **Expected gain**: +1.0% overall is the freeze bar; Opus estimated a ~25% chance of reaching it (estimate, Opus). [audit 10-27: was "+2.0% to +4.0%"; source `problems/attention_decode/NOTES.md:241-243,257`]
   - **Trigger condition**: Analysis of H200 `att-w1-prof` and `att-w1-nsys16/32` logs.
   - **Cheapest next measurement**: Profile `problems/attention_decode/r13/w1/cand_w1_lab.py` via `h200/remote_dev.sh queue okc-h200` (`problems/attention_decode/NOTES.md:79-88`).
2. **W2: Materially Different Sliding-v1 Drain/Merge Redesign**:
   - **Why promising**: nsys still shows `wv_kernel` 7.3–7.7 µs plus a 2.5 µs `wv_merge` tail. The tested page-table hoist is closed; f16 partials were skipped because that precision is not explicitly permitted (`problems/attention_decode/NOTES.md:259-299`).
   - **Expected gain**: Unquantified; the previous +0.4%–0.9% range belonged to the refuted split-count experiment, not a validated redesign. [audit 10-27: was "+0.4% to +0.9% and rerun b9674da0"; source `problems/attention_decode/NOTES.md:278-299` / `dev/research/ideas/BACKLOG_2026-10-27.md:32`]
   - **Trigger condition**: A new mechanism that removes drain/merge work without repeating the failed hoist or unapproved f16 partials.
   - **Cheapest next measurement**: Profile the proposed new mechanism on H200 before any judge check; do not rerun `b9674da031cd44ee`. [audit 10-27: was "OKC check of the already-failed cand_w2_lab.py"; source `problems/attention_decode/NOTES.md:288-299`]
3. **Full-d1 Cross-Cluster In-Kernel Merge**:
   - **Why promising**: Removing the separate `sl_merge` could attack an approximately 3 µs tail, but requires a safe grid-wide wait over 264 co-resident CTAs (cooperative launch or deadlock risk). This is strong-model work, not the already-shipped SW tile (`problems/attention_decode/NOTES.md:348-356`). [audit 10-27: was "SW on SL decode"; source `problems/attention_decode/NOTES.md:352-353,419-424`]
   - **Expected gain**: Up to roughly +1.3% overall if the whole 3 µs tail is recovered (estimate, Opus arithmetic at 0.45%/µs). [audit 10-27: was "+0.5% to +1.0% for SW"; source `problems/attention_decode/NOTES.md:211-214,352-353`]
   - **Trigger condition**: A forward-progress-safe design review.
   - **Cheapest next measurement**: H200 prototype with memcheck and paired A/B; no judge check before that gate.
4. **W3: Decode In-Layer Attention Port (`t1f` / `t16s`)**:
   - **Why promising**: t1f attention was ×0.931 standalone but ×1.0018 in-layer; t16s was ×0.960 standalone (13.66 → 13.15 µs) but ×1.0061 in-layer. The cause is not yet established (`problems/decode_layer/NOTES.md:189-204`). [audit 10-27: was "4.0% standalone, 1.1% layer regression due to graph placement"; source `problems/decode_layer/NOTES.md:191-204`]
   - **Expected gain**: At most +0.13% decode score (estimate, Opus). [audit 10-27: was "+1.0% to +1.5%"; source `problems/attention_decode/NOTES.md:301-303` / `problems/decode_layer/NOTES.md:199`]
   - **Trigger condition**: Run the prepared stop2/stop3/PDL diagnostic rows, not a generic O3 timeline.
   - **Cheapest next measurement**: Diagnostic run of `problems/decode_layer/o15/make_o12_att.py`.
5. **Sliding-d1 Final Merge Chain**:
   - **Why promising**: Fine NCU attributes about 30% of samples to the push-wait → store epilogue; after UNR, roughly 1.3 µs remains in an 8-thread chain (`problems/attention_decode/NOTES.md:348-351`). [audit 10-27: was "A3 full-B1 unexplained gap"; source `problems/attention_decode/NOTES.md:348-351` / `NOTES.md:578`]
   - **Expected gain**: At most +0.5% overall from an estimated ≤0.4 µs saving (estimate, Opus). [audit 10-27: was "+0.5% to +1.0% from driver overhead"; source `problems/attention_decode/NOTES.md:348-351`]
   - **Trigger condition**: SL_PROF confirms the remaining chain, and a 64–128-thread merge plus smem combine preserves numerics.
   - **Cheapest next measurement**: H200 SL_PROF and paired A/B. The former A3 full-B1 gap was dropped as the documented warm-L2 versus cold-DRAM effect, not recoverable driver overhead (`NOTES.md:578`). [audit 10-27: was "trace O4 for a 4.6 µs unexplained gap"; source `NOTES.md:578`]
6. **NOFC Memory-Model Clarification (Not a Measured Dead End)**:
   - **Why promising**: R11-3 diagnostics measured full v16/v32 ×1.014/×1.010 without the consumer fence, but Astra found the formal removal question AMBIGUOUS and explicitly no demonstrated race (`dev/research/ASTRA_wv9_fence.md:5-7`). [audit: added]
   - **Expected gain**: Unquantified overall; do not ship based on the diagnostic timing alone.
   - **Trigger condition**: New formal or vendor memory-model evidence satisfying Astra's conditions (`dev/research/ASTRA_wv9_fence.md:122-135`).
   - **Cheapest next measurement**: Specification review first; only then a paired H200 A/B. Keep the conservative fence until that evidence exists. [audit 10-27: was "absolute do-not-retry, proven race, 0% win"; source `dev/research/ASTRA_wv9_fence.md:5-7,122-135`]

7. **Sliding: a single-tile compute chain well under 0.5 µs** (added 2026-10-29, single_phase lane):
   - **Why promising**: job 0548 (MEASURED) shows each extra pipelined 64-key tile per CTA costs ~1 µs at sd1 / sv1, and phase 0276 puts one tile's compute at 0.5–1.0 µs. The b1 sliding time is set by that chain (plus the ~2 µs dependency chain), which is why hard3 runs one tile per CTA and pays a global merge. Merge-free / cluster / deeper-ring variants all lose (A-SP-B1, 0310).
   - **Expected gain**: sd1 / sv1 are worth 2.0 / 1.4 % attention per µs (KernelLab 29g); halving the single-tile chain is ESTIMATED at 0.3–0.5 µs per sliding shape, more at q8.
   - **Trigger condition**: a concrete new tile pipeline (fewer dependent steps between TMA landing, QK, softmax, PV), not a merge or split-count change. q8 ping-pong (KernelLab) only pays together with it.
   - **Cheapest next measurement**: per-step stamps inside one tile (TMA wait, QK issue/wait, max/sum reductions, PV) on hard3 at sd1 / sv1 to see which step dominates.

---

## 5. Lessons & Rules Learned

- **Judge Noise Dynamics** (`dev/research/NOISE_LEDGER_2026-10-27.md:79-99`):
  - Attention decode exhibits a median pairwise run delta of **1.1%** and a p90 of **2.6%** (max 2.91%).
  - **Decision Threshold $X = 2.0\%$**: Never swap board rows on margins under 2.0% without at least $N = 2$ duplicate checks or an in-process paired A/B lab.
  - SGLang's FlashAttention-3 runtime is essentially invariant (CV ~0.35%), while our C1/WV9 kernels vary by ~1.45% CV due to graph replay placement and L2 alignment. Thus, noise does **not** cancel in the speedup ratio; our score moves 1:1 with kernel runtime.
- **Context Window Edge Effects** (`problems/attention_decode/NOTES.md:7-15`):
  - F-c12 heuristics frozen at ctx 80,000 degraded at longer contexts (full d1 ctx 120k = 1.509×), but the active F-d row widens full-layer coverage to about 141k and sliding verify to b64. F-c12 was faster than SGLang on every measured nearby shape, worst 1.144×; there was no evidence of “high disqualification risk,” and the robustness concern is now resolved by F-d (`problems/attention_decode/NOTES.md:21-40`; `AGENTS.md:34`). [audit 10-27: was "current heuristics collapse at 120k–140k"; source `problems/attention_decode/NOTES.md:21-40` / job fe834b0689e44541]
- **PTX Memory Model Compliance** (`dev/research/ASTRA_wv9_fence.md:5-7,122-135`):
  - Keep the conservative consumer fence pending better evidence. Astra found the formal model ambiguous and no demonstrated race; do not claim that NOFC is either proven safe or proven racy. [audit 10-27: was "NOFC creates a race and microbenchmarks will fail under contention"; source `dev/research/ASTRA_wv9_fence.md:5-7`]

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
- **Final Delivered State**: `cand_r12_frozen_d.py` (MD5 `94581c47df3299fac5728c75ef339f17`) passed exact check `9f588870` = 2.1771×, both reviews, and scored run `fe834b0689e44541` = **2.2469×**. It is the active robust board row. [audit 10-27: was "check only, Kimi review pending"; source job fe834b0689e44541 / `NOTES.md:670`]
- **Resume-From-Here**:
  No swap or withdraw decision remains. Preserve F-d's nearby-shape fixes and port the full-d1 span and sliding-verify b41–64 fixes into decode-layer attention (`NOTES.md:670`). [audit 10-27: was "wait for Kimi and decide whether to withdraw c12"; source `NOTES.md:670` / live leaderboard]

## TRIED addition (2026-10-27 23:41 UTC, vjeux rebase)

| id | what | file | evidence | score | verdict | note | next | where |
|---|---|---|---|---|---|---|---|---|
| A-VJ-BASE | Rebase onto vjeux `muse_attention_decode.py`, unmodified kernel | `problems/attention_decode/rebase/cand_vj_base.py` md5 `5c05547772c26067c09f69a5276f0a09` | judge check `8b38dff903be45ae` | **2.5530× [2.515, 2.603]**, pass, 16/16, no prepare_s | NEUTRAL vs published vjeux 2.5810× (−1.09%, inside 2% noise). Above our row 2.2469×. Not the board row | reproduction. Header + Apache-2.0 text only. No `prepare()` | harden after the H200 soak; F-d only via paired ratio ≤ 0.97 | `problems/attention_decode/rebase/NOTES.md` |
| A-VJ-HARD | Base plus K2 page-index fence and K3 cooperative launch. K5 not applied | `problems/attention_decode/rebase/cand_vj_hard.py` md5 `87b4ea6fd6bf4c6d5d80642be7d4565b` | H200 `0063` upstream barrier only; `0069` 2000-replay reference pass; judge `300271652ea243a0`; A/B `0116-ab-attn-h`; Argon and DeepSeek correctness reviews | **2.5678× [2.529, 2.606]**, pass, 16/16, no prepare_s. A/B vs base **REAL LOSS** geomean 1.0076 [1.0039, 1.0112], A/A ±0.48%. Losses: batch-1 full q_len 1 1.0885, batch-32 sliding q_len 1 1.0177. Other 10 shapes NOISE | **Review bytes stay. "No REAL LOSS" is false.** Argon and DeepSeek both CLEAN WITH NITS. Gemini's ~0 cost estimate is overridden by `0116`. Not submitted. Do not use `--use_fast_math` | K5 stays off. Leave the "Not frozen" header. No intra-kernel generic-global to TMA handoff | `0156`: k2 stays (NOISE 1.0031, batch-1 full 1.0244 required), k3 dropped (REAL LOSS 1.0087, batch-1 full 1.0878). The 0116 decode-1 full loss is K3 | `problems/attention_decode/rebase/NOTES.md` |
| A-VJ-HARD3 | Base plus K2 only. K3 dropped | `problems/attention_decode/rebase/cand_vj_hard3.py` md5 `8c222e4322b21dd8276caeada0aea432` | `0186` synccheck known `+0x153a0`; soak 12/12; judge `2c03677732454b72` | **2.5948× [2.556, 2.634]**, pass, no prepare_s. Exact-file A/B NOISE 1.0058 with the K2 per-shape losses | **FROZEN.** Judge NEUTRAL vs base (+1.64%). Do not edit | CUDA review bytes for hard4. n_splits 252 | hard4 carries the q_len route. Do not re-check | `problems/attention_decode/rebase/NOTES.md` |
| A-VJ-NS264 | hard3 with `_TUNED (1,1,full,1)` n_splits 264 | `problems/attention_decode/rebase/cand_vj_h_ns264.py` | job `0203` 5 blocks, 24 reps, shared `v298h3` name | overall NOISE 1.0060. batch-1 full 1.0387 REAL LOSS vs geomean band; same-shape A/A 1.0323 | **NOT ADOPTED.** 264 is not faster than the second-load artifact | only that one plan entry changes | leave 252 | `rebase/ab_ns264/ns264.json` |
| A-VJ-HARD4 | hard3 CUDA plus q_len 2..7 routed onto the q_len 8 kernel. Scratch rows keyed by data_ptr and numel | `problems/attention_decode/rebase/cand_vj_hard4.py` md5 `fb98ce3132e2452e26600492be48f010` | `0202` nearby A/B; `0205` eager + graph + soak + known synccheck; judge `5d600ee2b2e44059` | **2.5660× [2.527, 2.604]**, pass, 16/16, no prepare_s. Nearby 0.0042 / 0.0083 / 0.0050 | **FROZEN.** −1.11% vs hard3, judge NEUTRAL. Heavy shapes match. Not submitted | scored q_len 1 and 8 unchanged. Pad K/V goes to scratch rows. No K3 | sliding verify split sweep still open, only as an abstat REAL WIN | `problems/attention_decode/rebase/HANDOFF.md` |

## TRIED addition (2026-10-28 10:51 UTC, fullq8 lane — flat q_len 8 kernel `attn_kernel<8, true, 0>`, verify 16 / 32 full)

Phase 0 (H200 job 0341, MEASURED): the kernel is producer/memory-bound. The load-only path (consumers only wait/release) takes 95.7 % (b32) / 92.9 % (b16) of hard3's time; consumers alone 75 %; all softmax + MMA + transpose work adds only 7.9 / 7.1 µs. Exponentials ≈ 2.7–4.5 %, V transpose ≈ 1.6–2.2 %. So overlapping softmax with MMA can recover at most 4–7 % on these two shapes; the CLAIMED +4–6 % ping-pong gain is that ceiling, not an expectation. Details, stamps, ncu: `problems/attention_decode/fullq8/HANDOFF.md`.

| id | what | file | evidence | result | verdict | note | revisit-if | where |
|---|---|---|---|---|---|---|---|---|
| A-FQ8-PVD | PV wgmma left in flight across the tile edge (retired by the next tile's post-transpose wait) | `fullq8/cand_fq8_pvd.py` md5 `8aad3bc1644db99f1bda626af24cb092` | H200 0341 screen (1 process, 30 reps, A/A 1.003) | b16 1.017, b32 1.016 slower | REJECTED (screen) | wgmma groups retire in order: the QK(i) wait now also waits for PV(i-1) and delays the stage-empty arrive of a producer-bound kernel | a way to release the K/V stage before PV(i-1) retires | `fullq8/HANDOFF.md` |
| A-FQ8-PF | producer page indices 2 / 3 tiles ahead (registers) | `fullq8/cand_fq8_pf2.py` / `_pf3.py` | H200 0365 multi-arm, 5 blocks, A/A ±0.45 % | pf2 1.0033 NOISE + b2 REAL LOSS 1.013; pf3 1.0114 REAL LOSS | NOT ADOPTED | even the load-only path gets slower (0.9193 → 0.9244): the ncu page-index stall is a symptom, not the limit | — | `fullq8/results/ma_pf/` |
| A-FQ8-W0 | upstream `OKC_W0ENABLE=1` (uneven key shares of the 2 CTAs per SM; vjeux left it off) at W0_L8 1100 / 1135 / 1170 | lab `fullq8/lab_fq8.py` | H200 0370 multi-arm, 5 blocks, A/A ±0.55 % | 1135 1.0163 REAL LOSS; 1170 1.0213 REAL LOSS; 1100 0.9976 NOISE (b32 REAL WIN 0.993, b2 REAL LOSS 1.019) | NOT ADOPTED | b2 loses at every W0 value (fixed cost of the start-of-kernel registration); adds an in-grid wait | — | `fullq8/results/ma_w0/` |
| A-FQ8-PP | explicit warpgroup ping-pong | — | source: vjeux `OKC_TURN` (+1.3 %), A-29 | not built | REFUTED for this kernel | 4 consumer WGs per SM already interleave; ceiling 4–7 % (Phase 0) | a consumer-bound regime (not this one) | `fullq8/HANDOFF.md` |

## TRIED addition (20:02 UTC 2026-10-28): full-layer q_len 8 load-path investigation (Kimi K3.1, problems/attention_decode/loadpath/, CLOSED; report dev/research/ATTN_FULLQ8_LOADPATH_2026-10-28.md)

| id | idea | evidence | result | verdict | revisit-if |
|---|---|---|---|---|---|
| A-LP-CEIL | "3.87 vs 4.45 TB/s": what does the real paged-KV pattern reach? | real-page-table stream microbench + NCU | **4.053 TB/s** (NCU 4.074); contiguous pages 4.339 (LDG). Sorting gives nothing; physical page contiguity is the gap. 4.45 is bulk copy only | CEILING MEASURED | — |
| A-LP-STAGE | 5th / 6th pipeline stage (5-stage layout fits: 115,712 B/CTA) | spans / A/B | flat | REJECTED | — |
| A-LP-ALT | larger grids, half-swaps, SEGK, yielding, last-CTA finalize, extra workspace copies, TMA gathers; dynamic scheduling (spills at preflight) | H200 arms, reference-checked | all lose or no robust win | REJECTED | — |
| A-LP-BUDGET | where verify-16/32 full time goes | phase timing | exposed compute 6.24 / 6.67 µs; **merge/finalize 8.18 / 8.30 µs**; B32 slowest-CTA tail ~10 µs; Q staging 0.77 µs | MEASURED | remaining (non-additive) ceilings: v16 full merge 8.3 % / tail 8.2 % / LDG 9.7 %; v32 full 4.6 / 5.5 / 7.1 % of the shape. Only a materially new scheduler + merge design would reach them |

## TRIED addition (04:59 UTC 2026-10-29): single-phase sliding lane (Opus, problems/attention_decode/single_phase/)
| id | idea | evidence | result | verdict | revisit-if |
|---|---|---|---|---|---|
| A-SP-PREM | KernelLab lever 3 "single-phase sliding kernel" (merge-free, cluster DSMEM per request) | code reading: hard3 _plan + cluster_finish | the merge-free cluster mode (cs per request, ncl 1, DSMEM reduce) already exists in hard3 and vjeux measured it slower on every scored sliding shape (b1 q1 6.6 vs 6.5, b1 q8 13.0 vs 10.2, b16/b32 q8 19.0/22.0 vs 17.2/21.1, b32 q1 14.4 vs 13.1); fewer-CTA deep rings lost too (0310) | premise corrected (with KernelLab 29g) | — |
| A-SP-B1 | SP-b1: cs 8 per request + mbarrier st.async push to rank 0 (no cluster barriers) | ESTIMATED from the per-tile chain (0276 first tile 0.5–1.0 us; q8 softmax ~0.45 us/tile) and vjeux's cluster deltas | sd1 ~4.4–5.1 (central 4.75) vs kill line 4.6; sv1 ~8.5–9.5 vs 6.6 | KILLED by job 0548 (MEASURED, frozen hard3, 40 cold replays): sd1 default 5.25 / plain 2 tiles per CTA 6.43 / 4 tiles 7.78 / cluster cs16 7.78 / cs8 8.80; sv1 7.17 / 9.66 / 10.34 / 10.99 / 11.90. ~1 us per extra pipelined tile; the cluster epilogue costs +1.35 us more than the global merge at equal tiles. Kill line (sd1 4.6, sv1 6.6) missed by > 2 us even with a free epilogue. Lane closed | a single-tile compute chain well under 0.5 us (a new tile pipeline, not a merge change) |
| A-SP-RTREE | Astra survey #1: scheduled reduction tree + tail scheduler for full q8 b16/b32 (replace the grid drain) | loadpath 0438 (8.2/8.3 us no-fin delta = mostly grid wait behind a 10 us slowest-CTA tail; final work 1.35 us), tried list (last-CTA, copies, splits, SEGK, yield, dynamic scheduler, ready) | ESTIMATED save 0.5–1.7 (v16) / 1–4 (v32) us; even the survey's 3–5 us = +0.6–1.0 % attention, +0.07–0.11 % decode | NOT BUILT (gate +5 % attention / +1 % decode) | a way to cut the 10 us slowest-CTA imbalance without the dynamic scheduler's register cost |
