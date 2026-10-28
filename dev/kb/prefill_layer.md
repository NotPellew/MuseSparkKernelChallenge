# Knowledge Base: `muse_prefill_layer`

Prefill layer problem knowledge base. Tracks all experiments, measured results, architectural decisions, and agent contexts across NotPellew's campaign.

---

## 1. Current State

### Rebase candidate (not submitted, 2026-10-28)

`problems/prefill_layer/rebase/cand_vj_hard1.py` md5 `56236d80a81850936abf15f13f369334` is the frozen rebase file. Check `8ea3e7d8aeb143fb` passed **1.698× [1.673, 1.724]**, score_us 228142.57, prepare_s 52.811, 5/5. It is base plus one sm_90 `fence.proxy.async.shared::cta` in `rel_sync()` before the empty arrive. Dev-box abstat geomean B/A 1.0525, REAL LOSS on every scored shape, A/A band ±0.20%. The fence stays. `cand_vj_base.py` check `76bc6f9c` (1.7917×) is not the freeze. Not submitted. The board row below is unchanged.

### Active Board Row
- **File**: `problems/prefill_layer/r10/cand_r10_f5.py`
- **MD5**: `a69669d4383494feddc27fce6fa79bed`
- **Job ID**: `eb5ae001cc3149f1` (Scored run, 2026-10-27 17:41 UTC)
- **Score**: **1.4986×** speedup (`score_us`: 258511.72 µs, printed CI: [1.476, 1.521], rank 184)
- **Source**: `NOTES.md:632`, `problems/prefill_layer/NOTES.md:8-25`

### Best Candidates
| Candidate File | MD5 | Check / Run ID | Score / Speedup | Review Status | Notes |
|---|---|---|---|---|---|
| `problems/prefill_layer/r10/cand_r10_f5.py` | `a69669d4383494feddc27fce6fa79bed` | `b3a3a19af0664650` | 1.4946× (259201.95 µs) | DeepSeek CLEAN, GLM-5.3 CLEAN | Exact check 5/5 passed. Active board code (`dev/research/deepseek_presubmit_prefill_f5.md`, `dev/research/glm_presubmit_prefill_f5.md`). |
| `problems/prefill_layer/r10/cand_r10_f5.py` | `a69669d4383494feddc27fce6fa79bed` | `eb5ae001cc3149f1` | 1.4986× (258511.72 µs) | Verified | Active board row. Scored run (`NOTES.md:632`). |
| `problems/prefill_layer/r11/cand_r11_lab1.py` | `3c26abbf8d6ad0eff389e6614799d919` | `a8a0cda8836b4c9a` | 1.5234× (254307.55 µs) | Lab only (never submit) | Timed path is byte-identical to `f5`. The 1.523× vs 1.4986× difference is consistent with judge run-to-run noise, not evidence of a kernel gain (`NOTES.md:640`). [audit 10-27: was "pure judge run-to-run noise"; source job a8a0cda8836b4c9a / `problems/prefill_layer/NOTES.md:1`] |
| `problems/prefill_layer/r10/cand_r10_lab4.py` | `86823286...` | `726958798bee436b` | 1.4791× (261909.98 µs) | Clean | Lab 4 candidate where KPS2 pair won and was promoted to `f5` (`problems/prefill_layer/NOTES.md:8`). |
| `problems/prefill_layer/cand_r10_f4.py` | `...` | `06a520c9` / `d60fc443` | 1.4838× / 1.4652× | Kimi CLEAN | Prior board row (`dev/research/kimi_presubmit_prefill_r10_f4.md`). |
| `problems/prefill_layer/cand_r8_f2.py` | `...` | `25f81651` / `773bf78c` | 1.3933× / 1.4235× | Clean | Round 8 frozen baseline (`problems/prefill_layer/NOTES.md:50`). [audit 10-27: was "source NOTES:45"; source `problems/prefill_layer/NOTES.md:50`] |
| `problems/prefill_layer/cand_r6_f2.py` | `...` | `9f1d82a3` / `b981734b` | 1.3180× / 1.3755× | Clean | Round 6 frozen baseline (4.37% delta on identical code!) (`dev/research/NOISE_LEDGER_2026-10-27.md:221`). [audit 10-27: was "source NOISE:205"; source `dev/research/NOISE_LEDGER_2026-10-27.md:221`] |

### In-Flight Lanes
- **Prefill Optimization Round**: Currently paused. Standalone prefill does not move the overall leaderboard rank (which tracks `muse_decode_layer` rank) (`dev/research/ideas/BACKLOG_2026-10-27.md:12`). Work prioritized after the decode-step lanes. Scheduled H200 task P4 (NCU probe of 16K grouped GEMM) remains in queue.

---

## 2. TRIED Ledger

Grouped by architectural theme.

### Theme A: Initial Exploration & Dequantization Architectures (R1–R4)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| P-01 | Baseline uncompressed layer | Stock starter scripts | Check `f41c1f6729464776` (`sweep1`) | 1.013× | ADOPTED | Initial working baseline | Superseded | `problems/prefill_layer/NOTES.md:79-89` [audit 10-27: was "source NOTES:30"; source `problems/prefill_layer/NOTES.md:79-89`] |
| P-02 | Sweep 2 candidate | `cand_sweep2.py` | Check `80a598265ccc428c` | FAILED | REJECTED | Crash on timed shape B1 ctx0 full T=16384 | Never | `problems/prefill_layer/NOTES.md:91-105` [audit 10-27: was "source NOTES:32"; source `problems/prefill_layer/NOTES.md:91-105`] |
| P-03 | Standalone PyTorch dequant pass | `cand_f1_nw.py` | Checks `499dfae8` / `f389dcd4` | 1.2284× / 1.2145× | ADOPTED | Established separate dequant box + dense GEMM architecture | Superseded by R4 | `dev/research/NOISE_LEDGER_2026-10-27.md:219` [audit 10-27: was "source NOISE:203"; source `dev/research/NOISE_LEDGER_2026-10-27.md:219`] |
| P-04 | Hybrid dequant + quack BF16 GEMM | `cand_r4_f4.py` | Checks `15f2918c` / `1f1d5972` | 1.2841× / 1.2781× | ADOPTED | Replaces standard cuBLAS with quack grouped GEMM | Base for R6 | `dev/research/NOISE_LEDGER_2026-10-27.md:220` [audit 10-27: was "source NOISE:204"; source `dev/research/NOISE_LEDGER_2026-10-27.md:220`] |

### Theme B: Grouped GEMM Scaling & Pipeline Tuning (R6–R8)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| P-05 | Pre-gathered GEMM1 dispatch | `cand_r6_f1.py` / `f2.py` | Checks `9f1d82a3` / `b981734b` | 1.3180× / 1.3755× | ADOPTED | Overlaps token gather with activation quantization | Base for R8 | `problems/prefill_layer/NOTES.md:52-54` [audit 10-27: was "source NOTES:40"; source `problems/prefill_layer/NOTES.md:52-54`] |
| P-06 | MoE GEMM schedule at T=753/16K | `cand_r8_f2.py` | Checks `25f81651` / `773bf78c` | 1.3933× / 1.4235× | ADOPTED | Tuned tile configurations for short vs long sequence prefill | Base for R10 | `problems/prefill_layer/NOTES.md:50` [audit 10-27: was "source NOTES:45"; source `problems/prefill_layer/NOTES.md:50`] |
| P-07 | Lab 4 pre-gathered GEMM variants | `cand_r8_lab4.py` | Check `a6f249477a20417f` | 1.4061× | ADOPTED | Pre-gathered inputs at T=3012 (128,192,2,1,1,1) | Merged into r8_f2 | `problems/prefill_layer/NOTES.md:606-617` [audit 10-27: was "Check r8_lab4, 1.41×"; source job a6f249477a20417f] |

### Theme C: Round 10 KPS2 MoE Tuning (`cand_r10_f5`)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| P-08 | 14 ckw variant sweep on SM90 | `cand_r10_lab4.py` | Check `726958798bee436b` | 1.4791× | ADOPTED | Variants #2/#3 (KPS2 pair) achieved 201 regs / 0 spills / 169 KB smem | Promoted to f5 | `problems/prefill_layer/NOTES.md:8` |
| P-09 | Freeze KPS2 candidate (`f5`) | `cand_r10_f5.py` | Scored `eb5ae001cc3149f1` | **1.4986×** (check 1.4946×) | ADOPTED | Won on t1 s (1.458×), t4 s (1.551×), t1 f (1.295×); board row swap | Active board row | `NOTES.md:632` |
| P-10 | Pre-filtering frozen configs | `cand_r10_f4.py` | Scored `d60fc443` | 1.4652× (check 1.4838×) | ADOPTED | Pinned stable heuristic dispatch table | Superseded by f5 | `dev/research/NOISE_LEDGER_2026-10-27.md:223` [audit 10-27: was "source NOISE:207"; source `dev/research/NOISE_LEDGER_2026-10-27.md:223`] |

### Theme D: Fused MoE Engines vs Dequant Box (R11 A/B Experiment)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| P-11 | All-ckw (0,1) fused W4A16 engine | `cand_r11_lab1.py` (H200) | Check `a8a0cda8836b4c9a` | 1.12×–1.18× slower | REFUTED | Fused cp.async ring is ALU-bound compared to dequant + quack | Never | `NOTES.md:640` |
| P-12 | All-ckw (2,3) fused W4A16 engine | `cand_r11_lab1.py` (H200) | Check `a8a0cda8836b4c9a` | 1.11×–1.15× slower | REFUTED | Lacks tensor core throughput of isolated BF16 grouped GEMM | Never | `NOTES.md:640` |
| P-13 | r20 Fh hot-only fused engine | `cand_r11_lab1.py` (H200) | Check `a8a0cda8836b4c9a` | 1.50×–1.69× slower | REFUTED | Grid-wide spinning barrier deadlocks with concurrent cold GEMMs | Never with side-streams | `NOTES.md:640` |

### Theme E: Disproved Hypotheses & Rule Risks
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| P-14 | Softmax `ex2.approx.f16x2` + no-max | Softmax vectorization | SASS compilation / bound | NaN / 2× MUFU | REFUTED | nvcc emits 2× MUFU + PRMT; logit 43.8 overflows fp16 (65504) | Only with new hardware/SASS evidence; no-max remains invalid | `dev/research/ideas/VERIFY_prefill_2026-10-27.md:43-68` [audit 10-27: was "revisit sm_100+ and stale source line"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:43-68`] |
| P-15 | TMA on ckw MoE kernels (`ckw2`) | Bulk TMA loads | R10-4 H200 lab | All four variants slower; e.g. 221/345 µs vs 201/312 µs | REJECTED | The cp.async ring was not the limiter; TMA did not improve consumer latency | Never | `problems/prefill_layer/NOTES.md:841-846,899-901` [audit 10-27: was "unspecified slower / misalignment rationale / NOTES:1"; source `problems/prefill_layer/NOTES.md:841-846,899-901`] |
| P-16 | Swapping on sub-3% check gains | Candidate promotion | Group route analysis | Max delta 4.37% | REJECTED | Prefill identical-file pairs move by up to 4.37% from judge noise | Minimum N=3 checks | `dev/research/NOISE_LEDGER_2026-10-27.md:221-225,239-241` [audit 10-27: was "source NOISE:205"; source `dev/research/NOISE_LEDGER_2026-10-27.md:221-225,239-241`] |

### Theme F: vjeux rebase (2026-10-28)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| P-VJ-BASE | Rebase onto vjeux `muse_prefill_layer.py`, unmodified kernel | `problems/prefill_layer/rebase/cand_vj_base.py` md5 `9a3884c8f5ac016e35815c6e7c337851` | judge check `76bc6f9c3f55495d`; barrier audit of 34 `named_bar_sync` sites | **1.7917× [1.765, 1.819]**, pass, 5/5, prepare_s 54.248 | **FROZEN**. NEUTRAL vs published vjeux 1.798× (−0.35%, inside 3%). About +19.6% vs board 1.4986×. Not submitted | Header, license, and one `prepare_s` print only. Audit found no two-PC barrier. No K1 edit | Job `0211`: sliding q_len 300 and full q_len 753 synccheck clean (reference ok, no divergent barrier). Page-64 outliers did not finish in 45 minutes. FlashAttn `+0xc670` is upstream, in prepare's validator. No hard file. Extras only via `abstat.py` with no per-shape REAL LOSS | `problems/prefill_layer/rebase/NOTES.md` |

---

## 3. Do Not Retry (Structural Measured Losses)

- **Deleting the Dequantization Box with Fused W4A16 MoE Engines** (`problems/prefill_layer/NOTES.md:1`, `NOTES.md:640`, check `a8a0cda8836b4c9a`):
  Every fused W4A16 engine lost decisively against the dequant box + quack BF16 grouped GEMM at $T=3012$ and $T=16384$. All-ckw variants ran 1.11×–1.18× slower; the r20 Fh engine ran 1.50×–1.69× slower because its persistent grid-wide spin conflicts with side-stream cold GEMMs. The dequant box stays.
- **Unscaled / No-Max FP16 Softmax** (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:43-68`, `dev/research/ideas/BACKLOG_2026-10-27.md:79`):
  Logits reach ~43.8 in the judge's input distribution. Without tracking the running maximum, $e^{43.8} \approx 1.05 \times 10^{19} \gg 65504$, causing immediate overflow to infinity, NaN generation, and check failure. No-max FP32 also drops scores about 16 nats below the row max. [audit 10-27: was "nonexistent dev/research/VERIFY_prefill path and FP16-only rationale"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:59-66`]
- **Packed `ex2.approx.f16x2` on SM90** (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:53-57`):
  sm_90a lacks hardware support for vector half2 exp; nvcc decomposes it into two `MUFU.EX2.F16` instructions and a `PRMT` byte permutation, saving zero cycles.
- **TMA on ckw MoE Kernels (`ckw2`)** (`problems/prefill_layer/NOTES.md:841-846,899-901`):
  All four TMA variants were slower than the plain cp.async ring (for example 221/345 µs versus 201/312 µs cold-alone); the ring was not the limiter. [audit 10-27: was "unspecified degradation, cited NOTES:1"; source `problems/prefill_layer/NOTES.md:841-846`]
- **Boundary recompute (`rc`, 1-D and 2-D)**: measured slower on H200: 16K 839.6 → 927–955 µs alone and 941 µs in situ; 3012 168 → 184 µs; 753 51 → 56 µs. Epilogue fusion is a different, still-open idea. [audit: added] Source `dev/research/ideas/IDEAS_prefill_2026-10-27.md:646-655` / `dev/research/ideas/VERIFY_prefill_2026-10-27.md:107`]
- **`cp.async` + `.L2::cache_hint` + `createpolicy`**: illegal instruction on H200 in R10-6; do not reuse that cache-policy path. [audit: added] Source `dev/research/ideas/IDEAS_prefill_2026-10-27.md:652-654`]
- **Pre-gathering tokens per expert at 16K**: the copy exceeded the GEMM gain in R8-4. Rectangular per-expert M remains a separate unmeasured design. [audit: added] Source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:109`]
- **Hand-written dense GEMM for the current 660–790 TF range**: Round 1/R4 found no headroom over the library; this does not prohibit the narrow t1-full QKV algorithm search in REVISIT. [audit: added] Source `dev/research/ideas/IDEAS_prefill_2026-10-27.md:657` / `dev/research/ideas/VERIFY_prefill_2026-10-27.md:123`]
- **Boundary streaming hints / `evict_first`**: neutral to worse in R6/R8-4. [audit: added] Source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:107`]
- **Persistent whole-layer megakernel**: measured 2 µs slower than PDL + 32 KB pre-stage. [audit: added] Source `dev/research/ideas/BACKLOG_2026-10-27.md:75-80` / `dev/research/ideas/IDEAS_prefill_2026-10-27.md:658`]
- **Promoting Candidates on Single Check Gains $< 3.0\%$** (`dev/research/NOISE_LEDGER_2026-10-27.md:200-245`):
  Prefill exhibits massive cross-run variance (up to 4.37% overall delta and 15.4% per-shape delta on identical code). Never swap or submit a candidate based on a single check without at least $N = 3$ confirmations.

---

## 4. REVISIT (Ranked Priorities)

1. **P5: t1-full QKV Split-K Optimization**:
   - **Why promising**: The current splitK qkv costs about 77 µs against a 29 µs floor. This is the only dense-GEMM dispatch case retained by the verifier; the general sweep was dropped (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:123,157`). [audit 10-27: was "general long-sequence split-K rationale"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:123`]
   - **Expected gain**: About +0.4% if the call reaches the floor (estimate, Grok verifier). [audit 10-27: was "+0.4% to +0.8%"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:123,157`]
   - **Trigger condition**: Implement the missing prefill cuBLASLt heuristic path, then require ≥30 µs saved on a graph replay before a judge check (`problems/prefill_layer/NOTES.md:25`). [audit 10-27: was "standalone check next"; source `problems/prefill_layer/NOTES.md:25` / `dev/research/ideas/VERIFY_prefill_2026-10-27.md:123`]
   - **Cheapest next measurement**: H200 heuristic enumeration and A/B graph replay on t1-full; no judge check until that wins. This is new kernel/host work, not an existing lab row (`problems/prefill_layer/NOTES.md:25`). [audit 10-27: was "A/B split-K tile without noting missing machinery"; source `problems/prefill_layer/NOTES.md:25`]
2. **P2 (Epilogue leg): One Boundary Epilogue (take $f$ from `_wsum`)**:
   - **Why promising**: Fuses residual accumulation with RMSNorm/boundary, eliminating a full memory read/write pass over $T=16384$ sequence chunks.
   - **Expected gain**: +1.0% to +2.0% prefill score if the bytes disappear at the same bandwidth (estimate, DeepSeek; corrected and retained by Grok). [audit 10-27: was "unlabelled estimate"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:122`]
   - **Trigger condition**: H200 micro must improve the boundary pair by at least 25%; do not begin with a judge check.
   - **Cheapest next measurement**: H200 microbenchmark at $T=16384$.
3. **P4: NCU Probe of 16K Grouped GEMM Throughput**:
   - **Why promising**: One in-situ calculation gives ~492 TFLOP/s versus 755–781 TFLOP/s in an isolated lab, but route counts and routing distributions differ; first reproduce the rate at the real ft-ctx0 histogram (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:120,159`). [audit 10-27: was "certain 35% deficit"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:120`]
   - **Expected gain**: About +2.9% if 16K MoE really falls 20%; do not add this to the now-refuted fused-engine gain (estimate, Grok verifier). [audit 10-27: was "+3.0% to +6.0%"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:120`]
   - **Trigger condition**: Scheduled slot during tonight's H200 session (shares O3 slot).
   - **Cheapest next measurement**: One quack replay and NCU profile at the real ft-ctx0 route histogram; a result near 700 TF retires this item (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:159`). [audit 10-27: was "generic 10-minute profile"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:159`]
4. **P6: Fine-Grained MoE K1 $\to$ K2 Pipelining with CUDA Events (DISPUTED, Low Priority)**:
   - **Why promising**: DeepSeek proposes per-expert overlap, but the current layer has only ~70 µs of total overlap and hot/cold streams serialize at the SM. Grok recommends no build unless an existing timeline shows a real gap (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:124`). [audit 10-27: was "unqualified promising multi-stream pipeline"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:124`]
   - **Expected gain**: 0 to +2.7% (estimate, DeepSeek; disputed by Grok, whose corrected range is 0 to +0.5%). [audit 10-27: was "0 to +2.7% without Grok's corrected range"; source `dev/research/ideas/BACKLOG_2026-10-27.md:72` / `dev/research/ideas/VERIFY_prefill_2026-10-27.md:124`]
   - **Trigger condition**: An already-captured nsys timeline exposes usable K1-end/K2-start gaps; P4 does not decide this item. [audit 10-27: was "after P4"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:124`]
   - **Cheapest next measurement**: Read an existing nsys timeline if available; do not build or spend a judge check on speculation (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:124`). [audit 10-27: was "dedicated H200 nsys"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:124`]
5. **P8: Optional `_wsum` → K2 Epilogue H200 Micro (Replaces the Dropped General Dispatch Sweep)**:
   - **Why promising**: Removing about 65% of `_wsum` could help, but FP32 atomics over T×8192 are a contention risk and a single judge check cannot resolve the gain under router noise. The general per-shape dense dispatch matrix was dropped; P5 above is its only surviving leg (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:125,170-171`). [audit: added]
   - **Expected gain**: About +0.7% at best (estimate, Grok verifier). [audit: added] Source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:125`]
   - **Trigger condition**: A contention-aware design and an H200 micro win; not a standalone judge-check candidate.
   - **Cheapest next measurement**: H200 micro at T=3012, only after higher-priority items. [audit: added] Source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:125,170`]

---

## 5. Lessons & Rules Learned

- **Extreme Noise Dynamics** (`dev/research/NOISE_LEDGER_2026-10-27.md:200-245`):
  - Prefill is the most volatile workload in the competition:
    - Same-code median pairwise difference: **1.3%**; p90: **4.2%**; max observed: **4.37%**.
    - Identical-file pairs `cand_r6_f2` (4.37%) and `cand_r10_lab2` (4.09%) moved by over 4% without any code edits.
    - Single shapes swing by up to **15.4%** in runtime and **7.9%** in speedup across runs.
  - **Mechanism**: Prefill processes massive sequence chunks ($q = 16,384$) combined with MoE routing. Because token-to-expert router logits are redrawn randomly per run seed, expert token loads and chunk boundary alignments fluctuate significantly.
  - **Decision Rule**: **Threshold $X = 3.0\%$ (4.5% tail). Minimum $N = 3$ checks required** before believing any delta under 4%.
- **Dequant Box vs Fused Engine Trade-Off**:
  - On large sequence counts ($T \ge 3012$), separate dequantization to BF16 followed by a specialized grouped GEMM (`quack`) outperforms fused W4A16 kernels. Tensor cores achieve higher sustained utilization on clean BF16 tiles than on complex fused instruction streams.
- **Scoring Formula Validation** (`dev/research/ideas/BACKLOG_2026-10-27.md:104`):
  - The judge score is evaluated strictly according to the three-load formula in TASK.md (`replica_core.aggregate`). Intermediate `ft_*` shapes carry 2.8×–4.3× lower weight in the true objective function than naive unweighted geometric means.

---

## 6. Agent Context & Handoffs

### Opus Prefill Agent
- **Active Window**: 2026-10-23 through 2026-10-26.
- **Working Tree**: `problems/prefill_layer/`, `r4/`, `r6/`, `r8/`, `r10/`.
- **Primary Handoff File**: `problems/prefill_layer/NOTES.md:8-35`, `PRESUBMIT_opus_r10_f4.md`.
- **Final Delivered State**: Shipped `cand_r10_f5.py` (scored 1.4986× as `eb5ae001cc3149f1`, exact check 1.4946× as `b3a3a19af0664650`). Incorporated KPS2 pair for MoE dispatch.
- **Resume-From-Here**:
  Prefill is currently in holding pattern because standalone wins do not influence the overall board rank (which tracks `decode_layer`). When resuming, execute work item P5 (t1-full QKV split-K) and investigate P4 (16K grouped GEMM throughput gap) on the H200 dev session.

### Grok 4.7 Prefill Lane
- **Active Window**: 2026-10-27 (~17:40–18:00 UTC).
- **Working Tree**: `problems/prefill_layer/r11/`.
- **Primary Handoff File**: `problems/prefill_layer/NOTES.md:1-7`, `NOTES.md:640`.
- **Final Delivered State**: Evaluated fused W4A16 MoE engines in check `a8a0cda8836b4c9a` (1.5234×, timed path = f5). Demonstrated that all fused engines regress against the dequant box hybrid, closing backlog item P1.
