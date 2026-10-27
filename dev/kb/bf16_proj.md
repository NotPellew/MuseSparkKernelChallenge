# Knowledge Base: `muse_bf16_proj`

Dense projections problem knowledge base. Tracks all experiments, measured results, architectural decisions, and agent contexts across NotPellew's campaign.

---

## 1. Current State

### Active Board Row
- **File**: `dev/r12/cand_r12_a.py`
- **MD5**: `fb6958060bac55180b4e5bd698186ef2`
- **Job ID**: `9a6aabaa811e487f` (Scored run, 2026-10-27 15:27 UTC)
- **Score**: **1.3763×** speedup (`score_us`: 3509.87 µs, rank 243)
- **Source**: `NOTES.md:589`, `dev/r12/NOTES.md:450`, `dev/research/NOISE_LEDGER_2026-10-27.md:107`

### Best Candidates
| Candidate File | MD5 | Check / Run ID | Score / Speedup | Review Status | Notes |
|---|---|---|---|---|---|
| `dev/r12/cand_r12_a.py` | `fb6958060bac55180b4e5bd698186ef2` | `a2299f3c4d3b4a3f` | **1.3942×** (3464.99 µs) | DeepSeek CLEAN, Kimi CLEAN, Audit H9 CLEAN | Exact check 9/9 passed. Pooler m=128/256 cuBLASLt freezes installed. Fast-node draw (`dev/research/kimi_presubmit_bf16_r12a.md`). |
| `dev/r12/cand_r12_a.py` | `fb6958060bac55180b4e5bd698186ef2` | `9a6aabaa811e487f` | 1.3763× (3509.87 µs) | Verified | Active board row. Scored run. |
| `dev/r11/cand_r11_b.py` | `2543c8d7b04ef121db8fa597a56650bc` | `22ea3f25cceb483b` | 1.3665× (3535.22 µs) | Kimi CLEAN | Prior board row (`dev/research/kimi_presubmit_bf16_r11b.md`). Check `4690c5a3` = 1.3608×. |
| `dev/r10/cand_r10_d.py` | `15e2ca82...` | `cd6e4644` / `d3d1b9aa` | 1.3588× / 1.3513× | Clean | Round 10 frozen baseline (`dev/r10/NOTES.md`). |
| `dev/cz7/cand_cz7_f3.py` | `3cc89f4b...` | `346fc3eb` / `9f74265e` | 1.3355× / 1.3419× | Clean | 12-bit lskc compression baseline (`dev/cz7/NOTES.md`). |
| `dev/r3/cand_r3f1_frozen.py` | `...` | `b5810d1e` / `b8f8c3c2` | 1.2771× / 1.2894× | Clean | Route group `r3f1-table` across 8 runs (`NOISE_LEDGER_2026-10-27.md:110`). |

### In-Flight Lanes
- **Grok 4.7 BF16 Lane**: Completed Lab 5 check `7aec9601928249de` (1.3725×, nothing adopted: compressed `o` and 24-bit router refuted). Tonight's E0 NCU session on H200 scheduled to measure small-m ($m \le 32$) lsk/lzk stalls (`dev/r12/NOTES.md:760-800`).

---

## 2. TRIED Ledger

Grouped by architectural theme.

### Theme A: Early Baselines & Triton Implementations (R1, R2, R3)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-01 | Initial PyTorch / cuBLAS baseline | Stock `F.linear` fallback | OKC check | 1.000× | ADOPTED | Baseline reference for problem | Never | `NOTES.md:120` |
| B-02 | Triton dense GEMV/GEMM | `dev/r2/` kernels | Check `4b919c39` (`cand_r2g`) | 1.2697× | ADOPTED | Replaced cuBLAS on small batch slices ($m \le 16$) | Superseded by R3 | `dev/r2/NOTES.md` |
| B-03 | Frozen route table R3f1 | `cand_r3f1_frozen.py` | Check `b5810d1e` / `b8f8c3c2` | 1.2771× / 1.2894× | ADOPTED | Stable frozen table across all 30 evaluated shapes | Superseded by cz7 | `dev/research/NOISE_LEDGER_2026-10-27.md:105` |

### Theme B: Weight Compression Formats (cz7, lskc, lzk)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-04 | 12-bit linear scale code (`lskc`) | `dev/cz7/cand_cz7_f3.py` | Check `346fc3eb` / `9f74265e` | 1.3355× / 1.3419× | ADOPTED | Squeezed weight memory traffic by 25% on pooler/qkv ($m \le 16$) | Base for R10 | `dev/cz7/NOTES.md` |
| B-05 | 12-bit zero-overhead `lzk` kernel | `dev/r10/cand_r10_d.py` | Check `cd6e4644` | 1.3588× | ADOPTED | Inline CUDA dequantization during global memory load | Base for R11 | `dev/r10/NOTES.md` |
| B-06 | Compressed lskc for `o` at K=1024 | `cand_r12_lab5.py` (E1) | Check `7aec9601928249de` | 1.13×–2.6× slower | REJECTED | K=1024 leaves 8 K-split warps only two 64-wide chunks; ALU cost outweighs byte cut | Never at K=1024 | `NOTES.md:664` |
| B-07 | Compressed lskc for qkv/unp at m=32 | `cand_r12_lab5.py` (E1) | Check `7aec9601928249de` | 1.87×–5.82× slower | REJECTED | High decompression overhead on medium batch sizes | Never | `NOTES.md:664` |
| B-08 | 24-bit router split (B5) | `cand_r12_lab5.py` (B5) | Check `7aec9601928249de` | ~3× slower at $m \le 32$ | REFUTED | Decode latency (14–16 int ops/elem) dwarfs memory reduction on tiny tensors | Never | `NOTES.md:664` |

### Theme C: cuBLASLt Algorithm Sweeps & Freezes (R11, R12)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-09 | Router $m=0$ guard & clean table | `dev/r11/cand_r11_b.py` | Scored `22ea3f25cceb483b` | 1.3665× | ADOPTED | Eliminates edge-case fallback and stabilizes dispatch | Base for R12 | `dev/research/kimi_presubmit_bf16_r11b.md` |
| B-10 | cuBLASLt freeze for pooler 128/256 | `dev/r12/cand_r12_a.py` | Scored `9a6aabaa811e487f` | 1.3763× (check 1.3942×) | ADOPTED | Replaces split-K reduce algorithms with non-reducing LT descriptors | Active board row | `NOTES.md:589`, `dev/r12/NOTES.md:450` |
| B-11 | No-reduce qkv128/poo128 sibling algos | `cand_r12_lab2.py` (L2) | Check `9085c5444b1a463d` | 1.3705× (ratio 1.7337) | REJECTED | Same-tile `LTt:66/28/k1r0` was 1.73× slower than installed split-K 4 algo | Never | `dev/r12/NOTES.md:347` |
| B-12 | Lab 3 candidate freeze | `cand_r12_lab3.py` (B) | Check `6771fc588ad440b2` | 1.3839× | ADOPTED | Confirmed LT installation gains across node draws | Merged into r12_a | `dev/r12/NOTES.md:248` |

### Theme D: Router Architectures & Reductions
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-13 | In-kernel `rk_zero` / first-writer (B4) | First-writer atomic zero | H200 session (15:42 UTC) | 1.22×–1.25× slower | REFUTED | First-writer synchronization severely serializes router tiles | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:28` |
| B-14 | Router re-tile 16 → 132 CTAs (I4) | Grid restructuring | Structural verification | Premise false | REFUTED | Geometry premise wrong: S=8 already launches 128 CTAs; `_tmap` splits 16–33 | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:126` |

### Theme E: Hand-Written Kernels vs cuBLAS at $m \ge 128$
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-15 | Wide WGMMA tile + fused reduce (B6) | BN=128, S=2 SM90 kernel | H200 session (15:42 UTC) | 4.7× / 7.6× slower | REFUTED | Register pressure (255 regs + 272 B stack spills) catastrophically thrashes local memory | Zero-spill compiler | `dev/research/ideas/BACKLOG_2026-10-27.md:30` |
| B-16 | Sliced unpooler one-shot W issue (U1) | 132-CTA prologue | H200 job `0066` | 1.16×–3.06× slower | REFUTED | Unpooler m=1 1.16× slower, m=8 3.06× slower; memory controller saturation | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:35` |
| B-17 | Stream-K G=132 / split-K=2 (U2) | qkv m=256 stream-K | H200 job `0066` | 1.50×–3.27× slower | REFUTED | Stream-K fix-up epilogue overhead exceeds benefits vs tuned cuBLASLt | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:36` |
| B-18 | Byte-bound m=128 on TMA kernel (U3) | ('o', 128) on `_tma_kernel` | H200 job `0066` | 0.9969× (1.35× slower at 65) | NEUTRAL | Ties cuBLAS at 128, heavily loses on non-exact shapes | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:37` |

### Theme F: Cache Hierarchy & Memory Hints
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-19 | Cache bypass hints (B10) | `evict_last` x, `evict_first` W | H200 O5b NCU profile | No traffic reduction | REFUTED | x is ~95% L2-resident (1%–6% of DRAM traffic); memory bus is already saturated | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:34` |
| B-20 | RBW=4 access patterns | 4-byte read patterns | Historical sweeps (cz7/r7) | 2–8 µs loss | REJECTED | Repeatedly failed in cz7 C115/C116, r7 Z13/Z15, and tough wstream | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:126` |

---

## 3. Do Not Retry (Structural Measured Losses)

- **24-bit router split (B5)** (`NOTES.md:664`): Benchmarked on judge H200 (`7aec9601928249de`) at ~3× slower for all $m \le 32$. Bit unpack ALU instructions (14–16 integer operations per element) overwhelm the 25% memory traffic reduction.
- **In-kernel first-writer `rk_zero` (B4)** (`dev/research/ideas/BACKLOG_2026-10-27.md:28`): Tested on H200 at 15:42 UTC; ran 1.22×–1.25× slower at $m=32, 128, 256$. The synchronization barrier inside the atomic update destroys CTA parallelism.
- **Hand-written WGMMA tiles for $m \ge 128$ (B6)** (`dev/research/ideas/BACKLOG_2026-10-27.md:30`): BN=128, S=2 kernel resulted in 255 registers and 272 bytes of stack spilling, running 4.7× to 7.6× slower than cuBLAS on pooler $m=128/256$.
- **132-CTA one-shot weight issue for unpooler (U1)** (`dev/research/ideas/BACKLOG_2026-10-27.md:35`): Tested in H200 job `0066`. Ran 1.16× slower at $m=1$ and 3.06× slower at $m=8$.
- **Stream-K grid restructuring for qkv $m=256$ (U2)** (`dev/research/ideas/BACKLOG_2026-10-27.md:36`): Tested in H200 job `0066`. Ran 1.50×–3.27× slower than cuBLAS due to excessive fix-up tile overhead.
- **Compressed lskc on short-K / small shapes (E1)** (`NOTES.md:664`): Evaluated in check `7aec9601928249de`. `o` at $K=1024$ was 1.13×–2.6× slower; qkv at $m=32$ was 1.87×–5.82× slower; unpooler at $m=1/8$ was 1.87×–4.43× slower.
- **L2 cache eviction hints (`evict_first`/`evict_last`) (B10)** (`dev/research/ideas/BACKLOG_2026-10-27.md:34`): NCU counters (O5b) proved activation tensor $x$ is already ~95% L2-resident, making cache eviction hints ineffective.

---

## 4. REVISIT (Ranked Priorities)

1. **E0: NCU Stall Attribution of Small-m ($m \le 32$) lsk/lzk Kernels**:
   - **Why promising**: 83% of the performance gap separating us from the public leader (1.5186×) is concentrated at $m \le 32$ (7.37 of 8.87 board percentage points). The rivals convert identical 12-bit weights at 65%–79% of bus speed, while our kernels achieve only 57%–71% (`dev/research/BF16_GAP_vs_public_2026-10-27.md:12-25`).
   - **Expected gain**: +5.0% to +8.0% overall score if kernel efficiency is brought to the 75% floor.
   - **Trigger condition**: Tonight's scheduled H200 NCU session.
   - **Cheapest next measurement**: 15 minutes of NCU profiling on pooler $m=16, 32$ and qkv $m=1$.
2. **B7: Length-Limited Prefix Code on 4-Bit Plane**:
   - **Why promising**: Kimi K2.8 offline analysis confirms code plane entropy is 10.68–10.76 bits (down from 12 bits) with a global length-limited prefix code (max len 8, 256-entry table), achievable at only 3.0–3.7 instructions per byte (`dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md`).
   - **Expected gain**: +0.9% to +1.5% overall score.
   - **Trigger condition**: Offline CPU simulator validates decompression throughput.
   - **Cheapest next measurement**: CPU simulation of table lookup cost on pooler $m=1, 8$.
3. **B3: Pooler $m=128$ Split-K Reduce Elimination**:
   - **Why promising**: cuBLAS `splitKreduce` accounts for 3.3 µs (13.9% of shape runtime). The non-reducing sibling algorithm `66,21,1,0,0,3,35,0,5` was identified in Lab 2 (`dev/r12/NOTES.md:347`).
   - **Expected gain**: ~+0.5% overall score.
   - **Trigger condition**: Paired A/B measurement shows ratio $\le 0.97$.
   - **Cheapest next measurement**: Single OKC check of the pinned descriptor.
4. **B2: QKV $m=128$ cuBLAS SplitKreduce Optimization**:
   - **Why promising**: cuBLAS `splitKreduce` takes 2.8 µs (18% of runtime) on qkv $m=128$.
   - **Expected gain**: ~+0.6% overall score.
   - **Trigger condition**: Success of B3 pooler freeze.
   - **Cheapest next measurement**: Fold into next candidate check.
5. **X1: Evaluation of Pre-Installed Image BF16 GEMMs**:
   - **Why promising**: Inspect whether the judge image has native deep_gemm or flashinfer SM90 routines pre-compiled that can accelerate $m=128/256$ shapes without prepare JIT penalties (`dev/research/ideas/BACKLOG_2026-10-27.md:46`).
   - **Expected gain**: +0% to +3.0% on upper-batch cases.
   - **Trigger condition**: 10-minute slot during H200 dev session.
   - **Cheapest next measurement**: Run probe script during H200 VM session.

---

## 5. Lessons & Rules Learned

- **Noise Profile** (`dev/research/NOISE_LEDGER_2026-10-27.md:101-135`):
  - `bf16_proj` has the lowest noise among all OKC problems: median pairwise run difference is **0.4%**, p90 is **1.0%**, and max observed delta is **1.30%**.
  - **Decision Threshold $X = 1.0\%$**: Two checks must differ by $> 1.0\%$ before concluding code changed performance.
  - Standard GEMMs ($\ge 8$ µs) correlate tightly ($r = +0.71\text{--}0.96$) between our code and SGLang; timing swings are common-mode clock/memory drift that cancels in the ratio. Short kernels ($< 8$ µs) suffer driver launch jitter.
- **Decompression vs Bandwidth Roofline** (`dev/research/BF16_GAP_vs_public_2026-10-27.md:30-60`):
  - Compression only pays off if decompression ALU cost is $< 10\text{--}14$ integer instructions per byte. On small matrices, ALU pipeline latency is serial and cannot be hidden behind memory stalls.
- ** cuBLASLt Dominance at Large $m$**:
  - For $m \ge 128$, cuBLASLt is heavily optimized for SM90 tensor cores. Custom kernels, WGMMA implementations, and Stream-K attempts consistently regressed by 1.5× to 7×.

---

## 6. Agent Context & Handoffs

### Grok 4.7 BF16 Lane
- **Active Window**: 2026-10-26 through 2026-10-27.
- **Working Tree**: `dev/r11/`, `dev/r12/`, `dev/cz7/`.
- **Primary Handoff File**: `dev/r12/NOTES.md:760-800`.
- **Final Delivered State**: Shipped `cand_r12_a.py` (scored 1.3763× as `9a6aabaa`, exact check 1.3942× as `a2299f3c`). Validated against all 9 correctness tests and nearby routes.
- **Resume-From-Here**:
  Execute the E0 NCU profile on H200 to inspect `long_scoreboard` stalls and memory request patterns on pooler $m=16/32$. Do not attempt further weight compression on short-K shapes without profiling evidence.
