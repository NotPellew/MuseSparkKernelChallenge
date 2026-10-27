# Knowledge Base: `muse_bf16_proj`

Dense projections problem knowledge base. Tracks all experiments, measured results, architectural decisions, and agent contexts across NotPellew's campaign.

---

## 1. Current State

### Active Board Row
- **File**: `dev/r12/cand_r12_a.py`
- **MD5**: `fb6958060bac55180b4e5bd698186ef2`
- **Job ID**: `9a6aabaa811e487f` (Scored run, 2026-10-27 15:27 UTC)
- **Score**: **1.3763×** speedup (`score_us`: 3509.87 µs, rank 243)
- **Source**: `NOTES.md:588`, `dev/r12/NOTES.md:237-250`, `dev/research/NOISE_LEDGER_2026-10-27.md:107` [audit 10-27: was "NOTES:589 and dev/r12/NOTES:450"; source `NOTES.md:588` / `dev/r12/NOTES.md:237-250`]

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
| B-10 | cuBLASLt freeze for pooler 128/256 | `dev/r12/cand_r12_a.py` | Scored `9a6aabaa811e487f` | 1.3763× (check 1.3942×) | ADOPTED | Replaces split-K reduce algorithms with non-reducing LT descriptors | Active board row | `NOTES.md:588`, `dev/r12/NOTES.md:237-250` [audit 10-27: was "source dev/r12/NOTES.md:450"; source `dev/r12/NOTES.md:237-250` / job 9a6aabaa811e487f] |
| B-11 | No-reduce qkv128/poo128 sibling algos | `cand_r12_lab2.py` (L2) | Check `9085c5444b1a463d` | 1.3705× | REJECTED | qkv128 same-tile ratio 1.7337; pooler128 no-reduce sibling ratio 1.6591 | Never for these descriptors | `dev/r12/NOTES.md:345-365` [audit 10-27: was "only qkv ratio and broad Never"; source `dev/r12/NOTES.md:345-365` / job 9085c5444b1a463d] |
| B-12 | Lab 3 candidate freeze | `cand_r12_lab3.py` (B) | Check `6771fc588ad440b2` | 1.3839× | ADOPTED | Confirmed LT installation gains across node draws | Merged into r12_a | `dev/r12/NOTES.md:248` |

### Theme D: Router Architectures & Reductions
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-13 | In-kernel `rk_zero` / first-writer (B4) | First-writer atomic zero | H200 session (15:42 UTC) | 1.22×–1.25× slower | REFUTED as built | Measured loss at m=32/128/256; a distinct per-slice last-arriver design remains open | Never for this first-writer design | `dev/research/ideas/BACKLOG_2026-10-27.md:19` [audit 10-27: was "unsupported serialization mechanism and broad Never"; source `dev/research/ideas/BACKLOG_2026-10-27.md:19` / `dev/research/BF16_GAP_vs_public_2026-10-27.md:337-344`] |
| B-14 | Router re-tile 16 → 132 CTAs (I4) | Grid restructuring | Structural verification | Premise false | REFUTED | Geometry premise wrong: S=8 already launches 128 CTAs; `_tmap` splits 16–33 | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:92-93` [audit 10-27: was "source line 126"; source `dev/research/ideas/BACKLOG_2026-10-27.md:92-93`] |

### Theme E: Hand-Written Kernels vs cuBLAS at $m \ge 128$
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-15 | Wide WGMMA tile + fused reduce (B6) | BN=128, S=2 SM90 kernel | H200 session (15:42 UTC) | 4.7× / 7.6× slower | REFUTED as built | 255 regs + 272 B stack spills; does not refute small-m WGMMA or a zero-spill redesign | Zero-spill compiler / different regime | `dev/research/ideas/BACKLOG_2026-10-27.md:21` [audit 10-27: was "broad WGMMA refutation"; source `dev/research/ideas/BACKLOG_2026-10-27.md:21` / `dev/research/BF16_GAP_vs_public_2026-10-27.md:300-311`] |
| B-16 | Sliced unpooler one-shot W issue (U1) | 132-CTA prologue | H200 job `0066` | 1.16×–3.06× slower | REFUTED | Unpooler m=1 1.16× slower, m=8 3.06× slower | Never for this prologue | `dev/research/ideas/BACKLOG_2026-10-27.md:26` [audit 10-27: was "memory-controller-saturation rationale and stale source line"; source `dev/research/ideas/BACKLOG_2026-10-27.md:26`] |
| B-17 | Stream-K G=132 / split-K=2 (U2) | qkv m=256 stream-K | H200 job `0066` | 1.50×–3.27× slower | REFUTED as built | Measured at m=160/192/256; does not refute every stream-K geometry | Never for G=132/split-K=2 | `dev/research/ideas/BACKLOG_2026-10-27.md:27` [audit 10-27: was "all stream-K / unsupported fix-up rationale"; source `dev/research/ideas/BACKLOG_2026-10-27.md:27`] |
| B-18 | Byte-bound m=128 on TMA kernel (U3) | ('o', 128) on `_tma_kernel` | H200 job `0066` | 0.9969× (1.35× slower at 65) | NEUTRAL | Ties cuBLAS at 128, heavily loses on non-exact shapes | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:28` |

### Theme F: Cache Hierarchy & Memory Hints
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-19 | Cache bypass hints (B10) | `evict_last` x, `evict_first` W | H200 O5b NCU profile | No traffic reduction available from x re-reads | REFUTED for this pooler scheme | x crosses DRAM once, about 1% of traffic at m=16/32 and 6% at m=256 | Never for this scheme | `dev/research/ideas/BACKLOG_2026-10-27.md:25` [audit 10-27: was "x 95% L2-resident / bus saturated"; source `dev/research/ideas/BACKLOG_2026-10-27.md:25` / `NOTES.md:597`] |
| B-20 | RBW=4 access patterns | 4-byte read patterns | Historical sweeps (cz7/r7) | 2–8 µs loss | REJECTED | Repeatedly failed in cz7 C115/C116, r7 Z13/Z15, and tough wstream | Never | `dev/research/ideas/BACKLOG_2026-10-27.md:92-93,101` [audit 10-27: was "source line 126"; source `dev/research/ideas/BACKLOG_2026-10-27.md:92-93,101`] |

### Theme G: Public MIT v18 hybrid (r13, 2026-10-27)
| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| B-21 | Per-shape hybrid of Nathen Fernandes v18 with r12 | `dev/r13_hybrid/cand_r13_hybrid_frozen.py` md5 `ff4ddc0f` | Lab `6862af53d06441cf` 1.5153× (sfo3b); exact `3e6185f471614511` 1.5286× (sfo3). 9/9 both. Prepare 176 s. | 1.5153× / 1.5286× vs board 1.3763× | ADOPTED | Leading candidate, not submitted. 27/30 scored shapes at paired net ratio ≤ 0.97 with numerics, extreme-input guard, and NaN-poison replay. r12 kept on pooler 128 (0.9848), pooler 256 (0.9900), unpooler 128 (1.0038). Taken from https://github.com/NathenFernandes/muse-bf16-proj branch `solution` commit `86aff75e6aca72511bf9b41b6dc190bf1e763373`, MIT, Copyright (c) 2026 Nathen Fernandes: the whole stacked prepare and kernel_fn. Not a retry of the Do-not-retry list. | A later kernel beats this file paired on a kept shape | `dev/r13_hybrid/NOTES.md` |

---

## 3. Do Not Retry (Structural Measured Losses)

- **24-bit router split (B5)** (`NOTES.md:664`): Benchmarked on judge H200 (`7aec9601928249de`) at ~3× slower for all $m \le 32$. Bit unpack ALU instructions (14–16 integer operations per element) overwhelm the 25% memory traffic reduction.
- **In-kernel first-writer `rk_zero` (B4)** (`dev/research/ideas/BACKLOG_2026-10-27.md:19`): Tested on H200 at 15:42 UTC; ran 1.22×–1.25× slower at $m=32, 128, 256$. Do not retry this first-writer design; E6 below is a different per-slice last-arriver mechanism. [audit 10-27: was "unsupported serialization rationale and broad router-zero closure"; source `dev/research/ideas/BACKLOG_2026-10-27.md:19` / `dev/research/BF16_GAP_vs_public_2026-10-27.md:337-344`]
- **BN=128, S=2 wide WGMMA tile for pooler $m \ge 128$ (B6)** (`dev/research/ideas/BACKLOG_2026-10-27.md:21`): This specific kernel used 255 registers and 272 bytes of stack spilling and ran 4.7× to 7.6× slower than cuBLAS on pooler $m=128/256$. It does not close small-m WGMMA or a zero-spill redesign. [audit 10-27: was "all hand-written WGMMA tiles at m≥128"; source `dev/research/ideas/BACKLOG_2026-10-27.md:21`]
- **132-CTA one-shot weight issue for unpooler (U1)** (`dev/research/ideas/BACKLOG_2026-10-27.md:26`): Tested in H200 job `0066`. Ran 1.16× slower at $m=1$ and 3.06× slower at $m=8$.
- **Stream-K G=132 / split-K=2 for qkv upper batches (U2)** (`dev/research/ideas/BACKLOG_2026-10-27.md:27`): Tested in H200 job `0066`; ran 1.50×–3.27× slower than cuBLAS at $m=160/192/256$. This verdict is for the measured geometry, not every possible stream-K design. [audit 10-27: was "all qkv256 stream-K restructuring"; source `dev/research/ideas/BACKLOG_2026-10-27.md:27`]
- **No-reduce qkv128/pooler128 sibling descriptors from Lab 2**: qkv128 same-tile `LTt:66/28/k1r0` ratio 1.7337; pooler128 sibling ratio 1.6591. The installed pooler freeze is tile 15, so do not retime it as a new algorithm. [audit: added] Source `dev/r12/NOTES.md:345-365` / check 9085c5444b1a463d]
- **In-image BF16 GEMM replacements probed in O6**: no deep_gemm/flashinfer/torch route beat the board by ≥3% at $m=128/256$; best was flashinfer pooler $m=256$ at +2.0%. Do not repeat the same probe without a new library or kernel (`NOTES.md:596`). [audit: added]
- **Compressed lskc on short-K / small shapes (E1)** (`NOTES.md:664`): Evaluated in check `7aec9601928249de`. `o` at $K=1024$ was 1.13×–2.6× slower; qkv at $m=32$ was 1.87×–5.82× slower; unpooler at $m=1/8$ was 1.87×–4.43× slower.
- **Pooler `evict_last` on x / `evict_first` on W (B10)** (`dev/research/ideas/BACKLOG_2026-10-27.md:25`): O5b showed x crosses DRAM once (about 1% of traffic at $m=16/32$, 6% at $m=256$), so this x-reread hint scheme has no useful traffic to remove. [audit 10-27: was "all L2 hints / bus saturated"; source `dev/research/ideas/BACKLOG_2026-10-27.md:25` / `NOTES.md:597`]

---

## 4. REVISIT (Ranked Priorities)

1. **E0: NCU Stall Attribution of Small-m ($m \le 32$) lsk/lzk Kernels**:
   - **Why promising**: 83% of the performance gap separating us from the public leader (1.5186×) is concentrated at $m \le 32$ (7.37 of 8.87 board percentage points). The rivals convert identical 12-bit weights at 65%–79% of bus speed, while our kernels achieve only 57%–71% (`dev/research/BF16_GAP_vs_public_2026-10-27.md:12-25`).
   - **Expected gain**: Diagnostic only; estimated to enable 1–2 board percentage points through E2/E4, not a direct +5%–8% win (estimate, DeepSeek). [audit 10-27: was "+5.0% to +8.0% direct gain"; source `dev/research/BF16_GAP_vs_public_2026-10-27.md:259-276`]
   - **Trigger condition**: Tonight's scheduled H200 NCU session.
   - **Cheapest next measurement**: 15 minutes of NCU profiling on pooler $m=16, 32$ and qkv $m=1$.
2. **B7: Length-Limited Prefix Code on 4-Bit Plane**:
   - **Why promising**: Kimi K2.8 offline analysis confirms code plane entropy is 10.68–10.76 bits (down from 12 bits) with a global length-limited prefix code (max len 8, 256-entry table), achievable at only 3.0–3.7 instructions per byte (`dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md`).
   - **Expected gain**: About +0.9% to +1.2% after decode cost; +1.5% is the pre-haircut potential (estimate, Kimi K2.8). [audit 10-27: was "+0.9% to +1.5% without estimate label"; source `dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md:182-198`]
   - **Trigger condition**: Bit-exact offline round-trip and a pooler $m=1$ kernel gain ≥0.3 µs without a pooler $m=8$ regression; do not build chunk-local rANS (`dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md:200-214`). [audit 10-27: was "CPU simulator only"; source `dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md:200-214`]
   - **Cheapest next measurement**: Implement the pooler $m=1/8$ local codec, then H200 paired A/B before one judge check. [audit 10-27: was "another CPU simulation"; source `dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md:200-211`]
3. **E2: Small-m WGMMA/TMA Kernel (Pooler First)**:
   - **Why promising**: Small-m WGMMA was never built; the failed B6 kernel targeted $m \ge 128$. Decode 12-bit W into registers as the wgmma A operand and keep x in an smem ring (`dev/research/BF16_GAP_vs_public_2026-10-27.md:300-311`). [audit: added]
   - **Expected gain**: +1.2% to +2.2% board if the design lands; report's probability-weighted central value +0.8% (estimate, DeepSeek). [audit: added] Source `dev/research/BF16_GAP_vs_public_2026-10-27.md:259-268`]
   - **Trigger condition**: E0 indicates occupancy/MLP binding; kill if the first working pooler version is not ≥1 µs better at $m=16$.
   - **Cheapest next measurement**: H200 prototype A/B on pooler $m=8/16/32$ (`dev/research/BF16_GAP_vs_public_2026-10-27.md:300-311`). [audit: added]
4. **E3: Router $m=8/16$ onto Split-K `_tmap`**:
   - **Why promising**: These sizes currently use single-block lsk at about 1.18 TB/s, while `_tmap` handles the same weight bytes much faster at $m=32$ (`dev/research/BF16_GAP_vs_public_2026-10-27.md:313-320`). [audit: added]
   - **Expected gain**: +0.4% to +0.5% board (estimate, DeepSeek). [audit: added] Source `dev/research/BF16_GAP_vs_public_2026-10-27.md:263-264,313-320`]
   - **Trigger condition**: Add $m=8/16$ table rows and measure the exposed `rk_zero` separately.
   - **Cheapest next measurement**: One H200 lab A/B against 4.85/5.32 µs incumbents. [audit: added]
5. **E4: Pooler/Unpooler $m=32$ without Smem-Staged x**:
   - **Why promising**: The 64 MB L2 x-traffic diagnosis survives, but lzx smem staging lost. TMA multicast across CTAs owning different W rows, or a wider row block, is untested (`dev/research/BF16_GAP_vs_public_2026-10-27.md:322-328`). [audit: added]
   - **Expected gain**: +0.4% to +0.8% board (estimate, DeepSeek). [audit: added] Source `dev/research/BF16_GAP_vs_public_2026-10-27.md:265,322-328`]
   - **Trigger condition**: E0 indicates access-pattern binding; kill multicast if a 4-CTA cluster does not cut pooler32 by ≥1 µs.
   - **Cheapest next measurement**: H200 4-CTA multicast prototype. [audit: added]
6. **E5: Freeze the Two Measured LT Near-Misses as a Ride-Along**:
   - **Why promising**: qkv128 tile15/split1/cluster6 measured 0.9709 and unpooler256 measured 0.9713, both poison-clean and just above the 0.97 freeze bar (`dev/research/BF16_GAP_vs_public_2026-10-27.md:330-335`). [audit: added]
   - **Expected gain**: About +0.24% board (estimate, DeepSeek from measured ratios). [audit: added] Source `dev/research/BF16_GAP_vs_public_2026-10-27.md:330-335`]
   - **Trigger condition**: Another BF16 candidate check is already planned; do not spend a standalone check for this small gain.
   - **Cheapest next measurement**: Add both restore-guarded table rows to that candidate and confirm once. [audit: added]
7. **E6: Per-Slice Router Partials + Last-Arriver Reduction (Distinct from B4)**:
   - **Why promising**: `rk_zero` remains exposed, but split=1 and first-writer both lost. Plain per-slice partial slots with a fixed-order last-arriver sum have not been tried (`dev/research/BF16_GAP_vs_public_2026-10-27.md:337-344`). [audit: added]
   - **Expected gain**: About +0.5% if it lands, low confidence (estimate, DeepSeek). [audit: added] Source `dev/research/BF16_GAP_vs_public_2026-10-27.md:337-344`]
   - **Trigger condition**: A new kernel with per-slice slots and deterministic reduction, not another first-writer/atomic variant.
   - **Cheapest next measurement**: H200 prototype at $m=32/128/256$ with poison and counter-reset checks. [audit: added]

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


## Correction note (21:56 UTC 2026-10-27, DeepSeek DeepInfer study)
- Any past 'DeepGEMM lost' / 'deep_gemm bf16_gemm_nt: no wins' result (e.g. dev/h200_lab/RESULTS.md:26) is SUSPECT: on SM90 a bare `deep_gemm.bf16_gemm_nt` call dispatches to cuBLASLt (IdentityEpilogue alpha=1.0 early-out); DeepGEMM's own wgmma kernel runs only after `deep_gemm.set_num_sms(n)` with n ≠ device SMs, or in deterministic mode (DeepGEMM apis/gemm.hpp:517-521, runtime.hpp:78-91). Status: REVISIT / NEEDS-MEASUREMENT (ceiling ≤ 0.4 % board).


## H200 #3 measurement (22:32 UTC 2026-10-27, dev/r13_tma_probe on our 12-bit packed bytes)
- Best LDG stream ≈ best TMA bulk stream (within ~1–3 %): TMA is NOT the missing piece for bf16 small-m. Our lzk kernel sits 10–23 % above the pure-stream floor (pooler m=1 ×0.90, m=32 ×0.77 headroom); TMA feed + 12-bit decode ≈ our kernel → the gap is kernel structure / decode placement (what v18 / vjeux sk2 split-K do). Verdict for 'TMA-fed lzk2': DROP as stated; REVISIT only as part of a restructured consumer.
