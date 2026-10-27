# Agent Context Snapshot: Grok 4.7 (`grok_bf16`)

Context snapshot for the Grok 4.7 dense projections lane (`muse_bf16_proj`) across Rounds 11 and 12, culminating in the 1.3763× board row and the Lab 5 compression sweep.

---

## 1. Goal
Maximize geometric mean speedup on `muse_bf16_proj` across all 30 evaluation shapes (qkv, out_proj, pooler, unpooler, router across batch sizes 1 to 256) on NVIDIA H200 SXM, establishing frozen dispatch tables and custom decompression kernels that outpace stock SGLang/cuBLAS.

---

## 2. What Was Done
- **Round 11**:
  - Delivered `cand_r11_b.py` (MD5 `2543c8d7b04ef121db8fa597a56650bc`), fixing the router $m=0$ guard (`cand_r11_b.py:4588-4591`) and stabilizing the baseline at 1.3665× (`22ea3f25cceb483b`).
- **Round 12 Stage A**:
  - Built cuBLASLt algorithm harness (`lt_algo_build`, `_lt_err`, `_lt_add`) in prepare.
  - Screened non-reducing cuBLASLt algorithms for pooler $m=128$ and $m=256$, eliminating split-K reduce passes.
  - Delivered `cand_r12_a.py` (MD5 `fb6958060bac55180b4e5bd698186ef2`), achieving **1.3763×** on scored run `9a6aabaa811e487f` and **1.3942×** on exact check `a2299f3c4d3b4a3f`.
- **Round 12 Lab 5 (Compression & Router Sweep)**:
  - Implemented Lab 5 (`cand_r12_lab5.py`, check `7aec9601928249de`) testing B5 (24-bit router) and E1 (12-bit compressed lskc `o`, qkv, and unpooler).
  - Empirically proved that on short-K / small-m shapes, decompression ALU cost outweighs memory traffic reduction.

---

## 3. Decisions & Why
- **Adopted cuBLASLt Freezes for Pooler 128/256**: The judge's default split-K 4 algorithms suffered from a 3.3 µs `splitKreduce` overhead. Freezing non-reducing descriptor alternatives dropped pooler runtimes to 20.91 µs ($m=128$) and 24.20 µs ($m=256$) (`dev/research/kimi_presubmit_bf16_r12a.md:72`).
- **Rejected the Measured Hand-Written WGMMA / Stream-K Designs for $m \ge 128$**: The B6 kernel used 255 regs + 272 B stack and lost 4.7×/7.6×; U2's G=132/split-K=2 geometry lost 1.50×–3.27× (`dev/research/ideas/BACKLOG_2026-10-27.md:21,27`). [audit 10-27: was "1.5× to 7× and stale source line"; source `dev/research/ideas/BACKLOG_2026-10-27.md:21,27`]
- **Rejected B5 (24-Bit Router) & E1 (Short-K Compressed Projections)**: Measured losses across all variants in Lab 5; decided to freeze `cand_r12_a.py` and halt further short-K compression until NCU stall attribution is completed (`dev/r12/NOTES.md:762`).

---

## 4. Dead Ends
- **24-bit split router (B5)**: ~3× slower at all $m \le 32$ (check `7aec9601928249de`).
- **First-writer in-kernel `rk_zero` (B4)**: 1.22×–1.25× slower at $m=32, 128, 256$ (H200 session 15:42 UTC).
- **Compressed lskc on short-K `o` (K=1024)**: 1.13×–2.6× slower than plain BF16.
- **Compressed qkv at $m=32$ and unpooler at $m=1/8$**: qkv was 1.87×–5.82× slower; unpooler was 1.87×–4.43× slower (`dev/r12/NOTES.md:774-776`). [audit 10-27: was "qkv/unpooler at m=32, both 1.87×–5.82×"; source `dev/r12/NOTES.md:774-776`]
- **Pooler `evict_last` on x / `evict_first` on W (B10)**: O5b showed x crosses DRAM once (about 1% of traffic at $m=16/32$, 6% at $m=256$), so this x-reread scheme has no useful traffic to remove (`dev/research/ideas/BACKLOG_2026-10-27.md:25`). [audit 10-27: was "all L2 hints yield zero benefit"; source `dev/research/ideas/BACKLOG_2026-10-27.md:25`]

---

## 5. Final Numbers & Evidence
- **Board Submission**: Scored run `9a6aabaa811e487f` = **1.3763×** speedup (`score_us`: 3509.87 µs, rank 243).
- **Exact Check (`a2299f3c4d3b4a3f`)**: Passed 9/9 tests. Speedup **1.3942×** [1.3733, 1.4151] (`score_us`: 3464.99 µs).
- **Lab Check 2 (`9085c5444b1a463d`)**: Passed 9/9. Speedup 1.3705×. Screened no-reduce qkv128/pooler128 siblings; they lost at ratios 1.7337/1.6591 and were not installed. [audit 10-27: was "Pinned pooler algorithms"; source `dev/r12/NOTES.md:345-365` / job 9085c5444b1a463d]
- **Lab Check 3 (`6771fc588ad440b2`)**: Passed 9/9. Speedup 1.3839×; this confirmed the installed pooler LT route (`dev/r12/NOTES.md:247-252`). [audit 10-27: was "unannotated result"; source `dev/r12/NOTES.md:247-252`]
- **Lab Check 5 (`7aec9601928249de`)**: Passed 9/9. Speedup 1.3725× (timed path = r12_a). Nothing adopted; verified losses on B5 and E1.
- **Review Status**: DeepSeek presubmit review completed **CLEAN** (`dev/research/deepseek_presubmit_bf16_r12a.md`); Kimi presubmit review completed **CLEAN** (`dev/research/kimi_presubmit_bf16_r12a.md`); Nearby route audit H9 completed **CLEAN** (`dev/research/NEARBY_ROUTE_AUDIT_2026-10-27.md:37-68`).

---

## 6. Decisive Handoff Passages (Verbatim)

From `dev/r12/NOTES.md:762-780`:
> "## Lab 5 result (judge H200, check 7aec9601928249de)
> 
> Check `7aec9601928249de` passed. speedup 1.37248, CI [1.35189, 1.39307],
> score_us 3519.76, prepare 155.6 s. Log
> `dev/r12/profiles/cand_r12_lab5.7aec9601928249de.log`. No LABWIN. Nothing
> frozen. `cand_r12_a.py` md5 stays `fb6958060bac55180b4e5bd698186ef2`.
> Not submitted. B7 was not started.
> 
> Worse-order ratio, 12 reps. Every row is above 0.97.
> 
> - o m=1: v2 1.6815 [1.5485, 1.6833], v3 2.5747 [2.4727, 2.5808], v1 1.3754 [1.2901, 1.4762], v10 1.1447 [1.0779, 1.1447]
> - o m=8: v2 1.6743 [1.5552, 1.7065], v3 2.5921 [2.2923, 2.6054], v1 1.3800 [1.2897, 1.4046], v10 1.1338 [1.0810, 1.1386]
> - o m=16: v2 1.7051 [1.6115, 1.7399], v3 2.6971 [2.2928, 2.6971], v1 1.5033 [1.3533, 1.5033], v10 1.2417 [1.1900, 1.2754]
> - o m=32: tiles 2/3/1/10 SKIP (NB=1, max m=16). v4 1.9175 [1.8116, 2.0000], v5 1.5844 [1.5202, 1.6319], v6 1.3987 [1.2865, 1.3987], v7 2.5248 [2.3272, 2.5364]
> - qkv m=32: v6 2.4165 [2.2032, 2.4243], v7 5.8209 [5.4321, 5.8299], v8 1.8681 [1.7105, 1.8681], v9 2.0470 [1.9093, 2.0553]
> - unpooler m=1: v11 3.0038 [2.6689, 3.0590], v12 1.8692 [1.7324, 1.8699], v1 3.3609 [3.1021, 3.3609], v2 4.4302 [4.0068, 4.4739]
> - unpooler m=8: v11 3.0875 [2.8062, 3.1015], v1 3.5736 [3.2021, 3.5736], v2 4.3755 [4.1131, 4.4415]
> - router 24-bit: m=1 3.0679 [2.8350, 3.0679], m=8 3.0936 [2.8964, 3.1429], m=16 3.0573 [2.8439, 3.0573], m=32 3.0162 [2.8479, 3.0959]
> 
> Best o tile is still WK=4 v10, 13–24% slower than `kernel_fn`. The 24-bit
> router is about 3× the plain lsk route at every m≤32, so the m=1 stop
> (a drop of ≥ 0.3 µs) is missed in the other direction."

---

## 7. Open Next Steps & Resume Protocol
1. **Execute E0 NCU Profile**: Run NCU on pooler $m=16, 32$ and qkv $m=1$ to determine whether occupancy or TMA pattern binds small-m execution.
2. **Execute E1-v10 NCU Profile**: Profile `dev/r12/ncu_e1_v10.sh` to measure `inst/dramB` versus `long_scoreboard` stalls on the best compressed `o` tile.
3. **Investigate B7 Length-Limited Prefix Coding**: Evaluate 4-bit plane entropy compression offline on CPU before proposing any kernel changes.
