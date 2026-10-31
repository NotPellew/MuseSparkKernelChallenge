# KPERM3: can the idea be pushed further? (KernelLab review, 2026-10-31)

Requested by Yannic (t313u, scope widened in t314u). This review was done independently: no T3 or Astra KPERM3 optimization review files were read.
No KPERM3 v3 files were edited, nothing was committed, and okc check/submit was not used. The H200 was not touched.
Artifacts: `dev/research/kperm3_opt_2026-10-31/`.

Labels used below:
- **M** = measured in this review: static SASS for sm_90a, or a GPU/CPU run.
- **R** = a repo result, cited from `dev/kb/moe_w4a16.md`.
- **E** = an estimate.

## TL;DR
1. KPERM3's decode is already close to the floor for its bit layout. An exhaustive tiling search (M) shows that 4 LOP3/word is impossible.
   The minimum is 5 LOP3 plus at least 1 wrapping rotate per word. Today's DQ7 uses 7 ALU (LOP3/SHF) + 2 IMAD.SHL.
2. **New, exact and legal idea: L5 / L6.** A lossless prepare() repack swaps code bits 10↔26 inside each 32-bit word. The decode can then move its rotl14 (SHF, ALU pipe) to `IMAD.HI(q, 2^30)` (FMA pipe).
   Optionally, the rotl10 also moves to one `IMAD.WIDE.U32` whose lo|hi halves merge in the AND that already exists.
   Static sm_90a ALU ops per warp-stage (M), against kp3's 117:
   - L5wF: **91** (−22%)
   - L6F: 106 (−9%)

   IMAD rises from 42 to 71 (L5wF) or 55 (L6F). Registers stay at 32 and there are no spills.
   Exactness: the CPU GF(2) proof and the GPU bit-identical check both PASS (M), including all 14,161 accepted scale pairs.
3. **Honest value:**
   - bs1–16: about 0. Math is 0–1.2 µs, so it is not exposed (R).
   - bs32/128/256: at most about 1–3 µs, ≤ ~1–2% (E), and only if (a) the ALU pipe is what exposes math on Hopper and (b) IMAD.WIDE/IMAD.HI do not just make the FMA pipe the bottleneck.
   - On the 5070 Ti (sm_120) the variants are **not** faster (M: L6 ≈ kp3; L5 3–10% slower). sm_120 has a different INT pipe, so this does not decide the question for the H200.
4. **The memory feed is the bigger lever at bs32+ (R):**
   - bs32 runs at 3.54–3.65 TB/s, with 17.9% long-scoreboard and 74–76% DRAM, against 3.84–4.05 TB/s reachable with touched-expert TMA. That is about 8–12% of the bs32 stream time, several times the ALU ceiling.
   - bs8/16 are led by barriers and waits (R), so neither lever helps there.
5. **Cheapest falsifier:** add pipe metrics to an H200 ncu run that is already planned. A sealed 1-minute package is ready (below). **Proposed only; not queued.**

## 1. Where KPERM3 spends issue slots (M, static sm_90a, `kopt.sass`, `sass_static.json`)
Per warp-stage (16 words, 4 js):

| kernel | ops | ALU | IMAD | HMUL2 | dep depth | regs | ALU cyc @0.5/clk | IMAD cyc @0.5/clk |
|---|---|---|---|---|---|---|---|---|
| kp3 (DQ7, KPERM3 today) | 223 | 117 | 42 | 64 | 4 | 32 | 234 | 84 |
| L6F (rotl14 → IMAD.HI) | 225 | 106 | 55 | 64 | 6 | 32 | 212 | 110 (+16 IMAD.HI) |
| L5wF (also rotl10 → IMAD.WIDE) | 226 | 91 | 71 | 64 | 6 | 32 | 182 | 142 (+32 WIDE/HI) |
| L5pF (rotl10 → IMAD + IMAD.HI) | 226 | 91 | 71 | 64 | 6 | 32 | 182 | 142 |
| L6s (plain q>>2) | 223 | 117 | 42 | 64 | 4 | 32 | identical to kp3 (ptxas strength-reduces it) |

Notes:
- The ALU per warp-stage includes about 5 one-off constant SHF/LEA operations. In a real k-loop these are hoisted, or live in uniform registers, which gives about 84 ALU for L5 (E).
- The "F" variants feed the ×16 and ×64 multipliers from registers. Without this, ptxas turns `q*16` and `q*64` back into SHF.L, and the cut shrinks to −4 ALU (M: the non-F L6/L5w/L5p reach 113 ALU).
  In production, a uniform-register multiplier does the same job.
- Budget (E, from the earlier seqB ledger): about 550–640 clk per warp-stage at judge HBM rates. kp3's ALU pipe is therefore about 37–42% busy. It is not saturated, and that caps any ALU-side gain.

## 2. Ranked ideas

### #1 Memory feed at bs32+ (R + E). Biggest real lever, outside the decode.
- **Mechanism:** a deeper or earlier TMA ring at bs32, i.e. the existing R-FEED NS4 candidate. It cuts long-scoreboard stalls and moves the stream from 3.54–3.65 toward 3.84–4.05 TB/s.
- **Pipe relieved:** LSU/TMA latency, not ALU.
- **Exactness:** unchanged, because only data movement changes.
- **Gain (E):** bs32 ~4–9 µs of 117.8; bs128/256 smaller, since V3 is already at 4.28–4.34 TB/s; bs1–16 ~0 (they are wait/barrier-led).
- This was already identified in the repo, so the ranking here is a confirmation rather than a new idea.

### #2 L5wF / L6F: ALU → IMAD via a lossless bit-10↔26 repack (M + E). The new decode idea.
- **Mechanism:**
  - `r3 = ((q*64)&0x80C080C0) | (umulhi(q, 2^30)&0x01000100)` replaces `rotl(q,14)`. This needs code bit 26 where DQ7 has bit 10, so prepare() swaps the bits 10↔26 in each word. It is a fixed per-word bit permutation, so it is lossless, a bijection, and an involution.
  - Optionally, `r2 = (lo|hi)&M` from `IMAD.WIDE.U32 q·2^10` replaces the rotl10 SHF. This needs no extra repack.
- **SASS delta (M):**
  - L5wF: −26 ALU/warp-stage (about −32 with hoisting), +29 IMAD (16 WIDE + 16 HI).
  - L6F: −11 ALU, +13 IMAD.
  - Registers stay at 32 and there are no spills. The dependent depth rises from 4 to 6, which is hidden by ILP across 16 words.
- **Pipe relieved:** ALU (LOP3/SHF/PRMT). The FMA side gains load (fmaheavy for IMAD.WIDE/HI, E).
- **Exactness (M):**
  - `check_cpu.py` / `check_cpu.json`: the pre-HMUL2 map is GF(2)-linear. The zero word plus the 32 unit words match DQ7 exactly, which is a proof over all 2^32 words. The 32 output slots form a bijection, and 4.19M random words show 0 mismatches.
  - Mutations are caught: no repack, >>3 instead of >>2, and dropping the hi half of the WIDE product.
  - GPU (5070 Ti, `gpu_sm120_run.log`): all 7 variants on the repacked words are bit-identical to KPERM3. That covers 4.19M output registers per variant, with all 14,161 accepted scale pairs 0x08–0x7E each appearing at least 18 times.
  - KPERM3 itself matches a host-exact bf16 model on 4.19M registers, including about 1.05M subnormal bf16 halves (the e2m1 0.5 code). Subnormal multiplication is therefore exact on that GPU.
  - The scale path (PRMT·k16c+bias, HMUL2) is the same instruction on the same register, so exactness for every accepted scale follows.
- **Legality:** the repack is a per-word bit permutation inside prepare(), with no data-dependent control. It is SGLang-portable and CUDA-graph safe. It only needs the KPERM3 prepare and decode to change together; it must be one ABI bump.
- **Throughput risk (E, unresolved on Hopper):**
  - If IMAD.WIDE/HI issue at the full IMAD rate, L5wF's binding pipe falls from 234 to 182 cyc (−22%).
  - If they cost 2 slots on fmaheavy, IMAD-equivalents are about 103, or about 206 cyc (−12%).
  - If HMUL2 also shares fmaheavy, L5wF can lose, and then **L6F (16 HI only) is the safe pick (−9%)**.
- **5070 Ti timing (M, indicative only):** register-resident loop, SMSP-cyc per warp-stage over 3 reps:

  | variant | cyc |
  |---|---|
  | kp3 | 274–284 |
  | L6 | 275–279 |
  | L6F | 283–288 |
  | L5pF | 289–298 |
  | L5wF | 288–299 |
  | L5w | 298–311 |

  kp3's 165 ALU ops at 0.5/clk would need ≥330 cyc, so sm_120 issues INT faster than Hopper's ALU pipe. It is not ALU-pipe-bound the way H200 is assumed to be. This result neither confirms nor refutes the H200 case.
- **Gain per batch (E):**
  - bs1/8/16: 0 (math 0.8/1.2/0 µs, R).
  - bs32: ≤ ~1 µs of 117.8.
  - bs128: ≤ ~1 µs of 165.1.
  - bs256: ~1.5–3 µs of 206.1. M-B256 shows alu 10.0 vs mma 5.5 µs, so bs256 is the only place where ALU clearly shows.
  - In all cases this assumes a −10–22% ALU-pipe relief turns into exposed time one-to-one, which is optimistic.

### #3 Smaller or rejected ideas (E unless noted)
- **4 LOP3/word layout: impossible (M).** No tiling of Z/32 by the output bit set {6,7,8,15}+16 shifts exists (`tiling_search.tgz`: search.py, search2.py, search3.py). A single-bit IMAD (`q<<31` add) piece also has no solution. The 5-LOP floor needs one wrapping rotate, and L5w uses IMAD.WIDE lo|hi for it.
- **Moving more work to IMAD/HFMA2 (DQIMAD style):** L5 already does it. The remaining ALU work is 5 AND/OR-merges per word, and those cannot be expressed as IMAD without carry hazards. HFMA2 bit tricks would need FP-domain decoding, i.e. a magic-number FP16 bias plus a conversion to bf16. That costs at least as much as it saves. Reject.
- **Precomputing sgp (bf16 scale pairs) in prepare:** removes 1 PRMT + 1 IMAD per word-pair, but adds about 12.5% weight-stream bytes. Memory is the bigger lever, so reject.
- **Folding the scale into the accumulators** (dequant unscaled, multiply after the MMA): the scale varies along k (group size), so this needs a per-group accumulator rescale. It is more work than 64 HMUL2/stage. Reject.
- **Sharing scale work across N/k-tiles:** KPERM3 already loads one 8-byte scale word per 4 load groups. sgp is 1 PRMT + 1 IMAD per word, so about 4 ALU/warp-stage remain at most. That is negligible.
- **seqB / PRMT-table route:** measured earlier (seqB review). It costs more PRMT than it saves.
- **Registers and occupancy (M):** 32 registers in every variant, 47–64 in the loop bench, and no spills. There is no occupancy lever here.
- **ldmatrix / ld.shared vectorization:** the stage already uses 4 × 16-B code loads + 1 × 8-B scale load per thread. No obvious gain (E). This needs a check against the full WGS kernel, not this stage-only model.
- **ILP vs long-scoreboard:** depth 4 → 6 in L5/L6 is easily covered by 16 independent words. The long-scoreboard at bs32 is the feed (idea #1), not the decode.

## 3. Cheapest H200 falsifier (proposal; NOT queued; T3 controls the box)
- **Option A (zero extra GPU time):** piggyback on an already-planned KPERM3/WGS bs32 or bs256 ncu profile. Add:
  - `--section ComputeWorkloadAnalysis --section InstructionStats`
  - `--metrics sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_fmaheavy.avg.pct_of_peak_sustained_active,smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`
  - **Kill rule:** if pipe_alu stays below ~60% of peak and math_pipe_throttle is small at bs256, then L5/L6 cannot pay, and the idea should be dropped.
- **Option B (~1 min):** the sealed package `dev/research/kperm3_opt_2026-10-31/h200_pkg/`. It contains kopt.cu, test_gpu.cu, run_h200.sh and MD5SUMS:
  - kopt.cu md5 0bf0812c…
  - test_gpu.cu md5 a4fadb52…
  - run_h200.sh: its md5 is in MD5SUMS. The script self-checks md5, builds for sm_90a, then runs:
    1. bit-exactness of all variants plus the host model on the H200;
    2. a register-resident decode loop timing, 3 reps;
    3. ncu pipe sections and metrics into `./out/`.
  - It is standalone: no okc, no torch, no repo files.
  - **Decision rule:**
    - L5wF ≥ 8% faster than kp3 in the loop and fma-pipe below ~80% → prototype L5wF in a KPERM3 v4.
    - Only L6F faster → L6F.
    - Neither → drop.

## 4. Reproduce
```
cd dev/research/kperm3_opt_2026-10-31
python3 make_cu.py && bash ../exact_scaled_decode_2026-10-31/compile_ledger.sh kopt.cu kopt   # static sm_90a SASS
python3 ../seqB_cut_2026-10-31/sass_static.py kopt.sass sass_static.json
OKC_NOLOCK=1 ../../gpurun ../../../.venv/bin/python check_cpu.py                              # CPU proof
OKC_NOLOCK=1 ../../gpurun bash build_local.sh 120 && OKC_MEM=8G ../../gpurun bash -c './test_gpu_sm120 0 && ./test_gpu_sm120 1 4096'
../../../.venv/bin/python sass_mix.py test_gpu_sm90.sass bench_mix_sm90.json
```
sha256 values:
- check_cpu.py 8c185b2a…
- check_cpu.json 156de70b…
- gpu_sm120_run.log 2e901b65…
- kopt.cu 4634c788…
- kopt.sass 6fe7017a…
- sass_static.json 84204c3e…
- test_gpu.cu 10d90f34…
