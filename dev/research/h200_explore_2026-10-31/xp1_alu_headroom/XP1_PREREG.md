# XP1 pre-registration: how many integer ALU ops per streamed word hide under a cold-L2 HBM weight stream?

Written 2026-10-31 (UTC, before any H200 data). Sealed by the md5 of this file in `MD5SUMS`; the job refuses to start on any md5 mismatch.
**DIAGNOSTIC experiment.** Not candidate qualification, not a board/serving claim. It touches no candidate path, no okc, no ALLOWED_BASES.

## Question (one)
For a persistent grid-stride streaming kernel that reads the same number of bytes as the decode projection weight planes (8.4 MB … 67 MB,
cold L2, one CUDA-graph replay), how much extra *integer ALU work per 32-bit word* is hidden under the HBM stream, and where does it become
visible as time? Why it matters: it prices any dequant/decode arithmetic (NVFP4 dequant ≈ 9 ops/word, heavier lossless codes, hi+lo
router unpack) as "free" vs "exposed" before anyone builds it, and tells us whether the 3-6 µs GEMV gap to the byte floor is ALU-related.

## Design (all fixed in code; file hashes in `MD5SUMS`)
- Kernel family `alu_stream<U,N,MIX,TAG>` (`xp1_kernels.cu`): 512-thread CTAs, grid = 132 x (CTAs/SM from the occupancy API), `ld.global.nc.L1::no_allocate.v4`.
  - **Causal knob:** N = chained integer ops applied to each of the 4 words of every 16-B load (N = 0 control).
  - U = loads in flight per thread (2, 4, 8). MIX 0 = prmt/xor/rot/mul, 1 = prmt/xor/add/rot, 2 = imad only (x*x+K), 3 = packed bf16x2 multiply chain (HMUL2/HFMA2.BF16; the words are first forced into [1,2) so the chain stays finite and exactly reproducible; 4 sanitising LOP3s per load are the only extra ALU).
  - Output: one XOR partial per CTA (no atomics, no memset node); checksum of the final words.
- Sizes (bytes of the real planes): 8,388,608 (unpooler slice) · 16,777,216 (o) · 28,311,552 (qkv 12-bit) · 37,748,736 (qkv BF16) ·
  50,331,648 (pooler 12-bit) · 67,108,864 (pooler BF16). N ladder: 0, 4, 8, 9, 12, 16, 20, 28 (every N ends on a multiply/add/rot or, N = 9, a prmt).
- **Control:** N = 0 with the same U. **A/A:** `TAG=1` twin of the N = 0 control (own symbol, own graph, identical SASS, asserted).
- **Order:** two blocks in FRESH processes (B1 starts with arm order forward, B2 reversed; the order flips every rep); 100 reps per arm
  and size per block, 3 discarded warm rounds. Every rep times all 90 arms once each (paired by rep).
- Timing: cold L2 (256 MB reduction immediately before each replay), one graph replay, event-timed, net of the empty-graph replay cost.
  Clean timing is separate from the nsys pass (own process, `--cuda-graph-trace=node`).
- Gates (each fail-stop, exit 3, nothing re-rolled): md5 pins; sm_90a build; **SASS gate on the loaded .so** (LDG.128 count = U; ALU-class
  instruction delta vs the control within 0.75-1.6 x 4UN; MIX-specific opcode presence; twin SASS == control SASS); no spills; 132 SMs;
  emulation check (GPU single-step kernel == numpy for every step of every MIX); **per-arm numerics** (every arm x every size through its
  captured graph vs an independent torch int64 reference, plus ragged n16 = 262,147 and 5 adversarial patterns: random, zeros, all-ones,
  0x80000000/1 alternating, 0x7FFFFFFF); P4 clock validity per timing block (`p4_validity.py`: constant SM/mem clock, no slowdown bit);
  nominal floor (`bytes / 4.8 TB/s`): any arm median below it = INVALID.

## Predictions (CLAIMED, from arithmetic; none measured)
- Stream at ~4 TB/s -> ~1e12 words/s. INT32 pipe 64 lanes/clk/SM x 132 x ~1.83 GHz = 15.5e12 thread-ops/s -> **~15 single-pipe SASS ALU ops/word**;
  issue limit (4 warp-inst/clk/SM) ~31 inst/word. So the knee is predicted near **N ~ 12-20 for MIX 0/1 at U >= 4**, i.e. N = 9 (9.4-11 SASS ops/word
  measured by the local SASS count) should be hidden but not by a wide margin. The MoE W4A16 dequant is ~9 integer ops per 32-bit word (M-DQ9, dev/kb/moe_w4a16.md).
- MIX 3 (packed bf16x2 multiplies) is the pipe the exact_scaled_decode REVISIT-IF names (dev/kb/exact_scaled_decode_2026-10-31.md): compare its knee, in SASS instructions per word, with MIX 0/1/2. "HMUL2 costs > 4.8x an ALU op per instruction" would show as a knee 4.8x lower. REPORT-ONLY (no verdict), measured only inside a pure stream.
- U = 2 should expose ALU earlier than U = 8 (fewer loads in flight); higher N lowers occupancy through registers (reported, not removed).

## Verdicts (rule fixed now)
- `INVALID` if any gate above fails, a block is missing, A/A |median ratio - 1| > 0.015 in any (block, size, U), or the P4 verdict is not VALID.
- Cell class per block = ratio (arm / same-U N = 0, median of per-rep ratios, 1000-resample bootstrap 95% CI, fixed seed):
  HIDDEN if CI upper <= 1.03; EXPOSED if CI lower > 1.03; else AMBIG. A cell counts only if both blocks agree.
- **H1 cells:** N = 9, MIX in {0,1}, U in {4,8}, sizes >= 28 MB (4 sizes) = 16 cells. Verdict `ALU9_HIDDEN` (all 16 HIDDEN),
  `ALU9_EXPOSED` (>= 1 EXPOSED), else `ALU9_MIXED`. The knee table (largest N hidden in both blocks) is reported for every (size, U, MIX) without a verdict.
- Falsifies the mechanism "dequant-like ALU is free under the stream": any H1 cell EXPOSED at U = 8 and size >= 37.7 MB. Falsifies the *prediction* that a knee
  exists below N = 28: knee table 28 everywhere (then extend N in a new prereg).
- Thresholds are not changed after data. A failed or surprising run is a result; a new question needs a new prereg.

## What this cannot prove
- It is a synthetic stream: no MMA, no shared-memory staging, no scale gather, no coupled epilogue; real kernels add register pressure and warp-specialised roles.
  A HIDDEN verdict says ALU is not the limiter *in a pure stream*, not that a real MoE/GEMV kernel is stream-bound. An EXPOSED verdict at N = 9 would be strong evidence for that
  ALU-pipe pricing but still not a speedup for any kernel. Nothing here gets a speedup label from SASS.
- Pipe attribution (INT vs FMA pipe) is CLAIMED from public docs, not measured; only SASS counts and times are measured.
- Occupancy/register changes with N are part of each arm (reported per arm); they are not isolated.
- Single H200 specimen, flat 1830 MHz clock (as locked by root), not the judge's node.

## Time moved / per-op report
`nsys_table.md` (separate profiled pass, both-arm interleaved): kernel duration, flush kernel duration, wait between flush and stream kernel, x floor. Event-time
minus kernel duration = what the graph launch + ramp adds (INFERRED labels for wait reasons). `nsys_lanes.svg` = lane diagram. No producer/gather/zero cost exists in this design (no memset node, no atomics).

## Cost / scope
Expected 8-12 min on a warm box, honest cap 35 min (inner timeouts: build 300 s, warm 480 s, B1/B2 420 s each, nsys 300+120+60 s). One H200 job, no keepalive.
