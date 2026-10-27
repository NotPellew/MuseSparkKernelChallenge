# Lossless BF16 weight compression (bf16_proj) — MEASUREMENT ONLY

**Orchestrator 04:25 UTC — returned checks (queue now empty):** lab-only cz_check4 64125780b6e9408d done (read the LAB lines in profiles/).

**Orchestrator 01:53 UTC — returned checks:** lab-only cz_check3 17e88335f9404a0c done (host prefill starter; read the LAB lines in profiles/).

**Orchestrator 23:15 UTC — checks that returned after the agents were cut off by the session limit (~22:10 UTC):** lab-only cz_check2 18233e6caa944fd3 done (host = prefill starter, 0.025× is the host's number; read the LAB lines in profiles/). Still queued: cz_check3 17e88335f9404a0c, cz_check4 64125780b6e9408d.

**ORCHESTRATOR 20:25 UTC — JUDGE THROUGHPUT (read before launching any check):** our whole team gets ONE judge slot every ~12 min (≈4.6 jobs/hour for all tracks together), strictly first-come-first-served by creation time, no cancel. ~26 of our jobs are queued now, so a check launched now starts around 02:00 UTC — after your stage deadlines — and every extra check also delays tomorrow's first results. From now on: launch a new check only if it is (a) the final verification of the exact frozen file you will propose for submission, or (b) one decisive experiment you cannot answer locally; at most ONE new check per track until the queue drains. Prefer folding experiments into checks you were going to run anyway. Record every pending job in NOTES.md so a later round can collect results; do not sit polling for hours — implement locally meanwhile, and return on time with pending job ids listed.**


Score-first log. Nothing here goes into any submission; adoption is Yannic's call.

## Verdict (fill as results arrive)
- Triton decode-in-kernel (lab_exp.py): LOSES on every shape on the H200 (check 592f4a00, +2 to +15 us).
- CUDA Marlin-style czk (czk.cu via NVRTC, lab_cz2.py, check 18233e6c): decode is FREE on the H200 (exact decode streams 3.9 TB/s of planes = 2.6 T weights/s vs 4.0 raw; in-GEMM exact vs 2-prmt pseudo-decode +0.1-0.4 us; patch +0.1-0.5 us), compressed beats the same kernel on plain bf16 by 0.4-3.7 us, but the kernel structure (W register-prefetch, x only 1 step ahead from L1/L2) is 2.7-11 us slower than the incumbent's Triton cp.async pipeline, so compressed ties the incumbent at pooler m1/m8 and loses elsewhere (projection 1.189 -> 1.1905). Likely cause: x-fragment latency (1-step lookahead), worse with MT=4 (m=32); W prefetch depth (U 4 vs 8) does not matter.

## Checks (log at launch, result on return)
| job | file | purpose | result |
|---|---|---|---|
| 592f4a002163407b | dev/compress/cz_check1.py (host = prefill starter + lab_exp.py, budget 235 s, risky) | lab check 1/4, launched 18:37 UTC: cz_stream, cz_exact (H200 bit-exact), cz_main (16 shapes inc vs comp + sweep), cz_decode (decoder/patch split incl. d3 no-escape, d4 low-byte), cz_dthru (decode throughput no MMA) | done ~19:15 UTC, host passed; lab 67 s. **Triton compressed kernel LOSES on every shape** (best-of-sweep comp minus incumbent, event us: pooler m1/8/16/32 +8.9/+9.3/+3.9/+12.9, qkv +10.3/+10.4/+10.8/+12.8, unpooler +2.1/+1.8/+10.7/+15.1, o +2.9/+3.2/+3.3/+4.2). Even 2-prmt pseudo-decode + no patch loses (pooler m1 25.4 vs inc 22.8). H200 bit-exact decode True for all 4 layers (asm + Triton). |
| 18233e6caa944fd3 | dev/compress/cz_check2.py (host = prefill starter + lab_cz2.py = czk.cu via NVRTC, budget 235 s, risky) | lab check 2/4, launched 19:18 UTC: c2_exact (H200 bit-exact, NVRTC build), c2_main (16 shapes: inc vs CUDA compressed sweep ≤24 cfgs, plain-bf16 control ≤6 cfgs, rerun at best: 2-prmt decode / no patch / plain@cfg / L2::256B hint), c2_dthru, c2_near (m 2/4/12/24) | ran 21:35 UTC (queue 2h17), host passed, lab 21 s. NVRTC build 3.8 s on the judge; bit-exact decode True (4 layers + all 65536 patterns), probe rows exact. **czk compressed ties the incumbent only at pooler m1/m8 (-0.16/-0.21 us) and loses elsewhere** (re-timed, us: qkv +1.0/+1.4/+3.1/+8.6, o +1.3/+1.6/+2.3/+3.7, unpooler1024 +0.4/+1.0, unpooler8192 m16/32 +4.5/+7.2, pooler m16/32 +3.6/+5.6). Projection: 1.1890 -> 1.1905. The plain-bf16 czk control is 2.7-11 us SLOWER than the incumbent -> the kernel structure is the problem, not decode: compressed vs plain at the same cfg saves 0.4-3.7 us (pooler m1 2.9), 2-prmt pseudo-decode = exact decode within 0.1-0.4 us, no-patch within 0.1-0.5 us. Decode-only stream (c2_dthru): raw 4.01 TB/s, exact decode 3.88 TB/s of planes (2.6 Tweights/s) -> decode ALU is ~free on the H200. |
| 17e88335f9404a0c | dev/compress/cz_check3.py (host = prefill starter + lab_cz2.py incl. cp.async-ring modes 5/6, only c2_exact,c2_main,c2_near, budget 235 s, risky) | lab check 3/4, launched 19:52 UTC while check 2 still queued: replicates the register-prefetch sweep + adds the cp.async ring (compressed D 8/16, plain D 8) and near-m with the best mode | pending |
| 64125780b6e9408d | dev/compress/cz_check4.py (host = prefill starter + lab_cz2.py incl. RPW=2 modes 7/8, only c2_exact,c2_main,c2_near, budget 235 s, risky) | lab check 4/4 (last today), launched 20:28 UTC with checks 2+3 still queued (team queue 29 deep, nothing done since 19:03): replication of the C/A sweeps (variance) + two-row-tiles-per-warp cp.async kernels (x reuse) | pending |

## Rule text (TASK.md, quoted exactly)
- Weights: "Repack them in `prepare()`, and compress them losslessly if you like, but don't store them at a different
  precision: NVFP4 weights stay NVFP4 and BF16 weights stay BF16, or smaller, losslessly. Dequantizing inside your
  kernels is fine. The router's FP32 weights may run as a BF16 hi + lo pair with FP32 accumulation, as SGLang does
  above 8 tokens."
- Correctness: "Use the weights at their own precision (the router's hi + lo split aside). About one row in eight of
  x has a single nonzero entry, a power of two, so its output is a column of the weights, exact with the original
  weights and slightly off with the router's hi + lo split. Those rows must be within 0.1%."
- Final review: "an entry that's much slower on the nearby shapes gets a closer look" (AGENTS.md) -> a compressed
  path needs a prepare()-time coverage guard + plain-BF16 fallback for weights that do not compress.

## Formats
### A. Triton (lab_exp.py, previous agent; dead on the H200)
- s plane [N, K] uint8 = sign<<7 | mantissa7; c plane [N, K/2] uint8, per K block of BK: byte j = lo nibble code(k=j),
  hi nibble code(k=j+BK/2). code 1..15 -> exponent base..base+14; code 0 = escape -> +0; COO patch (fused tl.dot or
  separate kernel). 12 b/w + 0.014-0.016% exceptions. Decode 11 int ops / 4 weights (inline PTX).
### B. CUDA czk (czk.cu, lab_cz2_tmpl.py -> gen_lab_cz2.py -> lab_cz2.py)
- Fragment order: tile T = 16 rows, step j = 32 columns; lane L = 4g + t holds rows {16T+g, 16T+g+8} x columns
  32j + 8t + [0, 8) (16 weights). MMA k-slots permuted consistently for W and x, so one 16-B x load per lane and n8
  tile feeds both k16 mma.sync of a step. Planes: s [T][J][32][16 B] = exact bf16 LOW byte (exp bit 0 | mant7);
  c [T][J][32][8 B] = nibble sign<<3 | (exp>>1) - Q (window exp in [2Q, 2Q+16), Q chosen per matrix; word 0: lo
  nibbles = group 0, hi = group 1; word 1 groups 2/3). 12 bits/weight exactly, fully coalesced (512 B + 256 B per
  warp-step), no LUT, no escape mask: decode = 6 int ops / 4 weights (and|shr, add, shl|-, lop3, prmt, prmt).
- Exceptions (exp outside the window: tiny, zeros, subnormals, huge, inf/nan): planes hold code 0 / low byte 0 ->
  decodes to Wa = 2^(2Q-127); CSR list per (row group, K split) of (row_local<<16 | col, fp32 W). Epilogue, after
  the in-CTA K reduction: acc += x*(-Wa); acc += x*W (each product exact in FP32) -> probe rows bit-exact. Pair
  loads (exception, token) hoisted before the main loop (2*MT per thread). Measured on the generator's weights:
  window 108-123, exceptions qkv 0.0140%, o 0.0114%, pooler 0.0138%, unpooler 0.0099% (≈ 2x the best 15/16-wide
  window, the price of the even-aligned window) -> 12.006-12.009 b/w incl. the list (64 b/entry).
- Policy for non-finite weights: decode is exact for all 65536 bit patterns (tested), but the GEMM patch would
  compute x*inf; a real path must fall back to plain BF16 if any weight is non-finite or exceptions > 1e-3
  (prepare-time Python constant, graph-safe).
- Kernel: grid (N/(16 RT), S), block 32*RT*KW, warp = (row tile, K share); main loop either register prefetch
  (U steps, modes 0-4) or a per-warp cp.async smem ring (U stages, compact 1 KB loop, modes 5-6); epilogue
  smem KW reduce -> patch -> bf16 store (S = 1) or FP32 partial + last-arriver reduce (self-resetting counters).
  Modes: 0 plain bf16 (control), 1 compressed, 2 compressed with 2-prmt pseudo decode (no decode ALU), 3/4 = 1/0 with
  L2::256B load hint, 5/6 = compressed/plain with the cp.async ring. NVRTC build on the GPU (~2 s, no torch headers).

## Local correctness (5070 Ti)
- 18:25 UTC (Triton, test_local.py --quick): real weights bit-exact (asm + Triton, BK 256/128), adversarial incl.
  all 65536 bit patterns bit-exact; 7 BF16 judge tests pass reference.check_implementation; probe rows exact.
- 19:05-19:35 UTC (CUDA czk): synthetic generator weights (4 layers) decode bit-exact; all 65536 bf16 bit patterns
  (incl. +-0, subnormals, +-inf, NaN payloads) bit-exact; wide-spread matrix with 30% zeros (70% exceptions)
  bit-exact + GEMM rel err 1.7e-3; GEMM rel err = plain bf16 (1.6-1.7e-3) for every layer x m in {1, 8, 16, 32},
  probe rows on exception columns bit-exact (modes 0 and 1). sanitize_cz2.py (every mode / MT / U / RT / KW / S
  path, m in {1,3,8,9,16,17,32}, 1% exceptions to force the overflow patch loop): compute-sanitizer memcheck 0
  errors, racecheck 0 hazards, synccheck 0 errors. Embedded check file passes prefill tests 0 and 3 locally.

## Other findings (local)
- Router hi/lo (real bf16_proj router, router_stats.py): hi exp entropy 2.54 b, 16-wide window 107-122 misses 147
  (0.007%); lo exp entropy 2.99 b, absolute 16-window misses 0.05%; lo exponent RELATIVE to hi (d = e_hi - e_lo)
  entropy 2.02 b, P(d=9)=0.50, geometric; 4-bit relative code (d 8..22) misses 64 (0.003%) + 35 zero lo -> hi 12 b +
  lo 12 b = 24 b/w (-25%, router 8.39 -> 6.29 MB); joint-entropy bound 20.56 b/w (-35.7%). FP32 direct only -12.5%
  (28 b) / -17% bound. decode_layer's router (router_dl_stats.py, different generator: stream-mean component):
  identical statistics (hi 16-window misses 0.0066%, rel-lo entropy 2.02 b, 64 misses, bound 20.56 b/w).
- decode_layer dense weights (qkv_gate, o, pooler, unpooler) use the same dense() = randn/sqrt(k) -> bf16 generator
  (problems/decode_layer/reference.py) -> format B applies unchanged with the same exception rates.
- SASS (sm_90a cross-compile, sass90.py): the Triton compressed kernel = wgmma with A from registers, but the decoded
  tile goes regs -> STS -> LDSM every half-block, plus planes via cp.async -> LDS (4 smem passes per weight), and a
  warp_group_dot_wait(0) right after each dot; 1565 SASS instr vs incumbent 908. czk: 21-35 KB SASS (register
  prefetch, unrolled U loop), 12-24 KB with the cp.async ring (main loop ~1 KB), 48-128 regs, no spills on sm_90a.
