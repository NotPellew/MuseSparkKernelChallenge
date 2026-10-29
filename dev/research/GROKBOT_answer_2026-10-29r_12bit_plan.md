# 12-bit plan for muse_bf16_proj (KernelLab, 2026-10-29 09:10 CET)

Yannic asked whether a well-run 12-bit kernel would beat the bf16 leader (1.6367) and approved starting tests.
This file gives: (1) the bound and where the gain comes from, (2) whether unpacking 12-bit is cheap enough at
m=128/256, (3) why the earlier tries failed, (4) three ranked designs, and (5) the cheapest box probe.
It is CPU-only desk work. No jobs ran. Script: dev/research/tools/k12_bound.py (judge medians of board job
9217ec59 embedded; run `python3 dev/research/tools/k12_bound.py`).

## 1. The bound in plain math

Score = geomean over the 6 loads of (sum SGLang us / sum our us). Every shape has weight 62, so each load is a ratio
of plain sums. We measure 1.5009 (loads d1 1.659, d16 1.579, d32 1.384, v1 2.036, v16 1.286, v32 1.204).

Model per shape: time = R + max(bytes / 4.45 TB/s, 2*m*n*k / (989 TF * eff))
- bytes = 1.5*n*k for 12-bit (0.75 of bf16), 2*n*k for bf16. The router is fp32 hi+lo (4*n*k = 8.39 MB), so it
  cannot be 12-bit; its floor is 1.89 us + R.
- R = fixed cost per call (launch tail, prologue, split-K reduce). 1.5 us is good, 2.0 us is normal for us.
- eff = how much of the tensor peak we get. 100% is impossible, 75% is a realistic best (cuBLAS's m256 pooler
  already runs at about 75%: 24.79 us measured vs 24.66 modelled).
- A shape that is already faster than its model keeps its measured time.

What the floor would give:

| fixed cost R | tensor eff | all shapes at floor |
|---|---|---|
| 1.5 us | 100% | 1.938 |
| 1.5 us | 75% | **1.860** |
| 2.0 us | 100% | 1.825 |
| 2.0 us | 75% | **1.758** |

So the realistic ceiling is about 1.76-1.86, above the leader's 1.6367. (The 29q note said 1.824; I could not
rebuild that exact number. It most likely ignored the tensor limit at m=256. Use the table above instead.)

Where the gain comes from (R 1.5, eff 75%; three groups):
- (a) m<=32 shapes that are already 12-bit but slower than their floor (d1, d16, d32, v1 = m8): alone 1.501 -> 1.666.
- (b) m>=128 shapes that are still bf16 cuBLAS (v16 = m128, v32 = m256): alone 1.501 -> 1.618.
- (c) routers down to their fp32 floor: alone 1.501 -> 1.545.
- Order a,b,c: 1.666 -> 1.796 -> 1.860. Order c,b,a: 1.545 -> 1.672 -> 1.860.
- Fair split of the gain (Shapley, average over all orders): **a 49%, b 36%, c 15%** (at R 2.0: a 44 / b 42 / c 14).
- Fixed cost: with every shape at its floor, R=0 gives 2.285, R=1.0 gives 1.982, R=1.5 gives 1.860, R=2.0 gives 1.758,
  R=3.0 gives 1.631. **Each 0.5 us of fixed cost per call costs about 6% of score.** Fixed cost is not a separate
  lever. It is built into every design below and decides whether any of them win.

The biggest single gaps (measured minus 12-bit floor, R 1.5):
- d32: qkv +4.17, pooler +3.33, unpooler +2.83, router +1.78, o +1.52 us. d32 alone at its floor = +4.1% score
  (1.501 -> 1.563).
- d16 qkv +2.17, v1 qkv +1.68 / unpooler +1.62, d1 qkv +1.59 us.
- v16: qkv 13.94 vs 8.01, o 6.76 vs 4.40, pooler 20.53 vs 13.08, unpooler 18.91 vs 13.08 us.

m=128 versus m=256 (this is the key point for "12-bit bf16"):
- At m=128, 12-bit pays. With only b changed: bf16 at its floor gives 1.565 (v16 1.563). 12-bit at its floor gives
  1.618 (v16 1.907). Pooler m128: bf16 floor 16.58, 12-bit floor 13.08, tensor-only 11.58 us (75%).
- **At m=256, 12-bit is useless.** m256 is compute-bound. Pooler m256: 12-bit stream 11.3 us, tensor at 75%
  23.2 us, measured 24.79 us. Streaming 12-bit needs 154% of the tensor peak (bf16 needs 115%). The only lever at
  v32 is tensor efficiency. So **12-bit work targets m=32 and m=128 only.**

One design does not beat the leader by itself. My realistic estimates: D1 (v16) 1.501 -> ~1.570, D3 (d32) -> ~1.536,
both together ~1.607. Getting past 1.6367 also needs lower fixed cost on d1/d16/v1 qkv/unpooler and the routers.

## 2. Unpack budget at m=128 (and m=256)

Ops per weight, counted from the real code (dec() in v18_inflated_source.py, line 7079), compiled for sm_90a
(nvcc 13.4, cuobjdump, CPU only, /tmp/k12/dec.cu). For 32 weights (one lane's four dec() calls) the code is:
24 PRMT + 20 LOP3 + 4 SHF = 48 integer-pipe ops = **1.5 ops per weight**. I budget 1.75 per weight for loop,
address and escape overhead. Escapes are rare: the 3-bit code covers 16 binades, so about 1e-4 of weights escape
(estimate for weights of size ~1/sqrt(K)). The patch() loop is negligible.

Assumptions (H200 SXM): 132 SMs; 1.755 GHz sustained under load (1.98 GHz boost); 64 INT32 lanes/clk/SM (16 per
SMSP); 4 warp issues/clk/SM; dense bf16 tensor 989 TF (~2048 FMA/clk/SM); smem 128 B/clk/SM; HBM copy 4.45 TB/s;
L2->SM read 6.4-10 TB/s (6.4 is the zg note's number; I have not measured it on the H200).

At the full 12-bit stream (4.45 TB/s / 1.5 B = 2.97e12 weights/s):
- per SM: 2.97e12 / 132 / 1.755e9 = **12.8 weights/clk/SM** (11.4 at 1.98 GHz).
- integer pipe: 12.8 * 1.75 = 22.4 lane-ops/clk of 64 = **35%** (30% at 1.5 ops/w).
- issue slots: 22.4 / 32 = 0.7 warp-instr/clk of 4 = **18%**.
- tensor at m=128: 2*128*2.97e12 = 760 TF = **77% of peak** (80% at 1.755 GHz). Tensor is busier than the ALU.
- per 64-row x 64-k chunk of one warpgroup at BN=128: wgmma = 64*128*64 / 2048 = 256 clk of the SM's tensor
  cores. dec = 60 warp-instr per warp = 120 clk of its SMSP's integer pipe. **Unpack is ~half of the MMA time per
  chunk.**

Verdict: **unpack is hideable at m=128 on throughput, but only if it overlaps the MMA.** If it runs back-to-back
(unpack, then wgmma, then wait_group 0), time = tensor + unpack = ~1.47x tensor, which would need 113% of the tensor
peak, so it is impossible. Two ways to overlap: (i) two consumer warpgroups ping-pong (one unpacks while the other's
wgmma runs), or (ii) async wgmma with wait_group 1 and a double-buffered A. At m=256 unpack is still only ~35% ALU,
but 12-bit has nothing to save there (compute-bound), so the point is moot.

The real budgets at m=128 are smem and L2, not the ALU:
- smem, swap-AB with A (weights) from registers (RS), R=128 rows per CTA: wgmma B (x) read m/32 = 4 B/w + x TMA
  write 2m/R = 2 B/w -> 6 B/w * 12.8 = 77 B/clk = **60%** of 128. OK.
- smem, producer warps unpacking bf16 into smem then SS wgmma: +2 B/w write +2 B/w read -> 10 B/w = 128 B/clk =
  **100%**. At R=256: 9 B/w = 90%. **Too tight; this is why RS ranks first.**
- L2->SM traffic: weights (12-bit) + x re-reads. x re-reads = (n/R) * |x|, |x| = m*K*2 bytes.
  Pooler m128 (|x| 2 MB, W 50 MB): R=64 -> 128 MB of x (zg G0 did this). R=128 -> 64 MB. R=128 + cluster-2
  multicast -> 32 MB. Total 82 MB at 6.4-10 TB/s = 8.2-12.8 us, against an HBM stream of 11.3 us. **L2 can co-limit
  the m=128 kernels. This is the main unknown, and the probe measures it.**
- registers, RS, R=128 (2 consumer WGs x 64 rows), BN=128: acc 64 + A double buffer 32 + raw prefetch 24-36 +
  ~30 misc = ~150-170 regs. 256 consumer threads * 170 = 43.5K of 64K regs, so it fits at 1 CTA/SM. Do NOT try
  4 consumer WGs (77K regs) or BN=256 RS at m=256.

## 3. What failed before and why

- r5 "wg" (bf16 swap-AB SS wgmma, m128/256; dev/r5/NOTES.md): correct, but lost every shape by 0.7-2.5 us. W
  streamed at 3.3 TB/s vs cuBLAS 3.8 TB/s (TMA row tiles had poor DRAM locality), fixed cost 0.5-2.7 us, split-K
  reduce. BM128 with 2 WGs was worse.
- r10 "zg" (12-bit RS wgmma, m65-128; dev/r10/NOTES.md L3/L4): correct, but 1.7x slower than cuBLAS (unp128 36.2
  vs 22.4 us ev). The mma.sync twin was only ~10% slower, so **the MMA and the unpack were not the limit**. Causes:
  (1) the exception patch read its lists from global, then from smem with 32-way bank conflicts (5-14 us);
  (2) even with no exceptions it was 20-25% slower (unp128 27.0 vs 22.4), because of x L2->SM traffic (BM64 means
  128 MB of x per call) and wgmma serialized per chunk (ptxas put a DEPBAR 0 at the loop back edge);
  (3) **the cluster-2 multicast variants (G4-G6) were never timed**, because the co-residency filter dropped them.
  zg v4 fixed the bank conflicts and the filter, but was never run on the H200.
- r12 lab6_cheap (mma.sync family, BN=128 S=2): spilled (255 regs, 272 B stack), 4.7x / 7.6x slower at pooler
  m128 / m256. lsk/lzk cannot launch at m>=128 (max BN 32, LZK_MAX_ROWS caps m at 64).
- m32w_gemm (the current d32 unpooler, 12-bit): its mma16/32/64 macros end with commit_group + wait_group 0, so
  unpack and MMA are serial. That is fine at m=32 (tensor ~25% of stream), but it would not survive m=128.

In short: ALU throughput never failed. Data movement (x re-reads), serialization (wait 0 / DEPBAR), the exception
epilogue and registers did. Each design below fixes these explicitly.

## 4. Ranked designs

### D1 (first): "zg v5" swap-AB RS wgmma for v16 (m=128)
- Layout: W rows on wgmma M, 64 per consumer WG; 2 consumer WGs (R=128 rows per CTA); all 128 tokens on N (BN=128).
- W: m32w-style ld.global.nc of the 12-bit planes straight into registers (PF 2-3 deep, no smem for W), dec() into
  a double-buffered A, escapes patched in registers (m32w patch(), rate ~1e-4).
- MMA: async wgmma with wait_group 1 (A double buffer) plus WG ping-pong, so unpack runs under the MMA. Check the
  SASS for no DEPBAR 0 per chunk.
- x: TMA mbarrier ring, multicast across a CN=2 cluster (adjacent row tiles), so x is ~32 MB per pooler call.
  Split-K S=2-4 is reduced over DSMEM (cluster CN*S <= 8). One launch, no cuBLAS splitKreduce.
- Targets: v16 pooler, unpooler, qkv; o last (small).
- Expected (us): pooler 20.53 -> ~14.5, unpooler 18.91 -> ~14.5, qkv 13.94 -> ~10.0, o 6.76 -> ~5.5. Score
  1.501 -> ~1.570 (+4.6%). Floor case 1.603. If L2 caps it (82 MB at 6.4 TB/s): ~1.544.
- Risks: L2->SM bandwidth; ptxas serializing RS wgmma (register hazard) anyway; multicast co-residency (untested
  since zg v3); 150-170 regs; fixed cost of the cluster prologue/epilogue (each +0.5 us costs ~1.5% here).
- Basis: zg v4 code (dev/r10/cand_r10_zg4.py) + m32w loader/dec, BN 64 -> 128.

### D2 (second): finish the m<=32 group, starting with d32 (overlaps forum lead 2)
- d32 qkv/pooler/unpooler sit 2.8-4.2 us above floor, and group (a) holds 49% of the total gain.
- Route d32 qkv and pooler through m32w_gemm<32,...> as well (today only the unpooler uses it). In m32w, replace
  wait_group 0 with wait_group 1 plus a double-buffered A. Tune PF/Q/S per shape.
- Expected: d32 to ~9.5 / 5.0 / 14.0 / 14.0 us -> score ~1.536 (+2.4%); floor 1.563. The same async change then
  carries to d16/v1 qkv.
- Risks: low. The 12-bit format and correctness already exist. The m=32 tensor share is small, so wait 1 mostly
  saves latency, not throughput. Lead 2 (bf16 d32 via m32w) already touches this, so coordinate, don't duplicate.

### D3 (third, fallback if RS hazards kill D1): warp-specialized SS
- Producer warps LDG the planes, dec(), and st.shared swizzled bf16. Consumer WGs run SS wgmma with wait_group 1.
  Tokens on M (2 x m64), W on N=256, so x re-reads are already 32 MB without multicast.
- Expected: same ceiling as D1 on paper. But smem runs at 90-100% at m=128, so in practice probably bf16-floor
  level (v16 ~1.56).
- Risks: smem port bound; producer registers/issue; deeper smem stages. Run it only if probe step (iv) shows RS
  wgmma serializes.

Not proposed: anything 12-bit at m=256 (compute-bound). At v32 the lever is tensor efficiency / cuBLASLt algos, as
in r10 LT.

## 5. Cheapest box probe (one job, ~5 min, measurement only, no okc)

P1 "k12probe": loads+unpack-only microbench at m=128 on the real shapes pooler [4096x8192] and unpooler
[8192x4096], with c12 planes from the real prepare() packer. D1 grid: R=128, CN in {1,2}, S in {2,4}. 25 reps,
cold L2, CUDA events, median.
- (i) LDG planes only (XOR into a sink): weight TB/s at 1.5 B/w.
- (ii) (i) + dec() + patch: TB/s.
- (iii) (ii) + x TMA ring, no MMA, CN=1 vs CN=2 multicast: TB/s, plus L2->SM bytes from the x counter.
- (iv) (iii) + RS wgmma BN=128, wait_group 0 vs wait_group 1 (double-buffered A): us vs cuBLAS 20.53 / 18.91.
  Dump the SASS DEPBAR count.

Decision rules:
- (ii) >= 4.0 TB/s (90% of copy) means unpack hides behind loads. Below 3.6, stop: unpack is not hideable at
  stream rate.
- (iii) CN2 >= 3.8 TB/s means x traffic is fine. If it drops >15% vs (ii), L2 is the limiter: try R=256 / CN4
  before any MMA work.
- (iv) wait1 within 10% of (iii) and < 16 us on pooler means build D1 fully. If wait1 == wait0, ptxas
  serializes: go to D3.

P2 (D2, d32): same harness at m=32 with the m32w variants wait0 vs wait1 on d32 qkv/pooler; keep if >= 0.5 us per
shape.
