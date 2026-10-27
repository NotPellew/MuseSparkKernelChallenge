# Pre-submit review: cand_r17_fe.py (check 0c5cbce7f30d48c7 = 1.796x [1.769, 1.823], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-26, 08:40-10:20 UTC. Kimi reviewed independently; its r17_fe
  write-up was not read.
- **Board file:** cand_r15_f1.py at 1.741x (Opus and Kimi both CLEAN).
- **Budget:** no `okc check` or `okc submit` was run. The reviewed file was not edited.
- **Work dir:** scripts and logs are in /tmp/rev_moe_r17fe/:
  - gate.sh / gate.log and gate2.sh / gate2.log: the runtime gate.
  - make_hooked.py: builds the test copies fe_hook.py and fe_hook_a4s.py.
  - poison_rev.py, jl_rev.py, routings.py, san_rev.py, san_ctrl.cu: the test drivers.
  - sass_audit.py and fe_sm90.sass: the SASS audit.
  - The logs that NOTES cites in /tmp were lost in a reboot, so every runtime check below was re-run.

## Verdict: CLEAN

There is no blocker and no major issue. I found 2 minor items (L1, L2) and 4 informational ones (I1-I4); none needs a
change before submitting. Submit `problems/moe_w4a16/cand_r17_fe.py` as it is. It is byte-identical to
`r17/cand_r17_fe.py` and to the pin `h200/candidates/moe_w4a16/round10/08_r17_fe.py` (md5 a4dbc158).

## 0. Hash proof and judge log
- `python3 dev/okc_hash.py 0c5cbce7f30d48c7 problems/moe_w4a16/cand_r17_fe.py` returned
  `MATCH job=0c5cbce7f30d48c7 ... status=done`.
- Judge log (profiles/cand_r17_fe.0c5cbce7f30d48c7.log):
  - `[build] 44.7s arch=sm_90 variants=23` and `fused path ok, self-test worst rel err 4.88e-04`.
  - No `WARNING self-test failed` line and no graph-capture fallback line, so every bucket ran its DEFAULTS entry.
- The judge profile confirms which kernels ran:
  - Every scored shape except bs1 ran its DFL kernel pair: dss 67110913 for K1, 67127809 for K2.
  - bs256 ran the a4 K1 `<8,2,2,4,67110913,true,1,false,true>`.
  - bs1 ran the board pair.
- The judge's `[regs]` line matches my local nvcc 13.4 sm_90 build. The a4 K1 uses 219 registers with 0 stack at
  1 CTA/SM. The bucket-128 DFL K1 uses 128 registers with 24 B of stack (the board K1 has 16).

## 1. Weights (OK)
- `_repack_one`, `_repack` and `_il*` are textually identical to the board's. They pack the same 4-bit E2M1 codes into
  a bit-permuted int32 layout. Codes whose E4M3 scale byte is 0 are zeroed, which is lossless because their values are
  already 0.
- The E4M3 scale bytes are only permuted. The global scales are multiplied by 256 in fp32, which is exact.
- No IL or IL2 copy is made: no FE variant sets those dss bits.
- post_norm_w stays BF16 as given (`state["norm_w"]`), and 1 + w is formed in fp32 in-kernel.
- inter stays BF16, like SGLang's. y is fp32, which is wider than SGLang's BF16 and therefore allowed.
- DEFAULTS_BOARD is byte-identical to cand_r15_f1's DEFAULTS. Every board variant is still compiled. The only
  additions are 4 K1 and 3 K2 DFL variants.

## 2. Memory ordering (the main risk): correct

### Release (K1, DF == 2, cand_r17_fe.py:1229-1241)
- In each of the CTA's last FL tasks (`tl >= t_first`, a CTA-uniform condition), every warp runs `__syncthreads()`.
- Warp 0 then runs `fence.acq_rel.gpu` and a relaxed `red.add` of the precomputed per-expert count, with lane = local
  expert.
- This is the cumulative release pattern that cooperative-groups grid.sync uses: every warp's inter stores →
  bar.sync → fence by warp 0 → atomic.
- The counts live in the fused-combine flag area, which K1 does not otherwise use (1323-1333). Warp 0 writes them and
  only warp 0 reads them (the same thread writes and reads each slot). The highest slot used is
  (min(FL, NW) - 1) * 32 + 31, below NW * 32 + 4.
- Flush 0 releases tasks 0..t_first and flush k releases task t_first + k. So each K1 task is released exactly once,
  and each expert's counter ends at exactly its K1 task count.

### Acquire (K2, 1180-1183 and 753-759)
- Every lane calls `wait_ready` (ld.acquire; then a relaxed spin with nanosleep; then CCTL) at two points:
  - before the x-ring prologue of its first task;
  - in the super-step where the ring first loads the next task's rows (`first_x`), when that task's expert differs.
- `need` comes from K2's own routing (`SI_CNT[e]`) and K1's tiling (`k1nt8`, `k1adapt`, `k1nrbg`). It uses the same
  formula as K1's build_routing.
- The counters only grow until K3, and every update is an RMW. So the acquire synchronizes with every release of
  that expert (the release sequence).
- x L1 prefetch is compiled out (FEATURES XPF 0) and is also forced off under DF (`x2 = 0`).

### SASS audit (sm_90, local nvcc 13.4; the judge's register counts are identical)
I ran a CFG dataflow over every path of every variant actually built (/tmp/rev_moe_r17fe/sass_audit.py).
- **All 4 DFL K1s** (k4r2n1, k2r2n1, k2r2n2 and a4 k2r2a4): on every path to the one REDG, the last STG is followed by
  `BAR.SYNC 0x0`, then `MEMBAR.ALL.GPU` (+ CCTL.IVALL), then `REDG.E.ADD.S32.STRONG.GPU`.
- **All 3 DFL K2s:**
  - **Prologue:** `ACQBULK` (griddepcontrol.wait) runs only when pdl is set and dflow is 0. Otherwise, when dflow is
    set, the code is `LDG.E.STRONG.GPU`; `CCTL.IVALL`; compare with need; then a spin of `NANOSLEEP 0x80` and
    `LDG.E.STRONG.GPU` with a branch on the loaded value, then `CCTL.IVALL`. The first `LDGSTS` comes after this.
  - **In the loop:** the poll is gated on `dflow && tl + 1 < my_nt && ss == NSS - 1`, with ss == 7 for KS 2 and
    ss == 3 for KS 4. It also checks next expert != current. The next task's `LDGSTS` (0x5550.. in k2r2n1) can only be
    reached through the block that runs after the poll.
- K2 reads inter only through `LDGSTS.E.128` (cp.async.ca x ring). There is no inter `LDG...CONSTANT` (nc), and the
  `ldg_xx` path is compiled out by `if constexpr (XR > 0)`. The `.CONSTANT` LDGs are weights and ids. The weak
  `LDG.E.NA.128` loads are the PW prologue weight loads.
- (I1) ptxas drops the load of the trailing `(void)ld_acquire_gpu(p)` and keeps only its CCTL.IVALL. The spin exit is
  therefore a strong load whose value is branched on, followed by CCTL.IVALL. That is the same instruction pair ptxas
  emits for ld.acquire.gpu itself (the first poll), so ordering is intact.

### Counter reset (OK on every path)
- With df != 0, `_fused` always launches the separate combine kernel with nrdy = 32 (2337-2339). `fz` forces df = 0,
  and `v1 < 0` (mega) forces df = 0.
- K3 zeroes rdy after its griddepcontrol.wait (1591-1592).
- K2 completes only after some thread of it has read each active expert's final count. Every active expert has at
  least one K2 task, and every task polls. So the reset is later in coherence order than every red.
- The next call's K1 has no PDL attribute, so it starts after K3. That holds within a chunked bs > 1024 call too.
- If the sfgen or smem fallback swaps in non-DF kernels while df stays set, both K1 and K2 are swapped. The K2 then
  has DFC 0 and does griddepcontrol.wait, and K3 zeroes counters that are already zero, so nothing can hang.
- Every graph replay ended with rdy == 0: 726 judge-like replays, listed in section 4.

### Forward progress (deadlock-free by construction)
- K1 runs `griddepcontrol.launch_dependents` as its first instruction (1294). PDL launches K2 only after every K1 CTA
  has triggered or exited, so every K1 CTA is resident or done before any K2 CTA exists.
- K1 waits on nothing, so a polling K2 CTA can only wait on K1 CTAs that are already running.
- This holds whatever the occupancy is. If the K1 grid did not fit in one wave, its last CTAs would not have
  triggered, and K2 would simply not launch yet.
- Grids on H200 (132 SMs) are NSM x min(c, occ), which is one wave:
  - The decode DFL K1s are 264 CTAs at 2/SM, which fills the register file (2 x 127-128 registers x 256 threads).
  - The a4 K1 is 132 CTAs at 1/SM (219 registers, 57,344 per CTA). A 128-register K2 CTA (32,768) cannot co-reside
    with it, so K2 CTAs only start on SMs whose K1 CTA has exited.
- K3 is PDL on K2 and launches only after all K2 CTAs are resident. Its ACQBULK wait therefore blocks nothing.
- Spinning costs one strong load per 128 ns per warp.
- The 7 judge runs with DFL kernels (r17c, FB, FC, r17d, FD, r17e, FE) passed with no hang.

## 3. cp.async and sanitizers (OK)
- The K1/K2 x ring (XR 2, not CX) does `cp_wait<0>` followed by `named_bar(1 + ks, RBG*32)` over the k-slice group
  that shares the ring. The refill of the oldest slot comes after that barrier, which also covers the WAR hazard.
- The new DFL shared memory (counts) is per-thread, as described in section 2.
- compute-sanitizer results (gate.log; the driver builds state exactly as prepare does, minus the self-tests):
  - racecheck on moe_gemm: **0 hazards** on exact FE at bs 1/8/16/33/33-skewed/64/130/200, and on the a4-forced copy
    at bs 8/24/33/33-skewed.
  - synccheck: **0 errors** on the same sets.
  - memcheck on all kernels: **0 errors** on exact FE at bs 1/8/33/130/257/700/1100 and on a4-forced at 8/24/33.
- Positive controls (gate2.log). Each tool reports the bug it is meant to find:
  - **racecheck on FE's own kernels, restricted to CTA 3.**
    - Unmodified FE at bs16: 0 hazards.
    - The same build with the x-ring barrier removed (REVNOXBAR): "Race reported between Read access at
      moe::lds128 ... and Write access at moe::cp_async_x<2> [33280 hazards]". So racecheck does see FE's x-ring
      traffic.
    - The unrestricted version of this control found so many hazards that it was OOM-killed at the 8 GB cap.
  - **Tiny kernels** (san_ctrl.cu):
    - synccheck reports "Barrier error detected. Divergent thread(s) in warp".
    - memcheck reports "Invalid __global__ write of size 4 bytes".
    - racecheck reports "1 hazard displayed (1 error)".

## 4. Nearby shapes (OK locally, with the a4 caveat)
- **Slow-producer poison test**, on the hooked copy fe_hook.py: the hooks are inert macros, and the build is the same
  source with `#if` blocks added. K1 runs, then K2 (PDL, DFL), on a NaN-filled inter, without K3. For every run I
  checked two things:
  - no y row of a local pair is NaN;
  - the counters equal the exact per-expert K1 task count computed in Python.

| test | sizes | result |
|---|---|---|
| REVSLOW (every 5th K1 CTA sleeps 40 us per task), FE DEFAULTS | 3, 8, 12, 16, 24, 33, 48, 64, 96, 130, 181 normal x5; 8, 33, 130 skewed x5; 16, 33, 130 hot1 x3; 16, 130 all8 x3 | **0 poisoned, 0 count mismatches** |
| REVSLOW, a4 K1 forced onto buckets 8/32 | 4, 8, 24, 33 x5; 8, 33 skewed; 24, 33 all8 | **0 / 0** |
| control: REVSLOW + NOPOLL | 16, 130, a4 33 | **15/15 poisoned** (the test is sensitive) |
| REVSLOWW (warps != 0 of every 3rd CTA sleep 80 us before their stores), barrier on | 8, 33, 130, a4 24 and 33 | **0 poisoned** |
| control: REVSLOWW + NOBAR (the flush's `__syncthreads` removed) | 8, 33, 130, a4 33 | **20/20 poisoned** (the CTA barrier is what orders the other warps' stores) |

- **Judge-like replays** (jl_rev.py): for each shape, kernel_fn is captured once. Every replay then gets fresh
  inputs, a 256 MB cold-L2 read, the judge's `reference.check_implementation`, and an rdy == 0 check.
  - Exact FE, normal and skewed x10 at bs 1, 8, 16, 32, 33, 64, 128, 129, 200, 256, 257, 384, 512, 700, 1024 and
    1100: **320/320 pass**.
  - Exact FE, adversarial routings x3 at bs 1, 8, 33, 128, 257, 512 and 1100: **126/126 pass**. The routings were:
    - hot1: one local expert per token;
    - hot4;
    - all8: every token on experts 0-7;
    - sparse1: a single local pair;
    - nolocal: output must be exactly 0;
    - dup: a duplicated expert in one token.
  - a4-forced copy, bs 3-38 x10 normal and skewed, plus hot1/hot4/all8/dup at 8/24/33: **280/280 pass**.
  - rdy was 0 after every one of the 726 replays.
- **What only the judge covers.** On sm_120 the a4 K1 needs more shared memory than the 99 KB opt-in limit
  (101,376 B) from **bs 35 up**: 101,392 B at bs 35, rising to 107,456 at bs 256 and 114,624 at bs 512. NOTES says
  bs <= 38, but the a4 K1 actually fits locally only up to bs 34.
  - So locally, buckets 256 and 512 (bs 182-724) run fallback3. The a4-forced tests above exercise the a4 K1 only at
    bs 3-11 and 23-34, where it already runs multi-flush with FL 3 and W = 1/2/4 tiles. The a4-forced bs 38 cases ran
    fallback3.
  - The a4 K1 + DFL K2 path at bs >= 35, which includes scored bs256 and nearby 182-724, has been run only on the
    judge:
    - three exact-kernel checks (FD, r17e, FE), each passing the 5 tests including bs257, with a reference check on
      every timed bs256 call;
    - the prepare self-tests at bs257 and bs489 against the fp32 reference;
    - `_validate_table` graph replays at bs256 and bs512;
    - the r17d/r17e lab eq-diff 0 at 192-600.
  - No slow-producer poison test or sanitizer run on sm_90 / H200 exists for that path. This is the remaining rental
    item.

## 5. Rules (OK)
- **Graphs:** capturable (validated in prepare and by the judge).
- **Control flow:** kernel_fn branches only on shape and config (`_pick` on bs), with no host syncs. Allocations
  depend on shape only.
- **Fresh inputs:** nothing derived from data is cached. rdy is per-call scratch that returns to 0 within each call.
- **Isolation:** no timing patches, no harness or frame access, no reference import, no subprocess or network. The
  imports are hashlib, math, os, statistics, sys, time, torch, nvfp4 and tempfile, plus sglang in the fallback only.
- **Native code:** native CUDA goes only through torch load_inline.
- **Frozen:** TUNE is False and prepare never reads it.
- **Timing:** K2 skipping griddepcontrol.wait does not shorten the measured span, because graph completion still
  waits for every node.

## 6. Fallbacks (OK)
- A DF self-test failure sets `table[b] = table_board[b]`, the board entry for that bucket (2502-2511). If that also
  fails, fallback3 is used.
- A DF graph-capture or replay failure retries the bucket with its board entry (2623-2628), and then falls back to
  fallback3.
- A build failure goes to SGLang Marlin, then to torch.

## 7. Noise
- Three judge samples of exactly these scored kernels: FD 1.787, r17e timed 1.781, FE 1.796, mean 1.788.
- The board is 1.741 on the leaderboard and 1.746 in its check, so the gain is +2.4-2.7%. That is about one CI
  half-width (±1.5%) per run, but it held in all 3 samples. Expect about 1.78-1.80 on a scored run.
- The 2-3% per-run noise can cost one or two ranks either way.
- By shape, the gain comes from bs16/32 (+2.5%), bs128 (+3.5%) and bs256 (+4-7%). bs1 is the board kernel
  (2.253).
- Nearby shapes (lab, paired):
  - bs48 is +1.1-1.3 us slower.
  - Every other measured nearby shape ties or wins: 4, 12, 24, 96, 192, 300, 384, 512 and 600. bs384-600 win by 6-7%.

## 8. Prepare time (OK)
- The judge measured 45.8-45.9 s, of which the build is 44.7 s and the self-tests plus validation about 1 s.
- If the build fails late, the fallback goes to SGLang Marlin. That costs well under the 300 s budget.
- DF fallbacks add at most two eager runs and one capture per bucket.
- An actual DF deadlock would hang prepare, so it is the one unbounded case. It cannot occur by the argument in
  section 2, and none occurred in 7 judge runs and about 730 local replays.

## Issues
- **L1 (minor, robustness), cand_r17_fe.py:2621-2628 (`_validate_table` except branch).**
  - If a DF chain throws after K1 has launched but before the combine kernel (for example a K2 launch error),
    `state["rdy"]` keeps K1's counts.
  - The next DF call could then pass a poll early. That heals itself at the next K3 and never happened on the judge.
  - Fix: `torch.cuda.synchronize(); state["rdy"].zero_()` in that except branch. The numeric self-test fallback at
    2502 is fine as it is, because K3 ran.
  - No change is needed before submitting.
- **L2 (minor, upstreaming), cand_r17_fe.py:2459.**
  - One rdy buffer serves every call made with this state. Two calls in flight at once (two streams, two graphs
    replayed concurrently, two-batch overlap) would mix their counters.
  - This is harmless for the judge, which uses one stream.
  - Upstream it needs one counter buffer per concurrent instance (per stream or per layer).
- **I1 (info), cand_r17_fe.py:104-110.**
  - ptxas elides the trailing acquire load. This is correct, as shown in the SASS audit in section 2.
  - For an upstream version, prefer a loop condition on an acquire load
    (`while (ld_acquire(p) < need) __nanosleep(..)`), so that the PTX alone is the textbook acquire.
- **I2 (info).**
  - K2 reads inter through L1-allocating `cp.async.ca` (the board's XLD 2 flavour).
  - This is safe because every such read follows that thread's acquire. The acquire's CCTL.IVALL invalidates the
    SM's L1, and no inter line is ever loaded before its expert's counter is complete. XPF is compiled out and forced
    off under DF.
  - If x prefetch is ever re-enabled with DF, this argument breaks.
- **I3 (info, perf).** The bucket-128 DFL K1 spills slightly: stack 24 B, against 16 B for the board's
  `<8,2,2,2,2049>`. It still wins on the judge (bs128 1.835).
- **I4 (info, docs).** In NOTES, "local a4 runtime coverage only at bs <= 38" should read bs <= 34; the size table is
  in section 4.
