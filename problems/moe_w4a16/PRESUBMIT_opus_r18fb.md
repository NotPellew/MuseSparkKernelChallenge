# Pre-submit review: cand_r18_fb.py (check e5a844c557104e52 = 1.900x [1.871, 1.928], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-26, 13:35-14:00 UTC. Kimi reviewed independently; its r18 write-up was
  not read.
- **Board file:** cand_r17_fe.py, scored 1.779x. Opus reviewed it CLEAN in PRESUBMIT_opus_r17fe.md.
- **Budget:** no `okc check` or `okc submit` was run. The reviewed file was not edited.
- **Work dir:** scripts and logs are in /tmp/rev_moe_r18fb/. Builds used a private TMPDIR there, so no cached
  author build was reused.
  - lossless.py / lossless.log: inverts the L13 repack and decodes it independently.
  - bitexact.py: FA vs FB outputs.
  - sass_audit.py (K1, from r17) and sass_audit_k2.py (new, path-sensitive K2). Inputs are fb_sm90.sass and the
    control build ctrl_sm90.sass.
  - gate.sh / gate.log and gate_ctrl.sh / gate_ctrl.log: the runtime gate.
  - board.log: replays of the board fallback table.
  - smem.py: shared memory per variant.
  - make_hooked.py, poison_rev.py, jl_rev.py, san_rev.py, routings.py: the r17 drivers, retargeted to FB.

## Verdict: CLEAN

There is no blocker, no major issue and nothing new to fix. Submit `problems/moe_w4a16/cand_r18_fb.py` as it is. It
is byte-identical to `r18/cand_r18_fb.py` (md5 4b2445a9).
- The minor items L1 and L2 from r17 carry over unchanged.
- One new informational item (I5) covers what only the judge has run.

## 0. Hash proof and judge log
- `python3 dev/okc_hash.py e5a844c557104e52 problems/moe_w4a16/cand_r18_fb.py` returned
  `MATCH job=e5a844c557104e52 ... status=done`.
- Judge log (profiles/cand_r18_fb.e5a844c557104e52.log):
  - `[build] 54.6s arch=sm_90 variants=25` and `fused path ok, self-test worst rel err 4.33e-04, sf_fast=True, 55.9s`.
  - There is no WARNING or fallback line, so every bucket runs its DEFAULTS entry.
  - That includes bucket 1024, which was self-tested at bs 1001 and graph-validated at bs 1024 on the H200.
- The judge profile shows the new kernels ran as configured:
  - bs32 and bs128 ran the a2 pair `<8,2,2,2,67110913,..,true>` / `<8,2,2,2,67127809,..,true>`.
  - bs8 ran K1 `<8,2,2,1,67110913>` with K2 `<8,4,2,1,67127809>`.
  - bs256 ran the a4 K1.
  - bs1 ran the board pair.
- The diff against r17_fe is 65 lines:
  - dequant13 replaces the single dequant call site, at line 859; the old `dequant` is still defined but unused;
  - POS13;
  - 2 new variants, the a2 K1 and the a2 K2;
  - table changes for buckets 4, 8, 32, 128 and 1024;
  - bs 8 added to the self-tests.
- Everything else is byte-identical to FE, including the release/acquire code, K3's reset, the fallbacks, the rules
  surface and `_sgl_*`.

## 1. L13 repack: lossless, still NVFP4 (OK)
My own test (lossless.py) ran on all 64 real matrices: 32 local experts x (w13 gated, w2), from
`reference.generate_weights`, the judge's generator. It also ran on 2 uniform-random-byte matrices with random scales,
about 1/7 of them zero, which cover every code in every nibble position plus the zero-scale path.
- **Exact inversion.** I read each code's 4 bits back out of the packed int32 words through POS13. I then applied my
  inverse of `view(nrb,2,8,64,2,4,2,4).permute(0,3,2,5,4,6,1,7)` and of the gated row order. That returns exactly
  the given nibbles: **66/66 matrices**. Codes in groups whose scale byte is 0 come back as 0, as in FE; their value
  is 0 either way.
- **Independent decoder.** I wrote a numpy model of the kernel's `dequant13`: `(q<<2)&M`, `(q<<6)&M`,
  `rotl(q,12)&M`, `(q&0x81808180)|(rotl(q,8)&0x00400040)`. I read each bf16 half and multiplied it by 2^126. That
  equals `E2M1[code]` of the given bytes for every element, including the subnormal codes 1 and 9 and the signed zero
  8: **66/66**.
- **Register identity.** For every word, the a0..a3 that `dequant13` makes from FB's word equal, bit for bit, the
  a0..a3 that FE's `dequant` makes from FE's word: 66/66.
  - So the MMA operands are identical to the board's. hmul2 with the same Sg/Sg8 follows, unchanged.
  - End to end, FA (FB without L13) and FB produce **bit-identical** kernel_fn outputs in **124/124** eager runs. These
    cover bs 1-1100, normal, skewed, hot1, all8 and dup. The codes differ between the two files and the scales are
    equal.
- **Storage.** The codes are int32 [E,nrb,64,32,4]: 4 x numel = the given uint8 bytes. Shapes:
  - w13: 16,777,216 bytes in, 16,777,216 out;
  - w2: 8,388,608 in, 8,388,608 out.
  - The E4M3 scale bytes are only permuted (torch.equal to FE's).
  - gs is fp32 x 256 (exact, as in FE).
  - Nothing is stored wider, no extra copy is made, and the weights stay NVFP4.
- `POS` is a permutation of 0..31: the module asserts it, and I re-checked.

## 2. DFL / PDL ordering on sm_90 SASS (OK)
I made a fresh nvcc 13.4 sm_90 build of the exact file. Its register counts equal the judge's `[regs]` line.

**K1, all 5 DFL K1s built:** k4r2n1, k2r2n1, k2r2n2, the new a2 k2r2a2 and a4 k2r2a4. On every path, the last STG is
followed by `BAR.SYNC 0x0`, then `MEMBAR.ALL.GPU`, then `REDG.E.ADD.S32.STRONG.GPU`.

**K2, all 4 DFL K2s:** k4r2n1, k2r2n1, k2r2n2 and the new a2 k2r2a2. The r17 flow-insensitive check cannot prune
the dflow == 0 path, so I wrote a path-sensitive must-analysis (sass_audit_k2.py):
- It assumes a DF launch: `ULDC c[0x0][0x2d0]` is `a.dflow`, the offset checked against GemmArgs.
- It prunes branches on predicates proven equal to `dflow != 0`.
- Result: every LDGSTS (the x-ring cp.async reads of inter, 72 in the a2 K2) is preceded on every path by
  `LDG.E.STRONG.GPU` followed by `CCTL.IVALL`.
- The a2 K2 prologue is the FE pattern, at 0x3990 / 0x3c30-0x3c80:
  - ACQBULK only when `!dflow && pdl`;
  - otherwise the strong load + CCTL, then a NANOSLEEP 0x80 spin and a CCTL before the first LDGSTS at 0x3df0;
  - the in-loop poll at 0x5a70-0x5bb0 runs before the named barrier and the next task's LDGSTS.
- K2 reads inter only through LDGSTS. The extra `.CONSTANT` LDGs in the a2 K2 (25 against 15) are the weight loads of
  its second tile-width path.

**Positive control:** the same build with REVNOPOLL + REVNOBAR, sm_90. The K1 audit reports all 5 DFL K1s
UNORDERED, and the K2 audit reports all 4 DFL K2s NOT ORDERED. Both audits therefore detect the missing barrier and
poll.

**Counter reset:** that code is unchanged from FE (r17 section 2). The runtime confirms it: `rdy == 0` after every
one of 1,356 graph replays and every sanitizer call.

## 3. The 16-token tiles (a2) and bucket boundaries (OK)
- **Width rule.** `w = min(NTMAX=2, c <= 8 ? 1 : 2)`, `nt = ceil(c / (8w))`.
  - K2's `k1_need` uses the same rule from v1's (nt8, adapt), and K1's nrbg is passed in.
  - The slow-producer poison test checks that the counters equal my Python formula **exactly** in every run, with
    c up to 181 on one expert (hot1).
- **_pick boundaries.** The bucket is the log-nearest one, ties to the smaller:
  - bs 2 → 1, 3-5 → 4, 6-11 → 8, 12-22 → 16, 23-64 → 32, 65-181 → 128, 182-362 → 256, 363-724 → 512, ≥ 725 → 1024.
  - Tested there: bs 2/3/4/5/6, 11/12, 22/23, 31/32/33, 47/48, 63/64/65, 127/128/129, 181/182, 256/257, 724/725 and
    1024/1100/2049 (normal and skewed x10 each), plus the adversarial routings.
- **Tails and rows beyond an expert's count.** hot1, all8 and dup at bs 5-181 make experts with c = 9..181 tokens,
  so 16-token tiles have every tail length.
  - Reference check on every replay, plus memcheck: if a padded row wrote into another pair's inter or y, the output
    would change.
  - `nolocal` is exact zero.

## 4. Runtime gate (gate.log, gate_ctrl.log, board.log): all OK
**Slow-producer poison test** (every 5th K1 CTA sleeps 40 us per task; K1 then K2 on a NaN inter, without K3): **0
poisoned and 0 count mismatches** on all of these:
- 26 sizes, normal x5: 3, 4, 5, 6, 8, 9, 11, 12, 16, 22, 24, 31, 32, 33, 40, 47, 48, 63, 64, 65, 96, 127, 128, 129,
  130 and 181;
- skewed x5 at 4, 8, 32, 33, 48, 64, 128 and 129;
- hot1 x3 at 5-181;
- all8 x3 at 9-130;
- dup x3 at 8, 33 and 128;
- the a4-forced copy at bs 6-34, x5 normal plus hot1 and all8.

The controls are sensitive:
- NOPOLL poisons 25/25: bs 8, 16, a2 33, a2 128 and a4 33.
- Slow non-0-warp stores with the barrier on give 0 poisoned.
- The same with NOBAR poisons 20/20.

**Judge-like replays** (capture once; then for each replay fresh inputs, a 256 MB cold-L2 read,
`reference.check_implementation` and an rdy == 0 check): **ALL OK**.
- R1, exact FB, normal + skewed x10 at 32 sizes from 1 to 1100: 640 replays.
- R2, adversarial x3 (hot1, hot4, all8, sparse1, nolocal, dup) at 19 sizes, including 1, 4, 8, 9, 17, 31/32/33, 47/48,
  64/65, 127/128/129, 257, 512, 1024 and 1100: 342 replays.
- R3, bs 2049 (two 1024 chunks plus 1): 4 replays.
- R4, a4-forced at bs 6-34: 230 replays.
- Board fallback table as the live table (fb_board.py), 14 sizes x 2 routings x 5: 140/140 pass. This is the DF-off
  path, also on L13 codes.

**Sanitizers:**
- racecheck on moe_gemm, exact FB at bs 1, 4, 8, 16, 32, 33 skewed, 48 hot1, 64, 65 and 128 skewed: **0 hazards**.
- synccheck on the same sizes: **0 errors**.
- memcheck on all kernels at bs 1, 4, 8, 17 hot1, 32, 33, 64 all8, 65, 129, 257, 724, 1024 and 1100: **0 errors**.
- On the a4-forced copy at bs 8, 24 and 33 skewed, all three tools are clean.
- **Positive controls:**
  - racecheck restricted to CTA 3: exact FB at bs 16 / 32 (a2) / 128 (a2) gives 0 hazards.
  - The same with the x-ring barrier removed reports "Race ... lds128 ... and Write access at cp_async_x<2>" at all
    three sizes: 36k, 83k and 111k hazards.
  - The tiny kernels: synccheck 128 errors, memcheck 257 errors, racecheck 1 hazard.

## 5. Registers and stack (OK)
These are the judge's numbers; my sm_90 build agrees.
- Every table kernel matches FE except:
  - the a4 K1 is 221 registers, 0 stack (FE 219);
  - the board 1024 K1 is 238 (FE 239);
  - the new a2 K1 and K2 are each 128 registers with 16 B of stack at 2 CTAs/SM. This is the same 16 B as the board's
    bucket-128 K1, and the judge measured bs128 +16%.
- The sfgen fallback kernels went from 16 to 32 B of stack. They never run on these weights (`sf_fast=True`).
- Shared memory per CTA:
  - the a2 K1/K2 at bs 1024: 79,808 B, so 2/SM fits the H200's 228 KB;
  - the a4 K1 at bs 1024: 128,960 B, under the 227 KB opt-in.

## 6. Rules, fallbacks, prepare time (OK; code unchanged from FE)
- **Rules:** the imports and API surface are identical to FE (diff). The file is graph-capturable and frozen
  (TUNE False). It does not start processes, use the network, patch timing or import the reference. The weights stay
  NVFP4 and post_norm_w stays BF16.
- **Fallbacks:**
  - A DF self-test failure or a capture/replay failure sets `table[b] = table_board[b]`. The new bucket 4 has a board
    entry, FE's board bs8 entry.
  - Next comes fallback3.
  - A build failure goes to SGLang Marlin, which uses the original `state["weights"]` and is unaffected by L13.
  - The board table works on L13 codes (140/140 above).
- **Prepare time:** 56.0 s on the judge (build 54.6 s with 25 variants). If the build fails late (at most ~60 s), the
  SGLang fallback still finishes well under 300 s.

## 7. What stays judge-only (sm_120 limit is 101,376 B)
- The a4 K1 fits locally only at **bs <= 34**: 101,360 B at 34 and 101,392 B at 35.
- So locally buckets 256, 512 and **1024** (bs 182 and up, and every 1024-chunk and every tail chunk of 182 or more)
  run fallback3. The FB a4-DF path at bs 182-1024 has run only on the judge:
  - this check's 5 tests (bs257) and the timed bs256 calls, each reference-checked;
  - the prepare self-tests at bs 257, 489 and 1001;
  - `_validate_table` graph replays at 256, 512 and 1024.
- Locally the a4 DFL K1 is covered at bs 6-34 (forced copy): poison, replays and all three sanitizers.
- Everything else in FB, including all a2 and bucket-4/8 paths, is covered locally on sm_120.

## Issues
- **L1 (minor, carried over from r17), cand_r18_fb.py:2642-2650 (`_validate_table` except branch).**
  - If a DF chain throws after K1 launched, `rdy` can keep counts.
  - Fix: `torch.cuda.synchronize(); state["rdy"].zero_()` there.
  - Not needed for submit.
- **L2 (minor, upstreaming, carried over), cand_r18_fb.py:2480.**
  - One rdy buffer per state, so concurrent instances (streams or overlapped layers) need one buffer each.
- **I1-I4:** unchanged from r17. The trailing acquire is elided by ptxas, but the SASS is still ordered; K2 uses
  L1-allocating cp.async.ca, safe given the CCTL.IVALL; I3 now also applies to the a2 kernels' 16 B of stack.
- **I5 (info, coverage), cand_r18_fb.py:2070 (bucket 1024 = a4 DF).**
  - bs 725-1024 now run the dequant-once a4 K1 with the DFL K2. That has been exercised on the H200 only by one
    self-test (bs 1001) and one graph validation (bs 1024).
  - The kernels are the ones scored at bs256 (more tasks, 128,960 B smem). No action is needed; the H200 rental
    should add a poison test and a sanitizer run of the a4 path at bs 256/512/1024.
- **I6 (info, cleanup), cand_r18_fb.py:246.** `dequant` (L11) is now dead code. For an upstream version, delete it so
  only the decoder that matches POS13 remains.
