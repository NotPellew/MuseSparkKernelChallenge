# Round 9 morning report (2026-10-25 ~04:15 UTC)

Leaderboard and job data were read at 02:46 UTC and 04:10 UTC. No checks and no submits came from this report.

## Score first

| problem | board now (rank / teams) | leader / #50 / #100 | tonight's r8 submit | best round-9 exact-file check | rank it would take |
|---|---|---|---|---|---|
| attention_decode | **1.852** r4d (129 / 648) | 2.910 / 2.118 / 1.907 | r8a **not submitted** (both reviews CLEAN) | **r9_frozen_b 1.985 [1.955, 2.025]** c94d30f8, +7.2% | ~77 |
| decode_layer | **1.686** o8a (110 / 591) | 2.285 / 1.838 / 1.703 | **o8a landed** d31ad0dd 1.686 (check was 1.672) | o9g 1.693 (2b12eb58). o9h 1.684 (714d4bec) is not submittable: prepare 294 s of 300. The fix o9i is unchecked | o9g ~107; o9i at 1.70-1.71 ~95-102 |
| prefill_layer | **1.393** r8_f2 (134 / 338) | 1.867 / 1.602 / 1.475 | **r8_f2 landed** 25f81651 1.393 (check was 1.424) | **r9_f2 1.410 [1.389, 1.431]** 921000ff, +1.2% | ~127 |
| bf16_proj | **1.342** cz7_f3 (78 / 870) | 1.610 / 1.404 / 1.320 | - | r9_a 1.346 [1.326, 1.366] de61ee2a: noise; its qkv16 entry regressed | ~77; ~71 at ~1.352 with the qkv16 fix |
| moe_w4a16 | **1.741** r15_f1 (205 / 693) | 2.523 / 2.092 / 1.950 | - | none frozen. The LA lab's timed path ran 1.754 (50673d2d); DF dataflow was refuted | - |

Check quota on 10-25 (`okc problems`):
- Decode has used 8 of its 10 team-cap checks, so 2 are left for the orchestrator.
- Every other problem has used 1 of 20.
- Scored runs: 0 of 10 everywhere.

Round 9 returned "failed" for attention, MoE, prefill and bf16 because the agents stopped before writing a structured
result. Their checks ran and their notes are current up to that point; this report collects them.

## Per problem

### attention_decode: the biggest gain on the table
- **r9_frozen_b** (`problems/attention_decode/cand_r9_frozen_b.py`, md5 4a8212c5; pin
  `h200/candidates/attention_decode/round9/41_r9_frozen_b.py`): **1.985x, 16/16, hash MATCH.**
  - It is r8a plus the WV9 kernel. WV9 is warp-specialized:
    - 2 loader warps drive a cp.async + mbarrier ring that runs 2 tiles ahead on the page table;
    - 2 V-transposer warps;
    - 2 consumer warpgroups run FP8 wgmma: QK reads both operands from shared memory, PV takes P from registers.
  - Judge times against the board:

    | shape | WV9 config | r9b | board |
    |---|---|---|---|
    | full v16 | s8 BN128 SYNC | 133.6 us | 160.9 us (-17%) |
    | full v32 | s4 | 249.7 us | 296.4 us (-16%) |
    | full v1 | BN64 OVL s132 | 18.1 us | 21.0 us (-14%) |

  - The other 9 shapes run the board's code.
- F1 (bfec3e8c) was 1.943x with WV9 on full v16/v32 only.
- R9-3 lab (2acd2b30) tested FMASK, PP ping-pong, PEXP, VTR, FUSE, and CLM (a one-node sliding verify with a cluster
  merge). None beat frozen_b's configs:
  - FMASK costs +3-5%.
  - PP+PEXP costs +15-18%.
  - CLM sliding is +24% to +120% slower than SL.
- r8a (`cand_r8_frozen_a.py`, 1.859x, Opus CLEAN 21:30 and Kimi CLEAN 00:11) was never submitted. r9b supersedes it:
  lines 1-3104 of r9b are byte-identical to r8a.
- **Reviews: none for r9b yet.** The WV9 kernel itself was read in full by the decode o9h review (PRESUBMIT_opus_r9.md):
  barrier counts, phases and the WAR order on V^T are correct. Its local sanitizer runs were clean: racecheck 0 on the
  sync-load build, memcheck 0, synccheck 0.

### decode_layer
- **Board 1.686 (o8a)** since 21:51 UTC. o9g (1.693) is only +0.4% over it, within noise.
- **o9h** (714d4bec) scored 1.684x, but the score hides its gain. In-layer WV9 cut:

  | shape | o9h | o9g |
  |---|---|---|
  | v1f | 134.9 us | 146.7 us |
  | v16f | 457.5 us | 488.6 us |
  | v32f | 700.5 us | 749.1 us |

  The 9 shapes that run identical code drew slow. With o9g's numbers for those 9 shapes, the score would be 1.714x.
- **Blocker:** o9h's prepare_s was 294.2 s against the 300 s limit.
- **Fix:** `cand_o9i_frozen.py` (md5 4e054ab0). Its 5 load_inline builds become 2, with per-kernel SASS identical, and
  it adds budget guards. Local cold prepare went from 96.5 s to 43.4 s. On the judge it is expected at ~180-200 s.
  - Review: o9h NEEDS FIX (B1, prepare time only). The fix stage confirmed o9i unchanged.
  - **It still needs one exact-file check.** Decode has 2 checks left in today's cap.
- Compressed twin `cand_o9i_cz_frozen.py` (md5 22562c08): unchecked, and it needs Yannic's approval (compression was
  approved for bf16_proj only). The checked compressed sibling o9g_cz scored 1.712x (be80930a, prepare 232 s).

### prefill_layer
- **r9_f2** (`problems/prefill_layer/r9/cand_r9_f2.py`, md5 43a141ed): **1.410x, 5/5.** It is r8_f2 plus the ck
  cold-expert kernel pair (each weight row decoded once per call) at the 3012 bucket (threshold 256) and the 16K bucket
  (threshold 128).
  - t4: 1.516 / 1.304. All r8_f2 t4 samples were 1.453-1.482, so this is the second sample showing about +2.6% at t4.
  - t1 drew low (1.206 / 1.162). The fx path at t1 is unchanged.
- r9_f1, with ck at 753 too, scored 1.417x (2c241ce7). Its t1 was lower, so ck at 753 was not shipped.
- No pre-submit review yet.

### bf16_proj
- **r9_a** (de61ee2a) scored 1.346x against the board's 1.342x, which is noise.
  - The hypothesis failed: qkv16 on lzk var19 S4 took 13.43 us against cz7's lskc C138 at 11.60 us (+1.8 us).
  - The r7 lzk entries were otherwise at or below cz7_f3: poo32 17.94 vs 18.93, unp32 17.29 vs 18.22, poo1 14.87 vs
    15.37.
- Projection: r9_a with qkv16 moved back to C138 gives about 1.35x (+0.5% on the d16 load).
- Check 2 (the r9_s1 lzx sweep, md5 ed37d76c) never launched. It is ready, has passed the local gate, and is pinned
  for the rental.

### moe_w4a16
- **LA lab** (50673d2d, timed path = board + DFd) scored 1.754x. Measured inside prepare:
  - **The per-task release costs 3-7% of K1 alone in every placement** (MEMBAR.ALL.GPU waits on the in-flight ring
    loads). That meets the kill criterion for DF as built.
  - **The K1->K2 overlap itself is worth 4-10 us** at most sizes, so a cheap release would win.
  - Flat-streaming the touched experts' codes reaches 3.6-3.7 TB/s. The kernels already get ~95% of that, so "U" is not
    ours to fix.
  - Occupancy is worth ~9%. Dequant-once realizes only about a third of its gain at 1 CTA/SM.
- Built after LA, neither checked:
  - **r16c DFz** (lazy release) lab: local gate ALL OK (02:13 UTC).
  - **cand_r16_fa.py** (board + K2 KS8xRB2 at bs1, -0.8 us): local gate OK.
- r16b (DQ queue) failed its local build.

## Candidates that need Yannic's approval (in order of value)

1. **attention `cand_r9_frozen_b.py` (+7.2%, 1.852 -> 1.985).** It needs the Opus and Kimi pre-submit reviews. Most of
   the material already exists: the r8a reviews cover lines 1-3104, and the o9h review read WV9 in full. The rental's
   nearby and sanitizer items (h200 plan #1) would close the remaining risk: WV9 has run on an H200 only at the 3
   scored shapes.
2. **decode `cand_o9i_frozen.py`.** It needs one exact-file check (from the orchestrator's 2 remaining) and a short
   review of the o9i diff.
   - Accept it if: 13/13, hash MATCH, both "built as one module" lines, all 8 "[a9] ... ok" lines,
     "[lt] T256 ...: lt", prepare_s <= ~220 s, and a score of ~1.69-1.71.
   - Without a check, there is nothing worth submitting: o9g's +0.4% is noise against the new board.
3. **decode compressed twin `cand_o9i_cz_frozen.py`.** Approving compression for decode_layer is a separate decision;
   it is about +1.1-1.6% on top of o9i, judging by the o9b_cz and o9g_cz checks. If approved, it needs its own
   exact-file check.
4. **prefill `cand_r9_f2.py` (+1.2%).** It needs pre-submit reviews. The ck kernels were racecheck and memcheck clean
   locally and built and validated on the judge.
5. Not ready:
   - bf16: next is r9_a with qkv16 on C138, which needs a freeze and one check.
   - MoE: FA and DFz each need a check, or the rental's DFz lab first.

## Measured lessons (round 9)

1. **Prepare time is a hard budget.**
   - Every load_inline build costs 37-42 s on the judge, almost all of it the torch-header host compile. o9h reached
     294 s of 300 s, with judge nodes varying about ±12-15%.
   - Fix: concatenate sources into fewer load_inline modules. SASS is unchanged; local cold prepare went from 96 s to
     43 s.
   - The attention files import 5 builds (~195 s). That fits the 15-minute run limit, but the same trick applies.
   - The final review reruns entries, so a file near 300 s is a disqualification risk there too.
2. **Warp specialization works for FP8 verify attention on H200.**
   - One loader warp cannot feed WV9 once the V transposer shares the MIO pipe: 2.07 TB/s.
   - Two loader warps reach 3.87-3.93 TB/s, above C1 decode's 3.60 TB/s.
   - The gains carry into the layer: -12, -31 and -49 us at v1f, v16f and v32f in decode.
3. **Once the loaders are fixed, the consumers bind.**
   - Softmax+pack takes ~1,500-1,750 cycles per 128-key tile against an XU floor of 1,024.
   - XU throughput: ex2 is 0.5 warp-instructions/clk/SM; the e4m3x2 pack (0.64) runs beside MUFU, so a mix costs
     about the max of the two.
   - Mask-free interiors, ping-pong, poly-exp, VTR and fusing did not help on the judge. The next step needs ncu
     (rental #5).
4. **A one-node sliding verify (cluster merge) is far slower than SL on the judge (+24% to +120%).** Sliding verify
   stays on SL / WV.
5. **The MoE per-task release (MEMBAR.ALL.GPU + red.release) costs 3-7% of K1.** Deferring it within the task does not
   help, but the overlap it enables is worth 4-10 us. The next attempt is a lazy, batched release (DFz).
6. **Decode-once cold-expert kernels (ck) are latency-bound on H200**, at 181 TF and 1.1 TB/s with 8 warps/SM at 255
   registers.
   - They win where an expert has many routes (the 3012 bucket: t4 +2.6%).
   - They tie or lose at 753, where fx's 2 CTAs/SM hide latency.
   - A runtime token count under a compile-time tile loop gets predicated, so dispatch per pass.
7. **The judge's nvcc front end is stricter than local nvcc 13.4.** A size_t -> int64 narrowing inside a host
   brace-init failed only on the judge (prefill R9-1). Cast every brace-init element. The decode cuBLASLt C++ build via
   load_inline crashed on the judge (O9-5/O9-6); dlsym plus a g++ build worked (O9-7).
8. **Explicit cuBLASLt algorithms at T256 save 10-17 us in the layer but only 2.7 us standalone.** Measure in the
   layer.
9. **Noise is ±2-3% per run from the router and input draw.** Rank versions by paired in-prepare A/B, not by single
   checks:
   - r8_f2: check 1.424, scored 1.393;
   - o8a: check 1.672, scored 1.686;
   - o9h's single sample sits below o9g's, although it is +1.2% better in a paired view.
10. **Lossless compression traps:**
    - exception values must be stored as BF16 bits, never FP32 (lesson 1);
    - the window-position guard is needed;
    - an epilogue patch (lskc) beats a GM1 prologue gather at S4 (qkv16, +1.8 us).
11. **Process.** Four of five round-9 workflows ended "failed" even though they produced checks and frozen files. The
    orchestrator has to collect from NOTES.md and `okc jobs`, not only from the workflow return value.

## H200 rental

The plan is `h200/PLAN_NEXT.md`, refreshed from these results. Its questions are ranked by expected score impact.
1. Attention r9b nearby + WV9 under compute-sanitizer on the real sm_90a path, and the forced-WV9 lab.
2. MoE bs256 per-SASS stalls (LB engine).
3. cuBLAS headroom at m128/m256 (bf16 + decode).
4. WV9 consumer stalls.
5. o9i nearby + its near-cold prepare.
6. In the 120-minute tier: prefill ck, then the DFz / lab4 / lzx labs.

The one-command batch is unchanged: `bash h200/rental_start.sh okc-h200 --minutes 60`. Preflight passes, and
`rental_start.sh` and `go.sh` dry-runs complete. Exact commands for manual re-runs are in `h200/notes/r9_commands.txt`.
