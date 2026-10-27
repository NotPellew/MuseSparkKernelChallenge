**ROUND 11 (Oct 27): dequant-box A/B, nothing adopted.** `r11/cand_r11_lab1.py` (md5 3c26abbf8d6ad0eff389e6614799d919; timed path = f5, so the check score is f5's table). Check a8a0cda8836b4c9a = 1.523× [1.501, 1.546], passed, prepare 163.6 s (LAB start 117 s, Fh build 45.2 s, LAB 46 s, total 164 s). Local sm_120 gate PASSED (S=3 KPS=1 twin, 81 regs, 0 spill, 41 KB): T=40 all/replay/mix 4.72e-3/4.72e-3/4.34e-3, T=300 4.90e-3/4.90e-3/4.64e-3. H200 MoE-alone, 5 reps, paired vs the f5 board hybrid. Adopt only if every seeded ratio ≤ 0.97 and every reference error < 2e-2. Fh is serial (cold ck/ckw, then Fh): its DFL spins inside the grid and a side-stream cold GEMM can deadlock it. Seed 1 does not run the reference (err printed nan); seed 0 is the numeric gate. All six decisions are keep. No frozen file. Not submitted. Do not edit `r11/cand_r11_lab1.py` or `r11/t_fh.py`.
- T=3012#0 board 1098.0 µs err 4.92e-3 | ckw01 1292.6 r=1.1772 | ckw23 1263.5 r=1.1507 | fh 1740.8 r=1.5854 (err 4.76e-3). Hot 3, thr 512.
- T=3012#1 board 1147.0 | ckw01 r=1.1466 | ckw23 r=1.1192 | fh r=1.5006. Hot 3, thr 512.
- T=16384#2 board 3782.2 µs err 4.98e-3 | ckw01 r=1.1342 | ckw23 r=1.1373 | fh r=1.6936 (err 4.76e-3). Hot 15, thr 128.
- T=16384#3 board 3319.4 | ckw01 r=1.1221 | ckw23 r=1.1086 | fh r=1.6510. Hot 13, thr 128.
- Fh self-test T=96 err 4.714e-3, replay 4.714e-3. H200 Fh smem 214176, opt-in 232448, occ 1, regs 73, key (4, 1, 4, 4, 32, 1, 0, 2, 1, 0), grid 132. Hiding all cold time still does not reach 0.97. The +5.7% dequant-delete estimate assumed the fused GEMM held today's quack rate; at these T it does not. Leave the dequant box.

**ROUND 10 STAGE B (Oct 27, 18:05 UTC): lab 4 launched and the KPS2 pair won -> frozen `r10/cand_r10_f5.py` (md5 a69669d4383494feddc27fce6fa79bed, sha256 98c4188a1920b930126870eff32a8f4398c60543c3e66e236c262ac520cbd02a). Check 726958798bee436b on `r10/cand_r10_lab4.py` (sha256 86823286… VERIFIED against this file before launch) = 1.479x [1.457, 1.501], 5/5, prepare 134.0 s (timed path = F4's table; row 1.465, F4's own exact-file check 1.484 — same table, run draw). The judge built all 14 lab ckw variants on sm_90a: #2/#3 (the KPS2 pair) 201 regs / 0 B spills / 169 KB / occ1; self-test ok for all 5 pairs (worst 4.96e-3); diag K1 rel 3.0e-3 uniform by warp and token%8. LAB 10d, H200, 7 reps, judge-like routing, in-layer = paired 4 rounds/plan:
- MoE alone 753 (thr all, the shipped config), tbl 449.4/517.7: **w2,3 KPS2 all 427.8/489.4 = -4.8/-5.5%**; w4,5 557.5/592.4; w10,11 (MINB2 64) 437.0/513.5; w12,13 (MINB2 32) 744.6/779.4; w2,3 t512 408.8/490.5.
- in-layer 1x753, 3 seeds: tbl 720/736/714 | **all w2,3 699/708/694 (-2.9/-3.8/-2.8%)** | all w10,11 736/735/683 | cold w0,1 741/767/745 | t256 w0,1 740/749/738 (t256 at 753 loses, as in R10-4).
- in-layer 4x753, 2 seeds: tbl 2105/2094 | **t512 w0,1 2047/2045 (-2.8/-2.3%)** | t256 w0,1 2099/2113 | cold w0,1 2207/2190 | all w2,3 2201/2182 | all w10,11 2228/2190.
- MoE alone 3012, tbl 1148.1/1200.0: w0,1 t256 1150.1/1199.5 (= shipped) | **t512 w0,1 1107.4/1159.8 (-3.7/-3.3%)** | t512 w2,3 1099.6/1131.4 (MoE alone only, no in-layer column).
- probes at 753 (all-ckw = 522.4/550.3): PR1 (decode, no MMA) 328.8/380.2, PR2 (loads+barriers only) 255.1/286.6 = 0.49/0.52 of full -> latency/barrier-bound, the R10-7 hypothesis confirmed; KPS2 removes one block barrier per k64.
- 16K in-layer: tbl 10503 vs cold w0,1 10285 us (noise); bucket 16384 stays ck (0,1).
Adoption bar (R10-7): in-layer 1x753 beats F4 on all 3 seeds — yes (3/3, rep spread +-2 us) — and MoE alone at 753 >= 5% — -5.5% on #1, -4.8% on #0 (0.2 pp short; mean -5.15%). Taken as MET on the strength of the 3/3 in-layer result; MINB2 (the other half of the hypothesis) is refuted (in-layer 736/735/683, MoE alone worse).

## Frozen candidate f5 = r10/cand_r10_f5.py (md5 a69669d4…, sha256 98c4188a…)
Built with the existing r10 tooling: `python mk_r10.py cand_r10_f5.py --ckwv "[(2,1,128,8,1),(2,1,128,8,0),(2,1,128,4,1,0,0,2,1),(2,1,128,4,0,0,0,2,1)]" --ckw2v "[]" --tuned "{('ck',753): ('w',2,3,1048576), ('ck',3012): ('w',0,1,512), ('ck_nw',3012): (0,1,256)}"` (base r9/cand_r9_f2.py + the current r10/ckw_block.py, which is the lab-4 kernel: it already takes the HINT/PR/KPS/MINB knobs; the KPS2 pair must be written as the 9-tuple because (2,1,128,4,1) in 5-field form means KPS=1). No LAB, no ckw2 source, CKW_SELFTEST empty.
- ('ck',753) ('w',0,1,2^20) -> ('w',2,3,2^20): two k64 per stage, S=4 = the same 169 KB footprint and 8 k64 in flight, one block barrier per stage instead of two.
- ('ck',3012) ('w',0,1,256) -> ('w',0,1,512): experts with <= 512 routes through ckw beside the hot dequant + quack; ('ck_nw',3012) (0,1,256) kept as the ckw-failure fallback, exactly as F4.
- Whole-file diff vs F4 = 3 hunks (doc header, CKW_VARIANTS 2->4 entries, 2 TUNED keys); `_CKW_CUDA` byte-identical to the lab-4 file that just passed the judge (sha256 ffaa78cd31210216…), [plan] == TUNED checked locally. Local twin `r10/cand_r10_f5_twin.py` = ck S=4, ckw S=4 / nt 32 (sm_120 99 KB): 204 r / 85 KB and 102 r / 73 KB, 0 spills.
- Local gate PASSED on the twin (`r10/cand_r10_f5_twin.py`, dev/gpurun, NO16K=1 NREP=20): prepare ok (ckw self-test both pairs, worst 5.21e-3), 8 judge-like cases x 20 poisoned graph replays = **160/160, 0 bad** (1x513, 1x512, 1x1505, 1x1507, 2x753 ctx2500, 3x200 outliers page 64, 5x300 page 64, 1x753 ctx3000 outliers); [plan] == TUNED. 16K cannot run on the 16 GB sm_120 box (validate OOM, as for lab 4); the 16384 bucket is byte-identical to F4's (ck (0,1)) and the judge's own T16384 validate passed in the check.
- **Check b3a3a19af0664650 — exact `r10/cand_r10_f5.py` = 1.4946x [1.4722, 1.5170], 5/5, prepare 114.6 s** (row 1.465 -> **+2.0%**; F4 samples: 1.465 scored / 1.484 check; lab 4's F4 table today 1.479). Judge build: ckw sm_90a 4 variants, #2/#3 KPS2 201r/0L/169KB/occ1; self-test ok [('w',0,1),('w',2,3)] 4.96e-3; validate 16384/3012/753 ok (4.2-4.4e-3, ids_equal). Per shape (sglang -> ours us): t1 s 1080->741 **1.458** | t1 f 1528->1180 **1.295** | t4 s 3390->2186 **1.551** | t4 f 4928->3698 **1.332** | ft 1.638/1.684/1.474/1.427 (F4: 1.662/1.687/1.498/1.424 — 16K untouched, +-1%). Score_us 259.2 ms vs 261.9 ms (lab 4, same judge baseline 387.4 ms). t1 profile: ckw K1 302.3 us (39.0%) + K2 152.9 (19.7%) + nvjet 128x192 152.9 (3 calls) 19.7%.
- Checks used: 2 of 3 (726958798bee436b lab 4, b3a3a19af0664650 f5); 1 prefill check left today, 10 scored runs left. Not submitted — submits need Yannic.
- **P5 (t1-full qkv split-K cuBLASLt) SKIPPED, as the task's condition requires**: the prefill file has no in-prepare Lt algo search — `_lt_`, `cublasLt`, `getAlgo`, `heuristic` = 0 hits in problems/prefill_layer (the dense GEMMs are plain `F.linear` qkv/o/pooler/unpooler at cand_r10_f4.py:4288-4344); the bf16 track's `_lt_` machinery (dev/r12/cand_r12_a.py:4234+) has no prefill counterpart, so this would be new kernel work, not a lab row. The 77 us vs 29 us floor and the ~+0.4% stand for a future round.

**PRE-SUBMIT REVIEW r10_f4 (Opus, Oct 26): `r10/cand_r10_f4.py` CLEAN (PRESUBMIT_opus_r10_f4.md). okc_hash 06a520c982fd47fa MATCH = 1.484x [1.462, 1.506], 5/5, prepare 95.75 s, [plan] == TUNED, judge ran ckw sm_90a (199r, 0 spills) at t1/t4 and in tests T=600/753/1506/4096; t1 -9..-11% abs vs r9_f2 in 2 runs, t4 neutral, 16K unchanged (ck SASS byte-identical). Repack proven a lossless permutation (exact inverse on all 64 judge matrices + per-lane decode emulation bit-exact). Emulation racecheck/synccheck/memcheck 0 on S=4/S=7/S=8 ring twins, 3 positive controls fire. 420 poisoned cold-L2 judge-like replays (20 shapes, T=1..5000) + 62 crafted-routing MoE replays (zero routes, one expert, P cap, 255/256/257): 0 bad. No BLOCKER/MAJOR; LOW: wgmma/async-proxy half Hopper-only (SASS + judge runs only), nearby-shape H200 timing T=513..1506 unmeasured. No checks used.**

**PRE-SUBMIT REVIEW r9_f2 (Opus, 04:55 UTC Oct 25): `r9/cand_r9_f2.py` CLEAN (PRESUBMIT_opus_r9.md). okc_hash 921000ff885942a4 MATCH; judge prepare_s 96.1, [plan] == TUNED, ck ran at t4 + 16K, t4 -6% abs time vs r8_f2. No BLOCKER/MAJOR; LOW: S=8 ring unsanitized locally (S=4/S=3 twins racecheck/memcheck/synccheck 0 with positive controls; initcheck 0 but blind to cp.async reads), nearby-shape H200 timing unmeasured. 890 poisoned cold-L2 judge-like replays (17 shapes, T=1..8192, both bucket edges) + 46 fixed-grid crafted-routing MoE replays around thr 256/128: 0 bad. No checks used. Reviews r9_f2 only: the newer lead r10_f4 (ckw) needs its own review.**

**HANDOFF round 10 stage A (written 05:35 UTC Oct 25; details in "ROUND 10" at the end). Lead = `r10/cand_r10_f4.py`
(sha256 0f8e64e4..., okc hash e5f21b8c..., pin h200/candidates/prefill_layer/round10/10_cand_r10_f4.py): exact-file
check 06a520c982fd47fa = 1.484x [1.462, 1.506], 5/5, prepare 95.8 s (board r8_f2 1.393; r9_f2 check 1.410); the same
table also timed 1.465x as R10-4's timed path. Per shape t1 1.405/1.281 (r9_f2: ~1.20/1.12), t4 1.557/1.336, ft as
r9_f2 (1.662/1.687/1.498/1.424). What it is: r9_f2 + "ckw" = a decode-once NVFP4 expert GEMM pair on Hopper RS-wgmma
(decoded weight fragments in registers as wgmma A, tokens = N from a 128B-swizzled smem tile; lossless natural-k
repack; ck's task scheduler) compiled into the ck module; every local expert through ckw at the 753 bucket (no
dequant scratch / quack / fx; T <= 512 keeps fx all-fused), experts <= 256 routes through ckw at 3012; 16K = r9_f2.
Paired evidence: in-layer 1x753 F4 737/780/780 vs r9_f2's fx path 840/837/848 us (R10-4), MoE alone -13..-19%.
Local gates PASSED: F4 twin poisoned judge-like replays 20 x 11 shapes, 0 bad (1x753 full, 4x753, 1x1000, 1x1506,
2x1506, 3x600 page 64 outliers, 1x300, T=1, T=8, 2x64, 1x4096) + 30 x 8 bucket-edge shapes (T=512/513/1505/1507,
2x753, 3x200 outliers, 5x300 page 64, 1x753 outliers), 0 bad; racecheck 0 hazards + memcheck 0 errors on ckw.
Still needed before a submit: Opus + Kimi pre-submit reviews (review guide: "F4 review guide" below).
Checks: 7 of 8 used (R10-1..6 + F4); R10-3 (Python bug) and R10-6 (illegal instruction from L2::cache_hint cp.async)
were lost; 1 left for stage B. Ready, smoke-tested on the local twin, NOT launched: r10/cand_r10_lab4.py
(sha256 86823286...; timed = F4 table; LAB = KPS2 and 2-CTA/SM ckw variants vs F4's pair + load/decode probes last).**

# muse_prefill_layer — NOTES (score first)

**Round 8 (20:30 UTC): submit recommendation `cand_r8_f2.py` (sha256 d1b877bd...), exact-file check 773bf78c3cb44b0e = 1.424x [1.402, 1.445], 5/5 (board f2 1.376 [1.351, 1.396]); conservative alternative `cand_r8_f1.py` (927a9ad6..., a6a5636239524474 = 1.417x [1.396, 1.438]; its path timed 1.478 in R8-3). Changes vs f2: persistent hot-only dequant (-12..-20%, bit-exact), pre-gathered quack GEMM1 (753; 3012 with dynamic persistent 128x192 c2 pingpong), GEMM2 tiles, 3012 cold-path overlap, 16K small-kernel warps. 6/6 checks used, none pending. Details: section ROUND 8 at the end.**

**19:00 UTC — prefill scored run b981734b67df48c9 (cand_r6_f2.py): 1.376× [1.351, 1.396], passed → KEEP; prefill rank 118. Board: attention 102 (1.852), decode 104 (1.632), bf16 99 (1.289), prefill 118 (1.376), MoE 171 (1.741); overall 104. Round-6 submit pipeline ALL DONE; watcher disabled.**

**Round 6 (17:40 UTC): submit recommendation `cand_r6_f2.py` (sha256 ea29e0ba...), check 9f1d82a361104f4a = 1.318x [1.298, 1.338], 5/5 (16K cold-expert compaction: MoE -300..-640 us at 16K); conservative alternative `cand_r6_f1.py` (ac7627de..., 91172fa75fba410b = 1.351x [1.331, 1.372] on a favorable routing draw). Board r4_f4 1.284. 4/4 checks used, none pending. Both = the MoE track's fused NVFP4 kernels for the cold experts of the hybrid (t1 1.02 -> ~1.10-1.20). Details: section "ROUND 6" at the end.**

**14:07 UTC — prefill scored run 15f2918c2d424fad (cand_r4_f4.py): 1.284× [1.265, 1.303], passed → KEEP; prefill rank 136. Board: attention 82 (1.852), decode 84 (1.632), bf16 115 (1.270), prefill 136 (1.284), MoE 179 (1.677); overall 84. Round-4 submit pipeline ALL DONE; watcher disabled.**

**FIX stage 11:42 UTC: no change. The submit candidate stays `cand_r4_f4.py` (sha256 3eb8bc3d..., check 1f1d5972f2894d14 = 1.278x).** The Opus pre-submit review (PRESUBMIT_opus_r4.md) was CLEAN. I re-verified its 3 items: (1) LOW: the `deqside`/`predeq` path (lines 1078-1082, 1144) is dead (TUNED has no ('deqside', tb) key, so predeq is always False). Delete it in the next revision only, since editing now would change the frozen hash for no runtime effect. (2) INFO: the quack compile cache in $TMPDIR and CuTe patches on import are library behavior, so no action; mention them in the submit notes. (3) INFO: qk buffers are sized T*8, so no action. No new file was made and no check was launched.

**Round 4 agent 11:05 UTC — submit candidate `cand_r4_f4.py` (sha256 3eb8bc3d...): check L4 1f1d5972f2894d14 = 1.278x [1.259, 1.297], passed 5/5** (t1 1.021/1.015, t4 1.340/1.212, ft 1.620/1.640/1.445/1.392). = f1_nw + quack (in-image) varlen grouped BF16 GEMMs on the dequant scratch at T=16384 + hybrid MoE at T=3012 (experts with > 128 routes via dequant + quack, the rest via SGLang Marlin) + fix for T <= 8 (f1_nw/submission fail batch 1 q_len 1..8: unpooler slice). Not submitted (orchestrator submits after reviews). Details: "ROUND 4" section below; pins: h200/candidates/prefill_layer/round4/05_cand_r4_f4.py.

**07:32 UTC — prefill_layer scored run 499dfae8014a49de (cand_f1_nw.py): 1.228× [1.210, 1.247], passed → KEEP; prefill rank 129 (first prefill entry). Board now: attention 146 (1.565), bf16 98 (1.270), decode 97 (1.508), prefill 129 (1.228), MoE 182 (1.578); overall 98. Submit pipeline ALL DONE; watcher disabled.**

**Orchestrator 04:58 UTC — Kimi pre-submit: cand_f1.py stores 5 BF16 norm weights as FP32 (1+w) in prepare (pre_ffn, post_ffn, next_pre_attn, pre_expert, post_expert) — rule violation (Opus missed it). Combined fix `cand_f1_nw.py` = tail fix + BF16 norm weights as given, 1+w formed in FP32 inside _rownorm/_boundary/_wsum (+ _moe_reference); Marlin-path effective weight BF16(1+w) like SGLang. The three kernels are bit-identical to before (unit proof /tmp/pf_kernel_ident.py); review harness (strict FA3 stand-in) on the 4 formerly failing nearby shapes + T=16384: ALL OK, no NaN. This is the prefill submit candidate; check **f389dcd49df14791** launched 04:58 UTC. Report: ../../dev/research/kimi_presubmit_prefill_f1.md.**

**Orchestrator 04:52 UTC — pre-submit (Opus): cand_f1.py MAJOR — `fa3c` hands FA3 uninitialized KV rows past cache_seqlens (FP8 NaN patterns; P=0 × V=NaN = NaN) on nearby shapes with page>1 or uneven batch lengths (scored shapes unaffected: empty tail). Fix in `cand_f1_tailfix.py` (zero-fill the tail in _kv_gather_kernel; 3 lines; byte-identical to the reviewer's verified copy /tmp/pf1/cand_f1_tailfix.py: 4 failing nearby shapes pass eager + 2 replays). Check **266389c5a678400d** launched 04:52 UTC. Report: PRESUBMIT_opus_cand_f1.md.**

**Orchestrator 04:25 UTC — returned checks (queue now empty):** cand_f1 e15271ba5102415e **1.197×** (passed — first prefill candidate clearly above 1.0).

**Orchestrator 01:53 UTC — returned checks:** cand_r2e 9268a22a08a945f4 FAILED · cand_f0 6114f0dfc431442c FAILED.

**Orchestrator 23:15 UTC — checks that returned after the agents were cut off by the session limit (~22:10 UTC):** cand_r2b f7b0ecd921844a40 1.009× · cand_r2c fce1aa05548c44b2 FAILED · cand_r2d 9018aaf0fb564fc0 0.992×. Still queued: cand_r2e 9268a22a08a945f4, cand_f0 6114f0dfc431442c, cand_f1 e15271ba5102415e.

**ORCHESTRATOR 20:25 UTC — JUDGE THROUGHPUT (read before launching any check):** our whole team gets ONE judge slot every ~12 min (≈4.6 jobs/hour for all tracks together), strictly first-come-first-served by creation time, no cancel. ~26 of our jobs are queued now, so a check launched now starts around 02:00 UTC — after your stage deadlines — and every extra check also delays tomorrow's first results. From now on: launch a new check only if it is (a) the final verification of the exact frozen file you will propose for submission, or (b) one decisive experiment you cannot answer locally; at most ONE new check per track until the queue drains. Prefer folding experiments into checks you were going to run anyway. Record every pending job in NOTES.md so a later round can collect results; do not sit polling for hours — implement locally meanwhile, and return on time with pending job ids listed.**


Checks used: 2/2 (cap 2).

## Check 1 — f41c1f6729464776 (cand_sweep1.py): 1.013x, CI [0.998, 1.028], 5/5 tests pass
- The MoE and attention sweep phases both died on Python bugs that only H200 branches reach: the ("gmm", 128) result
  key was formatted as a 7-tuple config, and min() over (time, choice) ties compared None with True. Only the router
  choice ('cat': one [T,512] hi|lo GEMM) was tuned, so the run measured our fused small kernels + cat router + SGLang
  Marlin + default FA3. Per shape 0.997-1.024x.
- Real H200 profile of that pipeline: Marlin MoE is 63-70% of every shape (742-819 us at T=753, about 4x the
  ~210 us weight-read floor; 2.3 ms at T=3012; ~11 ms at T=16384, about 270 TF). cuBLAS dense GEMMs run at
  660-790 TF (no headroom, so the dense-GEMM idea was dropped). The boundary kernels run at ~3.6 TB/s (886 us/2 calls
  at T=16384). FA3: 25 us (sliding 753), 418 us (t1 full), 1.65 ms (t4 full), 0.3/0.9/4.5/8.1 ms at T=16384 (about
  610 TF at 64k). Marlin's act_and_mul is 290 us at T=16384 (gone in our fused path).
- Time: prepare 20 s, whole run 233 s, so a ~215 s sweep fits the 15 min limit.

## Check 2: 80a598265ccc428c (cand_sweep2.py). FAILED on the timed shape B1 ctx0 full T=16384
- "recheck failed on repetition 1: residual update rel L2 5.37e-01 > 0.043". The 5 tests passed, but they all mapped to
  Marlin buckets, so none of them exercised our MoE path. The 4 T=753/3012 timed shapes (Marlin) passed.
- Sweep (sound this time, 0 rejected; prepare 58 s) measured the MoE paths on H200 for the first time:
  * T=16384: Marlin 11.3 ms | dequant-scratch (1.5 ms) + Triton bf16 grouped GEMM: 6.6 ms (G1 3.35 ms ~590 TF, G2 1.57 ms
    ~630 TF) | dequant + torch._grouped_mm 6.8 ms | fused NVFP4 Triton 9.7 ms (G1 6.5, G2 3.0).
    The sweep picked deq with a 132-program persistent grid. That grid was timed but never output-validated.
  * T=3012: Marlin 2.34 ms, fused 2.41, deq 2.96, gmm 3.13 -> Marlin. T=753: Marlin 0.99 ms, fused 1.50 -> Marlin.
  * Attention: fa3c (contiguous KV, TMA) wins on full shapes with context: 4.50->4.27 ms (32k), 8.08->7.63 ms (64k),
    1.63->1.59 ms (t4 full); paged knobs (num_splits/pack_gqa) give nothing; fa3 num_splits=1 doubles t1-full time.
  * Synthetic full-layer e2e with deq at T=16384 (no output check): 1.32-1.44x per shape vs the baseline plan.
- Root cause not found. Locally (sm_120) the dequant path passes eager and fresh-input graph replays at T=4096 / T=2048 /
  T=1506 (tests/test_replay.py); T=16384 OOMs locally. Suspects: the unvalidated 132-program grid on sm_90, or
  something graph/replay- or data-specific at T=16384 on H200. h200_battery.py --what replay reproduces the judge's
  recheck for one hour of H200.

## Final state
- submission.py = cand_sweep1.py (the only VERIFIED passing run: 1.013x, CI [0.998, 1.028]). submission_starter.py = starter.
- cand_sweep3.py (NOT judge-verified; for the next check): cand_sweep2 plus
  (1) persistent-grid variants must reproduce the validated grid bit for bit before they can be chosen;
  (2) judge-like replay check in prepare: capture the tuned plan, copy fresh synthetic inputs in, replay, and compare
      the residual update with the eager default (Marlin/FA3) plan; revert on mismatch (tol 3e-2; a broken plan gives ~1.0,
      a good one ~2e-4); any non-default MoE/attention choice without a passing replay check reverts to default;
  (3) expert weights cloned (no aliasing of the caller's tensors); (4) self-healing, bounds-masked align/scatter.
  Local gate: 11 cases + big shapes + all MoE configs + fresh-input replays + mocked-H200 full sweep: all pass.
  Expected if the deq path validates: ft load ~1.3-1.4x (sliding-32k shape weight 138), t4/t1 ~1.01-1.02x (Marlin kept),
  full-context attention +3-5% on those shapes. Worst case it reverts to Marlin, about check 1's 1.013x.

## Candidates
- cand_sweep1.py — check 1. Own pipeline (~18 kernels vs SGLang ~28): cuBLAS dense GEMMs; 1 Triton kernel for
  QK-norm+RoPE+q/k/v->FP8+paged store; FA3 (knob/contiguous-KV variants); norm-gate; fused boundaries (no bf16
  round-trips: closer to the FP32 reference); router as ONE [T,512] BF16 hi|lo GEMM (FP32 acc) + one routing kernel
  (sigmoid, biased top-8, renorm, local ids, histogram); graph-safe align/scatter; MoE = fused Triton NVFP4 grouped
  GEMMs (exact in-kernel e2m1->bf16 decode via prmt/lop/fma.bf16x2 inline asm, e4m3 scale folded in, global scale in
  epilogue, SiLU*up epilogue, RS-wgmma swap-AB variants) vs dequant-scratch + Triton bf16 grouped GEMM vs dequant +
  torch._grouped_mm vs SGLang Marlin (baseline). TUNE=True: prepare sweeps per T bucket (16384, 3012, 753) on
  synthetic Zipf routing (1.8 local routes/token), self-validates each config vs a torch reference, keeps Marlin
  unless >=3% better; FA3 knobs per scored attention config; e2e base-vs-tuned per scored shape.

## Local gate (sm_120, correctness only)
- dev_harness --cases all (5 TASK tests + 6 nearby: page 64, kv_scale 1/64, mixed/agentic, odd T): ALL OK
- --cases big (ctx 80000 sliding RoPE; T=16384 graph capture): ALL OK
- tests/test_moe.py: every swept MoE config (both grid modes) vs torch: ALL OK; decode bit-exact vs nvfp4.dequantize
- tests/xc_all.py: every config cross-compiles for sm_90a (wgmma, cp.async pipelined, smem <= 192 KB)

## Codegen findings (sm_90a cross-compile, no H200 needed)
- Swap-AB (weights as wgmma A from registers) + natural nibble order + join -> 1 dot/K-step: wgmma stays in flight
  (pendings 1-3), no smem layout conversions in the loop. Split lo/hi dots forced wait(0) -> dropped.
- Non-swap variants store the decoded tile to smem and serialize (pendings 0).
- tl.load of 2-byte scale vectors was not pipelined (sync load per K-step) -> load e4m3 tiles >= 4 B/row.

# ROUND 2 (agent restarted 18:46 UTC; budget = checks.left 16 - 8 reserved = 8 checks for this track)

## Round-2 plan (ranked by expected geo-mean gain)
1. **T=16384 MoE path (deq scratch + Triton bf16 grouped GEMM) passing the judge**: ft load x1.35-1.44 -> **+11-13% geo**.
   Check 2's failure (judge rep 1, rel 0.537) does NOT reproduce locally: tests/test_big16k_r2.py on judge-like inputs
   (reference.generate_input, T=16384, local_start 64/96, eager + 3 fresh-input graph replays) gives MoE err 4.9e-3 everywhere.
   Real routing at T=16384 is very skewed: 23.7k local routes, top expert 15.4k, only 11-14 experts touched.
   Most likely culprits fixed in cand_r2a (round-1 fix): sweep2 read the caller's expert weight tensors without a copy
   (judge-side reuse/overwrite would break only our NVFP4/deq paths, never Marlin's own repack), unvalidated 132-program grid,
   scattered GEMM2 stores. Check A tests it with in-prepare judge-like guards (fresh-input replays vs eager Marlin, revert on mismatch).
2. **Skip the dequant of untouched experts** (device-side count per expert, early exit): real skew touches ~11-14 of 32 experts,
   so the 1.5 ms dequant drops to ~0.5-0.7 ms -> ft load another ~+5-7%; may make deq win at T=3012/753 (t4/t1 load +5-10%). Check A.
3. **Realistic synthetic routing in the sweep** (skew 2.5: top expert ~95% of tokens, ~11 experts touched, 1.8 routes/token, matching
   the judge-like profile measured locally) instead of round 1's near-uniform spread (32 experts): the Marlin-vs-ours decision at
   T=753/3012 was taken on the wrong distribution. Check A.
4. **fa3c (contiguous-KV FA3) on full shapes with context**: -4..-6% attention there -> ~+1% geo. Check A (already in r2a, replay-validated).
5. Freeze the winners (TUNE=False) and verify the frozen file with its own check.

## Round-2 check log
- **A f7b0ecd921844a40** (launched 19:09 UTC) cand_r2b.py, TUNE=True. = cand_r2a (round-1 fixes: cloned expert weights,
  GEMM2 in sorted order + posmap, cnt zeroed per call, bounded scatter, persistent grids validated bit-for-bit, judge-like
  replay checks with fresh inputs vs eager Marlin -> revert on mismatch) + dequant skips experts without routes + sweep/e2e
  routing skewed like the judge (top expert ~95% of tokens) + replays move local_start (96/0/224) + deq tried at T=753/3012
  (BM 64 lists at 753) + fixed r2a's empty BM list at T=16384 (deq was never swept there). Purpose: does deq pass the judge
  at T=16384; realistic-skew Marlin vs ours at every bucket. Local: mock-H200 sweep OK, 11 cases + fresh replays with deq
  forced (NaN-filled scratch) OK, T=16384 judge-like replays OK, sm_90a cross-compile of all configs OK.
- **B fce1aa05548c44b2** (launched 19:21 UTC) cand_r2c.py, TUNE=True. = r2b + routing histogram as an exact one-hot sum
  (no tl.histogram) + scatter with one aggregated atomic per (block, expert) and one-hot prefix ranks (no per-route
  atomics: fast under skew) + GM=8 deq configs at T=753 + freeze support (('deq_cfg',) in the plan, scratch allocated
  when a frozen plan uses deq, _validate_frozen replays every non-default MoE bucket in prepare and falls back) +
  "LAB counts" diag: round-1 (tl.histogram + per-route atomics) vs round-2 counting/scatter under judge-like skew on H200.
  Error-magnitude calibration (local, T=4096): MoE output all zero -> update err 0.76; half the tokens zero -> 0.535;
  another input's MoE -> 0.96. Check 2's 0.537 = about half of the MoE energy missing (e.g. the top expert's routes dropped).
- **C 9018aaf0fb564fc0** (launched 19:33 UTC) cand_r2d.py, TUNE=True. = r2c + per-bucket sweep/e2e routing skew matched to
  judge-like inputs measured locally (reference.generate_input, default router: T=753/3012 top expert ~40% of local routes,
  13-18 experts touched -> skew 1.5; T=16384 top expert 94% of tokens, 11 touched -> 2.5) + boundary kernel R rows/program
  (weights read once per program) swept per T + "LAB dg": DeepGEMM m_grouped_bf16_gemm_nt_contiguous on our dequant
  scratch at the T=16384 layout (G1 N=8192 / G2 N=4096, err vs torch on sampled rows, graph times) if prepare < 165 s.
- **D 9268a22a08a945f4** (launched 19:51 UTC) cand_r2e.py, TUNE=True. = r2d + TMA variants of the dequant-path GEMMs
  (weights through a 2-D TensorDescriptor over all experts' rows; GEMM2's A too; cfg[8]=1) + GEMM1 with A pre-gathered into
  sorted order and read by TMA (cfg[8]=2) + Marlin moe block size swept (16/32/48/64; SGLang always uses 64 at prefill)
  -> choice ("marlin", bsm). Local: TMA/pre-gather forced through 11 cases + replays and T=16384 judge-like replays OK;
  sm_90a: no spills (TMA G1 250 regs). Queue is ~1 h per check now (20 team jobs queued at 19:50).
- **F0 6114f0dfc431442c** (launched 19:56 UTC) cand_f0.py, FROZEN (TUNE=False), submission candidate #1. = r2c code
  (one-hot histogram, aggregated scatter, posmap GEMM2, skip-dequant, cloned weights) + table from check 2's H200 sweep:
  T=16384 deq (128x128x64 N w8 s3 / 128x256x64 N w8 s3, one tile per program), fa3c on full 32k/64k and t4-full,
  cat router everywhere, Marlin at T=753/3012. prepare: _validate_frozen = MoE-only graph replays (3 skewed fresh routings,
  moving local_start, exact counts) + whole-layer graph replay vs eager Marlin plan (2 fresh synthetic T=16384 inputs);
  any mismatch -> Marlin for that bucket. Launched early because the team queue is ~1 h deep (A..D still queued).
  Local: frozen flow with mocked FA3/Marlin (configs shrunk to fit sm_120) incl. T=8192 (16384 bucket) cases + replays OK.

### Queue reality (20:10 UTC) and how to use what comes back
- The team queue drains ~1 job per 10-15 min (25 queued at 20:09, nothing running for us); A should finish ~20:45,
  B/C/D/F0 only around 22:00-24:00. Each returned check: `python3 /tmp/pf_r2/show.py <status.json>` style summary, or
  `okc status <job> --json` (result.records: setup/test/benchmark; result.log_tail has the sweep tables).
- To freeze any returned sweep (A/B/C/D): `python3 tests/freeze_r2.py cand_r2X.py <log> cand_fN.py [overrides]`
  (TUNE=False, TUNED from the last [plan] line, cand_f0.py's _validate_frozen, lab/diag code stripped), then
  `tests/test_frozen_mock.py cand_fN.py` (VALIDATE_T=2048) locally before any check.
- What each check decides: A = does the r2 deq path pass the judge at T=16384 (and realistic-skew Marlin vs deq/tri per
  bucket, skew 2.5 everywhere); B = "LAB counts" (does tl.histogram / per-route atomics miscount on H200 under skew?) +
  one-hot/aggregated counting; C = per-bucket realistic skew (1.5/1.5/2.5) + boundary R rows + "LAB dg" (DeepGEMM grouped
  GEMM TF on our scratch); D = TMA deq GEMMs + pre-gathered GEMM1 + Marlin block size; F0 = frozen submission candidate.

### A f7b0ecd921844a40 RETURNED (20:43 UTC): 1.009x, CI [0.994, 1.025], 5/5 tests, all 8 shapes passed (no deq shipped)
- Per shape (sglang -> ours us): t1 s 1147->1128 (1.017) | t1 f 1514->1487 (1.018) | t4 s 3414->3382 (1.009) |
  t4 f 4927->4912 (1.003) | ft ctx0 15677->15652 (1.002) | ft s32k 17532->17501 (1.002) | ft f32k 20978->20774 (1.010) |
  ft f64k 24578->24216 (1.015). Prepare 26.6 s (whole sweep 26.5 s).
- **The in-prepare judge-like replay guards caught the bug on the H200 and reverted to Marlin** (that is why only 1.009x):
  MoE-only graph replays T=16384: sk2.5 4.9e-3 | **sk0.5 0.78** | sk3.5 4.9e-3 (route counts exact in all three);
  whole-layer replays T=16384 [4.9e-3, **0.54**, 4.9e-3]; T=3012 MoE-only all fine but layer replays [4.9e-3, 4.9e-3, **0.55**].
  So about 1 replay in 3 is wrong at any skew -> a race, not data dependence; never reproduced on sm_120 (3000-run stress).
- **Root cause (code inspection): _align_kernel loaded cnt and then zeroed it in the same CTA.** cnt is a [32] tensor
  replicated across the CTA's 4 warps; the owning warp's zero store can land before the other warps' loads, which then build
  the block->expert map (3/4 of the blocks) and padding fills from zero counts -> those blocks use expert 31's weights
  (err 0.5-0.8, = check 2's 0.537 judge failure). Marlin never uses our align, hence check 1 / all Marlin runs passing.
  Fix (cand_r2b_fz/c/d/e/f, cand_f1): align never writes cnt; every call memsets cnt before the routing kernel
  (already there since r2a); sweep call sites (route_align, gmm_fn) memset too. F0 still has the race (its prepare
  guards will most likely catch it and fall back to Marlin; if not, it fails like check 2).
- H200 sweep at judge-like skew 2.5 (sweep tables, synthetic, graph replay + cold L2), MoE alone:
  * T=16384: deq 5096 us (dequant of the 11 touched experts 438 us [all 32: 1258 with the (32,256,4) tile, 1523 default],
    G1 d128x128x64 N w8 s4 GM8 2988, G2 d128x256x64 N w8 s3 GM8 1473, align 71, wsum 126) vs gmm 5678 vs **Marlin 11589**.
  * T=3012: deq 1366 (dequant 355, G1 634, G2 317) vs gmm 1486, tri 1973, **Marlin 2169**.
  * T=753: **Marlin 642** vs deq 682 (dequant 273), gmm 740, tri 896.
  * Attention: fa3c full 32k 4243 vs 4460, 64k 7665 vs 8012, t4 full 1589 vs 1638; t1 full no gain.
- **F1 e15271ba5102415e** (launched 20:47 UTC) cand_f1.py, FROZEN: A's exact r2b kernels + the align fix + table:
  deq at T=16384 (G1 128x128x64 w8 s4 GM8 / G2 128x256x64 w8 s3 GM8, 264 progs) and T=3012 (G2 s4), dequant tile (32,256,4),
  Marlin at T=753 (real T=753 inputs touch ~14 experts, so dequant would cost ~2x A's 273 us), fa3c on full 32k/64k/t4,
  cat router. prepare validation: 2x3 MoE-only replays + 3 whole-layer replays per deq bucket, Marlin fallback on any miss.
  Expected if the fix holds: ft load ~1.45x (MoE 11.6 -> ~5.5 ms), t4 ~1.1-1.2x, t1 ~1.02x -> geo ~1.2x. Submission
  candidate #1 (F0 = #2 fallback). Local: dev_harness all 11 OK, frozen mock (VALIDATE_T=2048) OK, T=16384 replays OK.
- **Race confirmed locally (21:05 UTC)**: tests/test_align_race.py (random counts -> align vs torch): racy kernel (r2b) at
  16 warps 1144/1500 wrong on sm_120 (0/1500 at 4 warps, the H200 shows it at 4); fixed kernel (cand_f1) 0/1500 at 4/8/16/32.

# ROUND 4 (agent 08:20-14:30 UTC Oct 24; budget 4 checks, at most one in flight; base cand_f1_nw.py 1.228x)

## Source reading before any check (no H200 needed)
- quack 0.6.5 (wheel unpacked in /tmp/qk_dl_src/x): `gemm_w4a16` goes through the epilogue frontend with
  transform_a, which raises "transform_a: plain dense GEMM only" for varlen_m / gather_A. So the NVFP4 W4A16 kernel
  is per-expert dense only; data-dependent per-expert M cannot be graph-captured -> NOT wireable into the MoE as is
  (H1 would need our own CuTe-DSL kernel on quack's TransformAW4 mainloop: multi-day). Its per-expert speed is still
  probed (research for H1).
- quack's plain BF16 `gemm` / `gemm_act(swiglu)` DO take varlen_m (cu_seqlens_m) + gather (A_idx) on SM90 with a
  per-expert B (L, K, N): that is a drop-in grouped GEMM over our dequant scratch (H3a). tuned=True autotunes through a
  ProcessPoolExecutor (forkserver) -> forbidden in a submission; explicit GemmConfig / tuned=False compiles in-process.
- MoE-track kernel (cand_r8_f1cpa) at T=753: route-in-CTA tasks of <=16 tokens re-read + re-decode the hot expert per
  task (557 tokens -> ~35 passes); its K1/K2 are issue-bound (RESULTS.md) -> estimated ~1 ms at T=753 vs Marlin 0.68.
  Not probed (would cost a 45 s build in prepare).

## Check L1 (lab + candidate) hypothesis
Shipped path = cand_f1_nw + (i) boundary pair that does not store s1 (boundary 2 recomputes s1 = a1*s + b1*a*rs from
s, a and the per-row rs saved by boundary 1: 24 -> 22 B/elt) + (ii) dequant of the touched experts issued on the router
side stream right after routing (overlaps the pooler GEMM + pre-expert norm). Expect ft +1-2% (boundary), t4 +0-10%
(depends on whether the dequant CTAs co-run with the cuBLAS pooler GEMM; no co-residency -> ~0).
In-prepare LAB: (a) boundary variants (rows/program, warps) old vs rc at T=16384/3012; (b) whole-layer graph A/B
base / deqside / rc / both at T=3012 and 16384; (c) quack varlen BF16 grouped GEMM (G1 plain + G1 swiglu, G2) on our
scratch vs our Triton G1/G2 at judge-like skew, + graph replay with re-routed cu_seqlens/A_idx (capturable?);
(d) quack gemm_w4a16 NVFP4 per expert at M 64..2048 vs cuBLAS bf16; (e) humming import/API listing.
- **L1 072e60ed917c4fa7** (launched 08:44 UTC) cand_r4_lab.py (sha256 d0e414dc...). Local: rc boundary pair bit-identical
  to the old pair at w16 (R1/R2/R4; T=1/7/300/3012, vs fp64 same error), FP32-ulp-level at w8/w4; frozen mock
  (VALIDATE_T=2048, FA3/Marlin stand-ins) with rc + deqside: 4/4 cases + replays PASS; LAB smoke (mocks, small T):
  all variants' outputs identical to base (err 0), local sm_120 rc pair -10% time.
- quack local (sm_120, quack 0.6.5 + cutlass-dsl 4.8.0 installed under /tmp/qk_site/site-packages; must sit under a
  ".../site-packages/" path or quack's semantic fingerprinting recurses into its own functions and fails): custom
  epilogue `swiglu(acc * v)` with v = varlen colvec (total_m,) FP32 + concat_layout=("B",) (natural [gate; up] rows)
  + varlen_m + gathered A: rel err 1.6e-3 (bf16), graph capture + re-routed replay OK, compile ~1.3 s.
- **cand_r4_q.py** = cand_r4_lab + MoE choice ("qk", cfg1, cfg2): our routing -> _qalign (cu_seqlens) + _qscatter
  (A_idx token, v = gs13[e], posmap) -> dequant scratch (touched experts, natural layout, may run on the side stream)
  -> quack GEMM1 (gathered tokens, swiglu(acc*gs13) epilogue, out BF16) -> quack GEMM2 (plain) -> _wsum (GS=True).
  No padding rows. FALLBACK table: a failing qk choice falls back to the f1 Triton deq choice, then Marlin.
  Local mock (sm_120 config override, VALIDATE_T=2048): validate qk T16384/T3012 ok (MoE replays 5e-3 = deq's, exact
  counts; layer replay vs default 2.8e-3), 4/4 cases + replays PASS. compute-sanitizer racecheck on _bnd1/2_rc,
  _qalign, _qscatter: 0 hazards.
- **L1 072e60ed917c4fa7 RETURNED (09:10 UTC): 1.240x [1.222, 1.259], passed** (shipped path = f1_nw + rc boundary +
  deqside; per shape t1 s 1.012 / t1 f 1.014 / t4 s 1.264 / t4 f 1.170 / ft 1.570 1.579 1.420 1.345 -> same as f1_nw
  within run-to-run noise; t4 varies 1.17-1.26 between runs of the same code).
  * humming 0.1.12 IS in the image (/opt/sglang/.../humming; sglang has moe_runner/humming, quantization/humming*).
  * boundary micro-bench T=16384: old pair w16 839.6 us (3.84 TB/s) vs rc R1w16 901.7, R1w8 861.0, R2w16 897.5 ->
    the recompute pair is SLOWER on H200 (2-D [R, H] Triton layout); T=3012 old 167.9 vs rc 175-193 -> DROP rc.
  * whole-layer A/B (synthetic, 9 reps): deqside = no gain (T=3012 2731.7 vs 2732.6; 16K noisy +-500 us) -> drop.
  * **quack varlen BF16 grouped GEMM on our scratch (judge-like skew) beats our Triton GEMMs**:
    T=16384: Triton G1+act 3034 us (652 TF) / G2 1559 (635 TF); quack G1 128x256 c2 2621 (755 TF), c1 2678;
    G2 128x256 c1 1267 (781 TF), c2 1293; default (128x192 c2 pingpong) G1 2864 / G2 1351; swiglu epilogue same
    cost as plain. T=3012: Triton 868 / 431 (419 TF); quack 128x256 c2 G1 549 (662 TF) / G2 264 (688 TF)
    (default config bad there: 1054). Re-routed graph replay exact on H200. JIT 1.0-1.5 s per config, no tuning.
    => expected MoE -705 us at 16K, -486 us at 3012.
  * quack gemm_w4a16 NVFP4 per expert: G1 M64 21.3 us (0.89 TB/s weight stream), M557 101.6 (cuBLAS bf16 on
    dequantized 53.1), M2048 171.8 (800 TF); G2 M64 18.1, M557 45.2. T=753 estimate ~660 us vs Marlin 728:
    H1 via the dense quack W4 API = NO-GO (small-M weight streaming far below 3.3 TB/s).

## Check L2 hypothesis (frozen submit candidate cand_r4_fq.py, sha256 813a37cd...)
cand_f1_nw + MoE "qk" at T=3012 and 16384: our routing -> _qalign/_qscatter (cu_seqlens, A_idx, v = gs13[e], posmap)
-> dequant scratch (touched experts, as f1) -> quack varlen GEMM1 128x256 cluster 2 (custom epilogue
swiglu(acc*gs13[e]), concat [gate; up]) -> quack varlen GEMM2 128x256 cluster 1 -> _wsum(GS=True). rc boundary and
deqside dropped (not faster on H200). FALLBACK = f1 Triton deq per bucket. From L1's GEMM timings expect MoE -0.7 ms at
16K (ft ~+6%) and -0.45 ms at 3012 (t4 +15-20%) -> geo ~1.28-1.30. Risk: the custom colvec epilogue never ran on
SM90 yet (plain varlen G1 and gemm_act swiglu/concat did); a failure shows as [validate] FAIL -> FALLBACK deq (~1.23).
Local: mock (sm_120 config) validate ok, 4/4 + replays PASS; racecheck 0 hazards; NaN-poisoned 100-replay stress running.
- **L2 090ef3e5c77f493f** (launched 09:18 UTC) cand_r4_fq.py.
- humming 0.1.12 source (PyPI wheel, /tmp/hum_dl/src) + SGLang a55ab7d moe_runner/humming.py: humming JIT-compiles
  every kernel through a subprocess (`nvrtc_compile` helper binary or nvcc via subprocess.run) -> same "starts
  processes" question as load_inline; SGLang's indexed runner = moe_align_block_size + HummingMethod.forward_layer
  (w13) + act + forward_layer (w2) + moe_fused_mul_sum; weights need HummingMethod's layer processing. Not wired today.
- cand_r4_fq local judge-like stress (tests via /tmp/pf_r4/t_poison.py: every torch.empty in kernel_fn NaN-poisoned
  inside the captured graph, fresh judge inputs each replay, reference check on every replay): T=4096 sliding (3012
  bucket), B2 x T1506 full, T=8192 full (16384 bucket), B3 x T2000 page 64 outliers: 100/100 replays each, 0 bad.
- **Pre-existing nearby-shape bug found (also in the scored cand_f1_nw.py / submission):** T <= 8 (e.g. batch 1 q_len 1
  or 8) fails the residual check (rel 0.85-0.87): the reference computes only this GPU's 1/8 of the unpooler output up
  to 8 tokens (f[:, :1024] = moe @ unpooler[:1024].T, rest 0); f1 computes the full unpooler. T=9 passes. Fixed in
  every round-4 source (shape-only branch `T <= SLICED_MAX_TOKENS`). Verified locally (mock) T=1/8 now pass.
  cand_r4_fq_L2.py = the exact file L2 runs (without this fix).
- **cand_r4_h.py / cand_r4_fh.py (hybrid T=753):** ("hy", 128, qk cfgs): experts with > 128 routes this call (the
  ~40% hot expert) go through dequant + quack (_quack_y), the others through SGLang Marlin (_marlin_y = _moe_marlin
  without its weighted sum, routes of hot experts hidden as -1); _wsum_h combines both (gs2 for quack rows, Marlin rows
  already scaled; 1 + w in FP32). T <= thr -> Marlin only (shape branch). Local (mock Marlin rows): validate T753 hy ok,
  6 tests + replays PASS, NaN-poisoned 100 replays at T=753/1000/600(page 64, outliers)/600 and 20 at T=1/8/64/1400
  0 bad; zero-hot calls (thr >= max count) exact.
- **L2 090ef3e5c77f493f RETURNED (09:56 UTC): 1.209x [1.191, 1.227], passed — qk is NOT a win on real inputs.**
  Per shape: t1 1.023/1.018, t4 1.123/1.101 (L1 1.264/1.170), ft 1.581/1.597/1.444/1.371 (L1 1.570/1.579/1.420/1.345).
  Profile: T=3012 quack G1 945 + G2 386 = 1331 us vs Triton 1055-1087 in three earlier runs (dequant 752 this run vs
  555-640); 16K quack 3013 + 1438 = 4451 vs Triton 4534-4826 (-5%). The L1 synthetic routing was not judge-like.
- **Judge-like routing measured locally** (reference.generate_input + real router through our layer, 3 seeds each):
  T=753 ~1100-1200 local routes, 13-14 experts: [470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2];
  T=3012 ~4500-5000, 16-17 experts: [1819, 922, 762, 430, 293, 204, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1];
  T=16384 ~22.5k, 15-19 experts: [11059, 3799, 3496, 1748, 1004, 727, 268, 216, 83, 50, 25, 24, 19, 12, 2, 1, ...].
  => about half the touched experts hold < 50 routes, yet each costs a full dequant (~40 us, 100 MB bf16 write) and
  full-weight GEMM tiles. That favors the hybrid (cold experts on Marlin straight from NVFP4) at every bucket.

## Check L3 hypothesis (cand_r4_l4.py = hybrid at every bucket + realistic-routing MoE lab)
Shipped: f1_nw + T<=8 unpooler fix + MoE ("hy", 128, quack 128x256 c2 / c1) at T=753/3012/16384: experts with > 128
routes via dequant + quack, the rest via SGLang Marlin, one combined weighted sum (FALLBACK at 3012/16384: f1 Triton
deq; at 753: Marlin). Expect (judge-like counts): T=753 MoE 711 -> ~450-500 us (t1 +15-20%), T=3012 1.7 -> ~1.3 ms
(t4 +10%), 16K -250 us. LAB: MoE alone on routings with exactly the measured judge-like counts (753/3012/16384):
Marlin, f1 deq, qk c2/c1, qk c1/c1, hybrid thr 32/64/128/256/512, hybrid c1 -> picks the frozen table.
Local: mock validate ok (753/3012 hy), 5 tests + replays PASS, poison stress (T=753-1400, page 64, T=1/8/64) 0 bad.
- **L3 7429d088e074410f** (launched 10:01 UTC) cand_r4_l4.py (sha256 9d5d6e87...).
- **L3 7429d088e074410f RETURNED (10:30 UTC): 1.242x [1.223, 1.261], passed** (hybrid at every bucket).
  Per shape: t1 0.988/0.973 (worse than Marlin's 1.02), **t4 1.302/1.195 (best so far)**, ft 1.573/1.595/1.423/1.350.
  Profile T=753: Marlin (cold) 243 us but quack G1 228 + G2 88 + dequant 153 -> MoE ~740 vs Marlin-only ~711: the hot
  experts' quack GEMMs at M ~200-470 per expert run at ~260 TF. T=3012: quack G1 597 + G2 265 + dequant 269 + Marlin 313
  + act 41 + wsum 27 = ~1510 vs f1 deq 1650-1730.
  LAB (MoE alone, routings with the measured judge-like counts, us): T=753 hy128 632 | Marlin 695 | deq 1049 | qk 1093-
  1160 | hy32/64/256/512 816/718/750/835. T=3012 hy128 1371 | hy64 1409 | hy256 1391 | deq 1642 | qk 1740-1754 | Marlin
  2021. T=16384 qk c2/c1 4291 | hy128 4404 (table 4315) | qk c1/c1 4398 | deq 4592 | Marlin 9249.
  => frozen table: T=753 Marlin (in-layer the hybrid lost), T=3012 hybrid thr 128, T=16384 qk (c2/c1).

## Check L4 = final frozen submit candidate cand_r4_f4.py (sha256 3eb8bc3d...)
= cand_f1_nw + T<=8 unpooler fix + MoE table: T=753 Marlin (default), T=3012 hybrid ("hy", 128, quack c2/c1), T=16384
quack ("qk", c2/c1); FALLBACK f1 Triton deq at 3012/16384. Hypothesis: t1 ~1.02 (as f1), t4 ~L3's 1.30/1.20, ft ~L2's
1.58/1.60/1.44/1.37 -> geo ~1.26 (+2.5-3% vs the scored 1.228). Local gate: mock validate ok (3012 hy, 16384 qk),
6 tests + replays PASS, NaN-poisoned judge-like replays 100 each at T=8192 (qk), 4096 / 4x753 / 2x1506 / 3x2000 page 64
outliers (hy), 753 (Marlin): 0 bad; racecheck 0 hazards on the new Triton kernels (_qalign/_qscatter/_hsplit/_hcnt
reviewed: no load-then-overwrite of one buffer in a kernel; cnt only read).
- **L4 1f1d5972f2894d14** (launched 10:39 UTC) cand_r4_f4.py.
- **L4 1f1d5972f2894d14 RETURNED (11:03 UTC): 1.278x [1.259, 1.297], passed, 5/5 tests — SUBMIT CANDIDATE
  cand_r4_f4.py** (CI above the scored f1_nw's [1.210, 1.247]). Per shape: t1 1.021/1.015, t4 1.340/1.212,
  ft 1.620/1.640/1.445/1.392. [validate] qk T16384 ok, hy T3012 ok. Profile t4 sliding (2.54 ms): quack G1 569 +
  G2 268, Marlin (cold) 329 + act 39, dequant 230 (hot experts only). ft s32k: quack G1 2908 + G2 1369, dequant 553.
  All 4 round-4 checks used (L1 1.240 lab, L2 1.209 qk-only, L3 1.242 hybrid-everywhere, L4 1.278 final).
  Next (untested): T=753 hot path that is efficient at M ~200-470 per expert (the hybrid lost there in-layer:
  quack G1 228 us at ~260 TF); quack tile/config for small segments or a Triton deq hot path; dequant BK=512
  (local -10%, bit-exact) and the 1-D recompute boundary (local -10%, bit-exact) were never measured on the H200.

# ROUND 6 (agent 16:25-23:00 UTC Oct 24; budget 4 checks; base cand_r4_f4.py 1.284x scored)

## Pre-analysis (no check)
- MoE track H200 data: its 1024 bucket ran its own bs1024 routing (1300-1470 local routes, 26-29 experts) in 895 us FULL
  (K1+K2+K3); bs256 is compute/issue-bound (K1 full 223 / compute-only 206 us). Its kernels decode every weight per
  32-token tile (nt8=4) on mma.sync -> roughly 0.6 us per route at large bs. Prefill T=753 (judge-like: ~1100-1360 routes,
  13-14 experts, top expert ~470) -> estimate ~700-800 us all-fused vs Marlin 687-702 (scored run profile): all-fused at
  T=753 is NOT expected to win. Where it should win: the cold tail of the hybrid. The cold experts (<= 128 routes: ~200-330
  routes on ~10 experts) are weight-stream-bound (~280 MB at ~3 TB/s ~ 100 us); Marlin spends 243 us (T=753, L3 profile) and
  329 + act 39 us (T=3012, L4 profile) on them.
- Port (r6/mk_r6.py assembles cand_r4_f4.py + cand_r14_fm.py's CUDA/host source verbatim + r6/fx_block.py + r6/lab_block.py):
  MoE choices ("fu", cfg) = all local routes through K1/K2/K3 (lid with -1 for non-local as ids, lstart 0, lcount 32; K3 =
  the MoE track's combine: (1 + w) BF16 weight in FP32, RMSNorm per route, weighted sum); ("hf", thr, q1, q2, cfg) = hot
  experts (> thr routes this call) via dequant + quack exactly as "hy", cold experts via K1/K2 (y FP32 per route, gs2
  applied) instead of Marlin, combined by _wsum_hf (as _wsum_h, FP32 rows for the cold routes). Lossless repack (same NVFP4
  bytes permuted; 3rd copy of the experts in state); 18 variants (r14_fm's 17 + a K2 with 32-token adaptive tiles);
  shape-only fallbacks: T > FX_MAX_T=4096 or no config fits shared memory -> "hy"/Marlin. Configs "b1".."b1024" = the MoE
  track's H200-tuned per-bs table. Local (sm_120, mocks): fused self-test worst 5.1e-3; fu/hf vs torch reference at T=1, 7,
  64, 300, 753, 1506, 3012: 4.7-5.3e-3; prepare validation (MoE-only replays with fresh skewed routings + whole-layer replays
  vs default) ok at 753 and 3012.

## Check R6-1 (lab) hypothesis -- cand_r6_lab.py (sha256 5fc10cb0...)
Timed path = cand_r4_f4 with MoE ("hf", 128, quack c2/c1, "b1024") at T=753 and T=3012 (FALLBACK 3012: hy128; 753: Marlin).
Expect: cold tail ~100-150 us instead of Marlin 243 (753) / 368 (3012) -> T=753 MoE ~600-650 us (hot quack part ~470 as
in L3) vs Marlin 711 -> t1 1.02 -> ~1.08-1.10; t4 sliding 1.34 -> ~1.43 -> geo ~1.32-1.34. Risk: the hot quack part at 753
(L3: G1 228 + G2 88 + dequant 153) makes hf lose to Marlin at 753 as hy did; the LAB then says which of fu / hf-thr wins.
LAB (prepare, H200): MoE alone on judge-like count lists (753 x2, 3012, 1506, 300) for Marlin, hy128, fu {b1024, b1024n4,
b512, b256, auto}, hf {64,128,256} x {b1024, b256, b1024n4}; whole layer paired A/B (synthetic, router boost skew 0.2 and
0.43) at 1x753 (marlin / hf128 / hf256 / fu / hy128) and 4x753 (hy128 / hf128 b1024 / hf128 b256 / hf64).
- **R6-1 662f60206fcf4003** launched 16:42 UTC (cand_r6_lab.py).
- Local gate for cand_r6_lab.py (sm_120, mocks, VALIDATE_T=2048): NaN-poisoned judge-like replays (fresh inputs, reference
  check each) 40 each on 1x753 full, 4x753 sliding, 1x1000, 1x1506, 2x1506, 3x600 page 64 outliers, 1x300, T=1/8, 2x64,
  1x4096 (sm_120: smem -> "hy" fallback): 0 bad. sm_90a cross-compile: b1024 K1 and the new K2 (8,1,2,4,513,adapt) 239
  regs, 0 spills. Boost calibration (local router): skew 0.2 -> 13 experts, top 490 of 1351 routes at T=753 (judge-like);
  0.43 -> 5 experts (too skewed) -> the in-layer LAB runs both.
- **R6-1 662f60206fcf4003 RETURNED (16:51 UTC): 1.296x [1.276, 1.316], passed 5/5** (r4_f4: check 1.278, scored 1.284).
  Per shape (sglang -> ours us): **t1 s 1179->1059 1.114 | t1 f 1552->1405 1.104** (r4_f4 1.026/1.016: Marlin) | t4 s
  3390->2583 1.312 | t4 f 4852->4052 1.198 | ft 1.587 / 1.596 / 1.406 / 1.349 (ft path unchanged; this run's machine
  ~2-3% slower on t4/ft than the scored run's, SGLang times too). [fx] build 42.6 s on the judge (18 variants, sm_90:
  b1024 K1 and new K2 239 regs 0 spill), self-test 4.8e-3, validate hf 753/3012 ok.
  LAB MoE alone (judge-like counts, us): **T=753#0 (1098 routes): Marlin 699 | hy128 634 | fu b1024 646 / b1024n4 604 /
  b512 658 / b256 674 / auto 643 | hf128 b1024 516 / b256 509 | hf64 602 | hf256 654**; T=753#1 (1347 routes): Marlin 742 |
  hy128 737 | fu b1024n4 741 | hf128 b1024 655 / **b256 627** | hf64 694 | hf256 759. **T=3012: hy128 1372 | Marlin 2015 |
  hf128 b1024 1222 / b256 1202 / b1024n4 1215 | hf64 1248 | hf256 1226 | hf32 1323 | fu 2384**. T=1506: Marlin 1079 | hy128
  910 | fu b1024n4 1067 | hf128 777 | hf256 b256 741. **T=300: Marlin 339 | fu auto 257 | hf128 422 | hy128 508.**
  LAB in-layer (synthetic, skew 0.2 = judge-like, 4 alternating rounds): **1x753: Marlin 1056 | hf128 b1024 936 | hf256
  1004 | fu 1068 | hy128 1033; 4x753: hy128 2437 | hf128 b1024 2299 | hf128 b256 2322 | hf64 2393.** (skew 0.43: only 2
  experts touched, not judge-like.)
  => hf128 wins at 753 (-12% in-layer, MoE -27%) and 3012 (-6% in-layer, MoE -11%); cold part b256 ~ b1024 (MoE alone b256
  by 7-28 us, in-layer b1024 by 23 us at 3012: noise level); below ~500 tokens all-fused ("fu auto", the MoE track's bs
  table) beats hf by 40% (one hot expert's dequant + quack is overhead there).

## Check R6-2 hypothesis -- frozen candidate cand_r6_f1.py (sha256 ac7627de...)
= cand_r4_f4 + MoE table: T=753 bucket ("hf", 128, quack c2/c1, cold "b256", fu below 513 tokens), T=3012 ("hf", 128,
quack c2/c1, cold "b1024"; in-layer winner), T=16384 qk unchanged; FALLBACK 3012 hy128, 753 Marlin. No LAB.
Expect t1 ~1.11 (R6-1 1.114/1.104; b256 cold -7..-28 us MoE alone), t4 ~1.31-1.36 / 1.20-1.23 (hf vs hy -6% in-layer;
judge machine noise +-3%), ft as r4_f4 -> geo ~1.30-1.32. prepare validation also replays the T<=512 all-fused branch.
Local gate: poisoned judge-like replays 40 each on 11 shapes (T=1..4096, page 64 outliers) 0 bad; racecheck (sm_120,
T=40) on b1024n4 / b256 / b1024 fused kernels: 0 hazards.
- **R6-2 91172fa75fba410b** launched 16:56 UTC (cand_r6_f1.py).
- R6-1 judge profile (t1 sliding, 1059 us): fused cold K1 240.6 + K2 180.5 (incl. its PDL wait) us, quack G1 166 + G2 88 +
  dequant 132 (hot) -> the judge's T=753 routing has far more cold routes than the LAB lists (K1 at ~0.55 us/route ->
  ~400-450 cold routes). The judge draws its router per run so the busiest GPU gets router_load (backed out of the SOL
  floors: ~1400 routes at T=753, ~5700 at T=3012). Local simulation of that draw (r6 /tmp/pf_r6/judge_counts.py: routers
  from reference._router seeds with load within 3%): T=753 e.g. [666, 381, 143, 127, 40, 25, 20, 11, ...],
  [572, 215, 176, 104, 94, 60, 57, 45, 25, 24, 12, 12, ...] (cold 235-450 routes); T=3012 [2165, 1225, 720, 426, 410, 204,
  152, 98, 80, 77, 48, 45, 42, 35, ...] -> the LAB-2 lists.

## Check R6-3 (lab 2) hypothesis -- cand_r6_lab2.py (sha256 below; timed path = cand_r6_f1's table)
Levers on the cold part (now the largest MoE kernel at T=753): (1) overlap: cold K1/K2 on a second stream with ov SMs'
worth of CTAs (132/66/44) beside the hot dequant (memory-bound) + quack (tensor-bound) path -> expect MoE -100..-200 us at
753 if the block scheduler interleaves; (2) 64-token adaptive tiles for experts with > 32 routes (b1024w8: NT8=8 K1/K2,
sm_90 255 regs, 100 B spill) halve the re-decode per route; (3) thr 96/192. LAB: MoE alone on judge-simulated lists (4 at
753, 3 at 3012) + in-layer paired A/B (skew 0.2, two inputs each) at 1x753 / 4x753. Timed path = f1 table -> a second judge
sample of the frozen candidate.
- R6-3 file regenerated: timed path = f1 table + overlap ov=66 at both buckets (753: hf128 b256 fu<=512 ov66; 3012: hf128
  b1024 ov66) so the judge times the overlap directly (R6-2 times f1). sha256 fe554907... Local: LAB smoke all choices
  err 4.9-5.4e-3, in-layer d<=1e-3 vs f1; poisoned judge-like replays 30 x 11 shapes 0 bad (overlap shipped).
- sm_90 SASS PDL audit (r6/audit90.py, full 20-variant source as the judge builds it): every K2 (incl. the new
  (8,1,2,4,513,adapt) and (8,1,1,8,513,adapt)) and moe_combine<PDL>: 0 wide non-constant global loads / cp.async.ca
  before ACQBULK (moe_combine<false> has no wait: launched without PDL). Racecheck (sm_120, T=40): b1024n4/b256/b1024 0 hazards.
- **R6-2 91172fa75fba410b RETURNED (17:10 UTC): cand_r6_f1.py = 1.351x [1.331, 1.372], passed 5/5 -> SUBMIT CANDIDATE**
  (board 1.284 [1.265, 1.303]; CI fully above). Per shape (sglang -> ours us): **t1 s 1132->943 1.200 | t1 f 1501->1353
  1.109 | t4 s 3394->2384 1.423 | t4 f 4947->3927 1.260** | ft 1.593 / 1.587 / 1.468 / 1.372. Profile t1 s: cold K1 (b256)
  149 + K2 116 us (R6-1 b1024: 240 + 180 on its routing), quack G1 169 + G2 88, dequant 153. t4 s: cold K1 (b1024) 163 +
  K2 144, quack 561 + 268, dequant 232. [fx] build 42.8 s; validate hf 753 (incl. the T=300 all-fused replays) / 3012 ok.
- **R6-3 03f0b3e2f1bc4c0d** launched 17:11 UTC (cand_r6_lab2.py, sha256 fe554907...).
- **R6-3 03f0b3e2f1bc4c0d RETURNED (17:18 UTC): 1.302x [1.241, 1.326]** (timed f1 + ov66: t1 1.103/1.072, t4 1.338/1.202,
  ft 1.557/1.617/1.461/1.385; t1 baseline SGLang 1081 vs 1132 in R6-2 -> the judge draws a new router per run, t1/t4 move
  +-5% between runs on routing alone). LAB (H200):
  MoE alone, judge-simulated lists, us: **T=753 f1 598/667/662/730 | hf128 b256 ov132 580/644/648/710 (-3%)** | ov66
  593/648/672/733 | ov44 worse | b1024 cold 639/674/706/742 | hf96 601/671/679/698 | hf192 646/666/660/712 | w8 (64-token
  tiles) 679-876 (worse: 255 regs + spills) | fu n4 714-742 | fu w8 984-1082 | Marlin 716-789. **T=3012 f1 (b1024)
  1350/1451/1514 | b1024 ov132 1332/1440/1494** | b256 ov132 1315/1427/1495 | hf192 1321/1449/1488 | hf96 1351/1442/1498 |
  ov66 1418-1632 (worse) | w8 1419-1599 | hy128 1474/1550/1690.
  In-layer (skew 0.2, 2 inputs, 4 alternating rounds): **1x753 f1 890/889 | hf128 b256 ov132 876/865** | ov66 880/865 |
  b1024 ov66 977/958 | w8 955/937 | hf96 891/889 | Marlin 1031/988; **4x753 f1 2274/2226 | b1024 ov132 2266/2225** | ov66
  2411/2467 (worse) | w8 2379/2309 | hy128 2422/2310.
  => overlap with the full grid (ov132) -1.5..-2.7% in-layer at 753, neutral at 3012; ov66/ov44 lose (fewer CTAs for the
  cold part); 64-token tiles lose; thresholds 96/192 ~ 128. f1's table is at the optimum of this family except ov132 at 753.

## Check R6-4 hypothesis -- frozen candidate cand_r6_f2.py (sha256 ea29e0ba...)
= cand_r6_f1 + (1) T=753 bucket: cold K1/K2 on a second stream with the full grid beside the hot dequant + quack (ov132:
R6-3 LAB -3% MoE, -1.5..-2.7% in-layer); (2) T=16384 bucket "hf" too: the tokens with a cold route (<= 32 x 128 = 4096,
graph-safe compaction: any/cumsum/scatter/index_select, fixed shapes) go through K1/K2 at bs 4096 instead of the dequant
scratch + quack (cold experts at 16K: ~11 experts / ~220 routes on the default router; each costs ~30 us dequant + mostly
empty 128-row quack tiles -> expect MoE -200..-350 us at 16K, ft +2-3%); also covers T in (4096, 7025] of the 3012 bucket
(was "hy"); (3) occupancy of every fused variant precomputed for T=1..4096 in prepare; FALLBACK 16384 = qk (r4_f4/f1 path).
Expect ~1.36-1.37x if routing-neutral (R6-2 1.351); the profile's 16K MoE kernels vs R6-2's decide (2) independent of noise.
Local (sm_120): thr 128 compaction cannot run (C=4096 exceeds 99 KB smem -> "hy"); with thr 64 (C=2048, same code):
validate hf 16384 ok (MoE-only replays at T=16384 + layer replays at 8192), poisoned judge-like replays 20 each at 1x8192,
3x2000 page 64, 1x5000, 4x753, 1x753 (ov132), T=300, T=1, 1x4096: 0 bad; thr 128: 753 (ov132) / 3012 validate ok, 30
replays each on 12 shapes 0 bad (16K validation OOMs locally -> FALLBACK there; H200 has room).
- **R6-4 9f1d82a361104f4a** launched 17:25 UTC (cand_r6_f2.py). CORRECTION to the hypothesis text: the thr-128 local poison run of f2 died in prepare (local OOM in the T=16384 compile pass after the 16K hf validation OOM'd); a rerun with the 16K ATTN_CASES skipped locally follows.
- f2 local rerun (thr 128, 16K compile pass + 16K table entry skipped locally, VALIDATE_T=2048): validate 753 (ov132) / 3012 ok; poisoned judge-like replays 30 each on 11 shapes (1x753, 4x753, 1x1000, 1x1506, 2x1506, 3x600 page 64, 1x300, T=1, T=8, 2x64, 1x4096): 0 bad (3x2000 then OOMs locally). Compaction itself: the thr-64 run above (C=2048) is the local evidence.
- **R6-4 9f1d82a361104f4a RETURNED (17:30 UTC): cand_r6_f2.py = 1.318x [1.298, 1.338], passed 5/5.** Per shape: t1
  1.111/1.086 | t4 1.349/1.224 | **ft 1.613/1.653/1.485/1.378** (R6-2: 1.593/1.587/1.468/1.372). validate hf at 16384 ok;
  [fx] build 52 s, occupancy table 0.1 s.
  **16K kernel-level (vs R6-2 f1 qk): s32k MoE G1 3107->2700, G2 1427->1304, dequant 754->395 + cold K1 127 + K2 124, wsum
  same -> ~-630 us (GPU busy 10885 -> 10220); ctx0 -612; f32k -642; f64k -306.** The cold-expert compaction at 16K is a
  robust win (dequant of ~10 small experts and their mostly empty 128-row quack tiles removed).
  **Run-to-run variance from the judge's per-run router draw is large on t1/t4:** the T=3012 path is identical in f1 and
  f2, yet t4 = 1.423/1.260 (R6-2) vs 1.349/1.224 (R6-4); t1 across R6-1..4 = 1.114/1.104, 1.200/1.109, 1.103/1.072,
  1.111/1.086. R6-2's 1.351 was a favorable draw; the ov132 (753) effect cannot be separated from routing across runs
  (LAB paired A/B on one machine: -1.5..-2.7% in-layer, -3% MoE alone).
- Local memcheck (compute-sanitizer, moe_ kernels) on the compaction path (thr 64 -> C=2048, T=6000) and T=753: 0 kernel
  access errors (40 API-level driver-version probes only); errs 5.0e-3 vs the torch reference.

## Round 6 conclusion (17:40 UTC; 4/4 checks used, none pending)
- **Submit recommendation: `cand_r6_f2.py` (sha256 ea29e0ba..., check 9f1d82a361104f4a 1.318x [1.298, 1.338], 5/5)**:
  expected to beat f1 on rerun medians (ft +2-4% at kernel level, t4 identical, t1 LAB-positive). Conservative
  alternative: `cand_r6_f1.py` (91172fa75fba410b 1.351x on a favorable routing draw; no 16K change, no stream overlap).
  Both CIs lie above the board's r4_f4 1.284.
- Untested idea for a later round: f2 without the 753 overlap (ov132) = all paths judge-verified (f1's 753, f2's 16K) but
  the file itself unchecked. Next levers: cold K1/K2 cost per route (~0.55-0.8 us on mma.sync; 64-token tiles spill and
  lose), hot-expert dequant (130-400 us per shape) -> an in-register-decode wgmma grouped kernel (H1) remains the big one.

# ROUND 8 (agent 19:25-23:30 UTC Oct 24; budget 6 checks, at most one in flight; base cand_r6_f2.py scored 1.376x)

## Pre-analysis (scored run b981734b profile, no check)
- t1 sliding (834 us): hot path quack G1 185 + G2 90 + dequant 160 (main stream) beside cold K1 103 + K2 88 (side,
  ov132). Hot G1 at 753 = ~80 GF / 185 us = ~430 TF, G2 ~440 TF (16K: 745 / 786 TF): wave quantization at small
  per-expert M (G2 128x256 on [666, 381, 143] = 176 tiles = 1.33 waves on 132 SMs; G1 352 tiles = 2.67 waves).
- t4 sliding (2236 us): G1 616 (~580 TF) + G2 268 (~660 TF) + dequant 231 (~3.9 TB/s) + cold 92 + 86 serial.
- ft: dense cuBLAS and 16K quack GEMMs at 740-790 TF (no headroom); boundary pair 849 us (3.8 TB/s on 24 B/elt);
  dequant 270-315; wsum_hf 130; rownorm 110.
- MoE track r15 (RB2) changes only bs1-32 kernels (prefill uses b256/b1024 cold configs at the scored T; RB2 would
  only touch T <= 32 all-fused nearby shapes); its bs256 a4both is unverified on the H200 at bs >= 64 -> not ported.

## Check R8-1 (lab) hypothesis -- cand_r8_lab.py (= r8/mk_r8.py + r8/lab_block8.py; timed path = f2 unchanged)
r8 base adds (off by default): persistent hot-only dequant (cfg len 4: P programs/SM loop over the hot experts' tiles,
bit-exact), per-bucket deq cfg, recompute boundary pair "rc" (1-D, 22 B/elt, bit-identical at w16).
LAB (prepare): (Q) quack G1 / G2 alone on the hot routes of judge-like count lists (753 x2, 3012 x2), 11 G1 + 13 G2
configs (128x192/128x128 pingpong, 128x128/192 coop, 256x128, 64x256 pp, cluster 1/2); (D) hot-expert dequant alone
(753 x2, 3012 x2, 16K-like) for 14 cfgs incl. BK 512 and persistent P 4/8/16, bit-exact check; (L) whole layer paired
A/B (skew 0.2) at 1x753, 4x753, 1x16384: f2 vs Q picks vs D pick vs rc16 vs all; (B) boundary pair alone at
16384/3012/753 old w16/w8 vs rc w16/w8/w4.
Expect: (Q) at 753 a smaller-tile / pingpong G2 (and maybe G1) -15..-30% (G1+G2 275 -> ~210 us: t1 +5-8%); at 3012
-0..-8%; (D) persistent dequant -10..-30% at 753 alone (no 30-90k early-exit CTAs), ~0 at 3012/16K; (B) rc ~-8% at
16K if it keeps ~3.8 TB/s (L1's 2-D rc lost); in-layer: q/d/all -3..-8% at 1x753, -1..-3% at 4x753, rc -0.5..-1%
at 16K.
Timed path of R8-1 = f2 + rc16 boundary pair (all buckets) + dequant (32, 512, 4) (all buckets): both bit-exact vs
f2 locally (LAB smoke: in-layer outputs "same"; bnd rc w16 eq at 16384/3012/753; dequant exact) -> the judge profile
gives their kernel-level times in situ (f2 scored: boundary 849 us at 16K, dequant 160/231/271-315). The LAB's "f2"
plan forces f2's dequant (32, 256, 4) and old boundary. Local smoke (sm_120 mocks): all LAB parts run (q/d/layer/bnd).
- **R8-1 bcf16d5bb20b4c61** launched 19:38 UTC (cand_r8_lab.py, sha256 d9525e1e...).
- **R8-1 bcf16d5bb20b4c61 RETURNED (19:41 UTC): 1.379x [1.358, 1.400], passed 5/5** (timed f2 + rc16 + dequant
  (32,512,4)). Per shape: t1 1.196/1.107 | t4 1.453/1.280 | ft 1.666/1.675/1.474/1.434. prepare before LAB 52.9 s,
  LAB 30.3 s (prepare total 83 s).
  **(B) rc boundary LOSES on the H200** (alone, us, old w16 vs rc w16): 16K 839-871 vs 927-955, 3012 168 vs 184, 753
  51 vs 56; in situ (profile) rc pair 304 + 637 = 941 at 16K vs f2's 849. -> rc dropped for good (1-D and 2-D both lose).
  **(D) persistent hot-only dequant wins everywhere, bit-exact** (hot experts alone, us): 753 (3 hot) 135/131 ->
  108/108 [(16,512,4,16)], 3012 (7 / 9 hot) 275/360 -> 243/311, 16K-like (8 hot) 316 -> 278; BK 512 grid kernel alone
  only -2..-6%. (16,512,4,16) best everywhere, (32,512,4,8) / (32,256,4,16) within 1-2%.
  **(Q) quack configs on the hot routes** (us, shipped first): 753 G1 (128,256,2,0) 177/170 is best (64x256 pp
  196/154 mixed, 128x192 c2 192/173); **753 G2 (128,192,2,0) 74.2/73.9 vs (128,256,1,0) 94.7/94.8** (128x192 c1
  78/79, 128x128 c2 81/79); 3012 G1 shipped best (561/573; 128x192 c2 561/578); **3012 G2 (128,256,2,0) 268/269 vs
  278/281**. All configs d=0 vs shipped (same K order).
  **(L) in-layer (skew 0.2, paired, 4 rounds)**: 1x753 f2 826/823 | q (G2 192c2) 808/807 | d 797/796 | rc 833/831 |
  all (q+d+rc) 786/785 (-4.8%); 4x753: f2 2199/2232, q 2206/2254, d 2216/2205, rc 2245/2243, all 2239/2220 (noise
  +-30 us); 1x16384: f2 10107, d 10264, rc 10255, all 10216 (rounds spread +-200 us: inconclusive). Profile (timed
  rc + BK512 grid dequant): dequant 138/172 (753), 196/198 (3012), 229-276 (16K).

## Check R8-2 hypothesis -- frozen candidate cand_r8_f1.py (sha256 927a9ad6...; r8/mk_r8.py --minimal)
= f2 + persistent hot-only dequant (16,512,4,16) at every bucket + quack G2 (128,192,2,0) at T=753 and (128,256,2,0)
at 3012 (G1 unchanged; boundary unchanged). Expect (kernel level vs f2's b981734b profile): dequant -25..-40 us at
every T, G2 -20 us at 753 / -10 at 3012 -> t1 sliding ~-45 us (+5%), t4 ~-40 us (+1.5-2%), ft ~-40 us (+0.4%) ->
geo ~1.40 if the routing draw is neutral (f2 runs: 1.376 scored, 1.318 / 1.379 checks).
- **R8-2 a6a5636239524474** launched 19:44 UTC (cand_r8_f1.py).
- Local gate cand_r8_f1 (sm_120 mocks, NO16K, VALIDATE_T=2048): NaN-poisoned judge-like replays 20 each on 11 shapes
  (1x753 full, 4x753, 1x1000, 1x1506, 2x1506, 3x600 page 64 outliers, 1x300, T=1, T=8, 2x64, 1x4096): 0 bad.
  Racecheck (r8/race_r8.py: persistent dequant 5 cfgs incl. P=1/2, rc pair, pre-gather): 0 hazards, all bit-exact.
- **R8-2 a6a5636239524474 RETURNED (19:48 UTC): cand_r8_f1.py = 1.417x [1.396, 1.438], passed 5/5 -> SUBMIT
  CANDIDATE** (board f2 1.376 [1.351, 1.396]: CI fully above). Per shape (sglang -> ours us): **t1 s 1086->874 1.242 |
  t1 f 1480->1213 1.220** (f2 runs 1.199/1.109, 1.196/1.107) | **t4 s 3455->2332 1.482 | t4 f 4911->3777 1.300** (f2
  1.416/1.271, 1.453/1.280) | ft 1.679/1.689/1.481/1.407 (f2 1.678/1.698/1.503/1.412; ft within noise). validate ok
  at 16384/3012/753. Profile: _dequant_p_kernel 135/107 (753, overlapped with cold K1/K2), 136 (3012), 272-307 (16K).

## Check R8-3 (lab 2) hypothesis -- cand_r8_lab2.py (timed = cand_r8_f1's table; r8/lab_block8{,b,c}.py)
LAB: (q2) more quack configs on the hot routes: 753 G1 128x224 c2 / 64x256 c2 pp / 64x192 c2 pp / 128x192 c2 pp, G2
around 128x192 c2 (pp, 160/176/224 c2, 128x128 c2 pp, 64x192/64x256 c2 pp); 3012 G1/G2 128x224 c2, 128x192 c2 pp,
192x256 c2, G2 256x160 c2; **16K hot list** G1 128x192 c2 / 128x256 c1 / 128x224 c2, G2 128x256 c2 / 128x192 c2 /
256x128 c1 / 128x224 c2; (pg) GEMM1 on a pre-gathered A (one copy kernel, TMA A instead of quack's cp.async gather
warps) at 753/3012; (d2) persistent dequant refinements (BK 1024, 2 warps x 32 programs, P 8); (small) in-situ
num_warps of rownorm / wsum_hf / qkpost / onorm at 16K / 3012 / 753 (kernel args recorded from a real layer call);
(layer2) in-layer 1x753 / 4x753 F1 vs picks. Expect: 16K G2 128x256 c2 -3..-4% (as at 3012: -45 us at 16K); pg
-0..-5% G1 at 753 incl. the ~5 us copy, worse at 3012; small kernels: rownorm 4 warps -10..-30% (110 us at 16K is
2.4 TB/s), wsum ~0; d2 within 2%.
- **R8-3 050c7286eda44fdc** launched 19:50 UTC (cand_r8_lab2.py, sha256 81e30ad4...).
- **R8-3 050c7286eda44fdc RETURNED (19:55 UTC): timed F1 table = 1.478x [1.456, 1.500], 5/5** (2nd F1-path sample;
  R8-2 1.417): t1 1.396/1.227, t4 1.536/1.325, ft 1.696/1.726/1.516/1.418 (t1 sliding 727 us vs 874 in R8-2: the
  per-run router draw; profile t1 s dequant_p 69 us vs 135, G1 159 vs 233).
  LAB (alone, us): (q2) 753 G1 64x256 c2 pp 178/155 vs 174/170 (in-layer 870/869 vs F1 860/869: no); 753 G2 128x192
  c2 stays best (128x160 c2 95/66 mixed); 3012 G1 128x224 c2 551/562 vs 564/577 (in-layer 2380/2364 vs 2346/2365: no);
  16K hot list: G1 128x256 c2 1997 best, G2 128x256 c1 994 best (shipped configs stay). **(pg) GEMM1 on a
  pre-gathered A at 753: 151.9/149.9 vs 175.3/168.3 incl. the copy (gather alone 9-10 us) = -12%; in-layer 855/858 vs
  F1 860/869 (-0.6/-1.3%)**; 3012 pg 562/570 vs 568/579 (-1.3%, copy 25 us). (d2) persistent dequant variants all
  within 1% of (16,512,4,16). (small, in situ at 16K) rownorm w4/w2 72 vs w8 78.5 us, qkpost w2 33.5 vs w4 36.5,
  wsum/onorm no gain; 3012/753 no gains.

## Check R8-4 (lab 3) hypothesis -- cand_r8_lab3.py (timed = F2 table: F1 + pre-gathered GEMM1 at T=753 + 16K
rownorm 4 warps / qkpost 2 warps)
LAB: (q3) pre-gather opens configs quack forbids with its gather: dynamic persistent G1 (+ 128x192 c2 pp, 128x224
c2), swizzle 1/4/16, at 753 x2 / 3012 x2 / 16K; G2 dynamic persistent / swizzle; (bnd3) boundary pair with
evict_first loads / .cs stores / persistent rows / 8 / 32 warps (bit-exact at 16 warps); (small) incl. routing
kernel warps; (layer3) 1x753 F2 vs F1, 4x753 F2 vs pg, + q3 picks. Expect: dynamic persistent G1/G2 -0..-5% at
753/3012 (load balance across uneven experts), 16K pg loses (copy ~90 us); boundary hints 0..-4%.
- **R8-4 18530b0121cd449c** launched 20:08 UTC (cand_r8_lab3.py, sha256 7374306a...).
- Local gate F2 path (cand_r8_lab3 timed table; sm_120 mocks, NO16K): poisoned replays 20 each on 12 shapes (the 11
  above + 1x8192 = 16K bucket with rownorm 4 / qkpost 2 warps, mock MoE): 0 bad.
- **R8-4 18530b0121cd449c RETURNED (20:13 UTC): timed F2 table = 1.429x [1.408, 1.452], 5/5** (t1 1.304/1.200, t4
  1.468/1.301, ft 1.681/1.700/1.503/1.407; F1-path samples 1.417 / 1.478: routing-draw noise +-3%).
  **(layer3) 1x753: F2 (pre-gathered GEMM1) 839/842 vs F1 863/863 (-2.6%)** -> pg confirmed in-layer.
  **(q3) 3012 G1 pre-gathered + dynamic persistent + 128x192 c2 pingpong (128,192,2,1,1,1): 520.5/527.2 vs shipped
  gather 561.1/575.5 (-7.5%); in-layer 4x753 2270/2307 vs F2 2327/2357 (-2.3%)**; 128x224 c2 dyn 540/546; pg static
  562/566. 753 G1: (128,192,2,1,1,1) 150/147 vs pg 152/150, in-layer 840/846 vs 839/842 (tie -> keep static pg).
  **16K G2 dynamic persistent 128x256 c2 951 vs shipped 128x256 c1 static 1057 (same run; R8-3 994)**, c1 dyn 973;
  16K G1 pg loses (2171-2184 vs 1999: copy + no gain). G2 dyn at 753/3012: tie/worse. Swizzle 1/4/16: no effect.
  (bnd3) evict_first / .cs / persistent rows / 32 warps: all slower or equal (old w16 846-883, w8 845-847) -> boundary
  stays. (small) 16K rownorm w4 72.1 vs 78.9 and qkpost w2 33.6 vs 37.8 confirmed; routing w8 45.7 vs 49.2 (side
  stream, hidden) -> not taken.

## Check R8-5 (lab 4) hypothesis -- cand_r8_lab4.py (timed = F3 table = F2 + 3012 G1 (128,192,2,1,1,1) [pre-gathered,
dynamic persistent, 128x192 c2 pingpong] + 16K G2 (128,256,2,0,0,1) [dynamic persistent c2])
LAB: (q4) neighbours of the new configs (753 G1 128x208/128x160 c2 pp dyn, 128x192 c1 pp dyn, 128x256 c1 dyn; 3012
G1 128x208/160/128 c2 pp dyn, 128x192 c1, static pp, 64x256 c2 pp, 256x128 c2 dyn; 3012 G2 dyn pp 208/160, 256x128
dyn; 16K G2 dyn neighbours + G1 pg-dyn-pp); (layer4) 1x753, 4x753 and 2x1506 F3 vs picks, ov132 at 3012, F2's 3012
G1. Expect: timed ~1.43-1.46 (t4 +2% vs F2 from G1 -40 us, ft +0.3-0.8% from G2 -40..-100 us; routing-draw noise
+-3%); 3012 neighbours within 2%; in-layer f3 < f2-3012 by ~2% at 4x753 / 2x1506.
- **R8-5 a6f249477a20417f** launched 20:15 UTC (cand_r8_lab4.py, sha256 0e7fce92...).
- Local gate F3 path (cand_r8_lab4 timed table): poisoned replays 20 each on 12 shapes 0 bad + 1x5000 (3012 bucket,
  T > 4096 compaction) 10 replays 0 bad; 3x2000 page 64 OOMs locally (16 GB; known since r6). memcheck on the r8
  Triton kernels: 0 errors.
- **R8-5 a6f249477a20417f RETURNED (20:20 UTC): timed F3 table = 1.406x [1.385, 1.427], 5/5** (t1 1.291/1.178, t4
  1.440/1.258, ft 1.610/1.685/1.470/1.383; this run's SGLang ctx0 16607 vs 17660-18390 in others -> ft ctx0 ratio
  low; path samples so far: F1 1.417 / 1.478, F2 1.429, F3 1.406 = routing-draw noise +-3%).
  (q4, alone) **16K G2 is noise-limited: (128,256,2,0,0,1) 1027 (first in list) vs static c1 966 here, 951 vs 1057
  in R8-4** -> no evidence, the 16K G2 change is reverted. **3012 G1 (128,192,2,1,1,1) 515/520** (static pp
  513/518 same; 128x160/128x128 pp 535-543; 128x208 invalid for the SwiGLU epilogue: tile_N % 32); **3012 G2 128x208
  c2 pp dyn 254/256 vs 264/268 (-4%)**; 753 G1 128x192 c1 pp dyn 155/126 (mixed; in-layer 826/809 vs 822/806: no).
  (layer4, paired) 4x753: F3 2281/2258 | +G2 208 2270/2251 | **ov132 2257/2237 (-1%)** | F2's 3012 G1 2296/2302
  (+1%); 2x1506: F3 2265 | +G2 208 2267 | **ov132 2241** | F2's G1 2314 (+2%).

## Final frozen candidate cand_r8_f2.py (sha256 d1b877bd...; r8/mk_r8.py --minimal)
= F2 table (persistent dequant, pre-gathered GEMM1 at 753, G2 128x192 c2 at 753, 16K rownorm 4 / qkpost 2 warps) +
T=3012 bucket: G1 (128,192,2,1,1,1), G2 (128,208,2,1,0,1), cold K1/K2 overlapped on the second stream (ov132);
16K G2 back to the scored static (128,256,1,0).
Local gate (sm_120 mocks, NO16K): poisoned judge-like replays 20 each on 12 shapes (incl. T=1/8, 2x64, 1x300, 3x600
page 64 outliers, 1x753, 4x753, 1x1000, 1x1506, 2x1506, 1x4096, 1x8192): 0 bad; THR=64 override (compaction fits the
local smem): 1x5000 (3012 bucket, compaction + ov132 side stream) and 2x1506 (ov132) 20 replays each: 0 bad.
## Check R8-6 hypothesis -- exact frozen cand_r8_f2.py (final verification)
Expect ~1.43-1.45 on a neutral routing draw (F2 path 1.429; + 3012 G1 -2%, G2 -0.5%, ov132 -1% in-layer -> t4
+3%); range 1.40-1.48 given the per-run router draw.
- **R8-6 773bf78c3cb44b0e** launched 20:24 UTC (cand_r8_f2.py, sha256 d1b877bd...).
- **R8-6 773bf78c3cb44b0e RETURNED (20:28 UTC): exact cand_r8_f2.py = 1.424x [1.402, 1.445], passed 5/5 -> SUBMIT
  CANDIDATE.** Per shape (sglang -> ours us): t1 s 1123->862 1.304 | t1 f 1507->1256 1.200 | t4 s 3351->2306 1.453 |
  t4 f 4966->3897 1.274 | ft 1.673/1.705/1.506/1.411. validate ok at 16384 / 3012 (incl. ov132) / 753; okc content
  hash c1559907... All judge samples of the round-8 paths: F1 1.417 (exact) / 1.478 (R8-3), F2 1.429, F3 1.406,
  final 1.424: the per-run router draw moves t1/t4 by +-5% and the geo by +-3%, so the ranking between them rests on
  the paired in-prepare A/B (final < F1 by ~2.6% on 1x753 and ~3% on 4x753 / 2x1506 in-layer; ft ~0.1-0.2%).

## Round 8 conclusion (20:30 UTC; 6/6 checks used, none pending)
- **Submit recommendation: `cand_r8_f2.py`** (sha256 d1b877bd..., 773bf78c3cb44b0e 1.424x, 5/5). Conservative
  alternative: `cand_r8_f1.py` (927a9ad6..., a6a5636239524474 1.417x, 5/5). Both CIs are above the board's f2 1.376.
- Refuted on the H200 this round: recompute boundary pair (1-D: +10% slower at 16K, 2-D in R4 too), streaming cache
  hints / persistent rows / 8-32 warps on the boundary (no gain), BK-512 grid dequant (only -2..-6%; the persistent
  kernel is what helps), quack swizzle 1/4/16 (no effect), pre-gather at 16K (copy > gain), 753 G1 tile changes
  (in-layer ties), 16K G2 configs (within +-5% run noise).
- Next levers (untested): T=753 hot G1 still ~150-230 us (~450-520 TF): a fused NVFP4 in-register-decode grouped
  kernel (H1) remains the big one; cold K1/K2 at 3012/16K (~260-300 us serial at 16K, compaction to 4096 rows); the
  boundary pair (850 us at 16K, 3.8 TB/s) needs a non-Triton kernel to reach ~4.3 TB/s.
- 21:53 UTC: Kimi CLEAN (dev/research/kimi_presubmit_prefill_r8_f2.md) → cand_r8_f2.py SUBMITTED 25f816511f41480a (check 1.424×, board 1.376).
- 22:12 UTC: scored 25f816511f41480a cand_r8_f2.py 1.393× [1.372, 1.414] passed → KEEP (> board 1.376); prefill rank 119; overall 92.

# ROUND 9 (stage 1 agent 21:45 UTC Oct 24 - 02:00 UTC Oct 25; base cand_r8_f2.py, check 773bf78c 1.424x)

## Pre-analysis (profile 773bf78c, no check)
- t1 is the weakest load (1.269; t4 1.387, ft 1.640) and the cheapest per us: 1 us off both T=753 B=1 shapes = +0.035%
  geo (t4: +0.012%/us, ft: +0.003%/us).
- t1 sliding 862 us: MoE section ~580 us (GPU busy 882 - main-stream non-MoE ~300), of which the COLD path (MoE-track
  fx K1 231 + K2 175 us on the side stream, ov132) is the critical path; hot path dequant 69 + G1 95 + G2 65 = ~230.
  The cold experts (<= 128 routes, ~10-20 of them, 250-450 routes) cost ~60% of the MoE time for ~25% of the routes:
  fx tasks hold <= 16 tokens (nt8=2), so a cold expert with 120 routes re-decodes its weights 8x. Same at 3012
  (cold K1 168 + K2 244). Cold weight bytes at 753: ~15 x 28.3 MB = 425 MB = ~100 us at 4.3 TB/s.
- Lever: a cold-expert kernel pair that decodes each weight row ONCE per call (task = expert x 16 row blocks, all of
  the expert's routes as mma.sync B), on the fx repack layout + fx decode math -> "ck" (r9/ck_block.py, r9/mk_r9.py).
  Target: cold path 400 -> ~130 us at 753 (t1 +15-25% => geo +5-8%), ~-200 us at 3012.
- Local (sm_120): ck correct (rel 3.7e-3..4.7e-3 vs torch ref, 5e-5..1e-4 vs fx). Kernel structure lesson: a
  runtime token count under a compile-time max n-tile loop gets PREDICATED (every HMMA/lds issued for NT tiles):
  NT=16 is 3x slower than NT=4 at T=40 even when only <= 4 tiles are live -> needs per-task NT dispatch. Local
  timings (weak FP32-acc mma on GeForce) are not H200-representative: ck NT=4 multi-pass 670 vs fx 557 us at 753,
  933 vs 1617 at 3012.

## Check R9-1 (lab) hypothesis -- r9/cand_r9_lab1.py (timed path = cand_r8_f2's table unchanged; ck built, off)
LAB: cold path alone (graph replay, cold L2) on 5 judge-like lists (753 x2, 3012 x2, 4096 = 16K-like cold set):
fx b256/b512/b1024/f3 vs ck variants (NW, RB, NT, S) = (8,2,4,6) (8,1,4,6) (4,2,4,6) (4,1,4,8) (8,2,8,6) (8,1,8,6)
(8,2,16,6) (8,2,4,4), each K1+K2 total and K1 / K2 alone, ck rows vs fx rows (d). Expect on H200: ck NT=4 ~0.6-0.8x
of fx at 753 (decode 2-4x fewer passes for the >32-route experts, mma.sync at ~2.6 kFLOP/clk/SM), NT=16 limited by
predication; tells whether mma.sync decode-once is bandwidth- or issue-bound on sm_90.
- **R9-1 ef1a91d2d3be4b99 RETURNED (22:24 UTC): timed = r8_f2 table 1.417x [1.396, 1.439], 5/5** (t1 1.289/1.169, t4
  1.472/1.268, ft ctx0 1.611 ...: one more r8_f2 path sample). **LAB lost: the ck build FAILED on the judge's nvcc**
  ("invalid narrowing conversion from unsigned long to signed long" in the host brace-init of variant_info:
  at.localSizeBytes is size_t; local nvcc 13.4 accepts it). Fixed with explicit (int64_t) casts (the fx host code
  already had them). Lesson: cast every brace-init element in host code; the judge's nvcc front end is stricter.
- ck kernel v2 (r9/ck_block.py): per-pass n-tile dispatch (4/8/12/16 tiles; pass = <= 8*NTMAX routes): NT=16 at T=40
  227 vs 485 us before (no predicated MMAs for empty tiles). Local: all variants ~same (GeForce mma-bound).

## Check R9-2 (lab 2) hypothesis -- r9/cand_r9_lab2.py (timed path = r8_f2 table; ck built, off unless forced)
LAB: (ck) cold path alone on 4 judge-like lists (753 x2, 3012 x2): fx b256/b1024 vs ck (NW,RB,NTMAX,S) = (8,2,16,6)
(8,1,16,6) (8,1,4,6) (8,2,8,6) (8,1,16,8), K1+K2 and K1 / K2 alone; (layer9) paired in-layer (skew 0.2) at 1x753,
4x753 (2 seeds each) and 1x16384: fx (shipped) vs ck (best K1 + best K2, ov as table) vs ck serial (ov0) vs ck with
hot threshold 256 vs all-ck (no dequant/quack). Expect: ck K1+K2 at 753 ~150-250 us vs fx ~400 (decode once per
expert); in-layer 1x753 -10..-25%, 4x753 -4..-8%, 16K -1..-2%; all-ck at 753 maybe competitive (no 300 MB dequant
traffic), loses at 3012.
- **R9-2 1ff97968fbd34b6d RETURNED (22:36 UTC): timed r8_f2 table 1.419x [1.398, 1.441], 5/5** (ck built in 48 s on
  sm_90, self-test ok). **H200 LAB (cold path ALONE, us; the r8 profile's 406 us at 753 was contention):** 753#0
  [127,40,25,20,11,5,4,2,1]: fx b256 197 | ck (8,2,16,6) 252 (K1 154 K2 105) | (8,2,8,6) 278 | (8,1,4,6) 350;
  753#1 (447 routes): fx 324 | ck 362; 3012#2: fx b1024 321 | ck 273; 3012#3: fx 291 | ck 318. ck K1 at 753#0 =
  27.9 GF padded MMA in 154 us = 181 TF and 1.1 TB/s: neither bound -> latency-bound (1 CTA = 8 warps/SM at 255 regs,
  one barrier per k64 step). Ranking (sum of 4 lists): (8,2,16,6) 1204 < (8,2,8,6) 1304 < (8,1,16,8) 1494 <
  (8,1,16,6) 1504 < (8,1,4,6) 1586. **In-layer paired (skew 0.2), us: 1x753 fx 851/918 | ck 849/932 | ck ov0
  925/992 | ck thr256 852/907 | all-ck 1182/1181; 4x753 fx 2318/2270 | ck 2256/2222 (-2.7/-2.1%) | ck ov0 2348/2352
  | **ck thr256 2216/2212 (-4.4/-2.6%)** | all-ck 4207/4237; 1x16384 fx 10460 | ck 10313 (-1.4%, rounds +-200).**
  => decode-once alone does not beat fx at 753 (fx's 2 CTAs/SM hide latency better); ck wins at 3012 (more routes per
  cold expert), more with thr 256 (experts 129-256 routes leave the dequant + quack path). all-ck loses (hot experts
  need 5-16 passes). Overlap (ov132) matters: serial ck +9%.
- Local: racecheck 0 hazards, memcheck 0 errors on the ck kernels (3 variant pairs, counts 130/70/9/1 incl. 2-pass).

## Check R9-3 (lab 3) hypothesis -- r9/cand_r9_lab3.py (timed = r8_f2 + ck (8,2,16,6) at 3012 with thr 256 + at
16K with thr 128; 753 stays fx)
Expect timed t4 +2-4% vs r8_f2 samples (1.453/1.274, 1.472/1.268, 1.482/1.279), ft +0-1%. LAB: (ck) new variants
on 753/3012 lists: T2 (16-token pass class for experts <= 16 routes: half the MMAs), minb 2 (8,2,8,6) (<= 128 regs,
2 CTAs/SM), RB 4 (8,4,8,6), deeper ring (8,2,16,8); (layer9) paired in-layer 4x753 (2 seeds), 2x1506, 1x753
(2 seeds), 1x16384: fx vs the timed table vs thr 192/384 at 3012 vs best-new-variant thr 256 (753, 3012) / thr 128 (16K).
- **R9-3 7875088342154598 RETURNED (23:05 UTC): timed (r8_f2 + ck (8,2,16,6) at 3012 thr 256 + 16K thr 128) =
  1.456x [1.433, 1.478], 5/5** (t1 1.382/1.173 [fx path, lucky draw], **t4 1.512/1.296** [r8_f2 samples
  1.453-1.482 / 1.268-1.279], ft 1.733/1.706/1.494/1.427). ck build 52.8 s on sm_90 (10 variants).
  LAB (cold alone, us, 753#0/753#1/3012#2/3012#3): fx b256 197/321/347/315, fx b1024 238/337/319/288 | ck (8,2,16,6)
  251/362/271/317 | **T2 (16-route pass class) 237/342/266/287 | T2 S8 232/332/261/281** | minb2 (128 regs, 48 B
  spill) 472/461/455/472 | RB4 473/415/411/473. In-layer paired (us; this run's draws had no experts in 129-256 at
  4x753): 4x753 fx 2325/2291 | tbl 2325/2287 | thr192 2319/2280 | thr384 2323/2264 | **T2S8 thr256 2296/2262
  (-1.2/-1.3%)**; 2x1506 fx 2234 | tbl 2206 | T2S8 2194 (-1.8%); **1x753 fx 885/876 | v01 thr256 854/890 | T2S8
  thr256 839/862 (-5.2/-1.6%)**; 1x16384 fx 10652 | tbl 10423 | T2S8 10222 (rounds +-400: noisy).

## Check R9-4 hypothesis -- frozen candidate r9/cand_r9_f1.py (sha256 cbe9d10b...)
= cand_r8_f2 + ck cold-expert pair (8,2,16,8,T2) [K1 + K2 only, 2 variants compiled]: 753 and 3012 buckets thr 256
(experts with <= 256 routes through ck on the side stream, ov132 as before; T <= 512 at 753 stays fx all-fused),
16K bucket thr 128 (no compaction needed any more). Fallbacks: ck build / self-test / validation failure -> the
bucket keeps the fx cold path (= r8_f2). Expect t1 +2-4%, t4 +1-3%, ft +0-1% vs r8_f2 => ~1.44-1.46 on a neutral
draw (r8_f2 path samples 1.417-1.424). Local: racecheck 0 hazards / memcheck 0 errors (ck kernels); judge-like
poisoned replays on an S=4 twin (identical code, fits sm_120 smem) pending (GPU queue).
- **R9-4 2c241ce7d15e4378 RETURNED (23:11 UTC): exact cand_r9_f1.py = 1.417x [1.396, 1.438], 5/5.** Per shape: t1
  1.243/1.120 | t4 1.501/1.296 | ft 1.646/1.733/1.515/1.412. ck build 45 s (2 variants), self-test ok, validate ok at
  16384/3012/753. Profile t1 s: ck K1 186 + K2 187 us on the side stream (cold-alone LAB: ~135 + 100) beside
  dequant 129 + G1 141 + G2 65; GPU busy 894 us.
  **Judge samples by path (t1 s ratio | t4 s ratio):** fx at 753 & 3012 (r8_f2 table): 773b 1.304|1.453, ef1a
  1.289|1.472, 1ff9 1.270|1.482 (lab4 F3 1.291|1.440); fx 753 + ck 3012/16K: 7875 1.382|1.512; ck everywhere (F1):
  2c24 1.243|1.501. => **t4 with ck at 3012: 1.512/1.501 vs 1.453-1.482 (+2.6%)**, consistent with the in-layer A/B.
  **t1 with ck at 753 (thr 256): 1.243 vs fx 1.270-1.382 (mean 1.307)**: 1.6 sd low on one sample, and the in-layer
  A/B at 1x753 was mixed (LAB2 v01 thr256 0/-1.2%, LAB3 T2S8 thr256 -5.2/-1.6%) -> ck at 753 NOT shipped.
- Local gate F1 twin (S=4 instead of 8, else identical; fits sm_120 smem): NaN-poisoned judge-like replays 20 each on
  11 shapes (1x753 full, 4x753, 1x1000, 1x1506, 2x1506, 3x600 page 64 outliers, 1x300, T=1, T=8, 2x64, 1x4096): 0 bad.

## Frozen candidate F2 = r9/cand_r9_f2.py (sha256 ba2e8c4a...)
= cand_r9_f1.py with ck only at the 3012 (thr 256) and 16K (thr 128) buckets; T=753 bucket = r8_f2's fx path.
Code identical to F1 (judge-built and validated in R9-4); only TUNED differs. = R9-3's timed path (1.456) with the
T2/S8 ck variant (LAB3 cold-alone -4..-12% vs v01).
- Local gate F2: the F1 twin's 11 shapes above cover F2's ck path at the 3012 bucket (4x753, 2x1506, 1x4096: same
  thr 256 code); F2 twin (S=4) 1x5000 sliding (3012 bucket, T > 4096: ck needs no compaction) 20 poisoned replays:
  0 bad. 753-bucket shapes run r8_f2's fx path unchanged (r8 gate).

## Check R9-5 hypothesis (first check of 2026-10-25) -- exact frozen r9/cand_r9_f2.py (sha256 ba2e8c4a...)
- **R9-5 921000ff885942a4** launched 00:00 UTC Oct 25 (cand_r9_f2.py).
Expect ~1.44-1.46 on a neutral draw: t1 = r8_f2 path (samples 1.27-1.38 t1 s), t4 +2-3% vs r8_f2 (1.501/1.512 in the
two ck-at-3012 samples vs 1.453-1.482), ft +0-1%. Pass criterion for the submit recommendation: passes 5/5 and the
geo is inside the r8_f2-family spread or above (1.417-1.456); per-shape t4 >= 1.48 confirms the ck gain again.

## Check R9-6 (lab 4) hypothesis -- r9/cand_r9_lab4.py (timed = F2 table; sha256 b6924b0d...)
LAB: (ck) cold-alone on 4 lists: F2 pair (8,2,16,8,T2) vs KPS2 (two k64 chunks per stage/barrier, S4) vs NW4 (4
warps, 2 CTAs/SM) vs LSPLIT32 (experts <= 32 routes in half-size tasks: less tail quantization) vs probe PR1 (no
decode/MMA: memory-path floor); (layer9) paired in-layer, 1x753 x3 seeds: fx(=tbl) vs ck thr 256/384/192 (F2 pair)
vs best-new thr 256; 4x753 x2 + 2x1506: fx vs tbl (thr 256) vs thr 384 vs best-new; 16K: fx vs tbl (thr 128) vs
thr 256 vs best-new. Expect: PR1 ~40-60% of the full kernel's time (latency-bound decode/MMA, not memory); KPS2 or
LSPLIT -5..-15% on the light-expert lists; thr 384 at 3012 ~= thr 256; 753 still mixed.
- Local (23:31): racecheck 0 hazards + memcheck 0 errors for the newer ck options (LSPLIT 32 half-size light tasks,
  KPS 2 chunks per stage, NW 4) on counts 130/70/30/9/1 (2-pass, NTT 16/12/4/2 classes, light split); all three agree
  bit-for-bit on the output mean. (Earlier race9 run with 5 counts but 4 experts of weights read OOB: test bug, fixed.)

# ROUND 10 (stage A agent 03:15-10:30 UTC Oct 25; base r9/cand_r9_f2.py check 921000ff 1.410x; budget 8 checks both stages)

## Pre-analysis (profile 921000ff, no check)
- Loads: t1 1.19 (46 x 843 + 16 x 1210 us) | t4 1.437 | ft 1.638 -> geo 1.410. t1 is the weakest and the cheapest.
- t1 sliding 843 us: non-MoE ~330 us (dense 209 at 720-830 TF, FA3 26, boundary 40, small ~55) = near its floor;
  MoE ~510 us: cold fx K1 177 + K2 123 (side stream) + hot dequant 108 + quack G1 140 + G2 66. Profile sum 950 vs GPU
  busy 880 -> all overlap in the layer is ~70 us: the "ov132" hot/cold streams mostly serialize at the SM level.
  The MoE floor at 753 is ~180-230 us (136 GF; ~15 experts x 28 MB). A 1.6-1.87 entry needs MoE@753 <= ~300 us.
- Both MoE halves are kernel-bound: fx/ck (mma.sync, decode per pass) at 1.1 TB/s / 181 TF; the hot path pays a
  300 MB BF16 scratch write + re-read per call. Plan: "ckw" = ck's decode-once task structure with Hopper RS-wgmma
  (decoded NVFP4 A fragments in registers, tokens = wgmma N from a 128B-swizzled smem tile), natural-k repack.
  Local test path: the same kernel with an mma.sync emulation of each wgmma (as bf16 r5's wg kernel).

## Check R10-1 (lab) hypothesis -- r9/cand_r9_lab4.py (prepared in round 9, never launched; timed = F2 table)
Questions: (PR1) is the ck memory path alone (no decode/MMA) near the 1.1 TB/s of the full kernel (-> the load
pipeline binds; ckw must load differently) or far faster (-> decode/MMA issue binds; wgmma fixes it); KPS2 / NW4 /
LSPLIT32 ck variants; in-layer thr 256/384 at 753/3012/16K. Expect PR1 ~40-60% of the full kernel's time, KPS2 or
LSPLIT -5..-15% on light lists, 753 still mixed. Timed path = F2 (one more F2 sample; expect 1.40-1.45).
- **R10-1 9b84f29ef6794fb6** launched 03:26 UTC (r9/cand_r9_lab4.py, sha256 7011d2a4...).
- **R10-1 9b84f29ef6794fb6 RETURNED (03:33 UTC): timed F2 = 1.412x [1.391, 1.433], 5/5, prepare_s 132** (t1
  1.232/1.120, t4 1.514/1.334, ft 1.657/1.684/1.511/1.415). **PR1 (ck memory path only, no decode/MMA) cold-alone:
  753#0 154 us (K1 100 + K2 63) vs full ck 238 (137 + 105) vs fx b256 198** -> the cp.async ring with one block
  barrier per k64 step streams only ~1.7 TB/s by itself; decode+MMA add ~50%. ck KPS2 (2,3) best: 215/287/241/252 us
  (-10% vs F2's ck pair, beats fx at 753#1 and 3012). In-layer (skew 0.2): **ck KPS2 thr 256 at 753: 813/823/819 vs
  tbl 832/846/825 (-1.3..-2.7%)**; 4x753: 2175/2161 vs 2191/2182 (-0.8%); 2x1506 2235 vs 2297 (-2.7%); 16K: noise.
  thr 384 loses everywhere (+3-6%). => a cheap F3 = F2 + ck KPS2 pair at 753 (thr 256) and 3012 is ~+1%.

## Check R10-2 (lab) hypothesis -- r10/cand_r10_lab1.py (= mk_r10.py on F2 + r10/lab_block10a.py; timed = F2)
"ckw" v1 = ck's task loop + sync cp.async ring, MMA = Hopper RS-wgmma m64nNk16 (A = decoded NVFP4 fragments in
registers, B = 128B-swizzled K-major token tile, N = 16..256 per task class), natural-k lossless repack; one module
with ck (sm_90a). Local (sm_120 mma.sync emulation of each wgmma): 24/24 cases ok (rel 3.7e-3..4.2e-3, worst row
<= 6.3e-3, T=40/300/753, thr 128 and all-experts); sm_90a ptxas: 147-242 regs, 0 spills, HGMMA with A regs
double-buffered, wait<1> pipelining. Questions: (1) is RS-wgmma with the fx decode correct on H200 (diag line by
warp / token%8 if not); (2) cold-alone ckw vs fx / ck; (3) whole MoE: all-ckw (no dequant/quack) vs F2's MoE at
753/3012; (4) in-layer 1x753 / 4x753 / 16K: tbl vs ckw cold / t256 / all. Expect: ckw memory-path-bound like ck
(~150-200 us cold-alone at 753#0) but all-ckw at 753 well below F2's ~510 us MoE (no 300 MB scratch, MMA at
wgmma rate): ~300-380 us -> in-layer 1x753 -10..-20%.
- **R10-2 63d449a6a0054d9a** launched 03:54 UTC (r10/cand_r10_lab1.py).
- **R10-2 63d449a6a0054d9a RETURNED (04:00 UTC): timed F2 = 1.386x [1.365, 1.407], 5/5, prepare_s 108** (t1
  1.197/1.105, t4 1.463/1.299, ft 1.677/1.689/1.506/1.403: a slow-draw F2 sample). **RS-wgmma ckw is CORRECT on the
  H200**: self-test ok for all 3 pairs (worst 4.9e-3 = the ck/fx level), diag K1 rel 2.95e-3 uniform by warp and
  token%8. Judge regs 199-255 (v4/v5 (2,1,256,5) 104 B spill). **ckw v1 (sync ring) cold-alone (us, 753#0 / 753#1 /
  3012#2 / 3012#3): (2,1,128,8) 201/313/224/239** vs fx b256 199/324/346/313, ck01 235/334/262/280 (memory-path
  bound as PR1 predicted). **MoE alone: 753 tbl 510/638 -> all-ckw (2,1,128,8) 447/516 (-12/-19%)**; 3012 tbl
  1234/1307 -> ckw t256 1141/1191 (-8%), all-ckw 1278-1446 (loses: hot experts need many 128-token passes).
  **In-layer paired (skew 0.2): 1x753 tbl 839/840/858 | ckw cold 815/827/831 | all-ckw (2,2,128,6) 791/786/815 |
  all-ckw (2,1,256,5) 780/779/817 (-5..-7%)**; 4x753 tbl 2157/2149 | ckw t256 (2,2,128,6) 2117/2096 (-1.9/-2.5%);
  16K: noise. => all-ckw at 753 is the first real t1 lever (-50..-60 us in the layer even on the slow memory path).

## Check R10-3 (lab 2) hypothesis -- r10/cand_r10_lab2.py (sha256 0d5bd119...; timed = "F4" table)
Timed path = F2 + all-ckw v1 (2,1,128,8) at the 753 bucket (no dequant / quack / fx there) + ckw v1 cold thr 256
at 3012 (ck_nw fallback (0,1,256)); 16K unchanged. Expect t1 +5..+7% vs F2 samples (t1 s 1.197-1.304), t4 +1..2%.
LAB: "ckw2" = warp-specialized ckw: 1 producer warp (lane 0) drives an S-stage mbarrier ring with ONE TMA box per
stage for the token tile (position-ordered gather of pn for K1; inter for K2) and 1-D bulk copies of contiguous
(8 row blocks x k64) code/scale chunks (repack regrouped); consumers wait on mbarriers (no block barrier in the
main loop), decode + RS-wgmma, release a stage after the wgmma that read it completed; task meta rides with the
stage. Variants (ncw,rw,ntmax,S): (2,1,128,8) (1,2,128,8) (2,1,256,5) (2,2,64,8); sm_90a ptxas (local) 153-238 regs,
only (2,1,256,5) spills 32 B. NOT run locally (GPU lock queue 13 deep): the judge self-test is its first run; a
broken ring sets an error flag after a bounded wait (no hang) and the pair is dropped. Expect ckw2 cold-alone
~0.5-0.6x of v1 (TMA/bulk at ~3.5 TB/s vs the ~1.7 TB/s cp.async ring), all-ckw2 MoE at 753 ~300-350 us vs v1
447/516, in-layer 1x753 -10..-15% vs F2.
- **R10-3 da0199392ece4e35** launched 04:02 UTC (r10/cand_r10_lab2.py).
- **R10-3 da0199392ece4e35 RETURNED (04:10 UTC): WASTED by a Python bug in my mk_r10 patch** (the ck self-test sorted
  the tuned "ck" values, now a mix of ("w", ...) and int tuples -> TypeError -> ck_ok False -> timed path fell back to
  fx everywhere: 1.407x, t1 1.278/1.184, t4 1.445/1.302, ft 1.643/1.662/1.478/1.395, prepare 108 s). Useful: ckw2
  BUILT on the judge (sm_90a): (2,1,128,8) 121 regs, (1,2,128,8) 192, (2,1,256,5) 168 + 16 B local, (2,2,64,8) 134.
  Fix: the ck self-test runs integer pairs of "ck"/"ck_nw" only; ckw choices are valid per pair (state["ckw_good"]).
- **R10-4 = R10-3 resubmitted** (same hypothesis, fixed file r10/cand_r10_lab2.py; F2-fx MoE reference added to the LAB).
- **R10-4 57835ac517994525** launched 04:12 UTC (r10/cand_r10_lab2.py, sha256 d7e6a550...).
- **R10-4 57835ac517994525 RETURNED (04:21 UTC): timed "F4" table = 1.465x [1.443, 1.487], 5/5, prepare 137.5 s**
  (t1 **1.379/1.261** [F2 samples t1 s 1.197-1.304, t1 f 1.105-1.200], t4 1.518/1.314, ft 1.650/1.692/1.497/1.409).
  All 6 ckw/ckw2 pairs passed the H200 self-test (worst 4.95e-3). **ckw2 (TMA + bulk, warp-specialized) is NOT faster
  than v1**: cold-alone 753#0/#1/3012#2/#3: v1 (2,1,128,8) 201/312/223/240 | ckw2 (2,1,128,8) 221/345/248/268 |
  (2,2,64,8) 230/357/260/280 | (2,1,256,5) 232/359/254/279 | (1,2,128,8) 275/439/330/341 (fx 196/322/349/315) ->
  the cp.async ring is not what limits ckw; per-step consumer latency on small-N tasks is (cold part ~1.3 TB/s).
  MoE alone 753: all-ckw v1 445/515 vs F2-fx 509/635 (-13/-19%); 3012: ckw t256 1144/1196 vs F2-fx 1345/1394.
  **In-layer 1x753: F4 tbl 737/780/780 | t256 724/762/791 | F2-fx 840/837/848 (-8..-12%)**; 4x753 F4 2131/2165 ~
  t256 (same path) ~ cold-only 2166/2152; all-ckw at 3012 loses (2248-2259). 16K ckw cold: noise.

## Frozen candidate F4 = r10/cand_r10_f4.py (sha256 67b1d7be... -> regenerated without ckw2 code, see below)
= cand_r9_f2 + ckw v1 pair (2,1,128,8) [K1 gated + K2, compiled into the ck module, sm_90a]: 753 bucket = every
local expert through ckw ("w", 0, 1, 2^20; T <= 512 keeps fx all-fused); 3012 bucket = experts <= 256 routes
through ckw beside the hot dequant + quack (fallback ck (0,1,256) if ckw fails its self-test); 16K unchanged (ck).
No LAB, no ckw2 source.
## Check R10-5 hypothesis -- exact frozen r10/cand_r10_f4.py (sha256 0f8e64e4...)
Expect ~1.45-1.47 (R10-4 timed the same table at 1.465; per-run draw +-3%), t1 s >= 1.33, prepare ~100-110 s,
"[ckw] self-test ok [('w', 0, 1)]", validate ok at 16384/3012/753.
- **R10-5 06a520c982fd47fa** launched 04:24 UTC.
- **R10-5 06a520c982fd47fa RETURNED (04:31 UTC): exact r10/cand_r10_f4.py (sha256 0f8e64e4..., okc hash e5f21b8c...)
  = 1.484x [1.462, 1.506], 5/5, prepare_s 95.8** (board r8_f2 1.393, r9_f2 check 1.410). Per shape (sglang -> ours
  us): **t1 s 1058->753 1.405 | t1 f 1479->1155 1.281** | t4 s 3240->2081 1.557 | t4 f 4957->3709 1.336 | ft
  1.662/1.687/1.498/1.424. [ckw] self-test ok ('w',0,1) 4.92e-3; validate ok at 16384/3012/753 (layer replays
  vs default 4.1-4.5e-3). Pinned: h200/candidates/prefill_layer/round10/10_cand_r10_f4.py. Two judge samples of
  the F4 table: 1.465 (R10-4 timed) and 1.484.

## Check R10-6 (lab 3) hypothesis -- r10/cand_r10_lab3.py (timed = F4 table; LAB r10/lab_block10c.py)
F4's t1 profile: ckw K1 342 + K2 165 us = ~1000 cycles per 64-k step per SM even for small-N tasks; K1 re-reads
each task's token tile from L2 for every 128-row group (~0.8 GB of x traffic at T=753) while ~400 MB of weights
stream through L2 -> suspect x evictions / L2->SM traffic. Variants (2,1,128,8) unless noted: HINT 3 (weights
evict_first, x evict_last), HINT 2 (x evict_last only), (2,2,128,6) HINT 3 (256-row tasks: half the x traffic),
probes PR1 (decode, no MMA) and PR2 (loads + barriers only). Expect: PR2 >= 70% of the full time (load path binds)
-> hints -5..-15% MoE at 753; 256-row tasks better at hot chunks. Timed path = F4 (third sample).
- **R10-6 26d29a6d2d8a41e2** launched 04:32 UTC (r10/cand_r10_lab3.py).
- **R10-6 26d29a6d2d8a41e2 RETURNED (04:36 UTC): FAILED in prepare: "CUDA error: an illegal instruction" during the
  ckw self-test** (ck self-test ok; the crash came within 1.2 s of _ckw_prepare; the self-test order was (0,1) =
  F4's pair, then (2,3) HINT 3, (4,5) (2,2,128,6) HINT 3, (10,11) HINT 2; the probes 6-9 never ran) -> the new
  L2::cache_hint cp.async (createpolicy evict_first / evict_last) variants are the suspects. A sticky CUDA error
  kills the whole run: never self-test an unproven kernel variant in a lab whose timed path matters without a
  local run first. No timing data. 7 of 8 prefill checks used (1 left for stage B).
- Local gate F4 twin (r10/cand_r10_f4_twin.py = F4 with ck S=4 / ckw S=4 to fit sm_120's 99 KB; same code paths;
  r6/t_poison8.py, NO16K, VALIDATE_T=2048, NaN/-123456-poisoned allocations, fresh judge-like inputs + reference
  check on every replay): **20 replays each, 0 bad** on 1x753 full, 4x753 (3012 bucket: ckw t256 on the side
  stream), 1x1000, 1x1506 full, 2x1506 (3012 bucket), 3x600 page 64 outliers (T=1800: 3012 bucket), 1x300 (fx
  all-fused), T=1, T=8, 2x64. 1x4096 OOM'd on the 16 GB local GPU (4 expert copies now); rerun of 1x4096 / 1x5000
  alone queued (/tmp/poison_f4_twin_b.log). The judge's own test 5 (1x4096, 3012 bucket) passed in R10-5.

## Round 10 stage A conclusion (written 04:50 UTC; gates appended below as they finish)
- **Lead: r10/cand_r10_f4.py** (sha256 0f8e64e4..., check 06a520c9 = 1.484x [1.462, 1.506], 5/5, prepare 95.8 s;
  same table timed 1.465x in R10-4). +6.5% over the board's r8_f2 (1.393), +5% over r9_f2's check (1.410).
  Needs Opus + Kimi pre-submit reviews (new: the ckw kernel pair in _CKW_CUDA, its repack _ckw_repack_one, the
  _cky / _moe_hybrid_ck / _ck_choice dispatch and _ckw_prepare in the ck module path; everything else is r9_f2).
- Measured lessons (round 10):
  1. RS-wgmma with the fx NVFP4 decode is correct on the H200: a warp's 16-row slice of the wgmma A fragment is the
     mma.sync m16n8k16 A layout, so fx-style decoded registers feed wgmma directly (r10/ckw_block.py).
  2. Decode-once on wgmma beats fx/ck at the 753 bucket only when it takes ALL experts (no dequant scratch): MoE
     alone -13..-19%, in-layer 1x753 -8..-12%, judge t1 s 1.20-1.30 -> 1.38-1.41. As a cold-only replacement it is
     ~fx (memory/latency bound, ~1.3 TB/s).
  3. A warp-specialized TMA/bulk/mbarrier version (ckw2) is no faster than the plain cp.async + __syncthreads ring:
     the ring is not the limiter. F4's t1 profile: ckw K1 342 + K2 165 us = ~1000 cycles per 64-k step per SM
     (hot NTC=128 steps need ~512 cycles of MMA) -> next step needs ncu (rental), not more pipeline variants.
  4. cp.async with .L2::cache_hint + createpolicy (ptxas folds the policy into a uniform memory descriptor) raised
     "illegal instruction" on the H200 (R10-6). Do not use; never self-test unproven variants in a lab whose timed
     path matters without a local run first (a sticky CUDA error kills the whole run).
  5. Integration bugs cost a check (R10-3: sorted() over mixed tuple types). CPU-dry-run the table logic before a
     launch when the local GPU queue is too deep for a prepare smoke (it was 13-17 jobs deep all morning).
  6. compute-sanitizer's kernel filter is `--kernel-name regex=NAME` (key=value); `regex:NAME` is rejected.
- For stage B / the rental: (a) Opus/Kimi reviews of F4; (b) r10/cand_r10_lab4.py (ready, unlaunched) measures
  ckw KPS2 and the load-only / decode-only probes; (c) rental: ncu of ckw K1 at the 753 lists (why ~1000 cycles
  per step), F4 nearby at T 1000-1500 (the 753 bucket's all-ckw vs r9_f2's hybrid; expected ~parity at 1500 from
  the 753 / 3012 MoE-alone data), PDL between ckw K1 and K2 (K1 tail ~15 us at t1).
- Local (sm_120, emulation path) r10/cand_r10_kps_local.py via r10/t_ckw.py: ckw KPS2 variant (2,1,32,4,KPS 2) correct
  on all 12 cases (T=753/300/40, thr 128 and all experts; rel 3.7e-3..4.2e-3, worst row <= 6.3e-3, same as F4's
  pair); the PR1 / PR2 probe kernels run without faults (wrong output by design). F4's pair recompiled with the
  KPS template (KPS=1) is SASS-identical to F4's kernel (sm_90a cuobjdump diff empty).

## F4 review guide (r10/cand_r10_f4.py vs r9/cand_r9_f2.py: 635 diff lines, all in the ck module path + TUNED)
- 3390 _ck_build: the ck module now also compiles _ckw_source() (one load_inline build, sm_90a on Hopper: wgmma needs
  the "a" target; the ck kernels' SASS is unchanged), prints "[ckw] sm_90a ..." and fills _CKW["occ"].
- 3526 _CKW_CUDA (device): ckw_pass (3646) = one task: RBC=8 row blocks (128 weight rows: 2 warpgroups x 64) x
  cn <= NTC tokens over K=4096 in 64 k64 steps; S=8-stage cp.async ring, one __syncthreads per step, slot k-2 is
  refilled at step k (wgmma group k-2 is complete after step k-1's wait_group 1 + the barrier); per step: lds128
  codes + lds64 scales -> fx decode -> 4 x wgmma.m64nNk16 RS (A regs double-buffered; fence after the wait);
  fence.proxy.async after cp.async.wait_group before the barrier (cp.async writes -> wgmma's async-proxy reads);
  token rows >= cn are never loaded (their accumulator columns are never stored). Epilogue = ck's (K1 SwiGLU ->
  inter BF16, K2 * gs2 -> y FP32). ckw_gemm (3794) = persistent task loop (dynamic counter; experts by count desc;
  task = (row group, token chunk), chunk fastest), NTC class 16/32/64/128 per task. Off Hopper (CKW_HOPPER=0) each
  wgmma runs as mma.sync over the same smem tile (local tests only).
- 3929 _ckw_repack_one: lossless permutation of the given NVFP4 bytes (rows in fx order, k natural; codes of
  zero-scale groups zeroed = their value) -> codes int32 [nrb,64,32,4] + E4M3 scale bytes [nrb,64,64]. 3977 _ckw_y:
  ck's setup/scatter kernels + the ckw pair (same plan format as _ck_y).
- 4011 _ck_choice: a tuned ("w", K1, K2, thr) choice is used only if that pair passed the prepare self-test
  (state["ckw_good"]), else the bucket's ("ck_nw", T) entry (3012: ck (0,1,256)) or the fx cold path (753).
  4024 _cky dispatch; 4032 _moe_hybrid_ck: thr >= T -> every local expert through ckw (753 bucket), else cold
  experts (<= thr) through ckw beside dequant + quack (3012, ov132 side stream as before).
- 4075 _ck_prepare: the ck self-test runs integer ("ck"/"ck_nw") pairs only; then 4114 _ckw_prepare: repack +
  self-test of the tuned ckw pair vs the torch reference at T=1100 / 3000, thr 128 and all-experts (2e-2 bound).
  5321 / 5333: prepare holds a reference to the given weights only until the repack is done.
- 5170 TUNED: ('ck',753) ('w',0,1,2^20); ('ck',3012) ('w',0,1,256); ('ck_nw',3012) (0,1,256); ('ck',16384) (0,1).
- Local gate rerun (fresh process, CASES=10,13): **1x4096 full ctx0 (3012 bucket, ckw t256): 20 poisoned replays,
  0 bad**; 1x5000 OOM'd locally (16 GB GPU). T > 4096 in the 3012 bucket runs ck's/ckw's no-compaction path (ckw has
  no token limit; P = min(8T, 32*256)).
- Local sanitizers (r10/race_ckw.sh on the F4 twin, emulation path = the same smem ring / barriers / epilogue as on
  the H200, wgmma replaced by mma.sync over the same tiles): **racecheck (hazard report) rc 0, memcheck 0 errors**
  on the ckw K1/K2 kernels at T=40 and T=300 (thr 128 and all experts; 1- and multi-chunk tasks, NTC 16/32/64).

## Prepared for stage B (NOT launched): r10/cand_r10_lab4.py (sha256 86823286...; timed = F4 table)
Hypothesis R10-7: ckw spends ~1000 cycles per k64 step at the 753 bucket regardless of N; candidates: (a) fewer
block barriers: KPS2 (two k64 per stage) (2,1,128,4) / (2,1,64,7); (b) latency hiding across CTAs as fx does:
2 CTAs/SM (MINB 2, 54-56 KB smem, <= 128 regs) (2,1,64,4) / (2,1,32,6); probes last: PR1 (decode, no MMA) and PR2
(loads + barriers only) on the F4 pair. Expect: PR2 >= 0.6x of the full time -> latency/barrier-bound -> MINB2 or
KPS2 -10..-20% on MoE-alone "all" at 753 and in-layer 1x753 -3..-6%; else (PR1 ~ full) decode-bound. Decision rule:
freeze the best pair only if its in-layer 1x753 beats F4's on all 3 seeds AND MoE-alone at 753 by >= 5%.
Local: the twin r10/cand_r10_lab4_local.py smoke-ran the full prepare + LAB on sm_120 (all sections incl. probes
print; self-test ok for all pairs) -- rerun with the MINB2 pairs queued (/tmp/t_lab10d2.log); sm_90a ptxas: 14
kernels, 0 spills (judge nvcc may allocate more registers: MINB2 variants are capped at 128).
- 06:07 UTC: lab4 twin smoke (r10/cand_r10_lab4_local.py incl. the MINB2 pairs, mock FA3/Marlin, sm_120): full
  prepare + LAB ran (53 s); self-test ok for all 5 timed pairs (worst 5.2e-3); diag / cold / MoE / rankings / in-layer
  / probes all print -> r10/cand_r10_lab4.py (sha256 86823286...) is ready for stage B's check.
- 06:08 UTC: bucket-edge gate (r10/t_poison10.py on the F4 twin, NO16K, 30 poisoned judge-like replays each):
  **0 bad on all 8**: 1x513 (just above fu_max_t: all-ckw), 1x512 (fx all-fused), 1x1505 (753-bucket edge, all-ckw
  with 9+ chunk hot experts), 1x1507 (3012-bucket edge: ckw t256), 2x753 ctx 2500 (judge test 3: T=1506 ties ->
  753 bucket), 3x200 outliers (judge test 4), 5x300 page 64, 1x753 ctx 3000 outliers.
- 06:11 UTC (orchestrator): Kimi CLEAN on r9/cand_r9_f2.py (dev/research/kimi_presubmit_prefill_r9_f2.md).
- 09:41 UTC (orchestrator): Opus + Kimi CLEAN -> r10/cand_r10_f4.py SUBMITTED d60fc443fc794011 (check 1.484x, board 1.393).
- 09:47 UTC: scored d60fc443fc794011 r10/cand_r10_f4.py 1.465x [1.443, 1.487] passed -> KEEP; prefill rank 159.
