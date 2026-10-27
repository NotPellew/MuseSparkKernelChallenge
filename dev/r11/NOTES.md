# bf16_proj r11 NOTES (nearby-shape routing fix; 2026-10-27, work until ~15:00 UTC)

## SCORE FIRST
- Board: dev/r10/cand_r10_d.py scored d3d1b9aaa7cd4073 **1.351x** (check cd6e4644f1784a9f 1.359x). r11 must keep the scored shapes
  byte-identical in behaviour (same graph per scored (layer, m)) and never be slower than SGLang's F.linear elsewhere.
- Result lines are added at the bottom ("Checks") as they arrive.

## Problem (H200 rental 2026-10-27, h200/results/rental_mirror/20261027_083818/logs/bf16.nx.nearby.board*.log)
Paired replica (30 reps, cold L2, graph replay) of the board file vs SGLang's F.linear: m=192 unpooler 0.932, pooler 0.934,
qkv_gate 0.957; o m=96 0.994; edges o m=33 0.951, unpooler m=129 0.960, qkv m=257 0.963, qkv m=129 0.988, o m=257 0.989.

## Root cause (reading cand_r10_d.py kernel_fn + the logs)
- kernel_fn rounds every m UP to M_BUCKETS = (1, 8, 16, 32, 64, 128, 256) and runs that bucket's table entry. The entries of
  the buckets 64/128/256 are NOT F.linear: `cublas_t` (torch.mm on a pre-transposed W^T copy: NN layout, a different cuBLAS
  kernel family: poo64/128/256, qkv64, unp64/128), `addmm` (zero-bias cuBLASLt path: poo64, qkv128), Triton/TMA (o64) and
  three cuBLASLt algorithms frozen at EXACTLY m = 128/256 (their m != mm guard sends every other m to the incumbent). They were
  tuned and A/B'd at the bucket's own m (128, 256 = scored), and are applied to all m up to the bucket edge. SGLang's call
  (F.linear -> mm(x, W^T view), TN layout) re-runs cuBLAS's heuristic per m; the fixed-layout call does not follow it.
  m=192 pooler (cublas_t vs F.linear 0.934, q10-q90 0.897-0.972) is that effect; m=129..255 plain `cublas` entries are the SAME call
  as F.linear (x @ w.T = mm(x, w.T) = F.linear without bias), so their 0.93-0.99 readings are measurement noise, not code:
  identical-call controls in the same logs (m = 257 / 300 > bucket 256 -> `_default_choice` = x @ w.T) read 0.963-1.048 (pooler
  m=257 1.048 with identical code), per-shape std up to 4.5 us at m=192 (unp), q10-q90 0.68-1.36.
- m > 256 already is F.linear's call (default choice), so only m in (1..256) \ {scored} can lose by code.
- Wins to keep: m <= 32 (padded skinny kernels, same cost as at the scored bucket m: nearby readings 1.03-1.54x), the router at
  every m <= 256 (tmap / lsk kernels 2.0-3.8x; m > 256 is SGLang's own two-mm path).

## Design (dev/r11/mk_r11.py -> cand_r11_a.py)
- cand_r11_a.py = cand_r10_d.py byte for byte (md5 f74a4c3d, the scored run) + an appended routing tail (dev/r11/route_tail.py):
  `kernel_fn` -> `_kernel_fn_r10` (the old kernel_fn) when layer == router, m in SCORED_M = (1, 8, 16, 32, 128, 256), or m in
  R11_OURS[layer] (ranges where the tuned route was measured faster); otherwise `F.linear(x, state[layer][:n])` = baseline.py's call
  on the weights as given. Python-level branch only: the scored graphs are unchanged.
- R11_OURS comes from the H200 lab (dev/r11/lab_tail.py, a lab check only): paired in-prepare A/B of the r10_d route vs F.linear at
  every m in 1..64 and 68..256 step 4 (+ the review list 2,3,7,9,15,17,31,33,48,64,96,127,129,192,255,257, 300, 512) for
  pooler/unpooler/qkv_gate/o, NULL controls (F.linear vs a second capture of F.linear) and the router vs SGLang's path.

## Check L1 (lab): dev/r11/cand_r11_lab.py (= cand_r11_a with the default R11_OURS + lab tail, budget 200 s), hypothesis written BEFORE launch
- Hypothesis: (H1) the r10_d route ties F.linear (ratio within the NULL spread, ~+-1.5%) at m in 65..255 for plain-cublas entries
  (qkv/o/unp 129..255, o 65..127) and loses 3-8% where the entry is cublas_t / addmm at a non-exact m (pooler 129..255, pooler/unp/qkv
  65..127), as the rental shows at pooler 192. (H2) m <= 32: ours wins at every m (>= 1.03 net, o/qkv least). (H3) m 33..64: o (TMA)
  and pooler (addmm) win >= 1.04, qkv/unp (cublas_t) tie within +-3%. (H4) router wins >= 1.2x at 2..255.
- Decision rule for R11_OURS (frozen into cand_r11_a): keep (layer, m-range) only where the lab ratio is >= 1.03 at every dense point of
  the range (isolated 1.02 dips allowed only if the NULL spread covers them) and the scored-bucket argument (same padded kernel) holds;
  everything else F.linear. Refutes H1 if ours >= 1.03 at m in 65..255 (then keep that range).
- Accept for the file: prepare under ~200 s total in the lab, 9/9 tests pass, scored score within noise of 1.351 (the routing tail is
  a no-op on scored shapes).

## Checks (hypothesis at launch, result on return)
- **Check L1 (lab): cand_r11_lab.py exact file (md5 47a36f3e, LAB_BUDGET 200 s, 6 rounds x 25 reps)**, job cd106b07778741e2 launched 10:35 UTC
  (1 of 4 checks today). Hypothesis as written above (H1-H4). Read: [lab] header, LABR (ratio x100 per m), LABU (raw ev us), LABN (null
  F.linear vs F.linear: the noise floor), LABROU, [prepare] seconds, 9/9 tests, score (= r10_d routes at the scored shapes, expect ~1.35).
- **Check L1 RESULT cd106b07778741e2 (lab, cand_r11_lab.py): 1.363x [1.342, 1.383]**, 9/9, prepare 86.0 s + lab 35.2 s (all 4 layers x 118 m + router
  in 35 s; the log: dev/r11/checkL1.log, parser dev/r11/parse_lab.py). Ratio = F.linear net / r10_d-route net (ev us - 2.3), >1 = ours faster.
  * Noise floor: F.linear vs a second capture of F.linear, 24 (layer, m) pairs: 0.99-1.01. But ours vs F.linear at m where ours IS the same call
    (plain `cublas` entries, e.g. qkv 129..256, o 65..256, unp 129+) still shows sporadic 0.92-1.04 (qkv 140 0.93, 184 0.92, 300 0.97; unp 240 1.04):
    address / graph-pool placement, not code. So single-m readings of +-4% on identical calls are noise; only runs of consecutive m count.
  * H1 PARTLY REFUTED: pooler cublas_t is faster than F.linear at most m of 65..256 (1.00-1.12: 136 1.12, 152 1.11, 176 1.10, 224 1.08, 256 1.09)
    with isolated losses (76 0.91, 116 0.95, 192 0.94, 160 0.99); unpooler 68..128 cublas_t 1.00-1.06; qkv 68..112 addmm LOSES 0.90-0.98 (116..128
    1.01-1.06); qkv/o/unp 129..300 plain cublas = tie. => above m = 64 the winner flips from m to m (cuBLAS's heuristic picks different kernels), sampled only
    every 4th m, so no range can be proven there: F.linear (except the scored 128 / 256).
  * NEW root cause found: **o m = 33..47 loses 1-11%** (0.89-0.99, mean 0.94) = the bucket-64 TMA Triton kernel on a 64-row tile (10.2-11.4 us vs cuBLAS 10.5);
    o 48..64 wins 1.04-1.08, o 1..32 1.00-1.09. This is the rental's o m=33 0.951.
  * H2 confirmed (m <= 32: qkv 1..16 1.19-1.36; qkv 17..31 tie 0.99-1.02, the qkv32 sk kernel is not faster below m = 32; unpooler 1..32 1.07-1.42;
    pooler 1..32 1.13-1.37; o 1..32 1.00-1.09). H3: m 33..64: pooler (addmm) 1.02-1.14 all 32 m; unpooler 1.01-1.03 (+ m=64 1.10); qkv 1.00-1.04; o as above.
    H4 confirmed: router 2.0-4.4x at 2..255 (m=257: 1.01 = SGLang's own path).
  * Scored m in this lab (ours / F.linear): poo 1.37/1.34/1.34/1.18/1.10/1.09, unp 1.41/1.38/1.16/1.08/1.06/1.00, qkv 1.34/1.30/1.19/1.11/1.06/1.00,
    o 1.09/1.06/1.06/1.07/1.00/0.99 at m 1/8/16/32/128/256: the same ratios as the judge's scored table, so the method is calibrated.
- Frozen R11_OURS (dev/r11/cand_r11_a.py): qkv (1,16); o (1,32),(48,64); pooler (1,64); unpooler (1,32),(64,64); router (1,256); SCORED_M (1,8,16,32,128,256)
  always ours; everything else F.linear(x, W[:n]). Every included m was sampled (all m <= 64) and measured >= F.linear (all but o m=20: 1.00 by >= 1.02).
  Lost vs the board file: ~1-12% wins at some unproven m (unpooler 33..63, qkv 33..64, pooler 65..255 where cublas_t happened to win); gained: no nearby m below 1.00
  by code (o 33..47, qkv 65..127, pooler 76/116/192, ... now exactly SGLang's call).
- **Check E1 (exact file): dev/r11/cand_r11_a.py (md5 3856884c)**, launched after the dev/r11/verify_r11.sh routing gate was queued. Hypothesis: the routing tail is a
  Python-level branch, the scored graphs are the r10_d graphs -> scored 1.35-1.365 (r10_d samples: 1.351 scored, 1.359 check, 1.363 lab), 9/9 tests
  (m 33 o, 130 unpooler, 512 qkv, 1000 unpooler now run F.linear), prepare ~80-90 s, [lzk-table]/[lt] lines as r10_d. Refute: score < 1.335, a test fails,
  or any scored per-shape time above r10_d's profile by > 3% (then something in the tail changed a scored graph).
- (housekeeping) the lab-1 file as checked (md5 47a36f3e, judge content_hash 4e9fe1b6fa46...) had R11_OURS = default-before-lab and the first lab tail; the generator
  now freezes the table (R11_OURS_DEFAULT) and parametrises the lab tail (--lab = r10 route vs F.linear on every m <= 64 + every 4th m; --lab-final = the r11 kernel_fn
  vs F.linear on every m 1..256, for the confirmation lab). `python3 dev/r11/mk_r11.py dev/r11/cand_r11_a.py` reproduces cand_r11_a.py byte for byte (md5 3856884c).
- **Check E1 RESULT 0554e68584044bad (cand_r11_a.py exact file, content_hash MATCH): 1.363x [1.343, 1.384]**, 9/9, prepare 102.2 s (slow node: lt 13.8 s), score_us 3543.0.
  "[cz-table]" 8 entries, "[lzk-table]" 8 entries, "[lt]" poo128 / poo256 / qkv128 all adopted: identical to r10_d. Scored per-shape times within the usual run spread of
  r10_d (qkv1 10.17, o1 5.86, poo1 14.90, unp1 4.79, rou1 4.74, qkv16 11.83, qkv32 12.98, poo32 17.93, qkv128 16.05, poo128 23.23, poo256 28.31, rou256 8.71).
  => scored score unchanged within noise (r10_d: scored 1.351, check 1.359, lab-1 1.363, E1 1.363).
- **Check L2 (lab, confirmation): dev/r11/cand_r11_lab2.py (md5 e8479546) = cand_r11_a + the lab tail timing the r11 kernel_fn vs F.linear at EVERY m 1..256 (+300, 512)**,
  launched 10:48 UTC (3 of 4 checks today). Hypothesis: (a) at every F.linear-routed m (kernel_fn IS F.linear(x, W[:n])) the ratio is 1.00 within the lab's identical-call
  spread; if lab 1's sporadic 0.92-0.97 at plain-cublas m (qkv 140 / 184 ...) were a real property of `x @ w.T` vs F.linear they vanish here, if they are placement noise they
  reappear at other m; (b) at ours-routed non-scored m (<= 64) >= 1.02 as in lab 1; (c) scored m as lab 1; (d) router 2.0-4.4x. Refute: a CLUSTER of consecutive F.linear-routed m
  (>= 3) below 0.97, or any m below 0.93 that repeats lab 1's position (then the call differs from F.linear's and something else is wrong).

## Local gate of cand_r11_a (dev/r11/verify_r11.sh, logs dev/r11/*_r11a.log, summary verify_all_r11a.out): ALL OK
- Diff: cand_r11_a.py[1:4546] is cand_r10_d.py byte for byte (cmp), the rest is the 40-line routing tail (R11_OURS table + new kernel_fn); every kernel source / table /
  prepare() is the board file's, so the lossless-decode and sanitizer evidence of r10_c/d carries over; the lossless battery was re-run on the r11 module anyway:
  guard_test OK (window position), exact_cz7 (independent lskc decoder + identity sweeps) ALL OK, exact_lzk (one-hot sweeps, 2 weight seeds) ALL OK, adv_lzk ALL OK,
  adv_cz7 ALL OK.
- replay_r11 (--mock --force-frozen: 9/9 compressed entries adopted by the module's own apply code): 5 layers x (6 scored m with 50 judge-like replays each + 27
  nearby m {2,3,7,9,15,17,31,33,48,64,96,127,129,192,255,257, 4,5,12,24,65,100,130,200,300,512,1000} with 20 each; router above 256 only 257/300/512/1000), fresh inputs
  (normal / outliers) + cold L2 (256 MB write) + reference.check_implementation on EVERY replay: 165 shape lines, 0 bad replays, 0 routing mismatches. Routing identity
  (eager, bit exact): every F.linear-routed (layer, m) output == F.linear(x, W[:n]) (router above 256: SGLang's two-mm path); every scored / ours-routed output == the r10 route.
- gate_r5 --mock: the 9 judge tests + 260 nearby + graph == eager, ALL OK.
- Late build failures (replay_r11 --fail, each module sleeps 20-30 s then raises RuntimeError like a late nvcc error): lzk / lt / lsk(+lskc) / rk individually and all four at once:
  ALL OK, 0 bad replays on all shapes; prepare 20.9 / 21.9 / 20.9 / 20.9 s and 120.7 s (all four = 4 x 30 s injected delay + ~0.7 s). Cold caches (TMPDIR + TORCH_EXTENSIONS_DIR
  fresh, every build from scratch on the sm_120a box): builds lsk+lskc 13.7 s, lzk 10.7, rk 10.0, lt 6.2, prepare total ~41 s; ALL OK. The H200 judge prepare of this file was 102.2 s
  (check E1, slow node), so even with every CUDA build failing at its full compile time the prepare stays ~100-130 s: r11 adds nothing to prepare (final file has no lab code).

- **Check L2 RESULT 738bd2134dd54866 (confirmation lab, cand_r11_lab2.py = cand_r11_a + the lab tail on the r11 kernel_fn): 1.349x [1.328, 1.369]**, 9/9, prepare 103.9 s + lab 71.4 s
  (every m 1..256 + 300 + 512, 4 layers, 6 rounds x 25 reps; dev/r11/checkL2.log, summary dev/r11/analyze_lab2.py). Ratio = F.linear / r11 kernel_fn (>1 = ours faster):
  * F.linear-routed m (kernel_fn IS the baseline's call): pooler n=193 all 0.99-1.01; o n=208 all 0.99-1.01; unpooler n=224 0.99-1.01 except m=240 0.95 (lab 1: 1.04 there, one-off);
    **qkv_gate**: m <= 130 all 0.98-1.02, but m = 140..256 spreads 0.91-1.09 (13 of 117 below 0.97, 7 above 1.03, mean 0.997): a graph-placement lottery on identical code,
    symmetric around 1.0 (lab 1 on `x @ w.T` : 3 below / 1 above, mean 0.996; the rental replica's qkv m = 192 0.957 / 257 0.963 are draws of it). Not fixable by routing: the call IS SGLang's.
    The lab-1 dips at pooler 76 / 116 / 192 (0.91-0.95), o 33..47 (0.89-0.99), qkv 68..112 (0.90-0.98) are all 1.00 now (pooler 76 1.00, 116 1.00, 192 1.01, o 33..47 1.00-1.01, qkv 68..112 1.00-1.01).
  * Ours-routed non-scored m: pooler 1..64 min 1.04 (m=35), unpooler 1..32 min 1.08, m=64 1.08, qkv 1..16 min 1.20, o 48..64 min 1.05, o 1..32 min 1.01 (m=17; lab 1 min 1.00 at m=20).
  * Scored m (ours-route / F.linear), m 1/8/16/32/128/256: pooler 1.38/1.36/1.35/1.18/1.09/1.05, unpooler 1.39/1.38/1.17/1.08/1.06/1.00, qkv 1.43/1.34/1.24/1.11/1.06/1.00,
    o 1.06/1.06/1.07/1.06/1.01/1.00 = lab 1 (unchanged routes).
  * Router vs SGLang's path (kernel_fn): 2.0-4.3x at m = 2..255 (2: 3.11, 7: 4.32, 9: 2.60, 17: 2.53, 33: 2.55, 64: 2.41, 96: 2.11, 127: 2.10, 129: 1.93, 192: 1.96, 255: 2.11), m = 257: 1.00 (SGLang's own path).
  * NULL (F.linear vs a second capture of F.linear) 24 pairs: 0.99-1.03 (unpooler 192: 1.03).
  => nearby evidence: r11 is >= SGLang at every m <= 64 (kept ranges) and equal to it (the same call) everywhere else except the qkv_gate m 140..256 placement lottery; the board file
  was 0.89-0.98 at o 33..47, qkv 68..112, pooler 76/116/192.

## HANDOFF
- **Candidate: dev/r11/cand_r11_a.py** (md5 3856884c, generator `python3 dev/r11/mk_r11.py dev/r11/cand_r11_a.py`), exact-file check **0554e68584044bad 1.363x [1.343, 1.384]**, hash MATCH, 9/9,
  prepare 102.2 s; = cand_r10_d.py byte for byte + a 40-line routing tail. Scored (layer, m) routes unchanged; the board is d3d1b9aaa7cd4073 1.351x.
- Checks used today by this track: 3 of 4 (L1 cd106b07778741e2 lab, E1 0554e68584044bad exact file, L2 738bd2134dd54866 confirmation lab). 1 left. NO okc submit was run.
- Local gate ALL OK (section above); pre-submit reviews (Sonnet + Kimi delta) not run by this track: the delta against r10_d is only the routing tail (route_tail.py).

## m = 0 router fix (cand_r11_b.py)
- **Change:** `dev/r11/mk_r11b.py` -> **dev/r11/cand_r11_b.py (md5 2543c8d7b04ef121db8fa597a56650bc)** = cand_r11_a.py (md5 3856884c) + one
  4-line insertion in the routing tail's kernel_fn (lines 4588-4591): `if layer == "router" and x.shape[0] == 0: return
  F.linear(x.float(), state["router"])` + 2 comment lines. Python int compare on a static shape: no sync, no value read, graph safe.
  Nothing else changes: difflib over the two files shows a single `insert` op (no delete, no replace) and all eight CUDA sources
  (_LSK_SRC/_CPP, _LZK_SRC/_CPP, _RK_SRC/_CPP, _LT_SRC/_DECL) have the same md5 in both files. Regenerating reproduces the md5.
- Why: the tail sent every router call to `_kernel_fn_r10`, whose bucket-1 entry is lsk `(10, 8, 0, 0)`; at m = 0 its launch has
  gridDim.y = 0 -> `lsk_launch (10, 8, 0, 0) m=0 n=256: cuda error 1` (`_lsk_ok` has no `m >= 1` guard). SGLang returns an empty FP32
  [0, 256] there: **baseline.py:61-62** `F.linear(x.float(), state["router"])` (router branch, `x.shape[0] <= ROUTER_FP32_MAX_TOKENS
  = 8`). The fix calls exactly that expression on the same resident FP32 weight (`state["router"]` = the given weight, contiguous) and
  launches none of our kernels. Router 1 <= m <= 256 and m > 256 (hi/lo two-mm) are untouched, as are the four BF16 layers' m = 0
  (`F.linear(x, W[:n])` already).
- **Local gate of cand_r11_b (dev/gpurun, .venv-judge, RTX 5070 Ti sm_120; logs dev/r11/*_r11b.log, summary /tmp/opencode/verify_all_r11b.out): ALL OK**
  - guard / exact_cz7 / exact_lzk / adv_lzk / adv_cz7: all OK (lossless decode unchanged).
  - `replay_r11.py --mock --force-frozen`: 165 shape lines, 9/9 frozen entries adopted, 0 bad replays, 0 routing mismatches.
  - `gate_r5.py --mock`: 9/9 judge tests + 260 nearby + graph-vs-eager all OK.
  - late build failures (lzk, lt, lsk, rk, then all four): 0 bad replays; prepare 120.8 s for all four.
  - cold caches (every build from scratch): prepare 25.3 s, ALL OK.
- **m = 0 test** (`dev/gpurun .venv-judge/bin/python /tmp/opencode/m0_test.py <cand>`; baseline.py is loaded with a stub for the absent
  sglang import, so the comparison is baseline.py's own `kernel_fn`; this box's router bucket-1 entry is lsk `(10, 8, 0, 0)`, the same
  as H200): qkv_gate (0,2304) bf16, o (0,8192) bf16, pooler (0,4096) bf16, unpooler (0,1024) bf16, router **(0,256) float32** - eager
  and after CUDA-graph capture + cold-L2 replay, each **bit-identical to baseline**, same shape and dtype. Control on cand_r11_a:
  router m = 0 raises the reported `cuda error 1` while the other four layers pass, so the test does exercise the bug. Router
  m = 1 / 8 / 9 vs baseline: rel_l2 2.6e-06 / 2.4e-06 / 3.4e-07 (tolerance 1e-4), i.e. the old route is unchanged.
- **A/B against cand_r11_a at m > 0** (/tmp/opencode/ab_same.py): 125 (layer, m) shapes, m in {1..1000 incl. every route boundary}: 0
  differences - identical prepare tables, identical route decision, bit-identical outputs; the only byte differences are the router's
  split-k entries at m >= 65, which are non-deterministic within one module too (self-compare differs, rel_l2 <= 1.2e-07).
- No okc run (no submit, no check) was made for this fix; the score is unchanged because m = 0 is not a scored shape.
- 12:08 UTC (orchestrator): Kimi + Grok CLEAN, approved (swap if needed) -> cand_r11_b.py SUBMITTED 22ea3f25cceb483b (check 1.361x; old row d3d1b9aa 1.351).
- 12:11 UTC: scored 22ea3f25cceb483b cand_r11_b.py 1.367x -> row (above 1.351, no swap); bf16 rank 230.
