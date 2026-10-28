# rebase/ HANDOFF (decode_layer rebase onto vjeux v157e)

Owner: Opus implementation sub-agent. Round approved by Yannic ~23:05 UTC 2026-10-27. Git read-only; never submit or withdraw.

## State (update at each milestone)

- 23:07 UTC 10-27: folder created. `cand_vj_base.py` = vjeux `muse_decode_layer.py` @ 3fa2f6b (sha256 1549434…),
  body byte-identical from line 2, plus Apache-2.0 header (md5 `4ecfc001c886769d18a650d69516d71a`).
  Baseline check `76f9e7766dcf469c` submitted 23:07:28 UTC.
- 23:10 UTC: synccheck diagnosis drafted (NOTES.md §Sanitizer): all 14,912 errors = one named barrier `WS_JOIN`
  (`bar.sync 2, NTL`) in the tiny build, reached from two PCs (compute warps / helper warp). Launch failure =
  the tool aborting on the first launch (9 s job), not a separate fault.

- 23:14 UTC: logging check `51158996ef974d4f` 2.0750×, prepare 100.9 s (builds 55 s, bfp 25 s, tune 12 s); tuner
  picks recorded in NOTES (stable across two passes except ≤1 µs near-ties at T ≥ 64).
- 23:27 UTC: h1a (sync hardening, `make_h1.py`) compiled locally for sm_90a (`compile_sm90.py`), check
  `248bd7dc937543de` submitted (3rd and last check before 00:00 UTC).
- 23:31 UTC: h1a check `248bd7dc937543de` **2.0866×**, 13/13, prepare 85.7 s, coop+PDL accepted everywhere.
  h1b (frozen picks, deadline, nearby bucketing, moe-vs-Marlin and fused pooler/router self-checks, warm-up) generated
  (`make_h1.py` → `cand_vj_h1b.py`, md5 fb508b55); its CUDA is byte-identical to h1a. To check after 00:00 UTC.
- 23:34–23:41 UTC: H200 dev box okc-h200p (preemptible; run `bash h200/devbox_ensure.sh` before every sync/queue;
  `sync --host okc-h200p`, `log --host okc-h200p <full id>`). Gate `gate_vj.py` on h1b (job 0002): **GATE ALL OK**
  (13 tests + 12 scored + 7 nearby + 15 extra, eager + graph), moe vs Marlin worst rel 7.3e-3, fused pr 1.7e-3;
  dev-box cold prepare 304 s (nvcc + cold Marlin JIT) → deadlines tightened, phase prints added (h1b md5 71c376a8).
  synccheck: base tiny 11,136 errors (0003) vs h1b tiny 0 (0004); tiny2/mid/main synccheck + memcheck rc 0.
  Queued: att/sk2 sanitizers 0010–0013, soak 0014, A/B base vs h1b 0015, v18 probe 0016, racecheck 0017–0020.
- 23:41–23:48 UTC: attention synccheck (0010) found the same role-split barrier pattern in the flat q_len 8 kernel
  (src 1693/1891/3899, lineinfo job 0021) → h1 K5 (non-aligned barrier.sync 0), in make_h1.py; NOTE: make_h1.py now
  generates h1a with K5 (md5 a993f857), the judge-checked h1a (248bd7dc) was md5 55157377 (pre-K5). Soak 0022 (h1b
  pre-K5) and 0023 (base): SOAK ALL OK; non-determinism (float-atomic merges) inherent to vjeux. Current h1b md5
  83c01a4c (K1–K5, B1–B5). Pending on the box: A/B base vs h1b 0028, v18 probe 0029, racecheck 0030–0033, K5
  synccheck 0034. Grok's moe-hard jobs 0024–0027 share the queue.
- 23:50–00:13 UTC: H200 A/B base vs h1b(K5) 1.0043; decomposition: fences ~0.26% (0036), coop free (0037), frozen picks =
  tuner (0038). v18 probe: custom qkv/o kernels win at T128/256 (≈ +0.4% geomean), NN-layout cuBLAS only helps the
  unpooler (+0.1%): neither adopted (NOTES "Extras"). K5 (attention role-paired barrier → non-aligned) and K5b
  (syncwarp-bracketed) both trade the upstream barrier report for wgmma-sequence errors (0041/0050) → K5 DROPPED.
  make_h1.py now reproduces the judge-checked h1a byte-exactly (md5 55157377). B6: SK2_DELAY_ESC env read pinned off.
  **Frozen: cand_vj_np1_frozen.py md5 eb7250df** (= h1b 35d6e678 + header). Queued on the box: gate 0058, soak 0059,
  A/B base vs frozen 0060, per-case attention synccheck frozen 0061 / base 0062. Next: judge check #4 of the frozen file
  once the gate passes; then REVIEW GUIDE.
- 00:12–00:27 UTC 10-28: **FROZEN.** `cand_vj_np1_frozen.py` md5 `eb7250df366ed351cb548c64618dfbe0`, judge check
  `bdc0c72164684603` **2.0695× [2.038, 2.101]**, 13/13, prepare 94.9 s. Dev box on the exact file: gate 0058 ALL OK
  (47 cases), soak 0059 ALL OK, A/B vs base 1.0061, per-case attention synccheck 0061 = base 0062, forced-fallback gate
  0068 ALL OK. REVIEW GUIDE at the top of NOTES.md. Round done; no submit (Yannic decides). Checks used 10-28: 1 of 8.
- 00:59–01:52 UTC 10-28 (orchestrator round "np2", then URGENT np1b):
  * **np1b FROZEN**: `cand_vj_np1b.py` md5 `5e530be356b7a493b1953cf029dce453` = np1 + K6 (global async-proxy fences on
    the MoE WGS xA / xB TMA handoffs) + K7 (empty-chunk guard in wgs_range), Astra MoE review findings 1/2. New step
    `build_np1b` in make_h1.py; np1 still regenerates byte-exactly (eb7250df). Judge `d0f244ec08ab45af` 2.0721×,
    prepare 93.9 s; gate 47/47; changing-input soak ALL OK; sanitizers 0; A/B vs np1 NOISE (1.0008). Details:
    NOTES_np1b_np2.md.
  * np2 (in progress): `make_np2.py` → `cand_vj_np2.py` md5 4631f9f0 = np1b + v18 (MIT) at 65 <= T <= 256. v18's three
    custom kernels: static review clean, memcheck / synccheck / racecheck 0 (jobs 0120–0122). Queued on the box: A/B
    np2 vs np1b (6 blocks + A/A, 0164–0175), gate 0176, soak 0177, changing-input soak 0178. Then 1 judge check.
  * Decode checks used 10-28: 2 (bdc0c721 np1, d0f244ec np1b). This round's cap is 2 → np2's exact-file check needs
    the orchestrator's OK (or counts as the round's 2nd if np1b is considered the urgent side item).
- 01:52–02:20 UTC 10-28 (orchestrator: np1b is the submit candidate; np2 check approved as the 3rd decode check):
  * np2 `cand_vj_np2.py` md5 `4631f9f0764c4a0087ae573daa47cac1` (792,962 B), regenerated byte-exactly by make_np2.py.
  * Block A/B np2 vs np1b (0164–0175, 6 blocks + A/A): **REAL WIN 0.9924 [0.9913, 0.9934]**, A/A ±0.22%; verify 16/32
    −1.7…−3.1% vs per-shape A/A (`lab/pershape_aa.py`); abstat's REAL LOSS flags on decode 1 full / verify 1 full are
    T 1 / 8 shapes where v18 does not run and match the A/A offset there (noise vs A/A).
  * Gate 0176 ALL OK (47), soak 0177 ALL OK, changing-input soak 0178 ALL OK. Soak id-flips moved to verify 16/32
    sliding (data-dependent near-ties after v18's BF16 rounding; every re-checked replay passes reference.check).
  * **Judge `92b0adf806cb471f` (np2 exact file): 2.0845× [2.053, 2.116], 13/13, prepare 163.5 s** (v18 65.4 s cold).
  * v18 bitwise deterministic (0181); per-call audit m 65..256 ALL OK (0183).
  * **np2 FROZEN** (4631f9f0). np1b stays the submit candidate until the orchestrator / Yannic decide.
  * Docs: NOTES_np1b_np2.md "np2 evidence" + "np2 REVIEW GUIDE"; KB D-VJ-NP2.
- 05:00–05:50 UTC 10-28 (orchestrator: embed v18 as PLAIN text, trimmed; reviews run on np2b):
  * **np2b FROZEN**: `cand_vj_np2b.py` md5 `37a338910e963c3c0c5640f288f0051c`, 762,004 B, no compressed / exec'd code;
    generator `make_np2b.py` (from np2, byte-exact). 41 v18 definitions copied unchanged (56 KB of 1.09 MB) + ~60 lines
    of new glue; equivalence: strings / generated extension sources equal (generator), bitwise-equal outputs + same
    kernels at all 576 (layer, m) in 65..256 (0213), v18 cubins byte-identical + every kernel SASS-identical on fresh
    builds (0214 / 0230; vjeux cubins differ only in path metadata after the np2b_ rename).
  * Gate 0215 ALL OK, soak 0216 ALL OK, changing-input soak 0217 ALL OK, A/B np2b vs np2 (0218–0229) **NOISE 1.0007**.
  * **Judge `11b90b2da50a42df`: 2.0987× [2.067, 2.130], 13/13, prepare 97.3 s** (np2 163.5 s).
  * Decode checks used 10-28: 4 (bdc0c721, d0f244ec, 92b0adf8, 11b90b2d).
- 06:05–07:10 UTC 10-28 (orchestrator: fusion round, then ROOFLINE table; np2b submitted e617b3e2 2.0813x rank 86):
  * **ROOFLINE_np2b.md** written (rebase/): per-kernel roofline at all 12 shapes, MEASURED vs ESTIMATED labels,
    claims checked, ablation upper bounds, MoE phase stamps, NewCUDA ranking, open problems OP1-OP5, ~8 box-hours.
    Lost us vs the 4.45 TB/s ceiling: MoE 12.9 % of score, attention 5.6, bnd1 3.1, bnd2 3.0, pr 2.9, qkv 2.8,
    route 2.4, un 1.8, o 1.1. Kernel REMOVAL ablation (0253): bnd1 +2.74 %, route +2.80 %, bnd2 +3.35 %, all three
    +9.42 % (upper bounds for fusing them away).
  * Tools (lab/): fusion_driver.py, fusion_profile.sh, fusion_analyze.py, roofline.py, bw_probe.py, route_stats.py,
    make_ablate.py (v_abl.py: NP_ABL work skip / NP_ABL_RM removal), ablate_compare.py, make_moedbg.py + moe_phases.py,
    make_pf.py (v_pf.py L2-prefetch experiment), sass_compare.py, fence_count.py. Data: lab/results/fusion/.
  * **np2c** (orchestrator FENCE DECISION): make_np2c.py -> cand_vj_np2c.py md5 ef265935566ed8d2a51754311754e448 =
    np2b with the 11 K2 read-only consumer sites (R1-R11, table in make_np2c.py) on NP_READ_PROXY_FENCE (verbatim
    macro; empty on the judge's CUDA 13.0). Gate 0260 ALL OK, soak + change soak 0261 ALL OK; A/B 0262, fence count
    0263, sanitizers 0264 / 0265 running. Check optional (orchestrator).
  * Queued before the 08:00 cap: L2-prefetch experiment 0273 (NP_PF 0/1/2/3).
- 07:10–07:55 UTC 10-28: np2c DONE (A/B REAL WIN 0.9971 [0.9955, 0.9986] 0262; fence count 0263 shows the 11 sites
  emit nothing on CUDA 13.0; sanitizers MoE / sk2 0, attention = documented upstream pattern, np2b reference 0277;
  local nvcc 13.4 compile OK). L2-prefetch side-branch experiment 0284 NEGATIVE (1-CTA prefetch ~0.2 TB/s; the coop
  MoE launch waits for any concurrent kernel). Queued before the 08:00 cap: 0293 (BFP_PDL_N 4 / 16, sk2 L2
  self-prefetch 8 / 32 stages). ROOFLINE_np2b.md §10–12 added (standalone constants appear in decode; PDL table).
- 08:04 UTC 10-28: 0293 PDL-window variants all NEGATIVE (BFP_PDL_N 4 / 16: −0.84 / −1.66 %; sk2 L2 self-prefetch
  8 / 32: −2.76 / −4.84 %): latency-bound glue kernels and the first kernel slow down under the extra traffic.
  ROOFLINE §13. Box cap reached; next window: glue fusion prototype (routing -> MoE prologue, needs coordination with
  Kimi's MoE-constant lane; or boundary2 -> unpooler sk2 epilogue at T <= 32).
- 08:05–08:20 UTC 10-28 (orchestrator decisions: F2 first, routing second with Kimi, PDL test, np2c in the first freeze):
  * **np2d built offline**: make_np2d.py -> cand_vj_np2d.py md5 0126ba00e1ab45ea6bcc352bcca43e7a = np2c + F2
    (boundary2 in the unpooler sk2 epilogue, 128-CTA cooperative launch, one grid barrier, sums zeroed by
    _boundary1 of the same call, prepare self-check -> off on mismatch). Local nvcc 13.4 sm_90a compile OK.
  * Next-window queue (h200/next_window/queue.txt): opus-dec-pdlx, opus-dec-np2d-{check,spans,soak,ab,san}.
  * Routing -> MoE design and open-problem owners: ROOFLINE_np2b.md §14.
- 08:20 UTC 10-28: **np2de** (orchestrator: truly empty read-only fence on 13.0): make_np2de.py -> cand_vj_np2de.py
  md5 c6b4791be1202dcb6967b204b3afd71d = np2d with `do { } while (0)` on CUDA < 13.4. All 11 sites' releases are
  "memory" compiler barriers (audit in make_np2de.py / ROOFLINE §14). Queued next window after the np2d jobs:
  opus-dec-np2de-sass (13.0 SASS + lab/arrive_check.py), opus-dec-np2de-ab (6+6 vs np2d).
- 08:37–09:37 UTC 10-28 (box back): pdlx 0314 NOISE (closed). np2d F2 v1: correct (0315) but −10.8 % (0316: shared
  atomics in the epilogue). F2 v2 rewritten (np2d 6fd09bea, np2de bd4323d8, np2f = np2d + F1 4ddaab89; local compile
  OK); stale jobs 0318/0319/0322/0323/0328/0329 cancelled; job 0335 = correctness + gate + spans of np2d / np2f.
- 10:14 UTC 10-28: **F2 v2 / F1 REJECTED** (0335: correct, but −2.23 % / −4.77 % vs np2c; the fused epilogue keeps the
  boundary's latency chain on 4 consumer warps per SM after the GEMM tail). np2c stays the base. np2ce (np2c + empty
  read-only fence on 13.0, md5 4c63515f) queued: 0354 SASS arrive check, 0355 A/B. Next fusion candidate:
  routing -> MoE prologue (with Kimi).

## Budget

Decode checks: ≤ 3 before 00:00 UTC 10-28 (used 3: 76f9e776, 51158996, 248bd7dc), ≤ 8 until 00:00 UTC 10-29 (used 4 on 10-28: bdc0c721 np1, d0f244ec np1b, 92b0adf8 np2, 11b90b2d np2b). Every id goes in NOTES.md.

## Next

See NOTES.md §Plan.
