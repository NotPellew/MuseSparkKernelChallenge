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
- 10:27–10:47 UTC 10-28: np2ce ≡ np2c (0354: 13.0 SASS identical 125/125; 0359 A/B NOISE 1.0011), not frozen; elect.sync
  on sk2 NOISE (0359 0.9993); glue num_warps sweep NOISE (0361). np2c stays the base.
- 10:47–11:00 UTC 10-28: **routing -> MoE (np2g) design work, PARKED for the prefetch-piggyback probe** (orchestrator
  priority). No np2g files written yet. Design state (all from source reading, nothing measured):
  * T <= 32 builds: tiny (T 1, NW 8, FAST1, WS), tiny2 (T 8, FINPF), mid (T 16, SPLIT), main WGS (T 32, NW 16).
  * Routing step after the producer-return blocks and before `#if FAST1_ON` (consumer threads only; CTA_SYNC = bar 1,
    NT): warp per token, 8 logits per lane, sigmoid(x * 0.1767766952966369) + bias, 8 rounds of warp argmax (largest,
    lowest index on ties = tl.argmax), redux.sync-based; write S.eid (local ids) directly, weights to a new
    `float frw[256]`, per-token rstd to `float frs[32]` in Smem; CTA 0 writes the global `ids` output.
    route() skips its topk_ids load block when fused; FAST1 reads S.eid; topk_w sites (8678 FINPF __ldg, 8746, 8800,
    8820) read S.frw.
  * Smem budget (MEASURED with lab/moe_smem_size.py, host nvcc): tiny / tiny2 / mid 214784 B dynamic (17.7 KB slack),
    main WGS 231168 B (1280 B slack: +1152 B for frw + frs fits, 128 B left).
  * Pre-expert norm: pooler sk2 epilogue (store loop, bf16 OutT, N 4096) writes x' = bf16(bf16(p) * (1 + gpre)) and
    adds the per-token sum of bf16(p)^2 (segment-reduced over the R/4 lanes of a token, one RED per token per CTA,
    xss padded to 128 B per token) via a one-shot host setter consumed by the next pooler launch (checked from
    Python; T 1 / 8 / 16 use sk2f 'pooler' R 32, T 32 the separate 'pooler32_r144' R 32). Phase-A epilogue: gt / up
    *= rstd[token] at all 9 SwiGLU sites (6037 6443 6483 6516 6748 6788 6821 7633 8066; token = S.ent[st + tk] >> 3).
    xss zeroed by _boundary1 (USE gluev2 -> fused path off).
  * Cost concern: 8 argmax rounds ~0.4-0.6 us per warp-token on the critical path (before FAST1's weight issue); two
    tokens per warp at T 16 / 32 -> interleave them. Removal measured +2.80 % (0253).
- 11:03 UTC 10-28: **prefetch piggyback probe** (orchestrator lead, CLAIMED): lab/make_pp.py -> v_pp_{e,o,op}.py.
  Extra prefetch-only CTAs (up to one CTA per SM in total) in the attention launch at the 1-D sliding shapes
  (decode 1 sliding grid 32, verify 1 sliding grid 33; every other attention grid is full or 2-D), issuing
  cp.async.bulk.prefetch.L2 of o's sk2 stream (o) or o + 16 MB of the fused pooler stream head (op); e = empty extra
  CTAs (control). Attention register counts unchanged for the instances used there (local ptxas). Jobs 0374 (spans)
  and 0375 (6-block A/B + A/A).
- 11:18 UTC 10-28: **piggyback REAL LOSS** on every arm (0375: e 1.0040, o 1.0047, op 1.0036; A/A ±0.26 %). o with
  its whole stream in L2 gains only 0.24 µs (sk2 at T <= 32 is not DRAM-bound); attention +0.6 µs from the empty
  extra CTAs and +0.9–1.6 µs from the traffic. ROOFLINE §15, KB D-RF-PP. The megakernel condition is NOT met.
- 11:20 UTC 10-28 (orchestrator: GROKBOT 2026-10-28b §4): **PDLKV probe** lab/make_pdlkv.py -> v_pdlkv.py (ATTN7
  -DOKC_PDLKV=1; np2c built it with the default 0) and v_pdlkvq.py (+ the qkv sk2 triggers launch_dependents at entry
  via dg bit 16; np2c triggers after the main loop). Local compile OK. Jobs: 0378 / 0379 killed by VM stops; re-queued
  as 0380 (gate + spans) and 0383 (A/B). The VM stopped at 11:23, 11:42 and ~11:48 UTC ("idle shutdown or
  preemption"); watcher /tmp/np2g/watch_kv.sh re-queues a job that a stop kills (rc 96).
- 11:30 UTC 10-28: 13.4-branch fence audit (orchestrator spec note): every NP_READ_PROXY_FENCE site R1–R11 is
  executed by every lane / thread that read the slot, unconditionally, before __syncwarp / bar.sync and the
  single-lane arrive (R6 under a warp-uniform `lg`; R7 after the escape loop, all lanes). Correct as written.
- 11:45 UTC 10-28: **np2g built offline** (make_np2g.py -> cand_vj_np2g.py md5 4f0b2f0cfe6ed3e02ee11a93f2f792dc =
  np2c + R2M: routing in the MoE prologue, pooler epilogue x' + per-token sums, rstd at the 9 SwiGLU sites, one-shot
  setters, prepare self-check vs the unfused path). Local sm_90a compile OK for all 4 MoE builds + bf16_proj; no
  spills; WGS moe_fused registers unchanged, tiny / tiny2 / mid 149–153 -> 154–155. Not yet run on a GPU.
- 12:20–12:40 UTC 10-28: **lab/nvcc13_check.py**: compile-only check with the JUDGE's nvcc 13.0.88
  (~/.local/cuda13.0/nvcc13, device -cubin sm_90a, the candidate's own build flags). Its header shim adds the
  13.4 host-library headers torch needs and drops glibc 2.41's C23 rsqrt declaration, which clashes with 13.0's
  math_functions.h. np2c, np2g, v_pdlkv and v_pdlkvq all compile (ALL OK).
  SASS size: np2g's routing rounds were fully unrolled (+2.9k instructions per tiny moe_fused, +56 %, cold-icache
  prologue code). `#pragma unroll 1` on the 8 sequential rounds brings it to +960 (+19 %; WGS +2.4k, +10 %).
  **np2g is now md5 882eb6d0f5f517a90b16ea12dca358de.** lab/r2m_unit.py (local unit test of np2g_froute vs a torch
  _route_split reference: random + exact ties, M 1–32, local_start 0 / 96 / 224, NT 256 / 512) still ALL OK.
  Box watcher /tmp/np2g/watch2.sh: ssh first, vmctl status only when ssh fails and at most every 20 min, never starts
  the VM (devbox_keeper does); it syncs np2g and queues its check + spans, and requeues killed jobs.
- 14:20 UTC 10-28 (box up since 13:21): **PDLKV REAL LOSS** (0383: v_pdlkv 1.0083, v_pdlkvq 1.0061; gates OK 0391)
  and **np2g REJECTED as built** (gate OK 0389, R2M self-check OK; spans 0390 −1.38 %: routing on the MoE critical
  path +3.7…+6.0 µs, pooler epilogue +0.6…+1.0 µs, WGS build +2.6…+4.4 µs at T ≥ 128). ROOFLINE §16, KB D-RF-PDLKV /
  D-RF-NP2G. **No wins, so nothing to freeze; np2c stays the base.** A duplicate np2g gate (0394, from a restarted
  watcher) was cancelled before it ran. My "box down" note at ~14:10 was stale; the 13:05 watcher had already seen the
  box at ~13:25 and queued 0386–0390.

## Budget

Decode checks: ≤ 3 before 00:00 UTC 10-28 (used 3: 76f9e776, 51158996, 248bd7dc), ≤ 8 until 00:00 UTC 10-29 (used 4 on 10-28: bdc0c721 np1, d0f244ec np1b, 92b0adf8 np2, 11b90b2d np2b). Every id goes in NOTES.md.

## Next

See NOTES.md §Plan.
