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
- 14:20–17:25 UTC 10-28: **OP3 (qkv sk2 on 96 of 132 SMs) CLOSED** (ROOFLINE §17, KB D-RF-QKSW / D-RF-QKSK).
  * Config sweep lab/make_qk.py: CL 2 / 3 cluster K-split, 8 consumer warps. Every config is slower (0395, −0.65…−2.21 %).
  * Stream-K timing proxy lab/make_qksk.py: the same work on 132 CTAs, no fixup. qkv changes only −0.2…+0.75 µs
    (0414); the SM count is not the limit.
  * Unused: make_np2qk.py, lab/np2qk_jobs.sh, lab/san_qk.py (ready, no winning config). Nothing to freeze; np2c stays.
  * Tools added: lab/nvcc13_check.py (NVCC13_PTXAS=1 writes ptxas -v), lab/warm_build.py (used by
    dev/tools/localwarm.sh).

- 17:30–18:05 UTC 10-28: **T128/256 in-chain penalty (HANDED OVER to Opus #2, gemm_largeT lane, 18:05 UTC).**
  * Item 1 MEASURED (0425, np2c; lab/chain_iso.py + lab/chain_job.sh): every kernel node is cloned into a one-node
    graph (same args and attributes) and timed alone after a cold-L2 flush vs inside the full replay (median of 15).
    Chain − isolated µs (v16 sl / v16 full / v32 sl / v32 full):
    - attention −0.29 / +2.02 / −0.51 / +3.14;
    - pr (nvjet) +2.34 / +1.92 / +3.74 / +3.26;
    - MoE −1.92 / −4.29 / −1.18 / −2.11;
    - un (cuBLASLt) +2.14 / +2.11 / +2.30 / +2.11;
    - qkv, o, bnd1, route, bnd2 within ±0.8;
    - sums +2.0 / +1.6 / +3.6 / +4.9.
    np2c's fence change does not touch these kernels' timing paths, but the base is now np2b, so re-run on np2b
    before quoting deltas: `bash lab/chain_job.sh problems/decode_layer/rebase/cand_vj_np2b.py chain_np2b 15`.
  * Lifetime map (source reading, T128 / T256, sizes ESTIMATED from shapes):
    | buffer | MB | writer | last reader | note |
    |---|---|---|---|---|
    | qkv out bf16 [T, 2304] | 0.6 / 1.2 | qkv | attention | dead after attention |
    | o_in bf16 [T, 1024] | 0.25 / 0.5 | attention | o | |
    | P_o bf16 [T, 8192] (v18) | 2 / 4 | o | _boundary1 (row t by program t only) | **discard in _boundary1** |
    | s1 fp32 [T, 8192] | 4 / 8 | _boundary1 | _boundary2 | **residual: never discard** (evict_last store candidate) |
    | h bf16 [T, 8192] | 2 / 4 | _boundary1 | pr (cuBLAS) | pr's input |
    | P_pr fp32 [T, 4608] | 2.4 / 4.7 | pr | _route (row t by program t only) | **discard in _route** |
    | xm bf16 [T, 4096] | 1 / 2 | _route | MoE (gathered into xA) | discard after the MoE grid barrier |
    | MoE xA / xB bf16 (padded rows x 8 KB each) | ~2–4 each | MoE | MoE phases A / B | stored with st_keep (evict_last!); discard after the grid barrier |
    | MoE ybuf fp32 (pairs x 16 KB) | ~2.5 / ~5 | MoE phase B | MoE final combine (token's CTA) | evict_last; discard after the token's combine |
    | m bf16 [T, 4096] | 1 / 2 | MoE | un (cuBLAS) | un's input |
    | P_un bf16 [T, 8192] | 2 / 4 | un | _boundary2 | end of call: the untimed flush pays |
    | s2 fp32 / out bf16 | outputs | _boundary2 | – | never discard |
  * Dirty MB inherited (ESTIMATED): pr ~9 / ~18 (P_o, s1, h, qkv, o_in); un ~6 / ~12 (MoE scratch kept evict_last
    plus m); MoE ~3.4 / ~6.7 (P_pr, xm). This fits the MEASURED pr / un penalties and Opus #2's 0410 slopes.
  * Discard plan, half-built (no code shipped): _boundary1 (T > 32, S 1, bf16; P_o row t, 128 lines), _route (P_pr row
    t, 144 lines), MoE WGS (after the grid barrier: xA / xB / x ranges split over CTAs; ybuf rows of each token after
    its combine's closing CTA_SYNC; `#define OKC_WGSFINSS 1` branch). **Triton ordering finding:**
    tl.inline_asm_elementwise("discard.global.L2 [$1], 128; mov.u32 $0, 0;", "=r,l,f", [addr_i64, dep], is_pure=False)
    with dep = a value reduced over the whole row (e.g. its sum of squares) orders the discard after every thread's
    loads. Without that dependency LLVM may hoist the loads past the asm (no memory clobber). Local test: /tmp only,
    not kept.

- 18:05–18:15 UTC 10-28: **glue kernels on many CTAs (base np2b) REJECTED** (ROOFLINE §18, KB D-RF-GLUE).
  * lab/make_glue.py -> v_glue.py (md5 eb3aa9ca; + v_glue_{all,b1,rt,b2}.py arms, NP_GLUE_DEFAULT set).
  * Cluster boundaries and a warp top-8 router: unit-tested exact vs Triton (lab/glue_unit.py), nvcc 13.0 OK,
    preflight PASS.
  * 0431 spans: every kernel slower at every T <= 32 shape (weighted −0.07…−0.98 %). No A/B spent, nothing to
    freeze; np2b stays the safe base.
  * New tool: lab/ab_np2b.sh (block A/B vs np2b with A/A, merge / abstat / per-shape) for later candidates.

- 18:10 UTC 10-28: glue lane closed on 0431's per-kernel numbers. The phase-timed follow-up lab/make_glue2.py -> v_glue2.py
  (b1 as 1 / 2 / 8 CTAs with the same 1024 threads per token, globaltimer stamps) is built and nvcc 13.0 OK (61–64
  regs, no spills) but NOT run (orchestrator moved me to the MoE A->B gap).
- 18:10 UTC 10-28: **MoE A->B gap lane** (orchestrator). Queued Kimi's never-run chunked jobs as written:
  0442 (run_ab.sh, 5+5 blocks vs its hard3 base copy) and 0443 (run_phase.sh / phase_spread.py).
  * Preflight (MEASURED, local judge nvcc): cand_chunked vs cand_chunked_base = WARN. The flags are the new
    publication fences (MEMBAR / FENCE.VIEW.ASYNC up) and the non-scored fallback's spill 4->8. The war column is
    equal to the base (tiny / tiny2 9, mid 10, WGS 3), so chunked adds no new in-flight-LDS hazard.
  * **For the fence audit:** the hard3 base itself shows war 9 / 9 / 10 / 3 (fallback 21 / 19), and np2b shows MoE
    tiny / tiny2 8, mid 10, WGS 3 plus bf16_proj skinny_tma kernels war 3–8 (/tmp/np2g/preflight_np2b.log; preflight
    np2b alone: PASS).

- 18:17 UTC 10-28: **np2w** (orchestrator: WAR fix for the SUBMITTED decode file's skinny_tma_kernel).
  * make_np2w.py -> cand_vj_np2w.py md5 f94e8b59fd6080533f379383e6506085 (byte-exact regeneration).
  * Fix: dep = OR of one destination register of every slot load; redux.sync replaces __syncwarp(); the arrive address
    gets + (dep & ((uint32_t)M >> 31)). Zero MEMBAR.
  * Preflight vs np2b PASS: all 16 skinny_tma_kernel instances war 3–8 -> 0; the other 78 kernels SASS-identical; regs
    ±1, +2…+16 instructions, no spills.
  * Jobs 0444 (gate + soaks) and 0445 (lab/ab_np2b.sh: 6 blocks + A/A vs np2b). **Later decode candidates build on np2w.**
- **QUEUED (Yannic-approved, after np2w and the MoE A->B work): remove _route_split.**
  * Top-k in the pooler+router kernel's LAST router CTA (per-call counter zeroed earlier, no grid barrier; off the
    critical path while the pooler CTAs still stream).
  * Pooler epilogue: x' = pooled * (1 + gpre) plus per-CTA per-token partial sums of squares in fixed slots, summed in
    fixed order.
  * MoE: rstd per token on its phase-A outputs before SiLU (np2g's 9 sites). Its first weight stages need only the
    routing.
  * Spans first; A/B only if the spans win. Base np2w.
  * np2g lessons to apply: no routing in the MoE prologue; keep the WGS T >= 128 build untouched (a T <= 32-only build
    or compile-time gate); do the xss reads early.

- 18:35 UTC 10-28 (MEASURED):
  * np2w gate + soak + change soak ALL OK (0444); A/B vs np2b NOISE 1.0013 (A/A geo 1.0012) (0445). **np2w is the base.**
  * Kimi's chunked A->B: REAL LOSS 1.0135 (bs1 +6.4 %, bs8 +2.4 %) (0442); phase spread (0443): see
    dev/kb/moe_w4a16.md M-CHUNK.
  * Next: tiny / tiny2 / mid OKC_NS 4–5 (deeper phase-B ring during the A->B bubble) on np2w.

- 19:10 UTC 10-28 **constraint for the queued routing removal (sk2f) and any sk2 change** (orchestrator, KernelLab
  GROKBOT 10-28i, MEASURED on judge nvcc 13.0 SASS: 0 / 390 sk2 / sk2f arrives with a shared load in flight):
  * The full fence.proxy.async.shared::cta at cand_vj_np2w.py:10442 / 10523 / 10560 / 10594 is LOAD-BEARING (83
    load->arrive pairs). Never weaken or remove it unless every loaded value is register-consumed before its arrive.
  * Gate for sk2 changes, in addition to preflight war (which misses load->branch->arrive):
    PREFLIGHT_DUMP_SASS=<dir> .venv/bin/python dev/tools/preflight.py <cand> --base problems/decode_layer/rebase/cand_vj_np2w.py
    python3 dev/research/sk2_xblock_war_2026-10-28.py <dir>/<file>.sass sk2
    Count SYNCS.ARRIVE* hits only; zero is the bar.
  * Prior art for top-k in the last router CTA: SGLang PR #36557 (Apache-2.0, closed unmerged; ideas only), link in
    dev/research/GROKBOT_answer_2026-10-28h.md.

- 19:29 UTC 10-28: **T >= 128 glue, tokens per program and occupancy, REJECTED** (lab/GLUELT_NOTES.md, KB D-RF-GLUELT).
  * lab/make_gluelt.py -> lab/v_gluelt.py md5 903b0acc (fork of np2b, not np2w; CUDA untouched). Preflight vs np2b PASS.
  * 0462: H200 bit-exact on t2, t4, and boundary1 maxnreg=64. Spans, score-weighted: t2 −0.03% (T >= 128 −0.24%), t4 −1.82%,
    occ +0.11% of which the T >= 128 shapes are −0.003%. boundary1 t2 is −1.4 µs at T = 128 and +1.3 µs at T = 256;
    route and boundary2 t2/t4 are slower. No combo wins verify 16 and verify 32 together. No A/B spent.

- 19:45 UTC 10-28: OKC_NS 4 / 5 in the small MoE builds REJECTED (0470 spans: −0.56 / −1.16 %, MoE slower at every
  T <= 16 shape; KB M-RINGNS). MoE A->B gap: chunked readiness and a deeper ring both lose. Tools: lab/make_ns.py,
  lab/ns_job.sh, lab/ab_base.sh (A/B vs any base + its A/A), lab/v_aa_np2w.py (np2w A/A copy, md5 357ee717).

- 19:55 UTC 10-28: **np2rr** (_route_split removal, T <= 16 fused path) built: make_np2rr.py -> cand_vj_np2rr.py md5
  df0406caf26a34edd377dd90f04cb717 (byte-exact regeneration).
  * sk2f: the last of the 32 router-tile finalizers (rcnt[32], mod-32 acq_rel) runs top-8 for all tokens (np2g's redux
    code) and writes ids / lids / wts. Its pooler epilogue writes x' and per-(CTA, token) Σp² slots (no atomics).
  * MoE tiny / tiny2 / mid: rstd from the 128 slots in fixed order before route(); gate / up times rstd at the 8
    non-WGS SwiGLU sites. The WGS build compiles to identical SASS.
  * Local MEASURED:
    - preflight vs np2w PASS: MoE small builds' war equal to np2w (8 / 8 / 10), WGS identical, no spills.
    - KernelLab analyzer: 36 sk2 functions, 390 arrives, 83 fence-protected pairs (the 4 load-bearing fences, kept),
      0 unprotected.
    - sk2f regs 85 / 87 / 128 / 134 (np2w 85 / 87 / 130 / 135).
  * Jobs: 0493 spans vs np2w; then `bash lab/np2rr_jobs.sh check` (gate + soaks) and `ab` (vs np2w + v_aa_np2w)
    only if the spans win.

- 20:05 UTC 10-28: **np2rr v1 REJECTED in spans** (0493: −2.10 % weighted; sk2f +6…+10 µs, MoE +2…+6 µs at T 8 / 16,
  _route_split's 3.7–4.5 µs saved). Diagnosis and the v2 design (router-first + routing warp, [token][cta] slots, early
  norm loads) in KB D-RF-NP2RR. Waiting for the orchestrator's go / no-go on v2. No gate / A/B spent on v1.

- 20:15 UTC 10-28: **np2rr v2a** (cand_vj_np2rr2a.py md5 59519542): 0504 spans −1.31 % (v1 −2.29 %); decode 1 neutral,
  verify 1 −3.1 %, decode 16 −5.3 %. KB D-RF-NP2RR2A. Box rounds used for v2a + v2b: 1 of 3. Reported before v2b.
- 20:18 UTC 10-28: **np2rr lane CLOSED** on KernelLab's v2a stop line (d16-sliding MoE 74.3 vs np2w 70.7 µs, line +1 µs).
  v2b not built. Files kept: make_np2rr.py (v1 / v2a), lab/np2rr_jobs.sh. REVISIT only with a fix for the MoE growth
  (route() waiting on the frs prologue, or sk2f CTAs draining before the cooperative MoE starts).

- 20:20 UTC 10-28: **_boundary1 1:n split proxy NO-GO** (lab/B1PX_NOTES.md, KB D-RF-B1PX). Job 0508, single arrival counter reset by o-proj each replay. MEASURED proxy − removed: +5.8 / +6.3 µs at decode 1 and +13.1 / +14.1 µs at verify 1, all above the 1.0 µs gate; T = 16 +21 µs, T = 32 +51 µs. Removing boundary1 itself saves 3.2–4.2 µs (+2.10% weighted). Analyzer: 390 arrives, 0 new L2 pairs; the four fences untouched. 0499's +41–91 µs was the 128-flag poll. No real build.

## Budget

Decode checks: ≤ 3 before 00:00 UTC 10-28 (used 3: 76f9e776, 51158996, 248bd7dc), ≤ 8 until 00:00 UTC 10-29 (used 4 on 10-28: bdc0c721 np1, d0f244ec np1b, 92b0adf8 np2, 11b90b2d np2b). Every id goes in NOTES.md.

## Next

See NOTES.md §Plan.

## Coordination: gemm_largeT lane (Opus sub-agent, started 15:27 UTC 2026-10-28)

- Separate lane: dense projections at verify T = 128 / 256 (pooler+router, unpooler, o; ROOFLINE_np2b OP4). Works only in
  `problems/decode_layer/gemm_largeT/` (its own HANDOFF.md there); copies np2c, never edits np2c or rebase/ files other
  than this section. Touches only the T > 32 paths of `dense()` / `_after_attention`, so it does not overlap the
  qkv sk2 (T <= 32) work. Box jobs labelled `opus-glt-*`.
- 20:19 UTC CLOSED; 20:37 UTC freeze form gemm_largeT/cand_gld_hw2.py (md5 408fee1e; review cleanup of cand_gld_hw.py md5 dec6073e, on np2w) = np2w + glue discards of dead rows
  above 32 tokens + pinned FP32 cuBLASLt plans for pr at T 128 / 256; ~0.4 % (box A/B both orientations), for the
  combined decode freeze. Details and REVISIT items: gemm_largeT/HANDOFF.md.
