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

## Budget

Decode checks: ≤ 3 before 00:00 UTC 10-28 (used 3: 76f9e776, 51158996, 248bd7dc), ≤ 8 until 00:00 UTC 10-29 (used 0 so far on 10-28). Every id goes in NOTES.md.

## Next

See NOTES.md §Plan.
