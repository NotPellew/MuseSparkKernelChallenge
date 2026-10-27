# attention_decode round 9 (2026-10-24 22:25 UTC -): WV9, warp-specialized FP8 verify kernel (DESIGN_r9.md)

Files
- `wv9.cu` = `problems/attention_decode/r9/wv9.cu` (latest): 384 threads, 1 CTA/SM; WG0 = loader warp(s) (page-table
  entries 2 tiles ahead, cp.async 16 B, 4 whole rows per warp-instruction, cp.async.mbarrier.arrive.noinc) + 2 V
  byte-transposer warps; WG1/WG2 = consumers (one kv head each, M=64): QGMMA e4m3 SS QK, FP32 online softmax, P E4M3,
  QGMMA e4m3 RS PV; MODE 0 SYNC / 1 OVL (FA3 IntraWGOverlap). VAR bits: 1 LOADONLY, 2 LOADVT (diagnostics), 4 no
  consumer fence, 8 PROF, 16 FUSE (no pre-kernel), 32 TU (token-uniform split + merge v2), 64 VTR (V^T in its own
  ring). Partials -> wv_merge (= wv8's, PDL).
- `40_r9_frozen_a.py` = `problems/attention_decode/cand_r9_frozen_a.py` (F1, **check bfec3e8ce5f444aa 1.9431x [1.914, 1.972], 16/16, hash MATCH; full v16 135.76, full v32 256.09 us**): board `cand_r8_frozen_a.py` + one wv9
  build (128, 4, 2, 1, 0) for full v16 (s8) and full v32 (s4); every other shape = board route; fallback = the r8
  route per shape.
- `mk_r9lab.py`, `mk_r9freeze.py`, `plan_lab4.py`: generators (copies of problems/attention_decode/r9/).

Judge-H200 results (us incl. 4.7 graph)
- R9-1 55158d1e (lab1): full v16 WV9 s8 NLD2 OVL 134.4 / 136.5 vs h128 162.1 / 163.5 (-17%); full v32 s4 NLD2 OVL
  255.0 / 252.7 vs 300.2 / 297.0 (-15%). LOADONLY NLD1/2/4 3.40/3.93/4.01 TB/s, LOADVT NLD1/2 2.07/3.87 (C1 decode
  3.60). XU: e4m3x2 pack runs beside MUFU. Sliding v16/v32 and full v1 lose with NLD1.
- R9-2 c2081d82 (lab4, 2 loader warps): full v16 SYNC s8 132.3 / 134.2 vs h128 163.4 / 163.7 (-19% / -18%); full v32
  SYNC s4 248.9 / 247.2 vs 300.7 / 298.9 (-17%); TU / OVL / no-fence within 1-2%; **full v1 BN64 OVL s132 21.8 / 21.5
  vs wv8 24.8 / 24.8 (-12% / -13%)**; sliding v16/v32/v1 and full d1 still lose (3 nodes, latency-bound).
  PROF: consumers bind (softmax 1,733 cycles per 128-key tile vs XU floor 1,024; waiting only 364).
- `41_r9_frozen_b.py` = cand_r9_frozen_b.py (**check c94d30f8ae544244 1.9850x [1.955, 2.025], 16/16, hash MATCH; full v16 133.62, full v32 249.67, full v1 18.10 us = BEST**): full v16/v32 SYNC NLD2, full v1 BN64 OVL NLD2 (source wv9_frozen_src.cu).

Rental questions (ncu)
- WV9 full v16 (frozen_b route): consumer stall reasons in the softmax phase (math_pipe_throttle on XU vs short
  scoreboard on the max/sum shuffles), XU / tensor / FMA pipe %, DRAM %; SM clock under load (PROF suggests ~1.6 GHz).
- Loader warps (NLD2): lg_throttle / mio_throttle; LDGSTS request rate; would a third loader warp help?
- PP (inter-WG ping-pong) and PEXP: XU utilization with and without (if R9-3 is inconclusive).
- CLM sliding verify (one node): nsys timeline vs the board's SL; cluster launch overhead at sizes 2/4/8/16.
- `_r9_lab7.py` = r9/cand_r9_lab7.py (R9-3, to launch at 00:00 UTC 10-25): FMASK (mask-free interior softmax; the
  if-converted mask was ~250 of 654 SASS per warp-tile), PP (FA3 ping-pong), PEXP, VTR, FUSE at full v1/v16/v32, CLM +
  FUSE (one-node sliding verify / decode with a cluster DSMEM merge). Source `wv9_lab7.cu`; plan `plan_lab7.py`.

Pre-submit review pointers (41_r9_frozen_b.py)
- Diff vs the board (cand_r8_frozen_a.py): lines 1-3104 byte-identical; then `_TABLE_R8 = dict(_TABLE)` + one
  `_TABLE.update` (3 wv9 entries), a wv9 fallback block in `_choice` (wv9 unusable -> the r8 table entry for that shape),
  `_run_wv9` dispatch + `_fmt` label, the `_WV9_CU` source + `_wv9_module/_wv9_ok/_cid9/_run_wv9`, `_wv9_module()` in
  `_init` (built at import, never inside a capture).
- Kernel: r9/wv9_lab3.cu compiled for (128,4,2,0,0) and (64,6,2,1,0) only (+ emulation equivalents for sm_120). Weights:
  none (attention only); K/V read as given FP8; Q as E4M3 from the board's pre-kernel (same as FA3 / SGLang FP8 path);
  P as E4M3 x 2^8 (as FA3); every key attended (masks only for causal / window ends).
- PDL: only wv_merge is PDL-launched; its ws/wsl loads are ld.global.cg asm volatile after griddepcontrol.wait (SASS:
  only the seq/gate input loads precede ACQBULK). The main kernel is stream-ordered after the pre-kernel.
- cp.async + mbarrier protocol: landed (cp.async.mbarrier.arrive.noinc per loader thread), full (per transposer
  thread after fence.proxy.async), empty (per consumer thread after its wgmma reads completed + per transposer
  thread); racecheck 0 hazards with the synchronous-copy emulation build (-DWV9_SYNC_LOAD), memcheck/synccheck 0.
- Span guard: the board's 0.8-1.25 x tuned span; other shapes keep the board's routes.

## Rental lab (2026-10-25 morning report)
- `_r9b_wv9_wide_lab.py` = `mk_wide_lab.py` output: 41_r9_frozen_b.py + an appended `_table_choice` override that routes
  EVERY full-layer verify shape to WV9 (splits 132 // batch; B1 = the frozen BN64 config). Never submit. Used by
  h200 entry `attention.nx.r9.wide_vs_r9b` (paired `--vs` 41_, every rep checked) and, on small shapes, by the
  racecheck part of `attention.nx.r9.san.wv9`. Local smoke (5070 Ti emulation): B8 ctx 20K / B4 page 16 q_len 4
  kv 1/64 / B1 ctx 30K, `--check all` 3 reps each: all ok; sanitize_one.sh on B2 ctx 3000: memcheck 0, synccheck 0,
  racecheck 4,480 hazards all of the 'invalid memcpy_async synchronization' class (the known false positive), 0 other.
