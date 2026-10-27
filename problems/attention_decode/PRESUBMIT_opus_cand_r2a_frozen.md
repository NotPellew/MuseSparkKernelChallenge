# PRESUBMIT review (Opus): cand_r2a_frozen.py

Job: 8eb3f8034dbb426f (judge check, 1.562x [1.539, 1.586], 16/16). Board file: cand_c1_frozen.py (1.473x).
Status: DONE (2026-10-24). Verdict: CLEAN (4 minors, none blocking). Scripts and logs: /tmp/r2a_review/.

## Confirmed
- [OK, verified] Hash proof: `dev/okc_hash.py 8eb3f8034dbb426f cand_r2a_frozen.py` -> MATCH (status=done).
- [OK, verified] Diff cand_r2a.py (check A b1c44eac, TUNE=True) -> cand_r2a_frozen.py is exactly: TUNE True->False,
  _TABLE filled (12 entries, equal to the [table] line printed by both b1c44eac and 8eb3f803), and the untuned-verify
  routing line (h128 ns0 for full layers at batch >= 8 when _h128_ok, else hyb ns0).
- [OK, verified] Frozen: TUNE is assigned once (line 38, False) and read once (_init, line 2466). _tune, _graph_time,
  _gather_kernel, _sgl_replica, _synth and _self_check are reachable only from _tune. _C1_TRUST is written only in
  _tune. FORCE is assigned once (None). At import: inv_freq table, C1 load_inline build, print [table]. Nothing is timed.
- [OK, verified] Diff vs the board file (cand_c1_frozen.py), K1 Triton code (lines 1-406) is byte-identical. Changes are:
  1. C1 CUDA: dec_kernel gets (a) lazy rescale: `__any_sync(al != 1)` skips multiplying acc/l by exactly 1.0, so the
     result is unchanged; (b) mask/scale reorder: max over the raw s, then `* sc`. With sc > 0 this gives the same
     value, because rounding is monotonic; (c) MASK template so full tiles skip the mask (nval >= 32 means every
     token is valid; decode needs no window mask inside [lo, seq)); (d) POFF = 8: P' = 2^(s - m + 8) <= 256 in f16 and
     lse -= POFF. The offset cancels in o = PV / l and in the split merges, and it gives tiny probabilities 8 more
     binades before f16 subnormals. A P8 (E4M3 P) template exists, but every launch instantiates P8 = false
     (c1_launch lines 1675-1687), so P stays f16. That is finer than FA3's E4M3 P.
  2. New vf_kernel (f16 q, f16 MMAs) and the masked ver_kernel. On the judge both are unreachable: verify outside the
     table goes to FA3 whenever _HAS_FA3 (line 2036), and the table has no c1 verify entry. They are used only locally,
     without FA3.
  3. Q128/O128 flags in _pre_kernel/_post_kernel and the new _run_h128. With the flags off, the hyb path is unchanged.
- [OK, verified] h128 math (proof). The cache is [pages, page, Hkv=2, 64] contiguous, so view(pages, page, 1, 128) gives
  row r = [K0[r] | K1[r]]. _pre_kernel (Q128) writes q8[t, h] = [q_h, 0] for h < 8 and [0, q_h] for h >= 8
  (grp = h // (HQ/HKV), lines 1796-1799), and it writes all 128 bytes of every head. So
  S[h, r] = q_h . K_grp(h)[r] + 0 . K_other[r] = the GQA score of the reference (q.view(hkv, group, 64), head
  h -> kv head h // 8). The zero half adds exact +-0: E4M3 has no inf, and our stores saturate, so no NaN.
  Softmax is per row (one row per q head and token), so heads do not mix. O[h] = P[h] V_row = [P V0 | P V1], and
  _post_kernel(O128) reads the half grp(h) (line 1818). Scales: softmax_scale is passed explicitly (not FA3's
  1/sqrt(128) default). k/v_descale is expand(batch, 1), which matches FA3's (batch, num_heads_k = 1); kv_scale is one
  scalar for both heads, so this equals the baseline's (batch, 2) descale. scheduler_metadata = None, which is needed
  because the step's metadata is built for hdim 64 / 2 kv heads. q is the same E4M3 of the normalized q as the
  baseline, KV stays FP8, every key is attended, and P is FP8 inside FA3 as in the baseline.
- [OK, verified, local] h128 vs hyb glue through the same exact-fp32 FA3 mock, same inputs (/tmp/r2a_review/h128_vs_hyb.py):
  outputs equal up to fp32 summation order (rel 7e-10 to 9e-5; at most 26 of 131072 bf16 elements differ by 1 ulp),
  and the cache writes are byte-identical. This also holds with an adversarial cache (kv head 1's K/V x50,
  saturated): rel 7e-6 to 7e-5, so no cross-head leak. (Both paths fail the reference check identically on the x50
  data, which is an artifact of the perturbation.)
- [OK, verified, local 5070 Ti] harness_ad --set all --graph: 39/39 shapes pass eager + 2 fresh-input graph replays.
- [OK, verified, local] test_r2 --force none (judge routing, FA3 mocked with argument asserts): 39/39 pass. Routes: scored
  full v16/v32 -> FA3 (128, 1 kv head, ns 16/8); nearby B24 ctx60K full verify -> h128 ns0; every other verify -> FA3-64 hyb
  (dp -> hkv 16); decode never calls FA3. test_r2 --force h128:0: 39/39 pass (dp falls back to hyb).
- [OK, verified, local] 8 extra h128 shapes, judge route + forced h128, all pass: B8 full verify ctx80K (heuristic h128
  ns0), B8 ctx6000 page 64 edges kv_scale 1/64, B16 ctx30000 page 64 kv_scale (span guard -> h128 ns0), B16 ctx80K
  page 1 kv_scale (table h128 ns16 + descale), B32 ctx100K edges, B12 page 16 q_len 3, B9 ctx 1, and B10 sliding verify
  edges kv_scale (route hyb; forced h128 with window also passes).

## Per-shape: check 8eb3f803 vs the board file (check 9b50b8b9 and scored run 98d1f966)
| shape | board us (x) | 98d1f966 us (x) | r2a_frozen us (x) | ratio vs board |
|---|---|---|---|---|
| decode 1 sliding | 10.46 (1.961) | 10.39 (1.966) | 10.15 (2.012) | +2.4% |
| decode 1 full | 18.74 (1.670) | 18.85 (1.666) | 19.15 (1.649) | -1.2% (K1 code+config identical; raw 23.07 vs 23.01/23.14 us: noise) |
| decode 16 sliding | 14.60 (1.828) | 14.91 (1.805) | 14.72 (1.823) | 0 |
| decode 16 full | 96.33 (2.087) | 96.02 (2.083) | 95.04 (2.114) | +1.4% |
| decode 32 sliding | 17.25 (1.851) | 17.03 (1.834) | 17.88 (1.770) | **-3.5 to -4.3%** (see issue 1) |
| decode 32 full | 185.94 (2.068) | 184.34 (2.083) | 186.34 (2.057) | -0.5 to -1.2% (noise) |
| verify 1 sliding | 18.87 (1.198) | 18.73 (1.204) | 18.95 (1.209) | +0.5% |
| verify 1 full | 30.03 (1.209) | 30.09 (1.210) | 30.15 (1.202) | -0.6% |
| verify 16 sliding | 24.53 (1.209) | 24.18 (1.206) | 24.38 (1.200) | -0.6% |
| verify 16 full | 197.85 (1.034) | 197.98 (1.037) | 160.81 (1.274) | **+23%** (h128 ns16) |
| verify 32 sliding | 29.91 (1.165) | 29.86 (1.152) | 30.06 (1.154) | -0.5% |
| verify 32 full | 381.24 (1.020) | 380.28 (1.021) | 296.70 (1.311) | **+28%** (h128 ns8) |
Load speedups (board -> r2a_frozen): d1 1.850 -> 1.868, d16 2.008 -> 2.024, d32 2.023 -> 1.995, v1 1.202 -> 1.207,
v16 1.080 -> 1.252, v32 1.047 -> 1.275.

- [OK, verified, local] compute-sanitizer memcheck / racecheck / synccheck: 0 errors, 0 hazards (/tmp/r2a_review/san2.py).
  It covers the new dec_kernel (the table's c5120/g32 and c256/st2 configs, a 2-level tree c128/g2, page 64 with
  partial tiles), vf_kernel, the masked ver_kernel, and the h128/hyb pre/post kernels (mock FA3). Each config is called
  twice; the outputs are finite and bit-identical across calls, so the counters reset.
- [OK, verified] The H200 profile of 8eb3f803 shows dec_kernel<4,3,false> and <4,2,false> (P8 = false), which is the
  intended table.

## Issues (none blocking)
1. minor, verified (measured on the judge). decode 32 sliding is slower than on the board: 17.88 us, paired 1.770
   (check A b1c44eac: 17.36, 1.809) vs the board's 17.25 / 17.03 us (1.851 / 1.834; check 2: 1.821). The raw medians
   are 21.55-21.63 vs 21.06-21.10 us, about +2.5%. Two things changed: the table moved sB32L1 from c512/st3 (old
   dec_kernel) to c256/st2 (new dec_kernel), and the dec_kernel itself changed. Locally (5070 Ti, graph replay,
   5 x 40 reps) the new dec_kernel is about 1% slower than the old one at equal config (c512: 36.88 vs 36.37 us;
   c256: 40.66 vs 40.27 us). Effect: d32 load 2.023 -> 1.995, about -0.23% on the geomean, inside the CI. Fix (only at
   the next re-freeze, not worth a check alone): A/B on the H200 the board's c512/st3 on the old dec_kernel (the
   lazy rescale behind a template flag) against the new kernel for sB32L1.
2. minor, unverified (inferred from H200 data, no H200 here). The untuned-verify h128 route gates only on
   `batch >= 8` and has no span condition (line 2042). Check A measured h128 vs hyb at 2048 keys (the sliding
   shapes are the short-context analogue): +6.3 us at B1, +6.3 us at B16, +3.2 us at B32. At 80K keys h128 saves
   38 / 86 us. A nearby full-layer verify at B8-16 with ctx below about 10-20K would therefore take h128 and run about
   10-25% slower than hyb: roughly SGLang parity to about 5% slower than SGLang, where hyb would be about 1.2x faster.
   Not drastic, and no judge test hits it: all full-verify tests are B <= 4 or dp. Fix at the next re-freeze: add a
   span condition, e.g. `span >= 32768` with span = page_table.shape[1] * page_size, to the h128 heuristic.
3. minor, verified (reviewability, not a rule break). The file keeps the whole tuning harness behind TUNE = False:
   about 400 lines (_tune, _graph_time with CUDA events and synchronize, _sgl_replica importing SGLang's
   store_cache / FusedQKNorm / rms_norm_gate, the calibration _gather_kernel, _synth, and the
   STAGE1/C1_CHUNKS/H128_SPLITS/CHECK2 tables). The module docstring (lines 17-18) still says "at import, time candidate
   configs per scored shape ... and use the winners". The dead P8 (E4M3-P) template is also still there. None of it
   runs: TUNE is assigned once and read once, and P8 is never instantiated true. So the file is frozen by
   definition, but a human reviewer reads the docstring first, and the board file had all of this stripped. Fix at
   the next re-freeze: cut it as freeze.py did for c1 (the tuning section, the TUNE constants, the `if TUNE` block,
   `import math`, and the docstring paragraph). It needs a new check, so do not spend one on this alone.
4. minor, verified (carried over from REVIEW_EARLY #1). `_attn_torch` and `_attn_torch128` (lines 1840, 1896) have a
   host sync (`int(data["cache_seqlens"][b])`) and a value-dependent loop. They are unreachable on the judge:
   FA3 is present, and without FA3 and with FORCE None, hyb/h128 are rerouted to K1 (line 2047). They are now two
   functions instead of one. Same fix as before: delete them together with FORCE at the next re-freeze.

## Residual risk (not issues)
- On the judge, h128 has run only on the scored shapes (page 1, kv_scale 1, ns 16/8; checked on every timed call). A
  nearby rerun with page 64 or kv_scale 1/64 at B >= 8 full verify would be its first use of FA3 hdim-128 with
  descale (batch, 1) or page 64. The arguments meet FA3's contract (CHECK_SHAPE(k_descale, batch, num_heads_k = 1);
  page size is the same runtime parameter that the hyb tests already exercise at page 64), and the mock passes these
  shapes, so the risk is low.
- B8 full verify at 80K (heuristic h128 ns0) has not been timed on the H200. At B1 h128 loses 5.6 us; at B16 it wins
  38 us; B8 should win or tie.

## Verdict
CLEAN. No blocker or major under either lens. The h128 path is the same math as FA3's 64-dim call (proved, and
matched bit-for-bit up to fp32 summation order locally, including an adversarial cache). Routing is config/shape-only,
nothing runs at import beyond the C1 build, and the gain (+6.1% geomean: v16 1.08 -> 1.25, v32 1.05 -> 1.28) is real
and upstreamable. The four minors are for the next re-freeze. None justifies a check on its own.
