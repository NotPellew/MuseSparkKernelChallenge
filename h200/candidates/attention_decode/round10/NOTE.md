# attention_decode round 10 (2026-10-25 03:15 UTC -): merge tail, sliding verify on WV9, TU, prepare time

Base: `cand_r9_frozen_b.py` (check c94d30f8 1.9850x). Generator: `problems/attention_decode/r10/mk_r10.py`; new kernel
source `r10/merge_t.cu` (merge_t / merge_tu). Labs: r10/mk_r10lab3.py (R10-2), r10/mk_r10lab4.py (R10-3/4).

Files
- `50_r10_frozen_c.py` = `problems/attention_decode/cand_r10_frozen_c.py` (md5 e0f8a48c), **check c1916ceb 2.0150x
  [1.985, 2.045], 16/16, content_hash MATCH**; two more samples of the same routes inside lab checks: 2.0384 (287858ae),
  2.0270 (67d1cefb). = frozen_b + (1) 5 load_inline builds -> 2 (M1 = C1 + SL + WV, M2 = WV8 + WV9 + merge_t; sources
  unchanged, SASS identical; separate builds as fallback; judge builds 72-87 s instead of 195 s), (2) merge_t (warp per
  row, one wave) instead of wv_merge (one 256-thread CTA per row, 5-10 waves) at full v16 / v32: 133.6 -> 123.6 us,
  249.7 -> 230.5 us, (3) sliding verify B32 on WV9 BN64 OVL s4 + merge_t: 26.0 -> 20.7 us; untuned sliding verify
  B24-40 on WV9 s(128 // B) + merge_t; every sliding WV9 route falls back to SL without merge_t.
- `51_r10_frozen_d.py` = `problems/attention_decode/cand_r10_frozen_d.py` (md5 614f41d1): F-c + full v16 / v32 on TU OVL
  s132 + merge_tu (lab: x1.02 / x1.05 vs F-c's static + merge_t; 1.9-2.8x at mixed spreads, where static WV9 lost to
  h128) + full-layer verify outside the table on WV9 (B1 BN64 s132, B2-4 static s(128 // B), B5-32 TU OVL + merge_tu).
  **Exact-file check 4a2709e2 2.0338x [2.003, 2.064], 16/16, content_hash MATCH** (full v16 121.13, full v32 222.32).
  Local emulation caveat: merge_tu got the logical BN (128) while the sm_120 emulation runs BN64 -> local TU replays
  fail; sm_90a is consistent (judge: 0 bad). Fixed in the generator (tu_bn = _cid9(c) & 255); a re-freeze needs it.

Judge-H200 lessons (labs 41c942ba, 67d1cefb; every replay reference-checked, 0 bad in ~4,000 replays)
- wv_merge's tail at B16/B32 (~11 / ~20 us) was the merge's grid (B*L*16 CTAs at 3/SM behind a kernel that holds the
  whole register file), not its math; merge_t leaves ~3 us (main kernel alone is only 1-2% faster).
- The same tail had made WV9 look 1.45x slower than SL on sliding verify; with merge_t WV9 wins at B >= 24.
- Static splits (s = 128 / B) lose to FA3 when lengths are mixed (longest request = 4 x ctx); TU fixes it.
- merge_tu walks a request's partials in chunks of 8: fine at B >= 5, slower than static + wv_merge at B <= 4.

Open for the rental / stage B
- Sliding v32's _pre_kernel shows 4.8 us in the F-c profile (full v32: 1.9 us): time _pre alone (sliding vs full);
  a cheaper q/k RoPE prologue (or FUSE) would also make WV9 win sliding v16 (tie today).
- ncu on WV9 consumers (softmax+pack ~1.5-1.7k cycles per 128-key tile vs XU floor 1,024) is still open.

Pre-submit review pointers for 51_r10_frozen_d.py (diff vs 41_r9_frozen_b.py: 11 hunks, 352 lines; generator
`problems/attention_decode/r10/mk_r10.py --sliding-wv9 --tu-ovl-cfg --tu-ovl-routes --widen`)
- 3107-3108: _TABLE updates (fB16L8 / fB32L8 -> wv9 (132, (128, 4, 2, 1, 32), 't'); sB32L8 -> wv9 (4, (64, 6, 2, 1, 0),
  't')). 3158: _choice's wv9 fallback also when a sliding WV9 route lacks merge_t (-> the r8 SL route, lesson 6).
- 3179-3199: _choice0: untuned sliding verify 24 <= B <= 40 -> WV9 BN64 OVL s(128 // B) + merge_t (needs _mt_ok);
  full-layer verify outside the table -> WV9 (B1 s132 BN64; B2-4 static BN128 SYNC s(128 // B); B5-32 TU OVL +
  merge_tu, needs _mt_ok); h128 / hyb as before otherwise. _wv9_ok still gates tp8 heads, q_len, pow2 pages, window.
- 3440: label only. 6558-6566: WV9_CFGS += X(128, 4, 2, 1, 32) (TU OVL; emulation twin (64, 3, 2, 1, 32)).
- 6697-6720: _run_wv9: merge choice (static: ns <= 16; TU: batch <= 32; both need M2), wv9_launch(..., nomerge = 1)
  then wv9m_launch (PDL) with seq / window / tu_bn.
- 6726-7032: _MT_CU (merge_t<4/8/16>, merge_tu<8>, wv9m_launch), _M1 / _M2 combined builders, _mt_ok. Check: only
  inputs (gate row, v_scale, seq) are loaded before griddepcontrol.wait; ws / wsl only after, by ld.global.cg asm
  volatile (sm_90a SASS: LDG.E.STRONG.GPU after ACQBULK); merge_tu's slot range = wv9::tu_scan's (off_b, n_b);
  clamped (weight-0) reloads past n_b; warp-uniform early return after the wait; full-mask shuffles.
- 7039-7042: _init builds M1 then M2 first; the per-source builders return the combined module or build separately.
- Sanitizer (local emulation, merge_t): memcheck 0, synccheck 0, racecheck 0. merge_tu has not been under the
  sanitizer yet (queued with the local gate); TU kernel = R9 source (judge-run in R9-2 and the r10 labs).

52_r10_frozen_e.py = problems/attention_decode/cand_r10_frozen_e.py (md5 ebc0f6f2), **check 5ac71a49 2.1023x [2.071, 2.149],
16/16, content_hash MATCH = BEST** (sliding v16 15.68, sliding v32 19.10, full v16 119.68, full v32 220.05; full d16/d32
91.45 / 179.79 drew fast: code-identical C1, so ~+1.3% of the 2.10 is draw; paired estimate ~2.05-2.06). Generator
`mk_r10.py --sliding-wv9 --tu-ovl-cfg --tu-ovl-routes --widen --pre-r --sliding16-wv9 --admit`. Diff vs 51 (F-d), all
Python (every CUDA source string byte-identical to F-d's, so the judge-checked sm_90a SASS):
- line 28: `_IMPORT_T0` (prepare-budget clock). 3111: sliding verify B16 table entry -> wv9 (8, (64, 6, 2, 1, 0), 't').
- 3182-3185: untuned sliding verify rule 24..40 -> 16..40 (comment updated with the R10-5 numbers).
- 6703-6725: merge_tu's tu_bn = _cid9(c) & 255 (the compiled BN; identical on sm_90a, fixes the sm_120 emulation);
  q8 = _pre_r(data) for every WV9 route.
- 7038-7114: r10/pre_r.py (_pre_kernel_r + _pre_r; bit-identical to _pre_kernel locally on 6 shapes) and the admission
  block (_BUILD_EST, _PREP_DEADLINE_S = 270, _admit). 7121-7136: _init builds M1 -> C1/SL/WV -> M2 -> WV8/WV9, each
  admitted (elapsed + 1.35 x est <= 270 s); simulated worst case 250 s (r10/sim_prepare.py; F-d 333 s, frozen_b 262 s).
- Judge evidence: R10-5 (ff0698ab) scored part = F-e minus the B16 sliding routes and the admission: 2.0351x, 16/16;
  sliding B16 on WV9 + _pre_r x1.052-1.079 vs SL on 4 shapes (0 bad).
