# decode_layer round 10 (stage A, 2026-10-25 03:15 -> 10:30 UTC; checks only, never submitted)
Board decode_layer = cand_o8a_frozen.py 1.686x (d31ad0dd). Details: problems/decode_layer/NOTES.md (ROUND 10 STAGE A).

CHECKED (exact file, content_hash MATCH):
- 10_cand_o9i_frozen_CHECKED_1.715.py = problems/decode_layer/cand_o9i_frozen.py (md5 4e054ab0).
  O9-11 0ce7724fd4824463: 1.7146x [1.689, 1.740], 13/13, prepare_s 184.4 s on a slow node (o9h was 294.2 s).
  = o9h kernels/plans/routes (WV9 at T8f/T128f/T256f) with 2 combined CUDA builds instead of 5. BEST PLAIN FILE.
  Pre-submit: o9h review (PRESUBMIT_opus_r9.md) NEEDS FIX B1 only (prepare time) -> fixed here; the fix stage
  re-verified o9i (SASS identical, local gates). Needs a short diff review + Kimi second opinion before a submit.
- 90_cand_o9i_cz_CHECKED_1.713_PENDING_YANNIC_APPROVAL.py = cand_o9i_cz_frozen.py (md5 22562c08), compressed twin
  (lossless 12-bit lskc pooler/qkv at T1/T8/T16 + unpooler T16; window guard; cz skipped past 250 s of prepare).
  O9-12 99d9b43f5b6a4bb0: 1.7132x [1.687, 1.739], 13/13, prepare_s 169.2 s on a fast node (~228 s expected on a
  slow node). cz shapes x1.012 paired vs O9-11, unchanged shapes x0.987 (draw); net cz value ~+0.5-1% overall.
  Compression for decode_layer needs Yannic's approval.

UNCHECKED (local gates only; for Monday). Each = previous + one port; all on o9i (the MoE FA port was dropped: the
MoE track refuted FA on the judge).
- o10b (problems/decode_layer/cand_o10b_frozen.py) = o9i + attention r10 merge_t (warp-per-row WV9 merge) at T128f/T256f.
- o10c = o10b + attention F-c's sliding verify B32 route (T256s: WV9 BN64 OVL s4 + merge_t; fallback SL v2 n7).
- 21_ o10d (md5 0bbca6b3) = o10c + attention F-d's TU OVL s132 + merge_tu at T128f/T256f (fixes the mixed-spread
  loss of the static split; tu_bn fixed for emulation builds as attention found later).
- 22_ o10e (md5 10015feb) = o10d + MoE track's r17_fe (DFL lazy-flush PDL dataflow + a4k1L3 at 256; their check
  0c5cbce7 1.796x vs board 1.741x). MS kernels SASS-identical to the MoE track's FE build. The biggest expected gain
  (~+1-1.5% geo). Local gate in progress at writing time (see NOTES.md).
- 93_ / 94_ = cz twins of o10d / o10e (need approval).
- _lab13_o10e_CHECK_ONLY.py: Monday's lab check = o10e timed + in-prepare paired A/B (DFL on/off per bucket,
  TU vs static merge_t vs wv_merge, sliding WV9 vs SL2, mixed-spread TU vs static vs FA3 h128).
Twin recipe: python make_cz9.py <plain> problems/decode_layer/o8/_lab_cz2_o8c.py <out>; python cz_guard_o9i.py <out>.
Stack recipe (from problems/decode_layer): make_o10b.py cand_o9i_frozen.py o10/merge_t_r10.cu cand_o10b_frozen.py;
make_o10c.py cand_o10b_frozen.py cand_o10c_frozen.py; make_o10d.py cand_o10c_frozen.py o10/merge_t_r10fd.cu
cand_o10d_frozen.py; make_r17ms.py cand_o10d_frozen.py cand_o10e_frozen.py; make_o10lab.py cand_o10e_frozen.py <lab>.
- 93_/94_ cz twins use PREP_CZ_BUDGET_S 225 (o9i_cz: 250): with o10's ~195 s slow-node plain prepare the cz part (~43 s) would otherwise be allowed to end near 293 s.
