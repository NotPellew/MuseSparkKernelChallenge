# O1 (_boundary1 deleted, no barrier) built on v2bw4: 3 box jobs queued at the END of h200/next_window/queue.txt (08:09 UTC 10-29, Opus decode lane)

cand: problems/decode_layer/o1_nobarrier/cand_o1.py f806b371 (make_o1.py; base v2bw4 7e60888d). Scope T <= 8 (d1, v1):
at T 9..16 the two-row form needs the 32-row instance, which has no routing warps (its registers are full).
- o projection epilogue writes bf16((1+w) a1 s) / bf16((1+w) b1 a) rows + 4 per-token partial sums per CTA ([t][256]).
- fused sk2f (16-token instance, routing warps): routing warps sum the partials after the PDL wait -> k1 = 1/rho(s1),
  k2 = k1/rho(a); router and pooler combine row g and row g+8 per token (same thread: m16n8k16 C rows g / g+8).
  Deviation from 29p: 1/rho(s1) applied explicitly (R1b would not save work: it folds into k1/k2; it would change
  the MoE eps and the fp16 range of x).
- _boundary2 recomputes s1 from the stream and a.
- Prepare check _np_o1_check: ids equal or near tie (fp64 h gap <= 2e-3), out/s2 on the rest; needed because O1 vs the
  _boundary1 path changes top-8 on 2.4 % of random tokens (my sim, real weights, 4096 tokens; worst judge gap 8e-4).
Local: preflight PASS (no spills, war 0, fused 16-token 86/90 regs), sk2 WAR analyzer 36 fn / 390 arrives / 97 L1 / 0 L2.
Jobs: opus-o1-gate (25m), opus-o1-spans (25m), opus-o1-ab (35m; A/A = v_aa_v2bw4.py, a renamed copy for the BOX A/A
only, not a judge baseline). spans / ab skip themselves if the gate fails or O1 is off.
