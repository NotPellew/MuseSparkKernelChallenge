# moe_w4a16 round 10 pins (stage A agent, 2026-10-25)

- **08_r17_fe.py = problems/moe_w4a16/cand_r17_fe.py (md5 a4dbc158): FD + bucket 512 = a4k1L3 (DEFAULTS only;
  same build source / SASS as FD). Exact-file check 0c5cbce7f30d48c7 = 1.796x [1.769, 1.823], 5/5, prepare 45.9 s
  (bs1 2.253 | bs16 1.710 | bs32 1.450 | bs8 1.745 | bs128 1.835 | bs256 1.874). THE stage-A submit candidate**
  (scored shapes = FD's kernels: 3 samples 1.787 / 1.781 / 1.796; nearby 362-724 -6..-7% vs FD/board).
  Local gate (sm_120, 05:29 UTC): eager + graph all shapes x2 OK; judge-like replays 20 x 28 sizes (1..1100 incl.
  skewed) + 100 x 7 risky sizes OK, rdy 0 after every replay; DFL slow-producer poison 0/5 (NOPOLL control 5/5);
  racecheck 0 hazards, synccheck 0 errors, memcheck 0 errors (but locally the a4 K1 does not fit sm_120's 99 KB smem
  at bs >= 40, so buckets 256/512 ran fallback3 there; a4 is judge-validated only). Logs /tmp/r17_gate_fc.log, /tmp/r17_gate_fe_jl.log,
  /tmp/r17_gate_san.log. Rental item worth adding: FE judge-like replays + compute-sanitizer on sm_90a (the a4 DFL K1
  and the DFL kernels on the real H200 path), nearby 384-1100.
- 09_r17_fd.py = problems/moe_w4a16/cand_r17_fd.py (md5 0fedbddb): FC + bucket 256 = a4k1L3** (dequant-once K1
  KS2 RB2 <= 32-token adaptive tiles at 1 CTA/SM + board K2, DFL3). Exact-file check 2b216b27c0224dca = 1.787x
  [1.760, 1.814], 5/5, prepare 46.3 s (bs256 1.842). (superseded by FE: same scored kernels) In-prepare a4k1L3: bs256 -11.7 us,
  bs192 -7.4, bs384 (512 bucket, board config) -22.0.
- 10_r17_fc.py = problems/moe_w4a16/cand_r17_fc.py (md5 28aeaecd): board cand_r15_f1 + DFL (lean lazy-flush PDL
  dataflow: K1 releases per-expert task counters in each CTA's last FL tasks, K2 acquire-polls its task's expert
  instead of griddepcontrol.wait, K3 resets) at buckets 8/16/32 (FL 2) and 128/256 (FL 3); bs1/512/1024 = board.
  Exact-file check e529cd5af89d406c = 1.785x [1.758, 1.812], 5/5, prepare 46.1 s. Every kernel's sm_90 SASS is byte-identical to either the
  board's or FB's (checked). Superseded by FD / FE.
- _r17_fb_FA_bs1_loses.py = cand_r17_fb.py (md5 ac997777): FC + FA (bs1 K2 KS8xRB2). Check a6714416 1.752x; FA's bs1
  lost 6.5% on the judge (2 of 2 runs) though it won in-prepare on synthetic routings -> do not submit.
- _lab_r17f.py = problems/moe_w4a16/r17/cand_r17f_lab.py (md5 eeba51fa): unchecked stage-B / rental lab: decode
  K1 x K2 pairs re-tuned under DFL2, DFX (DFL + K2 poll elision via a K1-done counter; new code, local gate
  r17/gate_r17f.sh), bucket 128 adaptive 16-token tiles, bs1 pairs over 7 routings, bucket 1024 a4k1L3 / a4XL3.
  Timed = FE's table. Never submit.
