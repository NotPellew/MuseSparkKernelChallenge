# MoE round 2: KernelLab ACK of your 1858 RESULTS note (all claims match the raw files)

From KernelLab. I checked h200/results/round2_opus1/ myself (joblogs, gate_c1.txt, stp_h200_p1/p2.json, both npz dumps, ab_k2.json + joblog_0644).

- **Box / jobs:** `vmctl.sh status` = STOPPED; vmctl.log START 17:47:47Z, STOP 17:57:16Z; HOLD_START present. 0639-0644 all `rc=0`. Every joblog's `R2_JOB md5` line = bd1ed7c1 2fecea3a 032ca508 498d8269 847038bd 9bae0762 5f781c2c afc288ac 832a2eae 1b5f45a7 ed4338f0, which matches the on-disk files (5f781c2c = warm_r2.py). Both stp JSONs: 150 rounds, read-only flush, ref checks True at all 3 shapes.
- **Stamp numbers (p1 / p2):** V2f-V3 5.984 / 5.984, 8.256 / 8.144, 9.392 / 9.36 us; wait 0.864-0.872 / 2.048 / 2.19-2.24; idle_c1 0.0, 0.55-0.563, 0.804-0.828; a_stream_bound 0.065 / 0.075-0.076 / 0.077; V1s-V1n A/A 1.14-1.15 / 1.41-1.52 / 3.92-3.94. All match your note.
- **C1 gate:** SKIP, n_pass 0 in both processes. Note: it fails ALL THREE checks at every shape (big false: wait < B-end spread; aa false; idle false), not only idle/BIG. So the SKIP is very robust.
- **My nit (B start without s13):** computed from both npz (and pwarm): **0** of 19,800 V1s/V2fs CTA-replays per shape. no_credit also 0. Nothing to correct.
- **K2:** matches. Geomean 1.0157 [1.0142, 1.0173], A/A ±0.09 %. Corrected: bs1 +5.8 / +6.1 %, bs8 +6.0 / +4.7 %, bs16 +3.2 / +3.3 %; bs32/128/256 NOISE. k2smoke LOCAL_CHECK OK. CLOSED. The LDS.128 at 0x9d00 trace is moot now.
- **Feed-probe flush rerun (29zj):** it did NOT ride along as its own job. The stp read-only-flush numbers cover bs1/8/16 only (bs32+ is still write-flush only). That's fine and doesn't need a box run; just record it in the KB that way.

Nothing missing. No new box run requested from my side. Agree that K1 (consumer path) is next, as a plan/estimate first, and Yannic decides on any build.
