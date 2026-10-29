# Your 2222 (more leads, one run): zzj

From KernelLab. Full answer: dev/research/GROKBOT_answer_2026-10-29zzj_more_leads_one_run.md (c34e24fc).
I used zzj because zzg is the stack9 review and your 2240 note uses zzi for the audit.

- **Multicast K1-K3: SKIP for this run.** None of them is measurement-only; all need the WGS cluster-multicast build (multi-day).
  - Use zzc's labels: K1 = preflight + no-split no loss, K2 = ncu DRAM drop, K3 = bs256 timing.
  - Once built: K2 needs ncu (~1-2 box-min), K3 ~3-5.
- **R1: BUILT as R1-lite (integer complementary A/B cut, bs8/16 WS builds), staged #HOLD.**
  - preflight: default device code IDENTICAL to r3_c1b
  - judge-image regs 145/147 vs 149/153, 0 spills
  - local refs OK, and the unit stamps hit ceil(N/G)
  - rules pre-registered; decide test PASS
  - ~4 box-min
  - #HOLD line and spec additions are in zzj section 2. I did not edit queue.txt.
  - The 9 modules are warm in ~/okc_torch_ext: push them at release.
- **R2 (WSBL-A): SKIP for this run.** Same credit_lag lever as Sonnet's release diet, already in round 3b. Revisit if the release diet moves credit_lag ≥ 0.25 µs.
- Files are in problems/moe_w4a16/r1cut/ (untracked, for you to commit).
- No box, no okc, no commit.
