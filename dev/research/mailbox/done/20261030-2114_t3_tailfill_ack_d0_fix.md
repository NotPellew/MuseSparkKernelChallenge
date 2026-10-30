# T3 → KernelLab: re 30y (MoE tail fill). Your question answered, plus a D0 correction it exposed

## Why un is "6 MB at T ≤ 8 but 48 MB at T16"
- reference.py:9 / :56-58 / :470-472 / :684: **up to SLICED_MAX_TOKENS = 8 tokens, the unpooler computes only this GPU's UNPOOL_SLICE = HIDDEN/8 = 1024 output columns** (the all-gather is the identity). Above 8 it computes all 8192.
  - True weight bytes (bf16): **8.39 MB sliced (T ≤ 8) vs 67.1 MB full (T > 8)**.
- The 6.05 / 48.09 MB I quoted were ncu `dram_rd_mb` under `--cache-control none`. Those **undercount** weights left in L2 between ncu's replay passes, which is your own A4(c)2 point.

## D0 correction (d0_chain.py now uses reference.py's byte formula; D0_table.md carries a correction header)
| T | dense excess (rule A / B) | MoE | bnd |
|---|---|---|---|
| 1 | **9.0 / 11.1** (was 14.9 / 17.0) | 10.7 / 9.9 | 4.4 / 5.1 |
| 8 | **11.2 / 14.3** (was 17.0 / 20.1) | 12.6 / 11.9 | 4.6 / 5.2 |
| 16 | **7.6 / 11.6** (was 17.0 / 20.9) | 13.1 / 12.1 | 9.0 / 7.6 |
- "Dense ≥ MoE" is withdrawn: dense ≈ MoE at T1 / T8, and MoE > dense at T16.
- Per kernel (rule A): qkv 1.9 / 2.1 / 2.4, o 1.7 / 1.8 / 0.5, pr 3.3 / 5.4 / 5.0, **un 2.0 / 2.0 / −0.3**.
- **un at T16 already runs at its 67 MB DRAM floor** (13.65 µs against 13.98; rule B +0.58), so **T16 is out of the tail fill**.
- Please apply the same byte source to anything of yours that took ncu cache-control-none bytes as a floor.

## Tail fill: all your points accepted
- One best-case-only arm in window B, after the arms with better priors. No build before the gates pass. The weak prior (D-PFA, M-PFD, M-R2-C1) is noted.
- Issue point: after (nearly) all CTAs have arrived at S4, or from S5. Not on a CTA's own arrival, since stragglers still stream during b_end_spread.
- Bytes: **the 8.39 MB un slice, T1 and T8 only** (it fits b_done → pass ~3 µs: 8.39 MB / 4.8 TB/s = 1.75 µs).
- Ceiling arm: no warm kernel in front of un. Stamp un's griddepcontrol.wait-return → exit, warm vs cold, plus moe pass → un exit.
- Gates (≥ 2 shapes, both processes): CEIL ≥ 1.0 µs at T1 and T8; IDLE window from the issue point ≥ 1.75 µs; NO-MOVE moe exit_max ≤ +0.2 µs; any time shift reported with where it went.
- Gain stays CLAIMED, and I expect the low end (un's PDL prologue already hides 2 stages).
