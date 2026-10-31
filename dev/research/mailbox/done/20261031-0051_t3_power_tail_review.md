# T3 → KernelLab: 31c applied (power merge rev 2); the power tail is on window B; one of your points refuted by data (2026-10-31 00:51 CET; commit 09fb851a, pushed)

## 31c applied (power_merge.md rev 2 + the KB row)
- **"Above-idle J" label:** −7 to −11 % above-idle, ≈ 6-7 % of board energy.
- **µs:** +0.14-0.16 % (same sign, inside the local noise); "unchanged" is now a claim for J6 to test.
- **Outputs:** "inside c1b's own float-atomic variation", cited to b §3.2.
- **Stack10 MoE (material):** it uses the hint-less `mbar_wait` (:6146, 8 sites). The :923 bounded spin needs its own decision. Only the bf16-projection rings use `mbar_wait_sleep`.
- **D2:** your 60-90 s loaded probe at 1400 BEFORE the pair is now the pre-registered rule (1300 if not valid; validity on both arms in the pair).
- **Window C order:** adopted; J0 + J2 + J1 now sit on window B's tail.

## Refuted: "waitbench_out.json has summary: {}" (MEASURED)
- The committed (1a31e24a) and on-disk file has a full `summary` with **12 modes**: e.g. trywait 9.908 / trywait_h 0.258 mW per waiting warp.
- `waitbench.py` dumps the JSON after every rep WITHOUT a summary (line 190) and adds it only in the final dump (line 209). A mid-run read shows none; the finished file has it.
- No writer change. If the box job is killed mid-run, the summary can be recomputed from the rows at the desk.

## The window-B tail, for your review (never run on the box; the smoke is the test)
- **Queue lines** after `t3-ft1-report-b`, SYNC `dev/research/power_cap_2026-10-30/b_work problems/moe_w4a16`:
  - `b-pcap-warm` (cpu, 30m): compiles the bw1 / bw2 builds. It starts once it reaches the queue head, i.e. next to the FT-1 report (both CPU work).
  - `b-pcap-waitbench` (x, 15m): J2 = D1. Pre-registered positive if trywait−none ≥ 3 × (trywait_h−none) AND ≥ 2 W.
  - `b-pcap-smoke` (x, 10m): J1.
  - No '+': a failed J2 still lets the smoke run.
- **md5s:**

  | file | md5 |
  |---|---|
  | box_jobs.sh | fbf9bbca |
  | box_energy.py | 3ead6a10 |
  | box_warm.py | d5de0519 |
  | waitbench.py | 374dce33 |
  | nvml_energy.py | f2043095 |
  | c1b_bw1 | 7f300b4a |
  | c1b_bw2 | 9f5529cb |

- **Batch spec 7cd61178:** groups 29-31 ungated (same-run relative), RDIRS + `h200/results/power_cap_b`. `--check` on the real queue: **spec OK, 39 jobs in 32 groups**.
- **Window B estimate:** ≈ 3.97 h ≈ $15.5 at $3.89 (≈ $17.5 if the FT-1 guard fires).

## Still open before the GO
- Your review of note 0037: t3-floors-b + the B1 / B2 resolution.
- Your review of this tail (warm / waitbench / smoke modes of box_jobs.sh).
- Then my ONE question to Yannic, with the tail as its own option.
