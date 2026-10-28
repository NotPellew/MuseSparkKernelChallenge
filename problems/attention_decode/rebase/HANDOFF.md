# Attention rebase handoff

Updated 2026-10-28 00:52 UTC. **FROZEN**. Do not submit. Do not edit `cand_vj_base.py` (check `8b38dff903be45ae`) or `cand_vj_hard.py` (check `300271652ea243a0`). The review guide is the top of `NOTES.md`. The 2% judge band is no longer the loss test: job `0116-ab-attn-h` is 5 paired blocks of the hard file against the base, plus an A/A control, verdict from `dev/tools/abstat.py`. A REAL LOSS, overall or on one shape, reopens this freeze.

## Done

- `cand_vj_base.py` md5 `5c05547772c26067c09f69a5276f0a09`. Unmodified vjeux kernel, Apache-2.0 header, no `prepare()`. Check `8b38dff903be45ae` **passed 2.5530× [2.515, 2.603]**, score_us 1475.26, 16/16, no `prepare_s` (no setup record). −1.09% vs published vjeux 2.5810× (inside 2% noise). Above our board 2.2469×. Per-shape table is in `NOTES.md`. The monitor has exited.
- Atomic-then-zero audit: intra-kernel order is the CUTLASS semaphore (`OKC_MERGE2`/`OKC_MERGE3` default on). Cross-replay remains a soak question. Do not rewrite the merge unless a 2000-replay soak misses.
- In-grid spins run only when `p.coop` is set. The host drops that flag when occupancy cannot cover the grid (`OKC_COOPGUARD`). The non-cluster, non-PDL launch is still a triple-chevron, not `cudaLaunchAttributeCooperative`. Adding the attribute only on launches that already set `q.coop` does not change the finalize path. Time it on the H200 before a judge check: several coop shapes are near 11 µs.

## Hard file (frozen)

`cand_vj_hard.py` md5 `87b4ea6fd6bf4c6d5d80642be7d4565b`. Check `300271652ea243a0` **pass 2.5678× [2.529, 2.606]**, score_us 1466.75, 16/16, no `prepare_s`. **+0.58%** vs base 2.5530× (NEUTRAL). −0.51% vs published 2.5810×. Content hash `b910d597b36f544ccf386076265ce1d7c09e5f3f1f04a5e48d20693de8589bd5`.

K2 and K3 only. K5 is not applied (decode jobs 0041 and 0050). H200 `0063` showed only the upstream flat-kernel barrier class. `0069` ratios 1.0135, 0.9949, 1.0098, 0.9958, reference soak passed.

## Next

1. Orchestrator: one efficiency review and two correctness reviews of `cand_vj_hard.py`. This lane does not submit.
2. MoE `cand_vj_hard2.py` stays frozen (`37b6ba05f30f4ce0`). Do not edit it.
3. Prefill base check is next, one job, after this attention check has finished. F-d stays off until a paired lab ratio is ≤ 0.97.

## Checks used

| when | id | file | result |
|---|---|---|---|
| 2026-10-27 23:25 UTC | `8b38dff903be45ae` | `cand_vj_base.py` | 2.5530× pass, no prepare_s |
| 2026-10-28 00:36 UTC | `300271652ea243a0` | `cand_vj_hard.py` | **2.5678× [2.529, 2.606] pass, FROZEN**, no prepare_s |

Post-midnight cap: 6, used 1, through 2026-10-29 00:00 UTC. The pre-midnight leftover expired at midnight.
