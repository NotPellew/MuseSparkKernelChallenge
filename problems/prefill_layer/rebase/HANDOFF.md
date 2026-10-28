# Prefill rebase handoff

Updated 2026-10-28 05:28 UTC. **FROZEN.** Do not submit. Do not edit `cand_vj_base.py`. No hard file. The review guide is the top of `NOTES.md`.

Job `0211-prefill-sync5` ran synccheck on the frozen file with the cuBLASLt sweep and the FlashAttention validator skipped, and with `--kernel-name-exclude regex=flash`. Sliding `q_len` 300 and full `q_len` 753 both returned `SYNC_DONE ok=True` and printed no divergent barrier. The page-64 outliers shape was still inside the sanitizer when the 45 minute timeout fired (`rc=124`). That shape is unchecked. An earlier run (`0208`) died in prepare's FlashAttention reference at `FlashAttnFwdSm90+0xc670`. That barrier is the upstream library, not one of the 34 `named_bar_sync` sites. No K1 edit. No second judge check.

Earlier status, 2026-10-28 00:54 UTC. Ready for one efficiency review and two correctness reviews.

## Done

- `cand_vj_base.py` md5 `9a3884c8f5ac016e35815c6e7c337851`. Unmodified vjeux kernel, Apache-2.0 header, `prepare_s` print. Check `76bc6f9c3f55495d` **pass 1.7917× [1.765, 1.819]**, score_us 216219.57, prepare_s **54.248**, 5/5. **−0.35%** vs published 1.798× (inside 3%: NEUTRAL). About +19.6% vs our board 1.4986×.
- Barrier audit is in `NOTES.md`. The 34 `named_bar_sync` calls are not the two-PC aligned-barrier defect. No K1 edit. No cooperative launch added. Stay on commit `3fa2f6b`.

## Next

1. Orchestrator: one efficiency review and two correctness reviews. This lane does not submit.
2. No hard file. The check passed, and the barrier audit found no K1-style defect.
3. MoE `0115` and attention `0116` both finished REAL LOSS (see those HANDOFF files). This prefill base stays frozen. A hard prefill file waits until the MoE and attention hunk A/Bs land.

## Checks used

| when | id | file | result |
|---|---|---|---|
| 2026-10-28 00:49 UTC | `76bc6f9c3f55495d` | `cand_vj_base.py` | **1.7917× [1.765, 1.819] pass, FROZEN**, prepare_s 54.248 |

Post-midnight cap is 6, used 1, through 2026-10-29 00:00 UTC. One team judge job at a time.
