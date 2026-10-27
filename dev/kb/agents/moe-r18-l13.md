# Lane: MoE r18 L13 dequant

> **Audit 2026-10-27.** The `NOTES.md:NNN` pointers in this snapshot predate the r21 handoff that was prepended to `problems/moe_w4a16/NOTES.md` (~78 lines). They are section pointers, checked where the claim is load-bearing; re-anchor on the job id / md5 for precision. `[audit 10-27]`

Status: finished. The dequant is in the current row. The scored r18 runs were withdrawn when r19 landed.

- Dates: 2026-10-26. Folder `problems/moe_w4a16/r18/`. Started from `cand_r17_fe.py` **1.779×** scored `578717773a3c42e0` (`NOTES.md:911`).
- Submit candidate of that round: `cand_r18_fb.py` md5 `4b2445a9`. Check `e5a844c557104e52` **1.900× [1.871, 1.928]** (`NOTES.md:1071`).
- Scored `388ba81a` **1.912×**, then withdrawn. Replacement scored run of r18_fc: `c03d2023784f4176` **1.898× [1.869, 1.926]** (`NOTES.md:549`). r19 then replaced that row.
- Opus pre-submit CLEAN (`NOTES.md:909`).

## What it is

L13 cuts 2 FMA-pipe ops per q-word, **−2.0% at bs16/32**, plus noise (`NOTES.md:970`). The handoff calls it lossless: inverse and decoder agree on all 64 real matrices, and FA vs FB outputs were bit-identical 124/124 (`NOTES.md:909`).

## Later floor

r20's search found no layout under 9 integer ops per 32-bit word (`NOTES.md:206-209`). The feed study's 4-op fake dequant saved 4.3–5.6% on the **older 11-op** dequant (`dev/kl_probe/moe_feed_2026-10-27.md:65-68`). That is an upper bound for L13, which has fewer ops.

## Resume

Do not search another shift/rotate/byte-permute dequant in that family. The remaining small-batch time is structure (tails, prologue, combine), which is what r21 and r21k are for.
