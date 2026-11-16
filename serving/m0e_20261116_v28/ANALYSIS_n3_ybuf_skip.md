# v28 run: why N3 `ybuf_skip` was not caught at T = 16,384

Read-only analysis (builder, 2026-11-16). Nothing sealed was changed and nothing was re-run. Inputs: v28's run
`h200/results/m0e_20261116T090449Z/raw_results/50_v2e/` (`num/run/stage_num.json`, `v2e_report.json`), the sealed probe
`box/v2e_probe.py` and the sealed patch `patch.diff` (v2e eaeb7407). Labels: MEASURED (from the records),
SOURCE-READ (code), CLAIMED (inference).

## Verdict: class (a), the harness plant is a no-op at 16,384

At 16,384 the plant ran, but skipping the copy changed nothing. The rows it skipped still held the identical values
written by the previous call on the same input, because the regroup buffer `y` is uninitialised memory that the caching
allocator hands back. At 8,192 that memory had been overwritten in between, so the same plant was caught. v2e's copy is
needed: it is not dead or redundant (b). Nothing points to a v2e defect (c).

## Evidence

**1. The plant took effect, on real routes (MEASURED).**
- `defects.ybuf_skip.applied` is 384 in all 32 cases (8 items x U/S x 8,192 / 16,384), so the second call of
  `copy_route_rows` was intercepted and its 384 rows were not copied (`box/v2e_probe.py:444-449`).
- Each case is one pass (`plan_rows` 17,024-23,168 at 16,384; 8,832-11,840 at 8,192), so the skipped launch is rows
  384-767 of that pass (`patch.diff:2797-2811`).
- Those rows carry real routes, not padding. L59.r0 16,384 U: the slots of local experts 0 and 1 (501 and 527 routes);
  16,384 S: inside expert 1's 3,799 routes; 8,192 U: experts 1 and 2 (242 and 256 routes). Rows are 64 x ceil(routes /
  64) per expert, from the records' `counts`.

**2. At 16,384 the defect output is identical to clean G (MEASURED, 16 of 16 cases).**
- For every item and set, `defects.ybuf_skip.DL.num == GL.num` and `DL.rowmax == GL.rowmax`, bit for bit. So
  G_defect equals G (both are compared with the same L).
- d(G_defect, L) is 2.3e-4 to 3.6e-4, exactly d(G, L). Against it, 25 x d(L, M) is about 7.9e-3 to 9.9e-3. (d(L, M)
  itself is about 4e-4; the brief's "25 x d(L, M) of about 4e-4" is d(L, M) alone.)
- At 8,192 the same plant gives d(G_defect, L) = 0.22 to 0.28 in 16 of 16 cases, about 25 times over the bound. That
  is the expected size for 384 lost route rows.
- The other two defects are caught at both shapes (L59.r0: pos_shift d 0.85-1.06, slot_swap d 0.14-0.18). The FAIL
  list holds only `ybuf_skip` at 16,384 (16 findings; `v2e_report.json`).

**3. Why skipped rows can hold the right values (SOURCE-READ).**
- `y = torch.empty((regroup_rows_cap(m), 4096), float32)` (`patch.diff:2790-2792`) is uninitialised. Each launch's kernel
  writes `ybuf` (a persistent scratch slice, `:2793`), then `copy_route_rows` copies it to `y[a:b]` (`:2753-2756, :2811`).
  The finalize reads only rows that `pos` names, all of them written by this call's launches (`:2812`).
- `regroup_rows_cap` is 24,576 rows at both shapes (any m >= 2,820; v2e REPORT section 4b), so `y` is 402,653,184 B at
  both.
- `num_case` makes these calls in order (`box/v2e_probe.py:714, 727-735`):
  1. clean G;
  2. the `pos_shift` defect, which changes only `plan.pos`, so its kernel computes exactly the same `y` rows;
  3. `pair_stats(gd, lo_out)`;
  4. the `ybuf_skip` defect.
- The WGS kernel is deterministic (fixed-order stream-K: B1 and K1 bit-identical in v27 and v28). So the `pos_shift`
  call leaves the correct `y` rows in the 402,653,184-B block it frees.

**4. Why the two shapes differ (CLAIMED from the allocator's best-fit reuse; it fits every measurement above).**
- Between the `pos_shift` call and the `ybuf_skip` call, `pair_stats` allocates FP64 copies of [T, 4096] outputs
  (`box/v2e_probe.py:294`): 268,435,456 B at 8,192 and 536,870,912 B at 16,384.
- **At 8,192** they fit into the freed 402,653,184-B `y` block. The block is reused and overwritten, so the next call's
  `y` holds garbage in rows 384-767. The skipped copy shows: d 0.22-0.28.
- **At 16,384** they do not fit, so they get their own segment. The `y` block keeps the `pos_shift` call's identical rows
  and is handed to the `ybuf_skip` call's `torch.empty`. The skipped copy is invisible: G_defect equals G bit for bit.
- `gd` (bf16 [T, 4096]) reuses its own freed block of the same size.

## Why not (b) or (c)

- **Not (b), dead or redundant copy:** the copy carries the launch's result. Skipping it changes the output by d
  0.22-0.28 when the buffer's previous contents differ (8,192, 16 of 16). At 16,384 it only looked redundant because the
  memory already held a byte-identical result from the previous call on the same input. In serving, consecutive calls
  have different inputs.
- **Not (c), a real v2e issue:** every other rule passed at both shapes. The clean path copies every launch, and the
  finalize reads only rows this call wrote (`patch.diff:2797-2812`). No measurement shows v2e reading a row it did not
  write.

## What would make the plant shape-independent (for a later version; not done here)

The plant models "a launch's output never reaches `y`". The test sequence runs identical calls back to back, so a skipped
copy is only detectable when the memory was overwritten in between. Two deterministic forms of the same defect:
- write a sentinel (zeros, for example) into `y[a:b]` instead of skipping the copy;
- poison the `y` block before the call (fill it with a sentinel, then run the defect with the copy skipped).

Either breaks the dependence on allocator history; both are harness changes, so they need a new version and review.
