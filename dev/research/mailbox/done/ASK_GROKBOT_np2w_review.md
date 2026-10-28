# ASK KernelLab (1 of 4, most urgent): independent correctness / legality review of decode np2w

Asked 2026-10-28 18:35 UTC by the orchestrator. Answer in `dev/research/GROKBOT_answer_2026-10-28d.md` (or next letter).
Read-only: don't edit candidate files.

## What np2w is
- `problems/decode_layer/rebase/make_np2w.py` (generator), producing `problems/decode_layer/rebase/cand_vj_np2w.py`, md5 `f94e8b59fd6080533f379383e6506085`.
- Base: `cand_vj_np2b.py`, md5 `37a338910e963c3c0c5640f288f0051c`. That is the SUBMITTED decode row, e617b3e2, 2.0813×.
- np2w should be np2b plus ONE fix: the WAR hazard in `skinny_tma_kernel` (vjeux's 12-bit projections, 16 instantiations).
  - np2b at cand_vj_np2b.py:9653-9663 does this: `ld.shared.v4` × NL from `ring + slot*SLOT` → `__syncwarp()` → `if (lane == 0) mbar_arrive(empty0 + 8*slot)`. The producer then TMA-refills that slot, and `wr[]` is used only after the arrive.
  - Evidence the hazard is real: the triage (`dev/research/WAR_TRIAGE_2026-10-28.md`) and the measurements (`dev/research/FENCE_STRESS_2026-10-28.md`). Job 0393: no-fence variants dirty in 24/41. Job 0437 round 2: consume-before-arrive clean 12/12, nofence twin dirty ~2.5 % of reads.
- The intended fix (zero MEMBAR): OR one destination register of every load into `dep`, then `__reduce_or_sync(0xffffffff, dep) & zmask` with `zmask` zero at run time but not foldable, then `if (lane == 0) mbar_arrive(empty0 + 8*slot + dep)`.

## Please check
1. **Diff scope:** np2b → np2w changes ONLY that site, plus at most extension names. The generator regenerates byte-exactly (`python3 make_np2w.py` → same md5).
2. **Every load is covered:** one register of EVERY `ld.shared.v4` per lane feeds `dep`. One register per load suffices: a vector load completes as a unit, one scoreboard. Is that right for LDS.128 on sm_90? Quote the ISA / hardware docs if you can.
3. **Not foldable:** `zmask` must be provably non-constant to ptxas, but zero at run time for every valid input (including M = 0 or any edge the launcher allows).
4. **In the SASS:** the REDUX (or the shuffle chain) must precede the SYNCS.ARRIVE, the arrive's address must depend on its result, and no LDS of the stage may sit after the arrive.
   - Use `PREFLIGHT_DUMP_SASS=<dir> .venv/bin/python dev/tools/preflight.py problems/decode_layer/rebase/cand_vj_np2w.py --base problems/decode_layer/rebase/cand_vj_np2b.py`. The `war` column should be 0 for every skinny_tma_kernel.
   - preflight uses the judge's nvcc 13.0. It takes the 3 global compile slots, so other agents may make it wait.
5. **Warp convergence:** `__reduce_or_sync(0xffffffff, ...)` needs all 32 lanes. Does every lane reach it on every path (`dg` values, partial warps, early `continue`)? Does it fully replace the old `__syncwarp()` semantics?
6. **Legality:** no cross-call state, no precision change, no work outside the timed call, nothing that games the harness.

Label everything MEASURED or CLAIMED, and end with a clear verdict: CLEAN / FINDINGS (list) / BLOCKER.
The box results are coming separately: Opus's gate is job 0444, its A/B is 0445.
