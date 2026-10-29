# MoE push: ideas 1 and 3

Owner: implementation sub-agent (moegap thread), started 2026-10-29. No `okc check` without orchestrator approval. No submit/withdraw; git read-only.

## Base and evidence

- Freeze base for idea 1: `rebase/cand_vj_hard5.py`, md5 `b5569bc70a0da5ef1d3fef82457d7996`; judge 2.3197x. Hard5/full fences are retained verbatim.
- **MEASURED (prior rfeed 0180):** bs17-32 WGS NS=4, FT_T=32, MMAX=384 had bs32 B/A 0.9898 on hard3. See `rfeed/HANDOFF.md`.
- **MEASURED (prior 0194):** `MID_MAX_M=15` routes bs16 to WGS and had bs16 B/A 0.9767 on the box; it did not carry to the judge as hard4. This is a measurement hypothesis on hard5, not a claimed judge win.

## Idea 1 candidate

`make_mp1.py` generates `cand_mp1.py`, md5 `93235f4821c6d88ff04d037f44d12596`:

- M=16 uses the base WGS build (`MID_MAX_M=15`).
- M=17-32 with PRMT-exact scales uses `MP1_DEFINES`: WGS weight ring NS=4, FT_T=32, MMAX=384, and GS=1 to keep the accumulator fragment budget spill-free.
- All other shapes and the non-PRMT fallback keep the original hard5 path. The alternate build is added to prepare's module list, so no timed JIT is needed.
- The generator asserts one occurrence of every anchor and preserves all global/shared fences.

**MEASURED (local):** hard5 preflight PASS (10 kernels device-identical); NS4/GS1 versus the FT_T=32 NS3 control PASS, with 96 registers, zero spills, and 13,206 WGS instructions. The nine WAR analyzer hits are all producer `SYNCS.ARRIVE.TRANS64` expect_tx sites, so consumer-release WAR is 0. Serial localwarm built all five modules (`MP1_WARM_OK`). The H200 remains price-blocked, so box jobs go to `h200/next_window/queue.txt`: gate + changing-input soak, then six-block `dev/tools/vj_ab.py run moe` versus hard5 with abstat v2.1. No `okc check` is authorized by this lane.

## Idea 3: split-geometry stop-rule result

The 05:02 ruling stopped the dynamic prefetched-ticket work. `cand_mp4.py` was never queued and has no passing preflight or localwarm; it is not a candidate.

**MEASURED (CPU-only re-analysis, `split_geometry.py`, `results/split_geometry.json`):** the exact range implementation reproduces every recorded stage pack. It also reproduces 29c's standalone-bs32 result: the 7–13-stage lead plus >=9-stage trail class has 52 CTAs, means 90.426/83.259 us against the other 80, within-class sd 1.227/1.091 us, and explains 90.3% of per-CTA mean phase-A variance.

That rule does not generalize to the other required stamp sets:

| stamps | slow-pair R2 | residual systematic/replay sd | median rep-pair residual corr |
|---|---:|---:|---:|
| standalone 0353 bs128 | 28.6% | 2.606/1.301 us | 0.776 |
| standalone 0353 bs256 | 0.0% | 5.529/1.633 us | 0.935 |
| decode 0415 T32, i4/i5 | 12.4%/1.8% | 0.323/0.629, 0.864/0.700 us | 0.249/0.588 |
| decode 0415 T128, i8/i9 | 2.0%/0.5% | 2.144/0.858, 2.411/0.762 us | 0.877/0.926 |
| decode 0415 T256, i10/i11 | 1.4%/1.1% | 3.941/1.050, 3.310/1.120 us | 0.946/0.916 |

The ruling's stop condition is therefore met at standalone bs256 and decode T128/T256: the slow-pair class does not explain most variance and the residual tracks CTA id across reps. This does not by itself prove SM placement; other split/cost geometry remains possible. Work stopped before a static candidate or box queue line, pending orchestrator direction on dynamic/Mirage-style hybrid versus a different static model. No `okc check` was used.

## Richer work-geometry model (CPU only)

`work_geometry.py` and `results/work_geometry.json` regress the per-CTA mean phase-A residual after the slow-pair class on non-first split-chunk stages, job/expert switches, actual token-stage sum, a finisher proxy, and lead/trail sizes.

| stamps | total R2 (adjusted) | largest single feature |
|---|---:|---|
| standalone 0353 bs128 | 56.1% (54.0%) | token-stage sum 46.0% |
| standalone 0353 bs256 | 68.4% (66.9%) | token-stage sum 58.0% |
| decode 0415 T128 i8/i9 | 7.3%/3.8% (2.8%/-0.8%) | finisher proxy 6.7%/2.2% |
| decode 0415 T256 i10/i11 | 10.4%/7.6% (5.4%/2.4%) | token-stage sum 5.1%/0.3% |

Non-first split-chunk stages are absent in both standalone layouts. Decode T256 has one/two such jobs, but their per-CTA stage feature explains only 2.9%/0.7%. These are associations, not proof of mechanism.

### Token-stage cost sketch (ESTIMATED, not built)

The single-feature residual slopes are **-0.00278 us/token-stage at bs128** and **-0.00570 at bs256**: token-rich CTAs are faster than the current cost table predicts. Using the measured nt1 per-stage costs gives roughly -0.73/-0.85 table units per token. A centered sketch is `cost_nt(cnt) = table[nt] + alpha * (cnt - 8*nt)`, with `alpha ~= -0.73` at bs128 and `-0.85` at bs256, preserving `table[nt]` at full eight-token tiles. Any implementation must also change `wgs_cta_of` consistently and build on `unitready/cand_push_c1b.py` (832a2eae) so it stacks with c1b/TG and L2R.

If fresh-seed evidence says work, a first candidate could apply this only at bs128/256 and measure a token-cost A/B with judge plus default/extra seeds. **ESTIMATED bs256 B-end spread reduction: 0.58 x 4.9–7.0 us = 2.8–4.1 us**, before overhead and assuming the fitted association transfers. This is not a performance claim; do not build until the discriminator.

## MP6: bs32-only designated A-phase finisher

`make_mp6.py` generates `cand_mp6.py`, md5 `dc43d2637e2cfb9d415e6c9dda612c58`. This is option 3 from the ruling, gated to PRMT-exact WGS M=17..64: `OKC_WGSDFIN=3` makes the stage-15 share, already run first by the A reorder, wait and finish the split unit instead of exposing a last-arriver readback/epilogue at phase end. M<=16 and M>=65 keep hard5's exact build. The alternate build reloads the final-combine xbuf pointer from `S.xbuf_ptr`, removing its only spill; base dispatch remains 10/10 device-identical.

**MEASURED (local):** both preflights PASS. Alternate WGS has 96 registers, zero spills, 23,450 instructions, MEMBAR 113 / FENCE.VIEW.ASYNC 21 unchanged, and war 3 = hard5. GS=1 was rejected for introducing consumer WAR; an outlined finisher was rejected for spills and moved fences. Five-module serial localwarm completed (`MP6_WARM_OK`).

**REJECTED — MEASURED H200 0537/0538:** smoke passed. Six-block A/B + A/A gave corrected bs32 B/A **1.0327 [1.0306, 1.0348]**, p=2.1e-7, REAL LOSS; every other shape was NOISE. Aggregate B/A 1.0050 [1.0037, 1.0062]. The designated A-phase finisher is therefore closed and must not be promoted. No `okc check` was used.

## MP5: SM-versus-work discriminator, war 5, lab-only

`cand_mp5_smid.py` is hard5 plus debug timestamps and per-CTA `%smid`; `smid_phase.py` records five same-routing replays and five fresh routing seeds at standalone bs128/bs256, with host-verified stage packs, job switches, non-first split-chunk stages, token-stage sum, and partial/finisher features. `analyze_smid.py` prints categorical SM/CTA R2, work-feature R2, and cross-seed SM/CTA correlations. Results go to persistent `h200/results/kimi_mp5/`.

The exact file has 96 registers, zero spills, unchanged fences, and preflight PASS, but **war 5 versus hard5's 3**. The extra hits are next-group scale prefetches at consumer releases. A zero-valued current-group dependency and a compiler clobber did not help; full fences were scheduled before the prefetches and still left war 5; ordered scale-load asm grew war to 13; rolling the scale loop serialized WGMMA and spilled.

**Orchestrator-approved DEBUG-ONLY exception:** this is **war 5, lab-only**, never a candidate and never an `okc check`. Output tensors are not read or used as a correctness signal; only stamps, `%smid`, host stage packs, switches, and re-stream counts are used. MP4 stays parked unless this probe supports placement.

## Clean checkpoint (PC restart)

- MP6 is closed: 0537 smoke OK, 0538 bs32 corrected 1.0327 [1.0306, 1.0348] REAL LOSS. It is recorded here and in `dev/kb/moe_w4a16.md`; the new MoE multi-seed A/B rule is in `dev/kb/infra.md`.
- MP5 candidate md5 `7bcbd295f1628090af517b8446e19f48`; preflight PASS, zero spills, unchanged fences, **war 5, lab-only**. `smid_phase.py`, `analyze_smid.py`, and `run_mp5_smid.sh` are complete and syntax-checked; the analysis synthetic selftest passed. No output correctness read remains. Persistent output is `h200/results/kimi_mp5/smid.json` and `smid.log`.
- `MP5_WARM_OK ... modules=4` confirmed that all local modules built; only the box push was interrupted by the VM preemption. The build dirs remain cached for the next localwarm push.
- **MP5 is now queued at the END of `h200/next_window/queue.txt`** as `kimi-mp5-smid|20m|x|problems/moe_w4a16/push problems/moe_w4a16/rebase dev/tools|bash problems/moe_w4a16/push/run_mp5_smid.sh`, with comment `war 5, lab-only; outputs not read`. Next: retrieve the job and read `h200/results/kimi_mp5/smid.log` / `smid.json` for SM-versus-work.
- Token-stage sketch and 2.8–4.1 us ESTIMATED bs256 spread reduction are above. Build only after the discriminator, on `unitready/cand_push_c1b.py` (832a2eae). MP4 remains parked.

## MP5 verdict — MEASURED H200 0558 (war 5, lab-only)

Job 0558 completed rc=0 with 2,640 records at bs128/256, five same-routing replays and five fresh seeds per shape. Output tensors were not read. The CTA→SM map changes across seeds; same-map fractions are mostly 0–6%, which validates the discriminator.

Fresh-routing phase-A times, with per-seed means removed:

| bs | R2 SM | R2 all work features | R2 CTA | median SM pair corr | median CTA pair corr |
|---|---:|---:|---:|---:|---:|
| 128 | 0.260 | 0.015 | 0.461 | 0.025 | 0.414 |
| 256 | 0.177 | 0.031 | 0.693 | -0.066 | 0.627 |

Same-routing phase-A CTA correlations are 0.602 at bs128 and 0.949 at bs256. Fresh-routing B-end gives the same directional result at bs256 (SM corr 0.009, CTA corr 0.398); bs128 B-end is weaker (0.033/0.029).

**Verdict: SM placement is rejected.** Slowness does not follow `%smid` across fresh routings; it remains associated with CTA index. However, the measured work model (assigned cost, token-stage sum, switches, re-stream, finisher proxy, lead/trail) explains only 1.5–3.1%, so this is a static CTA-index-associated effect without a validated feature explanation, not a win for the proposed token-stage model. Every individual work feature is also near zero on fresh seeds; non-first re-stream leads at bs256 with only R2 0.019.

The default-seed token-stage association does **not** generalize, so **do not build the token-stage candidate yet**. MP4/dynamic remains parked. Raw persistent results: box `h200/results/kimi_mp5/`; local copies `push/results/kimi_mp5/`.
