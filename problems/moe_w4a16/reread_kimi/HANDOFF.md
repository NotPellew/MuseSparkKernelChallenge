# Kimi split-expert re-read reorder

Base: `problems/moe_w4a16/unitready/cand_push_c1b.py` (c1b, 832a2eae).
Candidate: `cand_rr.py`, generated only by `make_rr.py`.
Candidate md5: `60ec37b177753b2693d329af3a783da6`.
Independent lane: no files under `reread_sonnet/` were read or used.

## Design

For each expert with multiple WGS or MID chunks, enumerate logical work units block-major instead of chunk-major: chunk 0 / weight block k, then chunk 1 / weight block k. The intent is to reuse a split expert's weight unit while it is still in L2, without cache hints or extra traffic.

`rr_unit` is applied consistently to unit lookup, WGS stage-cost boundaries, and fixup ownership. Non-split routes and non-WS fallbacks retain their original enumeration. FAST1's pre-route preissue is disabled only in the MID split build when an expert exceeds `SK_T`, because that path runs before the reordered map is available. WGS uses `__maxnreg__(112)` to avoid the spills introduced by the mapping arithmetic. New state and scans are restricted to split/WGS builds; tiny, tiny2, and fallback are SASS-identical to c1b.

## Validation

- MEASURED (host generator): unit coverage, total cost, boundary ownership, and inverse-map checks pass (`RR_HOST_CHECK units=coverage cost=total owner=inverse`).
- MEASURED (local preflight): PASS; no WAR or spill increase on any kernel. WGS 112 registers / 0 spills / WAR 3 = c1b; MID WAR 10 = c1b. Tiny, tiny2, and fallback SASS are identical to c1b; the fallback's pre-existing spills are unchanged.
- MEASURED (final guarded candidate, local `unitready/local_check.py`): PASS, all cases including skewed bs16 and both explicit MID split cases; `LOCAL_CHECK OK`.
- Local host-build fix: removed the redundant `-lineinfo` define, which produced an invalid hyphenated `TORCH_EXTENSION_NAME`; `-lineinfo` remains in the CUDA flags. Candidate extension prefix is `okc_moe_w4a16_krr2_`, separate from c1b and the earlier pre-guard local build.
- MEASURED (final localwarm): PASS, `UR_WARM_OK ... modules=4`; all four `okc_moe_w4a16_krr2_` build directories pushed to the box cache.

## SASS comparison (MEASURED, CPU)

Source: localwarm sm_90a `cuda.cuda.o` for approved `cand_rr.py` 60ec37b1 and c1b, disassembled with CUDA 13.4 `cuobjdump` / `nvdisasm -g` and `-plr`. Both BIG template instantiations have the same counts.

- Whole WGS kernel, excluding NOPs: c1b 23,568 -> candidate 25,042 (+1,474).
- Whole inlined phase-A region, bounded by the source lines for `wgs_phase<false>` and `wgs_phase<true>`: c1b 10,856 raw / 10,840 non-NOP -> candidate 10,891 raw / 10,875 non-NOP (+35).
- Hot per-stage phase-A loop: normally c1b 323 raw / 322 non-NOP -> candidate 324 raw / 323 non-NOP (+1). One c1b 329-raw variant becomes 330; one candidate variant is 322 raw. Thus the steady-state loop itself changes in schedule and register allocation, but its instruction count is almost unchanged.
- Live GPRs across the phase-A region: peak 83 -> 99, median 64 -> 79, p95 73 -> 90. This is consistent with the whole-kernel register allocation rising from 96 to 112.

## Box result (0611; CLOSED, no re-roll)

close if the non-split aggregate > 1.005, or the split-seed CI is not entirely below 1.000, or any Holm-significant single-seed loss > 1 %; no re-roll.

MEASURED job `0611-nw-kimi-reread-ab`: the candidate fails its first bs32 WGS launch: `moe_fused cooperative launch (mode 1, grid 132): too many blocks in cooperative launch`. Block 0 stops there; bs128/bs256 are not reached, no `ab.json` is written, and no A/A, aggregate CI, split-seed CI, or Holm per-seed verdict exists. The statistical close-rule conditions are therefore unevaluable; the candidate is CLOSED on the runtime failure, with no re-roll and no feature-off job.

Raw one-block B/A observations before the failure (NOT verdicts): bs1 judge 0.9942 / default 0.9965; bs8 judge 1.0053 / default 1.0038; bs16 judge 1.0903 / default 2.5988 / seed 23000 2.6918 / seed 23008 3.1811. They must not be aggregated or treated as Holm-tested results.

NCU at bs256 seed 263001 also ends in candidate `LaunchFailed` (rc 9). Only c1b has valid bytes: DRAM read 602,882,304 B and write 3,286,272 B; candidate values are NaN. The NCU log prints `extra 0` for this routing, so it is not evidence about a split-expert case.

Fetched artifacts: `results/0611/kimi_rr/`; full job log locally at `/tmp/rr_0611_full.log`. The wrapper prints `RR_AB_DONE` and exits 0 despite the failed A/B, so rc 0 is not a passing result.

Approved files remain unchanged: `cand_rr.py` 60ec37b1, `make_rr.py` 0ae95761, `run_rr_ab.sh` 6886350e. No `okc check`, submit, or withdraw was performed.
