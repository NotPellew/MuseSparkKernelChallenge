# attention_decode: H200 rental plan (written 2026-10-23 23:50 UTC)

Manifest: `h200/experiments/attention_decode.py` (toolkit track name stays `attention`, so `--track attention`
works). `h200/experiments/attention.py` is now an empty stub; its old entries (ncu/nsys of the round-1 incumbent)
are superseded (old copy: /tmp/attention_manifest_before_stub.py). Pinned files and their sha256:
`h200/candidates/attention_decode/PINNED.md`.

## Where we are
- Submitted cand_c1_frozen (= submission.py): check 9b50b8b9 1.473x, scored run 98d1f966 1.473x [1.451, 1.501]
  (finished 23:27 UTC). Two judge runs of the same bytes give the calibration two reference points.
- Round-2 checks (TUNE=True, in-import sweep): r2a 1.550, r2b_lab 1.561, r2c_lab 1.568. Their CIs overlap.
  Per shape, r2c wins sliding d1 (10.1 vs 11.15 us, RoPE mode 2) and sliding v1 (decv 18.7 vs 19.3) but loses
  sliding d32 (18.6 vs 17.4 us; r2c chose chunk 384 with RoPE mode 1, r2a chunk 256).
- Still queued at 23:58 UTC: r2a_frozen 8eb3f803, r2d 6a246b9c. Content hashes MATCH the local files.
- No frozen r2c existed, so I built `10_r2c_frozen.py` with the track's own freeze2.py from check C's [table]/[rr]
  (same C1 CUDA source as the checked file). It has never been on the judge.

## Saturday: ~3 min calibration + ~8.4 min test block
Run only this day's entries with `go.sh N -- --plan-name saturday`, or select them with
`--only 'attention.calib.*,attention.sat_*,attention.ncu.sat_*'`.

| # | entry | est | decides | rule |
|---|---|---|---|---|
| C | calib.c1_frozen (P1) | 180 s | rental-vs-judge bias; fills the SGLang cache | median abs. deviation of our times > 3 %: use attention numbers as relative only |
| S1 | sat_lead_vs_r2a_frozen | 240 s | which file to submit | lead (05_r2d_frozen if built, else 10_r2c_frozen), 16/16 tests, every rep checked, paired vs 20_r2a_frozen ≥ 1.005 and no load < 0.98: adopt the lead. Within ±0.5 %: r2a_frozen if 8eb3f803 passed, else the lead. Below 0.995 or a failed test: r2a_frozen |
| S2 | sat_mix_vs_r2c_frozen | 75 s | refreeze entries for shapes 4, 6, 10 | per-shape paired ratio ≥ 1.015: take the mix entry (c256+rr2 at d32 sliding; rr2 at v1/v32 sliding) into 30_r2c_frozen_v2. Shape 0 is a null control; if it reads outside 1.00 ± 0.01, require ≥ 1.03 |
| N1 | ncu.sat_sv1_decv | 120 s | Sunday code for the 46×-weighted sliding shapes | no_instruction ≥ 15 % of the decv dec_kernel's stalls: build a compact sliding kernel. Otherwise work the split-merge latency chain |
| N2 | ncu.sat_sd1_k1 (fast set only) | 70 s | same question for d1 sliding (K1) | replace K1 at d1 sliding only if it is fetch-bound |

The replica's CI has the judge's ±1.5 % floor, so these rules use point estimates of paired ratios. For a
sub-1.5 % effect, a "CI low > 1" condition could never be met.

## Before Saturday
- When check 6a246b9c (r2d) returns, run `okc status 6a246b9cfc5f4113 --json` (read-only; it fetches the log),
  then `bash h200/candidates/attention_decode/_build_f2.sh`. It freezes F2 from the log, runs the local checks
  (routing, test_r2 with mock FA3 incl. h128, harness tests --graph; ~65 s) and pins `05_r2d_frozen.py`. The
  manifest then makes F2 the lead automatically.
- To force a different lead, put its repo-relative path into `h200/candidates/attention_decode/LEAD.txt`. It is a
  file, not an env var, because run_all runs inside the container.
- When check 8eb3f803 (r2a_frozen) returns, S1's tie rule uses it.

## Sunday (prioritised)
Runnable now, tagged `sunday`:
1. sun_lead_vs_r2a_frozen: S1 again for a new lead (F2 or the refreeze). Skip it if the lead is the file Saturday's
   S1 already ran.
2. sun_tournament: absolute speedups vs cached SGLang for every `[0-9]*.py` lead.
3. sun_nearby_lead: final-review robustness check. If any nearby shape is below 1.00x, route that shape class to FA3
   hyb.
4. ncu.sun_v32_full_h128: what limits FA3-h128 (2.2 TB/s vs a 3.7 TB/s ceiling). Decides the WGMMA verify kernel.
5. ncu.sun_sd32_dec / sun_sd32_dec_r2a: why the r2c dec_kernel is slower at d32 sliding.
6. nsys.sun_sv16_hyb_chain: launch gaps in the 5-kernel sliding-verify chain.
7. ncu.sun_sglang_v32_full: comparison point. Extra: sun_lead_cold_compile (cold import time).

needs_code (in `SUNDAY_NEEDS_CODE` in the manifest):
1. **wgmma_verify**: a warp-specialised verify kernel for full B16/B32. Two consumer warpgroups (M=64 per kv head)
   plus one producer warpgroup on C1's 128-B cp.async ring; FP8 QK wgmma; PV f16 wgmma. Build it as a full
   submission-format `_lab_wgmma_verify.py` and compile-check with nvcc -arch=sm_90a. Adopt if ≤ 0.85× FA3-h128 time
   and tests pass (+4-8 % geo-mean). Largest lever.
2. **refreeze 30_r2c_frozen_v2** from S2's winners (only a freeze2 run; use `_build_f2.sh --src cand_r2c.py --log <check C
   log> --out .../30_r2c_frozen_v2.py -- --override ... --rr ...`).
3. **compact_sliding**: SASS diet for the sliding B1 kernels, if N1/N2 show they are fetch-bound.
4. **cluster_combine**: DSMEM cluster merge for sliding / B1 splits.

## Local verification (5070 Ti, all through dev/gpurun)
- run_all --validate: 94 experiments, 0 errors. preflight.sh fails only on decode_layer's helper
  `candidates/decode_layer/_make_variants.py` (a .py without the `# okc:` first line), not on attention. Dry-run
  plans: Saturday 3.0 + 8.4 min; Sunday 29 min.
- judge_replica 10_r2c_frozen on shape 0 against the stand-in baseline: ok. The S1 form (with tests, two different
  C1 builds in one process): 16/16. The S2 form through run_all end to end: ok, 16.5 s, metrics parsed.
- SIGTERM at 9 s: status "interrupted", 3 shapes kept in replica.json.
- ncu.sh (N2 args): reaches the counters and exits 3 (RmProfilingAdminOnly=1 locally), which run_all records as
  skipped.
- profile_one --list: kernel regexes match (idx 6 `c1::dec_kernel<..,true>`, idx 0 `_k1`).
- test_frozen routing OK, and test_r2 --force none --set all (39 shapes, mock FA3 incl. 128-dim) ALL OK, for all
  three pinned files.
- No CUDA was added. The C1 source of 10_r2c_frozen is byte-identical to the judge-compiled check C source
  (b16077d1).

## Toolkit findings (for the Fix stage)
- replica_core lint: the `\brequests\b` pattern matches the English word "requests" in a docstring of every r2c-based
  file. It then prints "network access (judge rejects)", but the judge passed those bytes. Suggested regex:
  `^\s*(import|from)\s+(requests|urllib|socket)\b`.
- test_frozen.py's mock FA3 asserts head_dim 64. For r2 files with h128 routes, use test_r2.py; _build_f2.sh does.
- The local 5070 Ti event timer ticks ~1 µs, so local paired ratios at 10 µs spread 0.96-1.05. Not a replica bug, but
  local paired numbers are useless for small effects.
- preflight's per-track candidate count uses the toolkit names (`candidates/attention`), so it shows attention=0.
  The tournaments here glob `candidates/attention_decode/` explicitly.
- go.sh always passes `--plan-name 60|120`. Day tags therefore sit in `plans` together with "60"/"120", and a plain
  `go.sh N` runs both days in priority order.

## Integrate stage, 2026-10-24 00:30 UTC
- replica_core's network lint now matches code only (`import requests|urllib|socket`, `socket.socket(`,
  `urllib.request(`, `requests.get(` ...): the docstring word "requests" in the r2c files no longer warns.
- Saturday order (h200/order_saturday.txt): calib in the calibration block, S1 at test position 5, S2 at 6, sv1 ncu
  at 14 and sd1 ncu at 17 (after the 30-min cut). LEAD.txt / 05_r2d_frozen switching unchanged.

## Fix stage, 2026-10-24 01:15 UTC
- `attention.calib.c1_frozen` moved below the 40-min cut on Saturday (S1/S2 are paired duels and need no calibration;
  Sunday calibrates again). S1 est 240 -> 300 s (two cold C1 builds + 16 tests + 720 checked reps).

## Plan refresh, 2026-10-24 ~05:00 UTC (every queued check returned)
r2a_frozen 8eb3f803 1.562x is the attention submit candidate (20_r2a_frozen.py, content_hash MATCH); r2d 6a246b9c
1.556x, so `_build_f2.sh` is not needed. The judged r2c family (r2c_lab 1.568x, r2d 1.556x) is within +-0.4% of
r2a_frozen: S1 / S2 moved behind the 40-minute cut. New Saturday entries: `attention.sat_nearby_r2a_frozen` (8 nearby
shapes, 20 reps, before the 30-minute cut) and `attention.calib.r2a_frozen` (against 8eb3f803, after the cut).
`sat_sv1_decv` est 120 -> 150 s (it now builds r2c's C1 itself). Rules: PLAN_SATURDAY.md section 3 items 4, 17-22.
