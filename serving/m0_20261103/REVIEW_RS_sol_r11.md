# R-S (Sol), Round 11 delta review

**Single-H200 box batch: OK TO RUN. No blockers in this delta. B-R10-1 is CLOSED.**

Written after `date -u`: **2026-11-03 14:01:14 UTC** (MEASURED). Scope is only B-R10-1 and regressions its fix could introduce. This is source/CPU admission for the batch; H200 execution and serving qualification remain UNKNOWN.

Paths below are relative to `serving/m0_20261103/`. All counts, source constants and hashes below are **MEASURED(source/CPU)** unless identified as retained evidence. Duration values used in reproductions are injected CPU-fixture inputs, never measured GPU timings.

## B-R10-1 — CLOSED

**Fix locations:** `box/m0_box.py:1662-1672`, `:2189-2205`. `MANDATORY_ARMS` contains stock and all five candidate arms (`m0c`, `m0c_on`, `m0c_swapped`, `m0c_off`, `m0c_aa`). `MANDATORY_PAIRS` selects exactly `m0c/stock`, `m0c_aa/m0c`, `m0c_on/m0c`, `m0c_swapped/m0c` and `m0c_off/m0c`. The old two-arm constant has been removed with no remaining executable reference.

The shared validator now rejects every mandatory arm's recorded bad durations or missing/nonfinite/nonpositive median, p10 or p90, and every mandatory pair's missing/nonfinite/nonpositive median, p10 or p90. It checks every serving T, both clean and all rounds on the box. Local mode checks all rounds. The real timing stage consumes it at `box/m0_box.py:2311-2325`; the summary independently repeats it at `:2827-2837`. Both failure paths are effective.

**MEASURED(CPU), exact r10 reproductions rerun:** `/tmp/rs_r11_review_TYgp2n/delta.py`, receipt `delta.log:1-5` in that directory. The zero-duration stage and synthetic-summary mutation logic was retained from `/tmp/rs_r10_delta_cpu.py`, limited to B-R10-1 and run against frozen r10 and current r11:

- For each of `m0c_on`, `m0c_swapped`, `m0c_off` and `m0c_aa`, frozen r10 returns stage **exit 0 / REPORT** and summary **exit 0 / QUALIFICATION PASS**. R11 returns stage **exit 3 / INVALID** and summary **exit 1 / FAIL**. Stage diagnostics identify the faulty arm at every required T; summary diagnostics identify timing evidence.
- The default-arm discriminator remains **INVALID / FAIL** in both versions.

**Additional independent MEASURED(CPU) checks:** `delta.log:9-13` covers all serving T, both box scopes, all mandatory arms/pairs and each percentile: 1,152 invalid duration-statistic values, 960 invalid ratio-statistic values, 48 explicit bad-duration markers alongside otherwise positive statistics, and 184 absent statistic/pair keys all reject. Values include None, zero, negative, NaN, both infinities, bool and string. Local empty-clean records remain accepted when all-round evidence is healthy; missing mandatory all-round evidence rejects.

No further fix is required for B-R10-1.

## Regression and input checks

**Healthy controls remain optional.** `box/m0_box.py:1672` excludes control pairs; `:2213-2214` checks a control's captured-output evidence only when that control was measured. Independent real-stage CPU probes made M0 unavailable, M0b unavailable, then both unavailable through their legitimate captured-output gates. Each retained all mandatory comparisons and returned **exit 0 / REPORT**. Each actual inert-stage record, placed in an otherwise healthy complete synthetic box tree, returned **exit 0 / QUALIFICATION PASS** (`delta.log:6-8`). The fixture suite additionally PASSes with all three control pairs absent (`fixtures.log:331`). No unrelated rejection of a healthy box run was found.

**The skip switch is local-preflight only.** `box/local_preflight.sh:32-50` skips run C only with explicit `M0_PREFLIGHT_SKIP_MATRIX=1`; the default still runs it. The additional run-A check at `:120-131` reads local all-round arm medians and paired medians. It supplements the driver's full finite/percentile checks. The switch has no executable reference in `run_m0_qual.sh`, the driver or the matrix scripts. The box launcher is byte-identical to r10, preserves its normal build stage, and supplies an explicit container environment without this switch (`box/run_m0_qual.sh:169-177`). It cannot bypass a box stage or alter its evidence policy.

**Run C's input-identity claim is confirmed.** Independent byte comparisons authenticate both matrix scripts, all frozen overlay source/assets, generator, port tail and launcher against r10. Full driver comparison changes only the removed `MANDATORY`, added `MANDATORY_PAIRS`, shared timing validator and associated comments; all other definitions and top-level statements are unchanged. In particular, the matrix's module loading and `expected_defines()` call path (`tests/box_build_matrix.py:38-56`) is unchanged. This independently confirms `tests/out/r11_matrix_inputs.txt:3-21` (`identity.log:4-8`). No matrix compilation was run or inferred from this identity check.

## Verification and artifact identity

**Fresh MEASURED(CPU): 322/322 fixtures OK, exit 0**, including the real-stage and summary r11 regressions against frozen r10 (`/tmp/rs_r11_review_TYgp2n/fixtures.log:316-332`, `:357`). Command:

```sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  TMPDIR=/tmp/rs_r11_review_TYgp2n .venv/bin/python -I -B \
  serving/m0_20261103/tests/box_fixtures_cpu.py
```

Both shell scripts pass `bash -n`. The independent delta script completed with every assertion intact. **MEASURED(retained, read-only validation):** the existing r11 run-A timing JSON at `h200/results/m0qual_20261103T134316Z_NvwlA3/04_timing/run/stage_timing.json` passes the new local evidence validator for its two recorded shapes (`delta.log:14`); this is local plumbing evidence.

**Fresh MEASURED(source/CPU):** all manifest entries authenticate: current **327/327**, frozen r10 **308/308**, box pins **17/17** (`identity.log:1-3`). The pin-file delta is exactly the driver pin.

```text
MD5SUMS_ALL                  1cff0289c6b6c3989263d0a841e3ddf2
reviewed_r10/MD5SUMS_R10       ec0b25de05f7ab3ecce0e9d1bce125b8
box/PINS.md5                 f660e830d93429de2ab0f9d08dc05ed4
box/m0_box.py                b4e4b8ea4c65f423aefb4709c5d2e068
box/run_m0_qual.sh           63670d1370bc359fcff63d0093387adc
box/local_preflight.sh       036bb2f6b5b2f173acf6372720890f76
tests/box_fixtures_cpu.py    d1d5f277623dda2c84454c9ae1617c38
M0c module                   52478b9e2cb8161ff7a35a3ddf0698f2
M0b module                   bd7e7e948ad5f02ce33ad3707b19d6b6
M0 module                    76df71b3c0562e147f51eee0a17da80d
```

No Git, OKC, box/VM actions, installs, compilation, GPU execution or child agents. No sm_90a code was executed. Repository writes are limited to this report; scripts, logs and synthetic results are under the private `/tmp/rs_r11_review_TYgp2n/` tree. The suite's image-preflight probes started no containers.

## Residual risks

1. Native H200 durations, clock cleanliness, numerical margins, races and profiler attribution remain UNKNOWN; CPU probes establish validation behavior only.
2. The summary checks recorded evidence, not independently recomputed GPU tensors or every raw timing sample. Coherent fabrication remains outside this delta's claim.
3. The local matrix-skip switch trusts the operator's unchanged-input assertion. Its use is supported by independently verified identity for this release; future changes require a new comparison or matrix run.
4. Full-depth TP8/EP8 serving, real-weight agreement, text, throughput and TTFT remain UNKNOWN. This review changes no operator GO, price, start-attempt or teardown requirement.
