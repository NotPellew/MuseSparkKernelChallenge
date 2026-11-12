# ev2: ev1 with Sol's three memory-part fixes (report-only evidence job for v2c 75f5bab8)

Written 2026-11-12 (`date -u` 10:50 UTC) by the implementation sub-agent (Opus 5.5) for T3.
- **Not run:** no VM, vmctl, okc, git write, operator prep or image pull.
- **Where it ran:** dev-job `20261112T102025-m0e-ev2-build-ae736caf1317`. The runner ran from a private copy.

MEASURED = run or read here; CLAIMED = inferred.

## 0. Result

- **Sealed at 10:34:41 UTC:**
  - PREREG `e5f0594b37268dfb7facacddc3f28513`
  - PINS `4c8c2a9c1dea2b15f431f59fe751f7f6` (50 lines)
  - MD5SUMS `0975b1bf0ae4208e06e3ec59a30d3dfc` (74 files)

  `--check` reproduces them. ev1 and v23 still verify; neither is edited.
- **Runner:** **EV1_SUITES PASS (32 of 32)**, 10:35:01-10:48:10 UTC (`tests/out/run_final/`).
- **GO:** Yannic's of 2026-11-12 ~08:08 UTC, carried over under the standing rule (same patch md5, same conditions:
  one start, after Sol's CLEAN review of the sealed ev2 and the prep, spot < $3/GPU-h, cap 45 GPU-min, report only).
  It is in PREREG section 0 and `DECISIONS.log.t3`.
- **GPU-min: unchanged.** Rows a-e are 36.08 / 38.23 / 38.98 / 41.50 / 42.50; the last local command is by S+2640 =
  44.0 (cap 45). Expected about 18-30 (CLAIMED). No step and no deadline changes.

## 1. Changes against ev1

Seal P11 proves every other file is ev1's after the packet name's rename. File names keep ev1's.

**B1, `box/ev1_mem_score.py` (rewritten):** COMPLETE only when every required record is present and consistent.
Anything else is INCOMPLETE, and a malformed record can no longer raise. Required:
- **identity:** each arm's tree, by the md5s of the 14 patch-touched files as imported; an H200 device, the same in
  both arms; rank, layers and sizes;
- **captures:** the exact 94-capture inventory in order;
- **bytes:** native bytes per layer summing to the total and equal across the arms; held bytes summing to the
  after-P2 total; a consistent scratch;
- **finite:** all true, no nonfinite entry, with 189 checks;
- **phases:** exactly the recorded keys and consistent integer measures (now ≤ peak, allocated ≤ reserved, NVML now
  inside its sampled range);
- **sampler health:** source, failed samples, sample counts.

**`box/ev1_mem.py`:** it now records the tree md5s, the per-layer native bytes and the finite-check count. The
finite-check keys now carry the phase: ev1's collided for the 18 sizes in both the prefill and decode lists.

**B2:** the torch measures are reported as the allocator's true peaks, reset per phase. NVML values are named, and only
reported as, sampled maxima (`nvml_sampled_max` / `_min`; a legacy `nvml_max` key is refused). Failed samples are
counted, the interval stays 50 ms, and non-torch true peaks are INCOMPLETE. A phase where NVML lists no process is
reported as a finding.

**B3, PREREG section 3:** the other 7 ranks and the memory outside the MoE layers are UNKNOWN. The persistent-layout
figures stay as an estimate with their assumptions. The text states that these results leave the full-serving-memory
part of B2 unresolved. Every score prints the three NOT COVERED items.

**Also:**
- `box/ev1_summary.py` carries the coverage statements.
- `box/operator/SESSION_DIFF.md` is v23's with a new section 24 (deadlines, the 44.0 GPU-min ceiling, the new sync
  list, no tiny tools, no pull, disk) and an ev2 note in the Preparation.
- The seal tool runs chmod a+r / a+rX before sealing, and checks it (P12).

## 2. New controls (MEASURED, `tests/out/run_final/`)

| control | result |
|---|---|
| `tests/mutation_mem_score.py` | **1394 mutants, 1333 INCOMPLETE, 0 COMPLETE outside the whitelist**, 0 neutral broken, 0 crashes |
| ff: Sol's 7 record cases through ev1's scorer | **7 of 7 leak** (6 read COMPLETE, 1 crashes), as Sol found |
| Sol's own `review_probes.py`, unchanged, on ev2 (`tests/out/sol_review_probes_on_ev2.json`) | baseline COMPLETE; all 7 record cases INCOMPLETE; the modelled 10-ms pulse is still missed (sampled max 100 B), as sampling must miss it, now labelled and backed by "non-torch INCOMPLETE" |
| `tests/test_meter.py` | 4/4: the pulse is missed and labelled; failed samples are counted; all-fail is refused; the torch true-peak source |
| `tests/fixtures_mem_score.py` | 36/36, incl. Sol's cases as M23-M29 and the new identity, sampler and legacy-key cases; its real records were re-recorded with ev2's probe on this PC's GPU |
| seal_nc | 18/18, adding P11 (a kept-as-ev1 file edited), P12 (a file made 0600), P10 (the carry-over removed) |

Every ev1 suite still passes: the companion, process control, the end-to-end run and the stop plan.

## 3. Found and fixed while building ev2 (MEASURED)

- **The first dry run** under the strict scorer showed both arms importing the image's sglang: my dry-run command had
  not `cd`'d into its scratch dir. It also left `sgl/`, `base/` and `tree/` in the repo root, created 10:20 UTC and
  removed by me. The real scorer refused that run, which is the intended behaviour.
- **My first device-total rule** compared CUDA's total with NVML's, which differ by design. It is now "CUDA's total is
  constant and ≤ NVML's".

## 4. Risks

Unchanged from ev1 (PREREG section 8), plus: the P2 torch true-peak delta will most likely be OVER +2 GB, and
non-torch peaks, the other ranks and memory outside the MoE layers stay INCOMPLETE / UNKNOWN by design.
