# M0e v13: the box job re-pinned to the one-build patch 1f448599 (written 2026-11-09, `date -u` 01:21 UTC; NOT RUN on the box; SEALED 01:20:16 UTC)

**State.**
- **What this is:** v12's sealed stage 2b + stage 3 harness, re-pinned to the reshaped patch
  `serving/m0e_reshape_20261109_v2/patch.diff`:
  - md5 `1f44859940ceed1bb555e70858339aac`, 155,107 B;
  - CUDA sha256 `2a541f34...`;
  - one build, no small build, no `SMALL_BLOCK_BOUNDS`.

  It follows the builder's `BOXJOB_HANDOFF.md`, `REPORT.md` and `tests/README.md` (read in full).
- **Yannic's GO (2026-11-09 ~00:20 UTC; relayed by T3, received `date -u` 00:43:56 UTC)** is one H200 start for stages 2b
  + 3 of this patch, with limits of spot < $3/GPU-h, a cap of 90 GPU-min and the numerics-only exemption. It is recorded
  in PREREG as **decided** and applies once:
  - v13 is sealed;
  - Sol's narrow re-check finds nothing to fix;
  - T3 records stage 1 on these bytes.

  Decisions A-E of the v7-v12 harness stay.
- **Scope:**
  - dev-job session `20261109T004506-m0e-v13-build-dfc1078c198d`, CPU only, `-I -B` on every Python run;
  - no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
  - v1-v12 and `serving/m0e_reshape_20261109*/` not modified (read only).

## 1. What changed for the box job

Everything below follows BOXJOB_HANDOFF.md sections 1-6 unless marked.

**Identities re-pinned** (handoff section 1; `tests/prove_device_code.py` checks every one against the applied tree):
- patch md5 `1f448599`, the scored bytes (no finalizer);
- CUDA sha256 `2a541f34` and sha1 tag `2f21aa7a`;
- define tuples: SC6 `-DWGS_PRMT_SCALES=1 -DWGS_SC6_SCALES=1`, PRMT `-DWGS_PRMT_SCALES=1`, LUT none;
- extension names `sgl_muse_wgs_moe_2f21aa7a_..._sm90a`;
- entry point `wgs_moe_forward`; build child `wgs_build_child` / `WGS_BUILT`;
- the launcher's CUDA pin, cache glob and pkill name; stage 2b's `PATCH_MD5`;
- `manifest/tree_m0e.md5`, the 14 files of the handoff (MEASURED: equal to the tree `make_tree.sh` builds).

**Part A and the finalizer removed** (handoff section 4):
- No `10_part_a` stage, no `part_a` probe stage, no `part-a` scorer, no artifact, no NOT SEPARABLE (exit 5).
- Part B takes no bounds and runs after a clean warm-up.
- `tools/finalize_bounds.py` and `tests/test_finalizer.py` are gone.
- The four Part A items and their 31 fetch entries are gone, the handoff's recommended option. `tools/make_plan.py` with
  `PART_A = []` regenerates the plan: 20 items, 110 entries, 18,119,479,296 B. MEASURED equal to v12's minus exactly
  those entries; every other entry and key is equal.

**The stage 3 verdict:** Part B on the main build, with v2's rules (STAGES.md stage 3):
- at least 20 held-out items, no false fallback;
- every planted defect caught against `MAIN_BOUNDS` (0.130, 2.70e-3);
- mixed statistic below 2^-4, every mutant caught;
- one real hook path; no crash or nonfinite output.

The kept constants are AST-identical to v2's and v12's (the seal checks it).

**Schemas adapted only where the producer's record changed** (handoff section 5):
- path `n=1`, sequence choices `{main}`;
- clean `{main}`; defects `("main",)`;
- warm `built n=1` and gates `{main, mixed}`;
- Part B's stage record without `small_bounds` / `bounds_sha256`;
- `item_schema` for Part B only.

The run-identity check (patch md5, CUDA) moved from Part A's scoring into `final()` (`run_identity`). `R` is gone.

**The mutation test** reran on the adapted scorers:
- stage 3: 31,831 mutations, 324 whitelisted PASS, 0 not whitelisted, 0 crashes;
- stage 2b: 7,112 / 214 / 0 / 0.

**The whitelist is unchanged:** no rule was added, removed or edited. Stage 3 runs fewer mutations because the records
shrank (one build, no Part A).

**A probe fix beyond the builder's CPU copy:** the copy labelled the build with `_build_of(fast.defines[0])`. In the
one-build `FastMoe`, `defines` is one tuple, so `[0]` is a single define string and every build would read LUT. v13 maps
the tuple: `build_of(fast.defines)`. `prove_device_code.py` checks the label for all three families.

**Fail-first where the scorer logic changed:** v13's 114 scorer fixtures give 37/114 on v12's scorer and 37/114 on the
builder's CPU-test copy (both exit 1).
- Neither scorer can score one-build, Part-A-free records: most cases end INCOMPLETE.
- The cases that matter fail there and hold in v13:
  - the one-build path, clean and defect records;
  - no Part A;
  - the run identity;
  - the LUT and PRMT controls.

**Unchanged** (the seal checks byte-identity apart from the packet path): the idle guard and its tests, the operator
`session.py`, `stop_plan.py`, the preflight, deadlines, fuse and price gate, `flow.sh`, `detached.sh`, the schema module,
and the stage 2b producers and their tests.

**Operator preparation** (SESSION_DIFF.md "Preparation") gains two required steps:
1. every synced file must have o+r, and every repo-relative parent directory o+rx;
2. create the empty local results dir named in `paths.json`, then audit every local path the session writes.

The packet itself was `chmod -R o+rX` after the run (MEASURED: 0 files without o+r).

## 2. Budget without Part A (PREREG section 7)

Durations are CLAIMED; the arithmetic and v12's times are MEASURED. Full table in PREREG section 7.

**MEASURED, v12's H200 run of 2026-11-08** (`h200/results/m0e_20261108T210612Z/raw_results/`):
- warm-up 154 s, of which the second (small) build took 64.2 s;
- Part A 15 s;
- Part B 39 s for 20 items;
- stage 3: 222 s up to Part B's end;
- launcher start to stage 3: 716 s;
- the whole session: 1,065 s = 17.75 min, per T3's STAGES.log.

**v13's stage 3: about 141 s (CLAIMED),** at most 222 s if the saving doesn't show.

| row | GPU-min | vs the 90 cap | $ at the $3 ceiling |
|---|---|---|---|
| expected (stage 2b at its v4 estimates, stage 3 141-222 s) | **17.28 to 18.63** | below by 72.72 to 71.37 | 0.86 to 0.93 |
| v12's measured session minus the removed work | 16.40 | below by 73.60 | 0.82 |
| patched arm cold | 22.33 to 23.68 | below by 67.67 to 66.32 | 1.12 to 1.18 |
| every arm cold | **27.38 to 28.73** | below by 62.62 to 61.27 | 1.37 to 1.44 |
| bounded rows (deadlines unchanged, stop_plan.py) | 78.25 to **84.67** | below by 11.75 to 5.33 | 3.91 to 4.23 |
| the session's last local command (arithmetic ceiling S+5,170 s) | 86.17 | below by 3.83 | 4.31 |

**Removing Part A shortens the expected run, not the worst case.** The deadlines, the fuse and the stage 3 window are
v12's bytes.

## 3. v12 -> v13 changed files

| file | change |
|---|---|
| `patch.diff` | the one-build patch 1f448599 (155,107 B), byte-identical to `serving/m0e_reshape_20261109_v2/patch.diff` |
| `box/run_m0e.sh` | CUDA pin `2a541f34`, cache glob `sgl_muse_wgs_moe_*`, `pkill wgs_build_child`, Part A stage and the bounds hand-off removed, header comments |
| `box/m0e_probe.py` | one build (`fast.ext`, 5 weight slots, `wgs_moe_forward`), the warm-up's two gates, no `part_a`, Part B without bounds, the local `build_of(defines)` |
| `box/m0e_score.py` | the identity pins, `SEQUENCE` / `MAIN_DEFINES` / `FAMILIES`, the one-build schemas, no Part A / artifact / NOT SEPARABLE / `R`, `run_identity` in `final()`, `summary.json` without `part_a` |
| `box/verdicts.py` | no NOT SEPARABLE (exit 5); title |
| `box/stage2b_score.py` | `PATCH_MD5` only (AST-checked) |
| `manifest/tree_m0e.md5`, `items.json`, `fetch_plan.json`; `tools/make_plan.py` | the handoff's 14 files; 20 Part B items; 110 entries (`PART_A = []`) |
| `tests/fixtures_cpu.py`, `tests/dryrun_probe_cpu.py`, `tests/schema_vs_dryrun.py` | the builder's adapted copies (its J4 and J7 expectation changes, documented in the reshape packets' tests/README.md), path only |
| `tests/prove_device_code.py` | rewritten: v2-v12 compared with M0d's text, which the reshape changes on purpose; now the pinned one-build identities plus the builder's SASS records |
| `tests/fixtures_scorer.py` | one-build records; Part A cases removed, small-build cases converted, X1-X12 added (114 cases) |
| `tests/mutation_scorers.py` | no Part A records and no replay; whitelist unchanged |
| `tests/dryrun_flow.py` | no Part A commands; V4b: a NOT SEPARABLE record is INVALID; S1b: the one-build launcher pins |
| `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md`, `REPORT.md` | v13, the GO, section 5, the budget, the two preparation steps |
| `tools/seal_v13.py` (replaces `seal_v12.py`) | the v13 checks (seal section) |
| removed | `tools/finalize_bounds.py`, `tests/test_finalizer.py`, `tools/seal_v12.py` |
| 11 files, path only | `box/detached.sh`, `box/operator/session.py`, `SYNC_FILES.txt`, `check_pins.template.sh`, `tests/fixtures_stage2b.py`, `make_tree.sh`, `test_idle_guard.py`, `test_operator_paths.py`, `test_stage2b_arm.py`, `test_stop_plan.py`, `tools/line_counts.py` |

The other 19 files are byte-identical to v12's: the idle guard, `flow.sh`, `strict_schema.py`, the stage 2b producers,
`stop_plan.py`, the preflight, the manifests of the base and the docs.

## 4. Suites on the final bytes (MEASURED, `tests/out/RUN_STATUS.md`)

Full run 01:13:31-01:18:54 UTC on the final bytes. A first run (01:08-01:12) failed three entries in my own test
scaffolding; they were fixed and everything was rerun (`tests/out/RUN_STATUS.md`). No code byte changed during the final
run, and no `.pyc` was left.

| suite | result |
|---|---|
| stage 1 commands (selftest, CLEAN, applies) | 3/3; 155,107 / 409,600 B |
| fixtures_cpu (1f448599 tree) | 89/89 |
| prove_device_code / its negative control on v12's tree | IDENTICAL / DIFFERENT |
| dryrun_probe_cpu | OK, 5/5 defects, mixed True |
| schema_vs_dryrun | 8/8 |
| fixtures_scorer | 114/114 |
| fixtures_stage2b | 112/112 |
| mutation | stage 3: 31,831 mutations, 324 whitelisted, 0 other PASS, 0 crashes; stage 2b: 7,112, 214, 0, 0 |
| stage 2b arm | 14/14 |
| flow | 29/29 |
| stop plan | 27/27 |
| idle guard | 105/105 |
| operator paths | 22/22 |
| Kimi's scripts | 17 cases, 0 failures; post-watch 86.153 min; price gate 12/12 |
| fail-first (scorer fixtures on v12's scorer / on the builder's copy) | 37/114 / 37/114 |
| S6 negative control | 2/2 |
| rehearsal 3 rescore | OK: 0 schema violations, only identity findings added |
| syntax, ruff | clean |

## 5. Seals

`tools/seal_v13.py`, 01:20:16 UTC (`tests/out/seal.log`):
- PREREG `ef046c0f1ec092b4fcccfca59a023aad`;
- PINS `932457104830db294e51777fe61e0c96` (39 lines; `md5sum -c` from the repo root: 39/39 OK);
- MD5SUMS `f277c24f55339c9fb6c8725a11097bd9` (51 files; `md5sum -c` in the packet: 51/51 OK).

The seal tool refuses unless:
- the patch is the reshape builder's bytes;
- every file outside the 19 changed ones equals v12's apart from the packet path;
- stage 2b's scorer differs only in `PATCH_MD5`;
- the stage 3 scorer keeps v2's main-build rules and pins the handoff's identities;
- the manifests are v12's minus Part A;
- the v2 / v6 pins hold.

Also checked: v1-v12 still match their own seals (0 mismatches), and the reshape packet's MD5SUMS still holds (0
mismatches, read only). No `__pycache__` or `.pyc` in the packet; every file is o+r.

## 6. Remaining unverified

- **Stage 1 on 1f448599 is T3's to record.** These are this packet's runs of the same commands, not T3's record.
- **The one-build SASS identity is the builder's MEASURED evidence** (nvcc 13.0.88, cuobjdump). It is not recomputed
  here; the identity proof only checks its records and their md5s.
- **The T = 32 width now runs the main build** where v12 ran the small one. That path was timed in M0d's qualification
  but never numerically gated on real weights (the builder's REPORT). v13's stage 3 checks it at iso1024 and in the
  mixed T784 tail, not at T = 32 itself.
- **The real stage 3 envelopes, admission log lines, hook and memory on the H200 are unverified;** stages 2b and 3 are
  still to run. Expected log lines are in the handoff section 3.
- **The v13 stage 3 duration (about 141 s) is CLAIMED** from v12's MEASURED run minus the removed work.
- **The two new preparation steps are T3's to do;** they are written, not executed here. The repo-relative parent
  directories (`serving/`, the repo root) were not checked.
- **Stale comments and docs left unchanged, as path-only or v2-pinned files:**
  - `flow.sh`'s comments still mention Part A;
  - `DESIGN_m0e_selftest.md` and `PR_DESCRIPTION.md` describe the two-build patch 6afbe2f6 and are history;
  - `test_idle_guard.py` prints "v12".
- **Unchanged from v12:** the box's flag, clock and btime; decision E's premise; the live idle-script version; the SGLang
  overlap flags; SSH and cloud stop timing.
- **Pending people:** Sol's narrow re-check of v13; T3's stage 1 record on 1f448599.
