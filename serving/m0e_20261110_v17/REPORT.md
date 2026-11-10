# M0e v17: the box job for stages 2b + 3 on the rebased patch 79ee7d9d (base 297e54fd, image f832b5c3)

Written 2026-11-10 (`date -u` 20:17 UTC) by the implementation sub-agent (Opus 5.5) for T3. Yannic approved building it at
~19:05 UTC. **SEALED 20:15:17 UTC. NOT RUN.**
- No VM was started, `vmctl` was not touched and no `okc` command was run.
- No git write was made, no operator prep was done, and no secret was read or stored.
- CPU work ran in the dev-job session `20261110T191214-m0e-v17-build-e201ac1ab2c9`.

MEASURED means run or read here, with the file named. CLAIMED means inferred, with the basis given.

## 0. Result

| | |
|---|---|
| packet | `serving/m0e_20261110_v17/` |
| patch | `79ee7d9d931d8658f699fa49fed5a5e9`, the rebase packet's bytes (STAGE 1 PASS 18:45Z, Sol CLEAN) |
| seals | PREREG `b1ee1dcd760e45ac35d26587d65693fd`, PINS `11df2856b5a568d7b296f11d6771fd92` (43 lines), MD5SUMS `e40a8eb310468552b6e22655d7fc05b2` (56 files) |
| offline proof | `tools/run_tests_v17.sh`: **exit 0, 28 of 28** (`tests/out/run_final/SUMMARY.txt`, 20:05:35-20:15:02 UTC) |
| seal negative control | **19/19** (`tests/out/seal_negative_control/seal_nc_v17.log`) |
| budget | expected 21.4 to 32.4 GPU-min (CLAIMED). Cap: the bounded ceiling, **86.17 GPU-min**, as in v16, with the pull and the 900-s health cap inside it |
| GO | **pending**: v16's GO (md5 8c74d628) does not carry over |

For `check_pins.sh`, use the three seal values above.

## 1. Files changed against v16

The diff of every changed file, with v16's packet path read as v17's, is `tools/v16_to_v17.diff` (1,208 lines). The seal
refuses unless it matches. 19 files are v16's bytes apart from the packet path, among them:
- `flow.sh`, `idle_guard.py`, `verdicts.py`, `strict_schema.py`, `stage2b_handoff.py`, `host_memory.sh`,
  `paths.template.json`;
- the items, the fetch plan and the scorers' rule code;
- `session.py`, in all but its two path lines;
- `DESIGN_m0e_selftest.md` and `PR_DESCRIPTION.md`, kept as v16's history.

| file | change | forced by |
|---|---|---|
| `patch.diff` | the rebased patch, identity-checked | the patch |
| `box/run_m0e.sh` | (a) the image by digest (`IMAGE`, `IMAGE_INDEX`, `IMAGE_CONFIG`).<br>(b) New section 2a: when the image is absent, one `docker pull` (cap 900 s), then an identity read-back.<br>(c) The preflight's token audit and container write test, moved here.<br>(d) The base tree: the image's own `/sgl-workspace/sglang/python/sglang`, cut to 297e54fd's file list and checked against every md5, then the patch and `tree_m0e.md5`.<br>(e) The `serving/sglang` check is removed.<br>(f) The 297e54fd tool dir; `client.py` stays in the old dir.<br>(g) `make_tiny` / `verify_tiny` run under `-I`.<br>(h) `S2B_HEALTH=900`.<br>(i) `HARD_END = launch + LAUNCH_WINDOW + 960`.<br>From its stage 3 section to the end it is v16's bytes (the seal checks this). | base, image, tools, 19:14 decision |
| `box/operator/stop_plan.py` | `STAGE2B_CAP` is renamed `LAUNCH_WINDOW`, still 3,520; every deadline keeps v16's number | 19:14 decision (the window) |
| `box/operator/remote_preflight.sh` | (a) The token audit reads the image's environment from the packet's content-addressed config.<br>(b) The image may be absent, and no container runs.<br>(c) /var/tmp must have 100 GiB free (was 50 GB); a separate Docker root, 45 GiB (was 5 GiB). | image |
| `box/stage2b_score.py` | `PATCH_MD5`; the five tool pins; `LAUNCHER`; `TINY_FILES` (8 names); `HEALTH_MAX_S` 900; `BASE_MODIFIED`, now 297e54fd's three files; one message | patch, tools, base, 19:14 |
| `box/stage2b_arm.py` | `TINY` (the 297e54fd launcher), `CLIENT_DIR`, the default health 900 | tools, 19:14 |
| `box/make_overlay_m0e.py` | the import check names `layers.muse_spark.muse_spark_nvfp4_moe` | base |
| `box/m0e_probe.py` | pins `box/realprobe_297e54fd.py` (md5 7fc77198) | base |
| `box/realprobe_297e54fd.py` (new) | realprobe.py 29f0846e with three lines changed:<br>(a) `ROOT` names the realprobe dir, so the manifest binding Sol asked about is kept;<br>(b) the two moved imports.<br>Plus one docstring paragraph. | base |
| `box/m0e_score.py` | `EXPECTED_PATCH_MD5` | patch |
| `box/operator/SYNC_FILES.txt`, `check_pins.template.sh` | no `serving/sglang` and no `realprobe.py`; adds the 297e54fd tools and `ref/`; the `serving/sglang` md5 check is removed | base, tools |
| `manifest/` | (a) `a55ab7d5_*` and `base_a55ab7d5/` are removed.<br>(b) Added: `297e54fd_files.txt` (6,062), `297e54fd_symlinks.tsv` (6), `base_297e54fd.md5` (6,056). The seal re-derives these from `git archive 297e54fd`.<br>(c) `tree_m0e.md5` is the rebase's file.<br>(d) `image/` holds the index, the amd64 manifest and the config; their sha256 equal their digests. | base, image |
| `offline/qualify_offline.py` | the moved norm import; never-run scaffolding that needs an H200 | base |
| `PREREG_m0e.md`, `SESSION_DIFF.md` | PREREG: a new section 0 that governs, ahead of v16's text, which is kept as history. SESSION_DIFF: a new section 17. | all |
| tests | adapted to the new pins (section 2). New: `test_image_section.py` and `image_dryrun.py` | all |
| tools | `seal_v17.py`, `run_tests_v17.sh`, `v16_to_v17.diff` (seal_v16 is removed) | |
| `DECISIONS.log.t3` | Yannic's two v17 decisions, outside the seal | T3's request |

**My design calls (for review):**
1. **The pull runs inside the launcher**, after the idle guard is set. The session must launch by S+300, so the pull cannot be a pre-launch step.
2. **The base tree comes from the image's own package**, the organizers' `base.source`, instead of a synced git tree. That avoids a 91-MB upload before the S+290 cutoff. The image's package equals git 297e54fd for all 6,062 entries, plus exactly 6 extras (MEASURED here in f832b5c3).
3. **`LAUNCH_WINDOW` keeps v16's 3,520 s**, so no deadline moves. The pull and the 900-s cap come out of stage 2b's slack, and a step left without time fails closed.

## 2. Suites (MEASURED, `tests/out/run_final/`)

The runner exited 0 with 28 of 28: each suite exits 0 and prints its pass line, and each control exits nonzero and prints its refusal. MemAvailable was 15-16 GiB before every heavy suite. Environment: `.venv-judge` (torch 2.14.1+cu130, triton 3.8.0) and python3 3.14.4.

| suite | result |
|---|---|
| patch md5, `check_patch --selftest`, `check_patch` | 79ee7d9d; PASS; CLEAN |
| make_tree (full 297e54fd archive) + tree md5s | 14/14 |
| base_manifests vs the git archive | 6,062 / 6 / 6,056 |
| fixtures_cpu | 93/93 |
| dryrun_probe_cpu | OK, 10/10 defects |
| schema_vs_dryrun | 8/8 |
| prove_device_code | IDENTICAL; adds item 7, the rebase record |
| fixtures_scorer | 126/126; adds X17a and X17b |
| fixtures_stage2b | 115/115; adds V17a-c |
| mutation_scorers | s3: 74,327 mutants, 364 PASS whitelisted, **0 outside the whitelist**, 0 crashes. s2: 7,112, 214, **0**, 0. These are v16's counts. |
| test_stage2b_arm | 14/14 |
| dryrun_flow | 29/29 |
| test_stop_plan | 29/29; adds C2b (deadlines = v16's) and C3b (section 2a stays out of stage 3's 960 s) |
| test_idle_guard | 105/105 |
| test_operator_paths | 24/24 |
| **test_image_section** (new) | **16/16**: section 2a under a stub docker. Every refusal exits 2: pull fails, pull past its cap, low disk, wrong Id or digest, HF token, write test, a changed, missing or extra file, a wrong symlink. |
| **image_dryrun** (new, CPU, the real f832b5c3) | **6/6**. Section 2a with real docker builds the exact tree. The overlay is OK and its record passes the scorer's schema. `m0e_probe.modules()`, `publish_judge()` (explicit flags, MARLIN), `quant_config`, `real_post_norm` and `real_layer` work on 297e54fd. |
| qualify_offline `--help`; syntax (8 sh, 30 py); ruff | pass |

**Expectations that moved, and why:**
- **The health sweep in fixtures_stage2b:** H1-H11 and N1 move from 600 s to 900 s, following the bound Yannic moved.
- **v16's case H8** (a cap of 700 s must fail) would now be a legal cap, so it became a 1,000-s cap.
- **P1b in test_operator_paths** ("9 GiB passes") is now refused under the raised 45-GiB floor. 44 GiB and 46 GiB bracket the new floor.
- **Not weakened:** no check was dropped, and every boundary still has a case on each side.

## 3. Fail-first: the v16 pins are refused (MEASURED, in the runner)

| control | result |
|---|---|
| v17's stage 2b fixtures on v16's scorer | exit 1, **55 of 115 fail**, including the clean run P0 (old tool md5s, launcher, base files) |
| v17's stage 3 fixtures on v16's scorer | exit 1: X17a (79ee7d9d refused) and X17b (8c74d628 accepted) fail |
| v16's patch on 297e54fd | refused, exit 3 (the files moved) |
| v16's `tree_m0e.md5` on v17's tree | FAILED |
| v16's a55ab7d5 file list against 297e54fd | differs |
| one CUDA byte changed | DIFFERENT |
| v16's pinned `realprobe.py` on the 297e54fd tree, in the image (image_dryrun D4) | `real_post_norm` and `real_layer` raise `ModuleNotFoundError`: stage 3 would have crashed as pinned |

**Seal negative control** (`tests/out/seal_negative_control/`, run in a scratch mirror):
- The clean mirror reproduces all three seal md5s.
- Each of 10 mutants is refused, and 8 of them again after the diff is regenerated, so the semantic checks refuse them on their own: 19/19.
- The mutants are a widened health bound, a changed stage 3 window, v16's patch md5, an undeclared file, a fourth realprobe line, a fuse deadline, the diff itself, the old tag, v16's tool md5 and a missing base md5.

## 4. Budget

**Bounded rows (MEASURED arithmetic; every deadline is v16's number):** a-e are 78.25 / 80.40 / 81.15 / 83.67 / 84.67 GPU-min. The last local command ends by S+5,170 = **86.17**, below Yannic's 90.

**Expected (CLAIMED): 21.4 to 32.4 GPU-min ($1.07 to $1.62 at $3).** It is v16's measured 953 s plus:
- the pull, 4 to 8 min. 11.79 GB compressed and about 32.4 GB unpacked are new (MEASURED). On 10-27, an H200 VM of the same provider pulled the old 23.9-GB image in about 8-9 min (MEASURED, `rental_mirror/20261027_083818`);
- about 0.5 min for section 2a's other steps;
- 1 to 4 min of FlashInfer autotune on the cold arm, and up to 4 min more if the warm arms repeat it.

**What fits the window (3,506 s from v16's measured launch at S+104):**
- the pull at its 900-s cap plus one cold arm at its full 900-s health cap fits (about 2,363 s);
- three arms each at their full cap do not fit: stage 2b fails closed with exit 20, and stage 3 never runs.

## 5. Remaining risks (first seen on the H200)

1. **The pull's real time is unmeasured.** Over 900 s means exit 2, about 17-19 GPU-min wasted. Docker Hub's anonymous limits are CLAIMED not to matter for one pull. **Disk:** 285 GB was free on 11-09 (MEASURED); the floor is 100 GiB.
2. **The new image's cold start on an H200 is unmeasured** (autotune, capture, HiCache at 1 GB). Over 900 s is a stage 2b FAIL.
3. **The `[fast-moe]` lines in a live 297e54fd server, and `num_marlin_layers = 2` for the omni tiny model,** are CLAIMED from source.
4. **The stage 3 numbers on 297e54fd are unseen.** Stock's finalize at T < 32 is now a Triton kernel. The scorers and their bounds are unchanged.
5. **`publish_judge()` was verified on CPU only.**
6. **Section 2a's two `--rm` containers** are not in the session's cleanup inspection. They run for seconds, and the daemon removes them itself (CLAIMED).
7. **Untracked inputs:** the tiny tools and `client.py` are uncommitted. PINS refuses any change to them.
8. **The 20 stage 3 items were run once before,** in v16 on 8c74d628. No bound or design used them.

## 6. Housekeeping

- **v16's sealed directory:** an import of v16's `stop_plan.py` I ran without `-B` created `box/operator/__pycache__/` there. I removed it. v16's MD5SUMS verify, and its seals d7eb8e23 / 21a7e352 / d5d155e1 are unchanged.
- **Modes:** every file is o+r and every directory o+rx.
- **No `__pycache__`** is in the packet.
- **The dev-job session** is finished.
