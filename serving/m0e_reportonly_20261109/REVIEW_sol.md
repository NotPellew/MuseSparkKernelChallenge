FIX FIRST

Independent correctness review, including the additional dependency-scope questions. Written after `date -u` returned **Mon Nov 9 15:16:48 UTC 2026**. This is a source/CPU harness review, not GPU qualification or permission to start.

**MEASURED scope:** tests executed on private copies inside two dev-job sessions; no GPU execution, compiler, VM, vmctl, okc, external network or Git mutation. This review is the only repository file written. Both sessions finished with `session_open: false` and `scratch_removed: true`. No production test or expectation was weakened. Heavy suites started above 10 GiB MemAvailable; the minimum recorded across the first session's suite starts was 19,078,476 KiB.

Evidence directories:

- `ART`: `/home/yannic/.local/state/dev-job/jobs/20261109T150329-m0e-reportonly-sol-review-da1380db6f7a/artifacts/`
- `DEP`: `/home/yannic/.local/state/dev-job/jobs/20261109T151421-m0e-reportonly-sol-dependency-re-87175115398a/artifacts/`

Source references are relative to this packet unless a repository-relative path is given. MEASURED identifies source/CPU/retained-record evidence; CLAIMED identifies runtime implications or estimates.

**Blocking issues**

**1. TERM during host tree setup can leave its grandchild running after cleanup is marked verified.**

**MEASURED source:** `box/ro_lib.sh:54-65` records only the background timeout PID. `:99` uses this helper for the tree-building shell, whose commands are therefore descendants of that timeout. Cleanup at `:284` KILLs only that PID, not its process group or descendants, then `:311-312` can declare cleanup verified without checking host children. `box/run_ro.sh:102` subsequently stops the watchdog and exits. Container/scratch absence does not establish that the tree-builder's commands ended.

**MEASURED reproduction:** `ART/independent_foreground.py` exercises the real launcher, ro_lib and pinned rp_lib with the supplied fixture's device/Docker stand-ins, but **real GNU timeout**. Replace only the tree builder with a shell running a foreground child that sleeps, then TERM the launcher after that child starts. The launcher exits **143 after 0.114 s**, with `cleanup_verified.txt = 1`, `tree_removed.txt = removed` and report cleanup verified, while the child's `/usr/bin/sleep 120` is still alive. Receipt: `ART/foreground/independent_full_signal.json:2-9`. The reproduction explicitly kills its surviving child afterward. A direct-child control did terminate; the failing case requires the grandchild that an ordinary tree-building shell creates.

To reproduce, create a new managed scratch repo containing copies of this packet and `serving/m0_20261104_realprobe/box/rp_lib.sh`, then run `python3 -I -B ART/independent_foreground.py` inside that session. Its fixture constructs the remaining stand-ins itself; no Docker daemon is used.

**Why blocking / CLAIMED:** a hung copy/helper can lose its supervisor and remain running after the launcher and watchdog finish. This breaks the no-leftover-process guarantee; the cloud stop is then the remaining containment.

**Smallest fix:** terminate the recorded timeout's owned process group/descendants, not just its leader, and verify their termination within the cleanup reserve before declaring cleanup verified or disarming the watchdog. Add a real-time TERM-during-host-setup fixture with a foreground grandchild. The current TERM fixture covers the container-test path, whose teardown masks this host-process case.

**2. Missing, empty or corrupted pytest logs are accepted with no finding.**

**MEASURED source:** `box/ro_summary.py:305-307` records only `.exists()` for each log. `:309-339` never uses that result to set completeness or add a finding. `tests/test_summary.py:211-213` explicitly whitelists structural mutations of every `.log`, including deletion, emptiness and garbage; this exemption is not derived from the requested fail-closed log contract.

**MEASURED reproduction:** create the supplied `make_complete` fixture, delete `20_companion/gpu_companion.log`, and run the unchanged summary. It returns **0 / COMPLETE / zero findings**, still reporting **141 passed**. Deleting both CPU and GPU logs, emptying the GPU log or replacing it with `not a pytest run` has the same outcome. `ART/independent_repros.py` contains the executable cases; receipts: `ART/independent_summary.json:24-109`. The unchanged control also returns COMPLETE with no findings.

**Smallest fix:** require readable, nonempty, completed pytest logs for both runs, cross-check their completion/count evidence with exit status and JUnit, and make missing/malformed/partial log evidence INCOMPLETE. Remove the blanket structural-log whitelist and add literal rule-derived negative fixtures. Preserve the distinction between a fully recorded test failure and missing evidence.

**3. The JUnit parser can report 141 passed from malformed or contradictory evidence.**

**MEASURED source:** `box/ro_summary.py:174-195` accepts any parseable XML root, counts every descendant named `testcase`, and subtracts direct failure/error/skip children. It does not validate JUnit structure, case identities/uniqueness or declared suite totals. `:335-339` leaves completeness true even when the case inventory is partial.

**MEASURED reproduction:** on separate copies of the complete fixture, replace the GPU XML with each of:

- `<not-junit>` containing 141 unnamed `<testcase/>` elements;
- a suite containing the same named testcase 141 times;
- a suite declaring `tests="142" failures="1"` but containing only 141 passing case elements.

All three return **0 / COMPLETE / zero findings / 141 passed**. A suite declaring 141 tests but containing only 140 returns **0 / COMPLETE**, with a count finding instead of INCOMPLETE. Receipts: `ART/independent_summary.json:112-200`; reproduction: `ART/independent_repros.py`. The supplied fixture Y16 itself expects COMPLETE for a short inventory (`tests/test_summary.py:159-160`); it does not test the requested partial-evidence rule.

**Smallest fix:** validate the pytest JUnit envelope, require named unique cases, reconcile suite totals and outcomes with the actual cases and completed log, and require the planned inventory before treating evidence as complete. Malformed, contradictory or partial records must be INCOMPLETE. A valid full run with actual failures can remain COMPLETE with findings.

**4. The decode path reads two official configuration files without enforcing their sealed expected hashes.**

**MEASURED source:** `box/ro_probe.py:184-186` calls the pinned realprobe module's `official_configs`. That function directly reads `serving/m0_20261104_realprobe/box/realprobe.py:162-166`, namely `manifest/official/config.json` and `manifest/official/hf_quant_config.json`, without checking their hashes. The former supplies the norm epsilon through `box/ro_probe.py:149`; the latter supplies quantization settings through `:186` and realprobe's `quant_config` at `:169-173`.

The expected hashes exist in the pinned `serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json:15-24`, but this packet's pin checker (`box/operator/check_pins.template.sh:6-12`) and launcher (`box/run_ro.sh:60-63`) never compare those expectations with the consumed files. The fetcher only checks its plan-to-manifest identity and weight-file ranges (`serving/m0_20261104_realprobe/box/hfrange.py:573-584`); it does not validate these local config files. A SHA256 snapshot made from current working bytes by `tools/prepare_ops.py:177` proves transport identity, not conformity to the sealed config expectations.

**MEASURED reproduction:** `DEP/dependency_repros.py` changes only copied official metadata: `post_norm_eps` from **1e-8 to 0.125**, and quantization `group_size` from **16 to 17**, leaving PINNED_MANIFEST and all packet seals unchanged. The actual remote-form `check_pins` still returns **0 / ALL_PINS_VERIFIED**. The unchanged production `official_configs()` returns both altered values, although neither file matches its sealed expected MD5. Receipt: `DEP/dependency_repros.json:21-29`; checker output: `DEP/official_metadata_drift_pins.log`. These mutations model drift before operator preparation takes its current-byte snapshot. No weight download or GPU execution occurred.

**Why blocking:** the answer to the additional question 1 is **NO**. The intended configuration identity is not enforced before use, so changed numerical/build inputs can reach an observation advertised as using the pinned configuration.

**Smallest fix:** before either file is consumed, require its MD5 to match `small_official_files` in the already sealed PINNED_MANIFEST, or add both exact expected digests to this packet's PINS and reseal. Gate the probe on failure. Add separate config and quant-config drift fixtures; leave the expected manifest unchanged in those fixtures.

**Notes and remaining answers**

**Additional dependency questions — MEASURED.** The 11 specifically named files do not themselves expose a semantic input gap:

- The seven legacy manifests all occur in realprobe's `MD5SUMS_v2` and `MD5SUMS_v3` (`serving/m0_20261104_realprobe/MD5SUMS_v3:8-20`). All seven current hashes match v3; six match v2, whose older fetch_plan hash differs. Those historical seals are not enforced by this job, but these seven files are unused by the selected observation path. The host fetch explicitly takes **this packet's** sealed fetch_plan and the pinned PINNED_MANIFEST (`box/ro_lib.sh:112-114`). The probe defines its own Scratch, reading this packet's plan (`box/ro_probe.py:66-72`); it does not instantiate realprobe's legacy Scratch or run its Q2 stage.
- The four working-tree overlays are neutralized as claimed: restore three originals at `box/ro_tree.sh:18`, remove files absent from the base at `:19-21`, require the exact inventory at `:23-24`, verify originals at `:25`, apply the pinned patch at `:26`, and verify patched/test files at `:27,36`. Startup also checks the sealed base-tree manifest (`box/run_ro.sh:62-63`); the four dirty paths are intentionally outside that manifest.
- Independent copy test: replace all seven files with invalid text and all four Python overlays with a raising marker. The real pin checker and real tree builder both exit **0**; the old M0d file is absent and none of the three restored files contains the marker. The production fetch-plan loader, config loader and probe Scratch open only PINNED_MANIFEST, the packet's fetch_plan and the two official configs identified in blocker 4. The fetcher's network executor alone was replaced by a recorder, so this proves input selection, not HTTP behavior. See `DEP/dependency_repros.json:6-19`, `DEP/tree.log` and `DEP/legacy_seven.json`.

Thus, for additional question 2: **ordinary content drift in those 11 files cannot change the selected fetch or built Python/CUDA bytes through these paths without being neutralized or refused**. Not all 11 drifts cause refusal: unused data is ignored, and overwritten/removed overlays are deliberately accepted. The actual uncovered reads are the two official configs, beyond the reported 11. No concurrent-writer or hostile-filesystem claim is made under decision E.

**Seals and tests — MEASURED.** The requested three hashes match exactly: PREREG `b383537c1e9d8b72a9ff5617129f989b`, PINS `0bd644d48804f288dc2786ca6c366d8a`, MD5SUMS `3330b229cc076273bc0068acfae56f69`. The complete copied seal check passes (`ART/seal_check.log`). Stop-plan **28/28**, operator **45/45**, idle guard **105/105**, launcher **175/175** including all **11** fail-first mutants, and summary **31/31** pass. Summary mutations reproduce **1,126**, with **168** whitelisted unchanged outcomes and no unwhitelisted unchanged result or crash. The broad log whitelist explains why that green result misses blocker 2. Both deliberate broken-summary controls fail the expected **2 / 3** fixtures (`ART/summary_fail_first.json`). Launcher mutation expectations mostly encode the stated reserves, ownership and mount rules; the real timeout/grandchild case was absent. An initial direct operator-suite invocation under dev-job's restrictive umask produced **44/45** on its permission fixture; repeating under the suite runner's explicit `umask 022` gives **45/45**, without changing code or expectations.

All v2-v16 PINS/MD5SUMS verify: **30 manifests / 1,360 entries**. A wider inventory of **50 M0e manifests / 2,425 entries** finds four historical PINS mismatches, all for shared `serving/tools/STAGES.md` in offline v1-v4. For example, offline v4's `PINS.md5:71` expects `423953bf33c22c608fd038c094aba3ed`; current STAGES is `db0c1dd3c30899f0bb6400fb8fd68bb8`. Every inventoried MD5SUMS matches. These older documentation-pin drifts are a note, not a blocker for this job. Receipt: `ART/all_seals.json`. The main fetched results still match the builder's before-run inventory (`ART/main_results_check.log`).

**Numerical plumbing and isolation — MEASURED source/CPU.** The real tree-builder/probe dry run passes with **2/2** synthetic items and **128** runner calls, with a T=1-only defect visible at T=1 and absent at T=8 (`ART/dryrun_ro_probe_cpu.log`, `.json`). `box/ro_probe.py:153-175` selects the first T rows per expert and compares those exact FP64-reference rows using block_stats. This is a CPU stand-in, not the companion's 141 GPU cases or a real-weight run. Companion commands select the pinned seven CPU files and GPU file on the verified patched tree, use a fresh extension directory, and never install pytest (`box/ro_lib.sh:240-267`). Missing pytest is recorded as not run. Decode mounts are narrowed to this packet, realprobe, its own output/fetch state, tree and scratch (`:178-182`); the companion mounts tree and its own records (`:240-242`). No main-job result archive/delete/restore path remains. Desk margins recomputed from copied real records agree with the report (`ART/desk/margins.json`).

**Stop/budget controls — MEASURED source/CPU; durations CLAIMED.** There is one nonretrying VM-start call (`box/operator/session.py:231`). The price-expression controls accept **2.999999** and reject **3**, **3.01**, negative and nonfinite prices (`ART/price_and_start.json`); source also requires the correct region/platform, USD/GPU-hour and a fresh quote (`:210-228`). Fuse arming/readback precedes HOLD_START removal/start (`:220-231`); HOLD_START restoration is in cleanup and the fuse (`:154-157,221`). The v12 decision-E guard passes its copied 105-case suite, including malformed boot-time refusal. The stop-plan fixtures reproduce recovery end **S+1260**, stop-command end **S+1435**, fuse **S+1440**, watching end **S+1680**, and nominal last-local-command ceiling **S+1770 = 29.5 min** (`box/operator/stop_plan.py:19-35`). These client/control-flow bounds do not prove remote descendants have ended: blocker 1 is a measured counterexample. They also do not guarantee billing cessation if the cloud fails to stop. The **9.85-13.10 GPU-min** expectation remains CLAIMED for these bytes.

**Could not verify:** actual H200 companion cases, real-weight decode arithmetic, image pytest/dependency availability, cold-build duration, Docker/CUDA fault cleanup, real HTTP content-address enforcement, SSH cancellation/remote process lifetime, live decision-E exclusivity, current price/VM/fuse state, physical shutdown or billed GPU minutes. No live operator session was executed or imported. Preparation receipts were inspected read-only; they do not replace those runtime checks.
