# KPIP v2.3 prospective minimal counter-acquisition correction

READY FOR NEW INDEPENDENT REVIEW ONLY. No KPIP version has run CUDA/ncu here. This is not an accepted hardware release. Old v1/v2/v2_1/v2_2 and their seals stay immutable. This addendum inherits v2_2/PREREG_V22.md's population, seeds, 512MiB flush, three mandatory arms, indices3/5/11, three launches each, official sampled correctness/identity, interpretation limits and 1800s total/+1600s collection budget. No math/driver/fixture/precision/tolerance changes. No timing/preference/mechanism/serving claim.

## Exact prospective changes

Sol's v2.2 F1 counterexample controls the release despite Grok's independent CLEAR; this is a demonstrated acceptance gap, not a vote. Each MoE raw result MUST contain scalar launch__grid_size and launch__block_size, parseable finite positive INTEGERS. Missing columns/blank/NaN/Inf/zero/negative/fraction/tuple/text are INVALID. These are validated separately from counter-unit conversion. Existing marker/order/template/population checks remain. Both fields were already requested through LaunchStats, so there is no new experimental arm or counter population.

Elapsed cycles sm__cycles_elapsed.avg is explicitly mandatory, finite positive and unit-checked in the analyzer and preflight required-metric query. It was already in WANT; the v2.2 prose had not been implemented consistently. Per-pipe ALU/FMA zero remains legal; required counters are never filled with zero. Optional metrics remain optional.

Sol's F2 PC counterexample is addressed by withholding ambiguous attribution: equal canonical function names cannot identify raw result IDs across exports. If names repeat (as in this fixed multi-launch population), retain the raw source CSV but mark shape-specific PC attribution UNAVAILABLE and emit no per-shape PC percentages/sample-derived tags. Do not assign by position. Required raw counters stay marker-attributed and may qualify independently. No new unsupported launch-ID syntax is invented. Reordering same-named source blocks cannot change the reported per-shape read-out.

## Exact release surface after independent clearance

Inside okc_dev, repo cwd, unused OUT, exclusive queue; root refreshes spot price strictly below $2/GPU-h, spacing one start attempt/hour, supported1830/3201 readback and applicable restart warm-up. Clear inherited frozen keys; invoke ONLY the shell:

    timeout --signal=TERM --kill-after=5s 1800s env -u ARMS -u LAUNCHES -u DEADLINE_S -u ARM_TIMEOUT -u KPIP_FLUSH_MB KPIP_V23_SEAL=<reviewed literal> OUT=h200/results/kpip_v23_attempt1 bash dev/research/kperm3_imad_prof_2026-10-31/v2_3/run_prof_v23.sh

Root must provide a concrete parent-owned cgroup/job that owns ALL descendants including setsid sessions, and kills/reaps the group on cancellation/hard-kill/queue backstop. GNU timeout alone is not that containment. Queue1860s is cleanup slack, not extra experimental budget. Do not start if the outer cgroup is unproven. No keepalive; fetch and stop VM after ready queue drains.

Joint acceptance requires actual outer rc0, elapsed<=1800s, source seal unchanged, complete terminal verdict.json(status RAW_COLLECTED, terminal true), matching job_status.json verdict, VERDICT and last stdout exactly KPIP VERDICT RAW_COLLECTED. No grep acceptance. analysis.json is intermediate. Any timeout/nonzero/cancellation/mismatch is INVALID even with a positive file.

First live metric/export/schema/name/geometry/mapping/clock precondition/prepare/memory/budget mismatch is fatal INVALID. Preserve all files, no retry, after-data threshold/schema widening, allowlist or changed directory rescue. The original KPERM finish-time A/B+A/A -> separately reviewed timeline -> scale-work control sequence is separate and unchanged.

## Evidence and untested scope

Driver prof_drv_v2.py is BYTE-IDENTICAL to independently reviewed v2.2 c2c6a89d40f3f98b60b159a2db26c260. No actual driver/CUDA/ncu re-execution. Mapping scope still excludes most memory-loaded cubins/PTX except marker when exposed. The only supervisor logic delta is making the already-requested cycle metric mandatory at query time; output default/docs use the new version. Entry seal variable/path version changes only. Parent-cgroup, actual tool schemas, real loaded binary and full hardware numeric behavior remain root first-contact prerequisites.

Tests under root_tests are synthetic CPU/fake-tools evidence, not GPU/performance qualification. They write their result files IN PLACE: reviewers must inspect, redirect or copy a structured closure to their own scratch rather than mutate this sealed tree.
