# HANDOFF: single-H200 serving rehearsal + c1b MoE port

Owner: T3 implementation sub-agent, 2026-10-29 21:35-22:15 UTC. PC only: no box, no okc, git read-only (no commits;
the serving/sglang index untouched: the patch is `git diff` + `git diff --no-index` for the new file).
Plan, rules, can/can't, box-minute estimate: README.md. Do not re-derive; read it.

## State (2026-10-29 22:15Z)

* Built and verified on the PC (MEASURED; logs in `out/`): port module + hooks, patch CLEAN, judge-image import,
  judge-image build with SASS identical to c1b (4/4), local sm_120 PORT_CHECK OK, judge-image sm_120 PORT_CHECK OK
  with stock Marlin side by side, analyzer/summarizer offline test OK, 2-layer rehearsal checkpoint written and its
  plan checked against the released configs and the released drafter header.
* Box jobs: 9 `#HOLD` lines at the end of `h200/next_window/queue.txt` (rh-prep ... rh-wgs). Nothing ran on the box.
* Release needs: Yannic's GO for box time, then the localwarm push in the queue comment, then un-HOLD.

## Files

| file | md5 (8) | role |
|---|---|---|
| make_port.py | c8e08c94 | c1b -> port module generator (asserts c1b 832a2eae; `--check` = up to date) |
| port_tail.py | 7080dea6 | SGLang side appended by make_port.py (prepare_layer, FastMoe, self-test, reference) |
| port_check.py | caf27b1b | kernel-path check: local / `--with-sglang` (judge image on sm_120) / `--h200` |
| image_check.sh / image_smoke.py | c8a1d2ab / fcc0ac2a | judge image on the local card (with and without our kernels) |
| build_check.sh / warm_port.py / sass_compare.sh | 68e77b2a / 88fdf782 / b2984b2b | judge-image build + SASS identity vs c1b |
| make_shard.py | 24751160 | shard62 / shard2 checkpoints (target + DFlash2 drafter, one-rank shapes) |
| rehearse.py | 5ac999bc | one arm = one server; streaming multi-turn client, profiler, clock sampler, repeat |
| analyze_trace.py / summarize.py | 01f31522 / 3fd0b2d9 | step split / tables + rules D1-D7 |
| jobs.sh | 94c1accc | box entry points (md5 gate, preflight, stale-lock cleanup) |
| test_offline.py | 5fbbf47a | synthetic test of the analysis |
| MD5SUMS | cc8aa22d | what jobs.sh verifies on the box |
| ref/RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json | sha256 cc74b21a | the released drafter's tensor list (HTTP range read, repo ungated) |
| out/patch_c1b.diff | be89fae6 | the serving patch as it stands |

Port: `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py` 668b5eb5; hooks:
`layers/quantization/muse_spark_nvfp4_moe.py` 18f90998, `layers/muse_spark_fp4_moe.py` c810cff8, `environ.py` 827055b5.

## If you change something

* Port: edit `port_tail.py` (or c1b upstream), run `make_port.py`, then regenerate the patch
  (`cd serving/sglang && { git diff; git diff --no-index -- /dev/null python/sglang/srt/layers/moe/muse_spark_fast_moe.py; } > ../rehearsal_2026-10-30/out/patch_c1b.diff`),
  `check_patch.py`, `build_check.sh`, `port_check.py` (local) and `image_check.sh`; then refresh `MD5SUMS` (command in
  the git history of this file's creation: the list in README §1 + deps) and the md5s in the queue comment.
* A new body (not c1b): make_port.py's markers assume c1b's host layout (`_ext`, `_pack_codes`, `_unit_order`,
  `_wgs_copy`, okc_run's 14-slot w[] contract); check the slot table in port_tail.py first.

## Open items for whoever picks this up

1. Memory: `split` (default) is 2x stock per layer and cannot fit the real model; decide after rh-wgs whether `wgs`
   becomes the default for the node, or whether the skinny builds learn to read the WGS copy (kernel work).
2. c1b's run-to-run nondeterminism (atomic sum of squares): matters only if D4 says the check wants exactness.
3. If rh-ours shows TTFT > 2x stock (D2), prefill needs a path; Marlin is not available once the checkpoint layout
   is freed.
4. The torch-trace buckets are heuristic: audit the printed top kernels per bucket before quoting shares.
