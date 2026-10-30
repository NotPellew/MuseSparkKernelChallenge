# HANDOFF: single-H200 serving rehearsal + c1b MoE port

Owner: T3 implementation sub-agent, 2026-10-29 21:35-22:15 UTC. PC only: no box, no okc, git read-only (no commits;
the serving/sglang index untouched: the patch is `git diff` + `git diff --no-index` for the new file).
Plan, rules, can/can't, box-minute estimate: README.md. Do not re-derive; read it.

## Revision 4 (2026-10-30 11:25Z): window 3 results + its two follow-ups (details: README.md top)

* Profiler wrote 0 traces where we looked: relative output dir + server cwd /tmp. Arm dir now absolute; the server's
  "saved to" line is checked. Startup: the +127 s was the cold shard read (308 vs 12 s); the port's prepare is ~16 s
  for 62 layers and ours captures prefill graphs 217 s faster. `--prewarm`, `startup_phases`, per-layer repack /
  test times; wgs layers after the first self-test at T=128 only. New patch md5 746bb7b0 (overlay rebuilt per md5).

## Revision 3 (2026-10-30 09:05Z): the first box run's two tooling failures (details: README.md top)

* 0671 Rust TreeCore missing in the source-only tree -> make_overlay.py (image install + git apply patch_c1b.diff),
  jobs.sh `overlay` in prep / portcheck / arm / det (`RH_TREE`), rehearse.py `check_tree` refuses a tree without it.
* 0673 `/flush_cache` 400 (race with the scheduler's running batch, not the request schema) -> `?timeout=120`;
  HTTP error bodies logged; logprob accumulation fixed (was 1 of 220).
* New files: make_overlay.py, image_api_check.py, test_overlay_image.sh. Tests: test_rehearse 29, image_api OK,
  overlay OK; summarize / port_tail / offline unchanged and still OK.
* Nov 5: our patch does not cause or change this; see README revision 3 item 3.

## Revision 2 (2026-10-29 23:00Z): Kimi review + KernelLab zzn / zzo / zzp acceptance list, all items done

1. One final result.json write after every check; ok=false + error whenever rc != 0 (rehearse.py `validate`).
2. ours-type arms need n_fast == expected_layers (62 on shard62, from the model's config.json), n_fallback == 0 and
   the expected layout; image / stock arms need n_fast == 0 (rc 3 otherwise).
3. summarize.py decides D1-D7 in code; exit 1 on any missing / rejected input or INVALID rule (stored ok=false is
   rejected), exit 4 on a D2 / D5 gate FAIL; jobs.sh summary accumulates both modes.
4. Zero traces / an unusable trace / a failed or hung /start_profile fail the arm; the profiler request is joined.
5. Startup timeout, SIGTERM / SIGHUP and the whole-arm deadline kill the server's process group; the port check's
   Marlin comparison gates (8 rows), plus 5 fault-injection cases (4 run locally, self-test miss on the box).
6. Negative tests: test_summarize.py (33), test_rehearse.py (23, fake SGLang server), test_port_tail.py (3).
Port default layout = wgs (environ.py + prepare_layer); arm `ourswgs` is the candidate; arm `ours` (split) is not
released. The extension build runs in a deadline-bounded child process (S4). New queue line: rh-summary-final.

## State (2026-10-29 22:15Z, revision 1; superseded where revision 2 says otherwise)

* Built and verified on the PC (MEASURED; logs in `out/`): port module + hooks, patch CLEAN, judge-image import,
  judge-image build with SASS identical to c1b (4/4), local sm_120 PORT_CHECK OK, judge-image sm_120 PORT_CHECK OK
  with stock Marlin side by side, analyzer/summarizer offline test OK, 2-layer rehearsal checkpoint written and its
  plan checked against the released configs and the released drafter header.
* Box jobs: 9 `#HOLD` lines at the end of `h200/next_window/queue.txt` (rh-prep ... rh-wgs). Nothing ran on the box.
* Release needs: Yannic's GO for box time, then the localwarm push in the queue comment, then un-HOLD.

## Files

| file | md5 (8) | role |
|---|---|---|
| make_port.py | 4d03b10f | c1b -> port module generator (asserts c1b 832a2eae; `--check` = up to date) |
| port_tail.py | d2d12fbb | SGLang side appended by make_port.py (prepare_layer, FastMoe, bounded build, self-test, reference) |
| port_check.py | 3cbc6b20 | kernel-path check: local / `--with-sglang` (judge image on sm_120) / `--h200`; Marlin gate + faults |
| image_check.sh / image_smoke.py | c8a1d2ab / fcc0ac2a | judge image on the local card (with and without our kernels) |
| build_check.sh / warm_port.py / sass_compare.sh | 68e77b2a / 88fdf782 / b2984b2b | judge-image build + SASS identity vs c1b |
| make_shard.py | 24751160 | shard62 / shard2 checkpoints (target + DFlash2 drafter, one-rank shapes) |
| rehearse.py | d9bf388e | one arm = one server; validate-then-write-once, group kill, profiler join, trace checks |
| analyze_trace.py / summarize.py | 01f31522 / 308003d8 | step split / D1-D7 decisions + exit codes |
| jobs.sh | 237f62c1 | box entry points (md5 gate, preflight, stale-lock cleanup, summary rc accumulation) |
| test_offline.py / test_summarize.py / test_rehearse.py / test_port_tail.py | 7ed53300 / c8fe5e9a / 8f9b3a17 / cdf31c39 | PC tests |
| make_overlay.py / image_api_check.py / test_overlay_image.sh | 08785cb0 / 9c2f6bdd / 28520e5d | revision 3: the image-install + patch overlay; request schema vs the image API; overlay test |
| MD5SUMS | c59614bc | what jobs.sh verifies on the box |
| ref/RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json | sha256 cc74b21a | the released drafter's tensor list (HTTP range read, repo ungated) |
| out/patch_c1b.diff | 746bb7b0 | the serving patch as it stands (CLEAN) |

Port: `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py` a70152cc; hooks:
`layers/quantization/muse_spark_nvfp4_moe.py` 18f90998, `layers/muse_spark_fp4_moe.py` c810cff8, `environ.py` e2bc2bd5.

## If you change something

* Port: edit `port_tail.py` (or c1b upstream), run `make_port.py`, then regenerate the patch
  (`cd serving/sglang && { git diff; git diff --no-index -- /dev/null python/sglang/srt/layers/moe/muse_spark_fast_moe.py; } > ../rehearsal_2026-10-30/out/patch_c1b.diff`),
  `check_patch.py`, `build_check.sh`, `port_check.py` (local) and `image_check.sh`; then refresh `MD5SUMS` (command in
  the git history of this file's creation: the list in README §1 + deps) and the md5s in the queue comment.
* A new body (not c1b): make_port.py's markers assume c1b's host layout (`_ext`, `_pack_codes`, `_unit_order`,
  `_wgs_copy`, okc_run's 14-slot w[] contract); check the slot table in port_tail.py first.

## Open items for whoever picks this up

1. Memory: done in revision 2 (`wgs` default). Open: whether wgs is fast enough at T <= 16 (rh-portcheck timings,
   rh-wgs c=1/4); if not, the skinny builds would have to read the WGS copy (kernel work).
2. c1b's run-to-run nondeterminism (atomic sum of squares): matters only if D4 says the check wants exactness.
3. If rh-wgs shows TTFT > 2x stock (D2 FAIL), prefill needs a path; Marlin is not available once the checkpoint layout
   is freed.
4. The torch-trace buckets are heuristic: audit the printed top kernels per bucket before quoting shares.
