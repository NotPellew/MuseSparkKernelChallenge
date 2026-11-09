# shellcheck shell=bash
# M0e companion job order (sourced by run_m0e.sh; tests/dryrun_flow.py drives it with stub steps, no VM, no GPU).
# Yannic's decision G (2026-11-09): v16's stages 2b and 3 are replaced by ONE step, comp_run: the companion GPU test file
# and the CPU check in one container on the patched tree. Then v16's cleanup, and an exit code that only says whether the
# GPU test ran (no on-box scorer: the PC's tools/desk_companion.py parses the fetched records).
# Every step below is a function defined by run_m0e.sh; nothing of the companion is reachable except through comp_run.

flow_main() {
  comp_run                                       # the container, the CUDA pin, the build check, the GPU file, the CPU check
  final_cleanup
  final_verdicts
}
