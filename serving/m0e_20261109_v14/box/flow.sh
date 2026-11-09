# shellcheck shell=bash
# M0e job order (sourced by run_m0e.sh; tests/dryrun_flow.py drives it with stub steps, no VM, no GPU).
# Stage 2b (tiny model, STAGES.md) runs first. Stage 3 (real weights) starts ONLY if the stage 2b scorer
# says PASS. On any stage 2b failure: no weights are fetched, no stage 3 container, no warm-up or Part B; the
# launcher cleans up and exits 20, and the operator session then fetches the results and stops the VM.
# Every step below is a function defined by run_m0e.sh; nothing of stage 3 is reachable except through s3_run.
S2B_ARMS="stock_a stock_b patched"   # STAGES.md: stock, stock again, patched; each a fresh server

flow_main() {
  local arm ran=0
  STAGE2B=FAIL
  if s2b_setup; then
    for arm in $S2B_ARMS; do
      if s2b_arm "$arm" && s2b_gate_arm "$arm"; then ran=$((ran + 1)); else s2b_skip_rest "$arm"; break; fi
    done
  fi
  s2b_teardown                                   # always: servers, container, tiny model, overlay; handoff recorded
  if s2b_score_final && ((ran == 3)); then STAGE2B=PASS; fi
  if [[ "$STAGE2B" == PASS ]] && s3_handoff_ok; then
    s3_run                                       # stage 3: fetcher, NVML, container, warm-up, Part B
    # >>> v14 report-only addition (Yannic, 2026-11-09): a verified copy of the patched tree for the companion GPU test
    companion_snapshot
    # <<< v14 report-only addition
  else
    s3_not_run                                   # writes 30_stage3/not_run with the reason; starts nothing
  fi
  final_cleanup
  final_verdicts                                 # v14: runs the report-only companion step after verdicts.py, then exits
}
