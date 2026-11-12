# shellcheck shell=bash
# ev1 job order (sourced by run_ev1.sh; tests/dryrun_flow_ev1.py drives it with stub steps, no VM, no GPU).
# REPORT ONLY (decision F): Part 2 runs whatever Part 1 found. The only condition on Part 2 is v23's container rule: the
# memory container is named and started only after the companion container is verified gone and the GPU is idle
# (mem_handoff_ok); otherwise Part 2 is recorded as not run. The cleanup and the verdicts always run, in that order.
# Every step below is a function defined by run_ev1.sh.
COMP_RUNS="cpu gpu nc"   # the CPU companion (seconds), the GPU companion (141 cases), the negative control (47)

flow_main() {
  local n
  if comp_setup; then
    for n in $COMP_RUNS; do comp_run "$n" || true; done   # a run's failure is its result (its records), never a stop
  else
    comp_not_run                                 # writes 40_companion/not_run; no pytest run
  fi
  comp_teardown                                  # always: the companion container removed by name, verified gone
  if mem_handoff_ok; then
    mem_run                                      # the memory container: stock arm, then patched arm
  else
    mem_not_run                                  # writes 50_memory/not_run; starts nothing
  fi
  final_cleanup
  final_verdicts
}
