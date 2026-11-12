# shellcheck shell=bash
# ev4 job order (sourced by run_ev1.sh; tests/dryrun_flow_ev1.py drives it with stub steps, no VM, no GPU).
# REPORT ONLY (decision F). ev4 has Part 1 only (Yannic, 2026-11-12 ~12:05 UTC: the memory part is removed, out of scope
# and paused until today's stage 4 result shows whether the judge reports or enforces GPU memory). The cleanup and the
# verdicts always run, in that order. Every step below is a function defined by run_ev1.sh.
COMP_RUNS="cpu gpu nc"   # the CPU companion (seconds), the GPU companion (141 cases), the negative control (47)

flow_main() {
  local n
  if comp_setup; then
    for n in $COMP_RUNS; do comp_run "$n" || true; done   # a run's failure is its result (its records), never a stop
  else
    comp_not_run                                 # writes 40_companion/not_run; no pytest run
  fi
  comp_teardown                                  # always: the companion container removed by name, verified gone
  final_cleanup
  final_verdicts
}
