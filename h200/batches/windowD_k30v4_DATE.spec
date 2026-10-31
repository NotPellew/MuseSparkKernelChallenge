# Window D, 2026-10-31: the stack10 K=30 skew rate test RERUN under PRE-REGISTRATION v4 (KernelLab, prereg 0ec461cf, scorer v4 4b3b46ec), ONE job.
# GO (Yannic 2026-10-31 08:33 CET, card via KernelLab, and his AskUserQuestion answer "Path-gated K=30 rerun first" ~08:45 CET to T3):
#   "Option b: waive d32, rerun K=30 under new prereg with path gate + warm-up, submit if it passes." It covers exactly this one run; a rerun
#   after INVALID needs a new GO. Start only after the reviews (KernelLab + one cross-vendor) and Yannic's start confirmation with the price.
# Why a new window: window C's K=30 run (job 0758) is a pre-registered FAIL that comes entirely from s10on running the no-RR path after a cold
#   first prepare (KB decode D-WINDOWC-S10); v4 adds the warm-up + path gates so that cannot happen silently again.
# RELEASE:  WD_DATE=<YYYY-MM-DD> bash h200/release_batch.sh h200/batches/windowD_k30v4_DATE.spec
# CHECK:    bash h200/release_batch.sh h200/batches/windowD_k30v4_DATE.spec --check
NAME=windowD_k30v4_${WD_DATE:-DATE}
GRP=( "wd-s10-skew-k30v4" )
RDIRS=( h200/results/s10_skew_k30v4 )
WARM=()
CLOCK_GROUPS=()
