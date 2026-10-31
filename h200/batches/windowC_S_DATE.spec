# Window C, VARIANT S (power study; NOT approved, Yannic decides later with a price). Built 2026-10-31 by the window-C builder (Sonnet 5.5).
# Use S when window B's J2 (b-pcap-waitbench, Q1 rule in power_merge.md D1 + KernelLab 31e) says Hopper's hint-less try_wait ALREADY SUSPENDS:
#   NOT positive = trywait - none < 3 x (trywait_h - none), or < 2 W in total, or trywait's lowest round W <= none's highest round W (5 rounds).
# Then window C is only study (c)'s clock-locked falsifier (~30-45 min): unlocked wc-preflight, then release_locked.sh (host lock 1400, D2 probe,
# the pair kimi-pc1400-wgs / +kimi-pc1400-stock, or the 1300 twins). Read h200/spec/windowC/README.md.
# RELEASE (one command line; the second script takes over the VM stop from the first one's watcher):
#   WC_DATE=<YYYY-MM-DD> bash h200/release_batch.sh h200/batches/windowC_S_DATE.spec && WC_DATE=<YYYY-MM-DD> bash h200/release_locked.sh h200/batches/windowC_S_DATE.spec
# CHECK (no side effects):  bash h200/release_batch.sh <this> --check ; bash h200/release_locked.sh <this> --check
# WC_M1=1 adds the M1 fallback (only if window B's M1 summary says "NO tensor-core loop found"). WC_SKEW=1 / WC_S10V=1 add the two OPTIONAL unlocked groups (K=30 skew rate test; balanced d32-sliding A/B), +~15-20 min. CLOCK_GROUPS stays EMPTY: the gate's 1980 target never
# passes on this box (flat 1830, KB infra.md 2026-10-31) and the 1400/1300 lock is read by release_locked.sh's own exact loaded gate instead.
NAME=windowC_S_${WC_DATE:-DATE}
GRP=( "wc-preflight" )                                            # 0 unlocked: md5s, shard62 DONE, GPU idle (~1-2 min)
[[ ${WC_M1:-0} == 1 ]] && GRP+=( "wc-m1-app" )                    #   optional M1 fallback (ncu application replay)
[[ ${WC_SKEW:-0} == 1 ]] && GRP+=( "wc-s10-skew-k30" )               #  optional (flat clock, unlocked): KernelLab's pre-registered K=30 skew rate test v2 (8 sides incl. the A/A side s9onB), interleaved (~6-12 min ESTIMATE)
[[ ${WC_S10V:-0} == 1 ]] && GRP+=( "wc-s10v-d32s-bal" )              #  optional (flat clock, unlocked): balanced d32-sliding-only A/B stack10 vs v2bw4 (~8-12 min)
RDIRS=( h200/results/power_cap_1400 )
[[ ${WC_M1:-0} == 1 ]] && RDIRS+=( h200/results/m1_moe_ncu_app )
[[ ${WC_SKEW:-0} == 1 ]] && RDIRS+=( h200/results/s10_skew_k30 )
[[ ${WC_S10V:-0} == 1 ]] && RDIRS+=( h200/results/s10v_d32s_bal )
WARM=()
CLOCK_GROUPS=()
# --- read by release_locked.sh only (release_batch.sh ignores them)
LOCK_SM=1400; LOCK_SM_FALLBACK=1300; LOCK_MEM=3201
LOCK_PROBE=kimi-pc1400-probe
LOCK_PROBE_VERDICT=h200/results/power_cap_1400/probe/verdict.json
LOCK_GRP=( "kimi-pc1400-wgs +kimi-pc1400-stock" )                 # probe VALID: study (c)'s pair at 1400 (ourswgs, then stock)
LOCK_GRP_FALLBACK=( "kimi-pc1300-wgs +kimi-pc1300-stock" )        # probe INVALID: the same pair, "same-clock at 1300"
LOCK_REQUIRE=( wc-preflight )
LOCK_RDIRS=( h200/results/power_cap_1400 h200/results/power_cap_1300 )
AFTER_GRP=()
