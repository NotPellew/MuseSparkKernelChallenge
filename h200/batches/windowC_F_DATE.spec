# Window C, VARIANT F (power study; NOT approved, Yannic decides later with a price). Built 2026-10-31 by the window-C builder (Sonnet 5.5).
# Use F when window B's J2 (b-pcap-waitbench) says Hopper's hint-less try_wait SPINS HOT (the Q1 rule in power_merge.md D1, KernelLab 31e):
#   positive = trywait - none >= 3 x (trywait_h - none) AND >= 2 W in total AND trywait's lowest round W > none's highest round W (5 rounds).
# Then window C = study (b)'s energy arms + study (c)'s falsifier (~55-100 min, power_merge 5.1): unlocked part first (this GRP, the 1830-gate jobs J3 /
# J6 / J7 BEFORE any lock), then release_locked.sh (host lock 1400: D2 probe, b J4 energy-lock, the pair; or the 1300 twins).
# RELEASE (one command line; the second script takes over the VM stop from the first one's watcher):
#   WC_DATE=<YYYY-MM-DD> bash h200/release_batch.sh h200/batches/windowC_F_DATE.spec && WC_DATE=<YYYY-MM-DD> bash h200/release_locked.sh h200/batches/windowC_F_DATE.spec
# CHECK (no side effects):  bash h200/release_batch.sh <this> --check ; bash h200/release_locked.sh <this> --check
# Options: WC_M1=1 (M1 fallback, only if window B's M1 says "NO tensor-core loop found"); WC_J5=1 (b J5 nsys, an explainer; default off).
#          WC_SKEW=1 / WC_S10V=1 (OPTIONAL unlocked groups after J7: K=30 skew rate test; balanced d32-sliding A/B; +~15-20 min).
# J6 / J7 run unconditionally here: power_merge 5.1 step 3 says "only if J2 / J3 positive", but J3's result is not known when a batch is released
# (-19 min / ~$1.2 if you drop wc-b-timing + wc-b-ab-bw2 from GRP and from queue.txt order by hand). CLOCK_GROUPS stays EMPTY (see windowC_S_DATE.spec).
NAME=windowC_F_${WC_DATE:-DATE}
GRP=( "wc-preflight" )                                            #  unlocked: md5s, shard62 DONE, GPU idle (~1-2 min)
[[ ${WC_M1:-0} == 1 ]] && GRP+=( "wc-m1-app" )                    #  optional M1 fallback
GRP+=( "wc-b-energy-cap" )                                        #  b J3 under the cap, bs128/256 (~13 min est.)
[[ ${WC_J5:-0} == 1 ]] && GRP+=( "wc-b-nsys" )                    #  optional b J5 nsys (~5 min)
GRP+=( "wc-b-timing" "wc-b-ab-bw2" )                              #  b J6 (~4) + J7 (~15) at the flat clock, BEFORE the lock
[[ ${WC_SKEW:-0} == 1 ]] && GRP+=( "wc-s10-skew-k30" )               #  optional (flat clock, unlocked): KernelLab's pre-registered K=30 skew rate test v2 (8 sides incl. the A/A side s9onB), interleaved (~6-12 min ESTIMATE)
[[ ${WC_S10V:-0} == 1 ]] && GRP+=( "wc-s10v-d32s-bal" )              #  optional (flat clock, unlocked): balanced d32-sliding-only A/B stack10 vs v2bw4 (~8-12 min)
RDIRS=( h200/results/power_cap_b h200/results/power_cap_1400 )
[[ ${WC_M1:-0} == 1 ]] && RDIRS+=( h200/results/m1_moe_ncu_app )
[[ ${WC_SKEW:-0} == 1 ]] && RDIRS+=( h200/results/s10_skew_k30 )
[[ ${WC_S10V:-0} == 1 ]] && RDIRS+=( h200/results/s10v_d32s_bal )
WARM=()
CLOCK_GROUPS=()
# --- read by release_locked.sh only (release_batch.sh ignores them)
LOCK_SM=1400; LOCK_SM_FALLBACK=1300; LOCK_MEM=3201
LOCK_PROBE=kimi-pc1400-probe
LOCK_PROBE_VERDICT=h200/results/power_cap_1400/probe/verdict.json
LOCK_GRP=( "wc-b-energy-lock" "kimi-pc1400-wgs +kimi-pc1400-stock" )                 # probe VALID: b J4 at 1400, then (c)'s pair at 1400
LOCK_GRP_FALLBACK=( "wc-b-energy-lock1300" "kimi-pc1300-wgs +kimi-pc1300-stock" )    # probe INVALID: both at 1300, "same-clock at 1300"
LOCK_REQUIRE=( wc-preflight )
LOCK_RDIRS=( h200/results/power_cap_1400 h200/results/power_cap_1300 h200/results/power_cap_b )
AFTER_GRP=()
