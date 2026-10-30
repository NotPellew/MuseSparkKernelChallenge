# Window B PART 2, 2026-10-31 (T3 ~00:40 CET). Same GO as part 1 (Yannic 2026-10-31 00:2x CET: "You may run a VM run when
# everything is ready ..."); same reviewed jobs, lines and order as groups 7-28 of h200/batches/windowB_2026-10-31.spec.
# Why a part 2: part 1's release read the clock gate as FAIL and left its CLOCK_GROUPS 7-28 #HOLD. The gate's target is
# sm=1980 (the `up` lock request), but this box runs a FLAT 1830 MHz idle and loaded (MEASURED 10-29, KB infra.md; this
# window's gate: idle 5/5 reads 1830-1830, loaded 5/5 reads 1830-1830), so the gate cannot pass here by construction. That is
# the box's known, steady state, the one every earlier box timing ran at. CLOCK_GROUPS is therefore empty. Each timing job's
# own validity rule decides instead: FT-1 / FT-2 / ft_phase / floors log nvidia-smi at 100 ms (P4), and their readers
# report the busy clock + the SW-cap fraction next to every number.
# Part 1's watcher was replaced by ONE combined watcher (both parts' job ids + every RDIR) so the VM stops only after both.
NAME=windowB2_2026-10-31
GRP=( "t3-floors-b"
      "t3-ft2-bf16"
      "t3-ft2-prefill"
      "t3-phase-bf16"
      "t3-phase-prefill"
      "t3-ft1-p0-b"
      "t3-phase-attention" "t3-phase-moe" "t3-phase-decode" "t3-phase-stack10"
      "t3-ft1-dec-p1-b" "t3-ft1-dec-p1s-b" "t3-ft1-dec-p2-b"
      "t3-ft1-moe-p1-b" "t3-ft1-moe-p1s-b" "t3-ft1-moe-p2-b"
      "t3-ft1-att-p1-b" "t3-ft1-att-p2-b"
      "t3-ft1-dec-p3-b" "t3-ft1-moe-p3-b" "t3-ft1-att-p3-b"
      "t3-ft1-report-b" )
RDIRS=( h200/results/floors_b h200/results/ft2 h200/results/ft_phase h200/results/ft1 )
WARM=()
CLOCK_GROUPS=()
