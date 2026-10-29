# MoE round 3 (Opus fresh session "Rethinking fused MoE kernel design"): NW=16 (idea 1) + TG-at-bs8/16 (idea 2) falsifiers. Measurement only.
NAME=round3_2026-10-29
GRP=( "opus-r3-arms" "opus-r3-ncu" )   # MoE-standalone: no decode warm-up needed (r2c prepared in 0.4 s first in line)
RDIRS=( h200/results/round3_opus )
WARM=( "problems/moe_w4a16/round3/warm_r3.py all" )
CLOCK_GROUPS=()
