"""muse_bf16_proj: STUB (2026-10-24 00:00 UTC, bf16_proj track agent). The bf16 rental entries live in
experiments/bf16_proj.py (track key "bf16", names bf16.sat.* / bf16.sun.*, day-tagged with plans=("saturday",) /
("sunday",)), the same way attention.py / decode.py became stubs. Without this stub the old untagged entries (no
`plans`) would run in EVERY plan, including --plan-name saturday, on top of the tagged ones (~20 min).

Where the old entries went:
  calib.submission              -> bf16.sat.calib.submission + bf16.sun.calib.submission (same frozen file / args)
  calib.cand_fix_check3         -> dropped: the round-2 lead (G) is calibrated instead (bf16.*.calib.r2g), or tested
                                   in bf16.sat.tournament while its okc check is pending
  tournament (candidates/bf16/) -> bf16.sat.tournament / bf16.sun.tournament (candidates in h200/candidates/bf16_proj/)
  nearby.submission             -> bf16.sat.nearby.r2g (20 reps) / bf16.sun.nearby_full.r2g (lead, judge reps)
  ncu sub_qkv_m1 / sub_pooler_m1 / sub_router_m16 / sub_qkv_m128
                                -> bf16.sat.ncu.r2g_multi (7 shapes of the lead in one process)
  ncu sglang_qkv_m1             -> bf16.sun.ncu.sglang_poo256 (the m>=128 gap is the open question now)
  nsys sub_decode1_qkv          -> dropped (one kernel per replay; nothing between kernels to see)
  flushgate.submission          -> bf16.sun.flushgate.submission (only matters if Saturday's calibration misses)
  flush128 / nogate / writeflush-> bf16.sun.{flush128,nogate,writeflush}.submission (P4)
"""
EXPERIMENTS = []
