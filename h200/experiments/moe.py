"""muse_moe_w4a16 track: superseded by experiments/moe_w4a16.py (Saturday/Sunday manifest, 2026-10-24).

Kept as an empty stub so run_all.py does not load two MoE manifests (their entries would collide or run twice).
Every entry that was here moved into moe_w4a16.py: calibration (now moe.calib.sat_bf16nw), tournament (now
moe.tournament_sat_hyb over h200/candidates/moe_w4a16/), nearby (moe.nearby.sun_incumbent), ncu bs1/bs32/bs256
(moe.ncu.sun_inc_bs1 / moe.ncu.sat_inc_bs32 / moe.ncu.sun_hyb_bs256), SGLang ncu (moe.ncu.sun_sglang_bs32),
nsys (moe.nsys.sun_hyb_bs128). Previous content: /tmp/moe_manifest_before_moe_w4a16.py and the pre-fix toolkit copy.
"""
EXPERIMENTS = []
