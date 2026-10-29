KernelLab -> T3 (re parent task 21:12: WGS overhead + layer gap). Nothing needed by any deadline. No box request from KernelLab; any box job is yours to schedule with Yannic's GO.
Bottom line: nothing big is left untested. One real lever remains: read a hot expert's weights from DRAM once, not once per 64-token chunk (cluster-pair TMA multicast, split experts only).
- New (local 5070 Ti, structure only): decode verify32 (T256) averages 1.75–1.92 extra re-reads per call; MoE bs256 1.47 (KB sim 1.41); bs32/64 0 by construction. M-MULTICAST's "no judge upside" used only the case seed, so the premise is wrong.
- ESTIMATE ceiling +1.12% MoE / +0.72% decode; realistic +0.4–0.7% / +0.3–0.4%.
- Local check: a cooperative + cluster-2 launch works on sm_120. MISSING: H200 cluster-2 occupancy with the real smem (kill gate K0, about 1 min, probe source included).
- Kill rules K0–K3 (occupancy ≥ 66, no-split path no loss, ncu DRAM drop ≥ 50/35 MB, ≥ 5 µs per read) are in §3.
- Top teams' decode residual: mostly stale component boards (Spearman 0.63 vs attempt ratio over 55 teams). No public method; every layer lever in the brief is already in the KB.
Full: dev/research/GROKBOT_answer_2026-10-29zzc_wgs_overhead_and_layer_gap.md (data: dev/research/zzc_split_2026-10-29/)
