"""FT-1 why-hypotheses and falsifier tests per (problem, role). Every line is a HYPOTHESIS with the evidence it rests on
(dev/kb ids, desk table dev/research/timing_desk_2026-10-30/), never a measured cause. The report appends the ncu /
gpu-metrics MECHANISM of the same kernel at the same shape, labelled "mechanism, not cause"; a line is promoted to a
cause only by the named counterfactual arm (windowB_draft_2026-10-31.md B2 items), not by this run.
"""
from __future__ import annotations

WHY = {
    ("decode", "qkv"): (
        "~2.5 us fixed cost + ~3.8 TB/s single-kernel ceiling on a 37.7 MB stream; 96 -> 132 CTAs gave nothing (D-RF-QKSK), more warps lost (QKSW) [kb decode]",
        "C1 (a) whole-layer SOL stream at the box clock + C1 (b) null-compute qkv in place: excess that stays with null compute = fixed cost / launch"),
    ("decode", "o"): (
        "launch fixed cost on a 16.8 MB stream (~4.3 us fixed per isolated launch, D-BW); L2-resident o only -0.24 us (PP)",
        "C1 (b) null-compute o in place vs sum of singles"),
    ("decode", "pooler+router"): (
        "fused pooler + router: stream at 3.9-4.2 TB/s marginal + ~4.3 us fixed; routing CTA tail (lever A stamps: s9 restamp) [kb decode]",
        "stamps: routing-CTA end - median CTA end (stamp_sum.py lever A) at T1 / T8 / T16; C1 (b) null-compute pr"),
    ("decode", "pooler"): (
        "projection stream 3.9-4.2 TB/s marginal + ~4.3 us fixed per launch (D-BW)", "C1 (b) null-compute pooler"),
    ("decode", "router"): (
        "router fp32 8.4 MB stream + top-k; mostly fixed latency at T32", "C1 (b) null-compute router (ids from the reference)"),
    ("decode", "unpooler"): (
        "T <= 8: 8.4 MB slice, fixed latency dominates; T16: at its 67 MB DRAM floor (D0 rule A 13.65 vs 13.98 us)",
        "C5 tail-fill ceiling arm (un warm vs cold) at T1 / T8"),
    ("decode", "experts"): (
        "skinny MoE: consumer-bound structure over the weight stream (c1b stamps M-R2-STAMP: 5.98 / 8.26 / 9.39 us at bs 1 / 8 / 16), end tail exit_max - mean 2-4 us; pure stream 4.28-4.34 TB/s, not 4.8",
        "C1 (c) moe compute-only + (c') barrier-removed (timed, wrong output) in-layer; MoE STP stamp chain below"),
    ("decode", "attention"): (
        "sliding: SOL 0.1-3.7 us, the 5-15 us is fixed latency (launch, page table, combine); full: paged-KV stream ceiling 4.05 TB/s (A-LP-CEIL)",
        "A1 per-step stamps inside one KV tile (Q-arms) + A2 minimal-work arm"),
    ("decode", "glue"): (
        "fixed latency chain (PDL wait, L2 round trip, two reductions, store); removal-ideal bnd1 +2.74 % route +2.80 % bnd2 +3.35 % (D-RF-ABL); folding into GEMM epilogues LOST (F1 / F2) = time moves, not removed",
        "F1 / F1s phase stamps of the fused epilogue (Q-arms); K2 glue-removed ideal re-run"),
    ("decode", "dense_group"): (
        "T >= 128 projections (nvjet / qb / ol / rl_early); no causal split at these T; B-K12 m128 loads-only 2.38 / 2.60 TB/s suggests stream-limited",
        "per-kernel loads-only arm at m 128 / 256 (bf16 kb B-K12 method) in-layer"),
    ("decode", "gap"): (
        "idle GPU between kernels: graph launch latency between non-PDL nodes, or a kernel waiting on an event",
        "nsys gap position vs PDL attribute of the successor (graph edge audit, newcuda5b-1)"),
    ("moe", "moe"): (
        "skinny (bs <= 16): consumer-bound structure over the weight stream (M-R2-STAMP), readiness spin + end tail; WGS (bs >= 32): over pure stream math 9.9-16.4 us, final 4-9.6 us, +7.41 us per split-expert re-read (M-SPLIT-REREAD); stream 4.28-4.34 TB/s",
        "M1 SASS instruction mix + stall reasons at bs32 / bs256 (Q-arms); STP chain (bs <= 16) vs the V3 pure-stream kernel"),
    ("attn", "attention"): (
        "sliding: fixed latency over a 0.1-3.7 us SOL; full: paged-KV stream ceiling MEASURED 4.05 TB/s vs 4.8 (A-LP-CEIL) = ~16 % over SOL by itself, rest INFERRED (prologue / combine)",
        "A1 per-step stamps (Q-arms) sd1 + sv1; A2 one-tile minimal-work arm = the chain floor"),
}


def why(pkey: str, role: str) -> tuple[str, str]:
    r = role.split(":")[0]
    if (pkey, r) in WHY:
        return WHY[(pkey, r)]
    if r in ("other", "dense", "unassigned"):
        return ("no hypothesis recorded for this item", "map the kernel to a role first")
    return ("no hypothesis recorded", "-")
