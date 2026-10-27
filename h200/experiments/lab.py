"""P4 wildcards shared by all tracks: the h200_lab microbenchmarks that never ran on the judge (BACKLOG L9-L12),
risky ones allowed here because each experiment is its own process; cold-compile times vs the judge's 10-min limit.
"""
from common import shell

LAB = "{repo}/dev/h200_lab"

EXPERIMENTS = [
    shell("lab", "icache_cluster_dram_cuda",
          ["{py}", f"{LAB}/run_local.py", f"{LAB}/exp_icache.py", f"{LAB}/exp_cuda.py", "--budget", "200",
           "--max-chars", "40000"], phase="P4", priority=10, est_s=240,
          decides="L9 icache cost of big SASS, L10 cluster co-residency / DSMEM, L12 CUDA DRAM read variants "
                  "(feeds bf16 split-K via DSMEM, MoE / decode mega-kernels)"),
    shell("lab", "cupti_counters",
          ["{py}", f"{LAB}/run_local.py", f"{LAB}/exp_cupti.py", "--budget", "90", "--max-chars", "20000"],
          phase="P4", priority=20, est_s=120, needs=("gpu", "root"),
          decides="L11: in-process CUPTI range profiler works with root (then counters inside future runs)"),
    shell("lab", "dram_launch_recheck",
          ["{py}", f"{LAB}/run_local.py", f"{LAB}/exp_dram.py", f"{LAB}/exp_launch.py", "--budget", "120",
           "--max-chars", "40000"], phase="P4", priority=30, est_s=150,
          decides="re-measure judge lab numbers (DRAM ramp, launch chain, PDL) on this box: box-vs-judge check"),
    shell("lab", "coldcompile.moe",
          ["{py}", "{h200}/judge_replica.py", "problems/moe_w4a16/cand_tune3_frozen_bf16nw.py", "--problem", "moe",
           "--cold-cache", "--tests-only", "--out", "{out}"], phase="P4", priority=50, est_s=200,
          plans=("saturday", "sunday"),  # OBSOLETE 2026-10-24: round-1 file; next session: moe.nx.coldcompile.board
          decides="MoE incumbent: cold-cache compile + tests wall time (judge: whole run <= 10 min)"),
    shell("lab", "coldcompile.decode",
          ["{py}", "{h200}/judge_replica.py", "problems/decode_layer/cand_final_v2.py", "--problem", "decode",
           "--cold-cache", "--tests-only", "--out", "{out}"], phase="P4", priority=52, est_s=300,
          plans=("saturday", "sunday"),  # OBSOLETE 2026-10-24: round-1 file; next session: decode.nx.coldcompile.board
          decides="decode_layer incumbent: cold-cache compile + tests wall time"),
]
