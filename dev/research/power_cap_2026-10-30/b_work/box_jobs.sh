#!/bin/bash
# H200 box arm of power-cap study (b) (PREPARED, NOT RUN; needs Yannic's go and a box window).
# Runs in the repo root inside okc_dev (h200/remote_dev.sh queue). Outputs: h200/results/power_cap_b/.
# usage: bash dev/research/power_cap_2026-10-30/b_work/box_jobs.sh warm|smoke|waitbench|energy-cap|nsys|timing|ab|energy-lock
cd "$(dirname "$0")/../../../.."
B=dev/research/power_cap_2026-10-30/b_work
R=h200/results/power_cap_b; mkdir -p $R
date -u
md5sum $B/box_energy.py $B/nvml_energy.py $B/waitbench.py $B/c1b_bw1.py $B/c1b_bw2.py problems/moe_w4a16/unitready/cand_push_c1b.py | cut -c1-8
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,power.draw,power.limit,temperature.gpu,clocks_event_reasons.active --format=csv
case "$1" in
  warm)        # cpu lane: compile the bw1 / bw2 dispatch builds into the box torch_ext cache (no kernel launch)
    python3 -u $B/box_warm.py bw1 bw2 ;;
  smoke)       # 1-2 min: every arm, every shape, outputs checked, 1 round of 2 s (plumbing only, numbers not used)
    BE_SEC=2 BE_REP=1 BE_TAG=smoke python3 -u $B/box_energy.py --energy ;;
  waitbench)   # ~8 min: the wait-style microbenchmark on Hopper (132 SMs x 16 waiting warps), 5 rounds x 10 s per mode
    WB_ARCH=90a WB_MODES=none,barsync,trywait,trywait_h,trywait_ns,acq_ns32,acq_ns64,fma WB_OUT=$R/waitbench_h200.json \
      python3 -u $B/waitbench.py ;;
  energy-cap)  # ~19 min: the box's served clock state (up: lgc 1980; the 700 W SW cap governs), 5 rounds x 10 s per arm
    BE_TAG=cap BE_SHAPES=8,128,256 BE_ARMS=stock,c1b,c1b_aa,bw2,c1b_wgs,bw2_wgs python3 -u $B/box_energy.py --energy ;;
  nsys)        # ~5 min, separate pass, never used for J/call: SM / issue / tensor / DRAM activity per arm (NVTX "arm/bsN")
    BE_SHAPES=8,128,256 BE_ARMS=stock,c1b,bw2,c1b_wgs,bw2_wgs nsys profile --gpu-metrics-devices=all --gpu-metrics-set=gh100 \
      --gpu-metrics-frequency=20000 --trace=cuda,nvtx --sample=none -o $R/nsys_be -f true python3 -u $B/box_energy.py --nsys
    nsys stats --report nvtx_sum,cuda_gpu_kern_sum --format csv -o $R/nsys_be $R/nsys_be.nsys-rep >/dev/null 2>&1 || true ;;
  timing)      # ~4 min: serving-path latency gate (WGS forced at bs1 / bs8, + kernel_fn), cold L2, 150 rounds, x2 processes
    for k in 1 2; do BE_TAG=gate_p$k BE_SHAPES=1,8 python3 -u $B/box_energy.py --timing || exit 1; done ;;
  ab)          # ~15 min: kernel-track gate, the repo's A/B protocol (vj_ab 8 blocks + A/A vs c1b, judge + extra seeds)
    export AB_A_PATH=problems/moe_w4a16/unitready/cand_push_c1b.py AB_B_PATH=$B/c1b_bw2.py
    export AB_AA_OLD="okc_moe_w4a16_c1b_" AB_AA_NEW="okc_moe_w4a16_c1bxa_"
    export AB_SEEDS="judge,1:4243,8:4250,16:4258,32:4274,128:4370,256:4498"
    timeout 1500 python3 -u dev/tools/vj_ab.py run moe --blocks 8 --out $R/ab_bw2.json 2>&1 | grep -E "AB_BLOCK_START|AB_SHAPE|AB_SEED|AB_WROTE|Error|Traceback" | tail -100
    test -f $R/ab_bw2.json && python3 dev/tools/abstat.py $R/ab_bw2.json | head -40 ;;
  energy-lock) # ~13 min: fixed clock BELOW the cap (power at equal clock); restores the `up` lock (1980) on exit.
    # PCB_LOCKED=1: the 1400 MHz lock was set host-side (ssh <box> sudo nvidia-smi -lgc 1400,1400) and is restored there.
    if [[ ${PCB_LOCKED:-0} != 1 ]]; then
      out=$( (nvidia-smi -lgc 1400,1400 || sudo -n nvidia-smi -lgc 1400,1400) 2>&1 ); echo "$out"
      if echo "$out" | grep -qiE "not |insufficient|fail|error"; then
        echo "PCB_LOCK_FAILED: lock host-side, then rerun with --env PCB_LOCKED=1"; exit 3
      fi
      trap '(nvidia-smi -lgc 1980,1980 || sudo -n nvidia-smi -lgc 1980,1980) >/dev/null 2>&1; nvidia-smi --query-gpu=clocks.sm,clocks_event_reasons.active --format=csv' EXIT
    fi
    BE_TAG=lock1400 BE_SHAPES=8,128,256 BE_ARMS=stock,c1b,c1b_aa,bw2,c1b_wgs,bw2_wgs python3 -u $B/box_energy.py --energy ;;
  *) echo "mode: warm|smoke|waitbench|energy-cap|nsys|timing|ab|energy-lock"; exit 2 ;;
esac
rc=$?
date -u
exit $rc
