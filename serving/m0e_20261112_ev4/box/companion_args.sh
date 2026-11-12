# shellcheck shell=bash
# The three companion pytest runs' arguments (sourced by box/run_ev1.sh and tools/collect_inventory.sh, so the box runs
# exactly what the inventories were collected from). Paths are relative to the tree (pytest's cwd); rootdir = test/.
#   gpu  the GPU file, all 141 cases (3 formats x 47), SM90 only (a skip is INCOMPLETE)
#   cpu  the seven CPU files, 72 cases (GPU_RUN.md's CPU check; CUDA hidden)
#   nc   the negative control: the GPU file's SC6 cases (-k sc6, 47) on the tree with manifest/nc_mutation.diff applied
COMP_GPU_ARGS=(test/registered/kernels/ops/moe/test_muse_spark_wgs.py)
COMP_CPU_ARGS=(test/registered/unit/layers/moe/muse_spark_wgs/test_admission.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_lifecycle.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_runner_dispatch.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_launches.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_stats.py
  test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py)
COMP_NC_ARGS=(test/registered/kernels/ops/moe/test_muse_spark_wgs.py -k sc6)
