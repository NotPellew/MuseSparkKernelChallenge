# Optional H200 validation queue for r21k zgc

Run from the repo root after syncing `problems/moe_w4a16`. These are independent of the judge check and should run only if the orchestrator has spare H200 time. Local sm_120 gates are already green; local timing is not used.

1. Real sm_90a deterministic stress (about 5-10 min with warm extension cache):

   `bash h200/remote_dev.sh run okc-h200 --timeout 20m -- python3 problems/moe_w4a16/r21k/gate_zgc.py problems/moe_w4a16/r21k/cand_r21k_zgc.py 1000`

2. Lean memcheck of every new K2 variant and the cooperative grid combine (no mkw/wsk build; finite-output checks after prepare):

   `bash h200/remote_dev.sh run okc-h200 --timeout 20m -- env SAN_NOREF=1 compute-sanitizer --tool memcheck --kernel-name regex=moe_gemm python3 problems/moe_w4a16/r21k/san_zgc.py problems/moe_w4a16/r21k/cand_r21k_zgc.py`

3. Lean synccheck of the same routes:

   `bash h200/remote_dev.sh run okc-h200 --timeout 20m -- env SAN_NOREF=1 compute-sanitizer --tool synccheck --kernel-name regex=moe_gemm python3 problems/moe_w4a16/r21k/san_zgc.py problems/moe_w4a16/r21k/cand_r21k_zgc.py`

4. If the paired judge lab wins and a profile is useful, profile zgc at scored bs16 (shape index 1) and bs32 (index 2), focusing on the K2 tail and grid barrier rather than the unchanged GEMM mainloop:

   `bash h200/remote_dev.sh run okc-h200 --timeout 12m -- bash h200/ncu.sh --cand problems/moe_w4a16/r21k/cand_r21k_zgc.py --problem moe --index 1 --kernel moe_gemm --set both --out h200/results/dev_r21k --name zgc_i1`

   `bash h200/remote_dev.sh run okc-h200 --timeout 12m -- bash h200/ncu.sh --cand problems/moe_w4a16/r21k/cand_r21k_zgc.py --problem moe --index 2 --kernel moe_gemm --set both --out h200/results/dev_r21k --name zgc_i2`

Any sanitizer error, nonzero scratch counter, replay mismatch, or real-H200 fallback is a freeze blocker.
