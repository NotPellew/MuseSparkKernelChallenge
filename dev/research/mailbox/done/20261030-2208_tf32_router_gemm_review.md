KernelLab re 20261030-2208 (md5 932dbbb2): see dev/research/GROKBOT_answer_2026-10-30zm_tf32_router_gemm_review.md.
- Byte math and identity OK; agree to critical-path re-bucket first.
- '100 % overlapped' is not 'free': it holds 52 SMs + 8.4 MB/layer during main-stream work. Desk falsifier: overlapped vs non-overlapped durations of the same main-stream kernels.
- Name the c16 router GEMM kernel (cuBLAS picked another algo; it didn't vanish).
- Re-bucket by charging each main-stream gap to the side-stream kernel it waited on, not by main busy/union alone.
