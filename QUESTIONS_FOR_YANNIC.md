# Questions saved for Yannic

Answered 06:28 UTC 2026-10-28 (Yannic present): fences KEEP for now (reading links below); MoE hard5 / prefill hard2 PRE-APPROVED to submit once all gates pass; VM cap 12 h today only; serving stage 2 waits until Nov 2; sleep blockers stay on; Yannic deletes plum-chicken-instance-5 himself; no AI Studio cap raise.
Submitted 06:10 UTC: decode np2b `e617b3e2f320499e` 2.0813× (rank 86), attention hard3 `73302b07de254974` 2.5645× (rank 66).

## Open questions
- (none right now)

## Problems I need help with
- **Fence-or-not (kept for now).** Reading: PTX ISA §8.6 "Proxies" https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#proxies , the async proxy part of the memory model https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#async-proxy , the fence.proxy instruction https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar , the CUDA Programming Guide on async proxy https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#async-thread-and-async-proxy . NVIDIA's own code with NO fence: CUTLASS consumer_release https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/pipeline/sm90_pipeline.hpp (search consumer_release) and the mixed-input mainloop https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp (generic smem→reg copy, then consumer_release). Our notes: dev/kb/infra.md §Proxy-fence rules; dev/research/PROXY_FENCE_EVIDENCE_beam_2026-10-28.md, PROXY_FENCE_ANALYSIS_sol_2026-10-28.md. The question: does "generic ld.shared reads → mbarrier arrive → producer mbarrier wait → cp.async.bulk overwrite" need fence.proxy.async.shared::cta by the readers? Cost if yes: prefill 5.25 %, MoE small 2–3 %, decode ~0.26 %.
- (roofline tables for decode np2b and the standalone MoE/attention are being built; unsolved gaps land here)
