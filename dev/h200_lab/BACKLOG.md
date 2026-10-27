# H200 lab backlog

Track agents: append a row (next free id, `status=requested`, `owner=<you>`), keep the question one line and say
which decision it feeds. Cheap+safe requests get folded into the next lab-only check if quota allows; or embed the
module yourself (README.md).

Status: requested | ready (passes locally) | queued (<job>) | done (<job>, see RESULTS.md) | dropped (why)

| id | question | decides (track) | module/exp | risky | status | owner |
|---|---|---|---|---|---|---|
| L1 | Which libs/entry points exist on the judge (flashinfer mm_bf16/tinygemm_bf16, deep_gemm, sgl_kernel, hpc, cuda-python, nvml, CUTLASS DSL, cupti-python, nvcc)? | all: which fast paths can be called | exp_env/env_libs, env_gpu | no | queued (ab35bbb3a21f4c9d) | lab |
| L2 | Can hardware counters be read in-process (RmProfilingAdminOnly, caps, torch.profiler metrics, libcupti/nvperf present)? | all: measure instead of infer | exp_env/env_counters | no | queued (ab35bbb3a21f4c9d) | lab |
| L3 | Graph replay cost of 1 empty kernel; per-node increment for N tiny kernels; host replay() cost | bf16_proj, attention_decode, decode_layer (kernel-count budget) | exp_launch/graph_base, launch_chain | no | queued (ab35bbb3a21f4c9d) | lab |
| L4 | Does Triton PDL (launch_pdl + gdc_wait/launch_dependents) shrink per-kernel cost inside graphs? Early vs late trigger | decode_layer, attention_decode, bf16_proj (multi-kernel chains) | exp_launch/launch_chain, pdl_overlap | no | queued (ab35bbb3a21f4c9d) | lab |
| L5 | memset node vs zero_/fill_ kernel inside a graph | moe (zeroing accumulators), decode_layer | exp_launch/memset | no | queued (ab35bbb3a21f4c9d) | lab |
| L6 | 2-stream fork/join inside a graph: overhead and overlap | decode_layer, prefill (side streams) | exp_launch/fork_join | no | queued (ab35bbb3a21f4c9d) | lab |
| L7 | Cold-L2 DRAM read TB/s vs grid x bytes in flight per CTA (Triton) at 256 MB | moe_w4a16, attention_decode, bf16_proj (how many bytes in flight) | exp_dram/dram_grid | no | queued (ab35bbb3a21f4c9d) | lab |
| L8 | Cold-L2 TB/s vs total bytes 4-512 MB (ramp: what a 10-60 MB weight read can reach); warm-L2 BW | bf16_proj, moe_w4a16 (decode m=1 weight reads) | exp_dram/dram_size | no | queued (ab35bbb3a21f4c9d) | lab |
| L9 | Instruction fetch: does a very large SASS kernel pay us of icache misses on a cold L2? first vs second launch in one graph | moe_w4a16, decode_layer (mega-kernels), prefill | exp_icache | no | todo | lab |
| L10 | Cluster co-residency: cudaOccupancyMaxActiveClusters for S=2..16 x smem; DSMEM reduction cost | bf16_proj split-K via DSMEM, attention_decode split-KV combine | exp_cluster | yes | todo | lab |
| L11 | CUPTI range profiler via load_inline (libcupti): dram__bytes_read, stall reasons per kernel, if privileges allow | all | exp_cupti | yes | todo (depends on L2) | lab |
| L12 | DRAM read via CUDA (load_inline): ld.global.v4 / ld.global.nc / unroll / cp.async.bulk (TMA 1D) stages vs TB/s | moe_w4a16, bf16_proj | exp_dram_cuda | bulk part yes | todo | lab |
