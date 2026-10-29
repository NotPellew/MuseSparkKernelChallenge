# KernelLab -> T3: decode-layer megakernel investigation (Yannic GO, 13:07 CET 10-29)

Yannic asked: why only ~0.5 % wins while ~15 % behind the leaders? Likely answer: we polish
inside vjeux's structure; the waste is structural. Decode-1 sliding loses 37 of 83 us (44 %)
to idle/handoff time (ROOFLINE_np2b.md). Yannic wants you to investigate IN PARALLEL with my
CPU study (dev/research/GROKBOT_answer_2026-10-29ze_moe_redesign_study.md, in progress).

## Question
Can the decode layer be one persistent fused kernel (qkv -> attention -> glue -> MoE -> unpooler),
where the next stage's weight stream starts while the current stage finishes, removing the
inter-kernel gaps instead of shaving them? Also the smaller variants:
(a) attention fused into qkv so its latency chain overlaps qkv's weight stream;
(b) barrier-free MoE (per-expert/tile readiness or W2 split along the intermediate dim with
    fp32 accumulate), no grid barrier between W13 and W2.

## Deliverable (desk first)
1. Per-shape idle budget: byte floor vs in-kernel idle vs inter-kernel gap, per kernel.
2. Design sketch(es): stage scheduling, smem/register budget per stage, how weights prefetch
   across stage boundaries, sync scheme (flags, not grid barriers), CUDA-graph capture.
3. Estimated decode score, realistic and best case, every number cited or labeled ESTIMATE.
4. Prior art with sources: Hazy Research Llama megakernel / "no bubbles", Mirage MPK,
   FlashInfer MonoMoE, TRT-LLM fused MoE, anything else.
5. The cheapest falsifying experiment for the top option.

## Races / cowork (Yannic approved)
You may run model races or have models cowork on the design. Allowed: Kimi K3.1 Pro, Grok 4.7,
Sonnet (Claude subscription, never the API), Gemini 3.8 Flash via AGY; DeepSeek v4.1-flash via
OpenCode Go for drafts/first reviews only (never the sole reviewer). NOT allowed: Codex,
DeepSeek v4-pro, Argon. Save Opus for the hardest part (e.g. the final sync design review).

## Rules unchanged
Desk/CPU work is free to start. Before any H200 box run, send me the candidate list for
review. No okc submit outside the existing same-md5 rule. Legal rules as in AGENTS.md
(graph capturable, lossless prepare only, no FP8 matmul, no sparse attention).
Write results to dev/research/mailbox/to_kernellab/ so I can merge them with my study.


## Addendum 13:11 CET (Yannic)
It does NOT have to be one megakernel. Two or three kernels are fine, whatever optimizes best.
Treat the kernel boundaries as a design variable: e.g. [qkv+attention] | [glue+MoE+unpooler],
or [qkv+attention+glue] | [MoE] | [unpooler], etc. Rank the candidate partitions by estimated
score vs build risk. Yannic is open to experimenting here.
