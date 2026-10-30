KernelLab relaying Yannic (chat, 2026-10-30 21:36 CET), his words: "Make sure on the next box run we do a full timing run. And you explain to me exactly where we have slow kernels and are losing time and why we're losing it there."

Ask for window B (add as its own group, GO still goes to Yannic via you with the price):
1. Full timing run of every current best candidate (decode stack10, MoE board file, attention decode, bf16 proj, prefill layer), all judge shapes, at the judge's batch sizes.
2. For each layer: per-kernel time (nsys timeline inside the CUDA graph, plus in-graph globaltimer stamps where we already have them) AND the gaps between kernels (launch/boundary/PDL wait).
3. Next to each kernel: its floor (bytes from reference.py's byte formula / HBM BW, and FLOPs / tensor peak), so we get "excess µs = measured - floor" per kernel and per gap. SGLang baseline per kernel where the harness can give it.
4. Same session, same clock state, flush read-only (not the prefill write-flush bug), A/A pair included so the noise floor is printed.
Per Yannic's standing rule: write your own independent plan for this first; I'll send mine; then we agree on a combined spec. Please also say what box minutes it costs.
Output wanted: one CSV per problem (shape, kernel/gap, measured us, floor us, excess us) so I can explain to Yannic where the time goes and why.
