# BF16 I4 v4 recipe delta review

2026-11-01. Independent exact review of sealed `bf16/i4_testfirst_v4/`.
Manifest SHA256 `600d24afecc5d0deed74093676de06aeb6f53b27765f2b620d2636ea9954b7f4`,
MD5 `c6f0135384eb55b19e0610084ac4c5dc`, 14 payloads. Verdict:
`SCOPED_PASS_FOR_BOUNDED_FIRST_CONTACT`. Not device acceptance and not READY.

The fetched v3 packet is one top-level nvcc rc 255. Its ptxas log names
`probe.compute_90.ptx` and `.target sm_90` for setmaxnreg and WGMMA. No raw
PTX was in the packet. CUDA 13.0's `-arch=sm_90a` shorthand adds generic
`compute_90`; v3 did not record `NVCC_PREPEND_FLAGS` / `NVCC_APPEND_FLAGS`,
so that injection stays an open retrospective input. v4's worker argv is only
`--generate-code=arch=compute_90a,code=sm_90a`, and nonempty values of those
two variables raise before `Popen`. Reverse proof of the two worker
replacements is exact. Six runtime files, the core manifest
`6067bd385e11c9266b692e1f1b8c570231ffa8089a4f1202146d8096feb2c03f`, and
`i4_feed.cu` `04521e19c687510a737d563609f6335057f82d76de5f20d0cbbb79d6066d7167`
are unchanged. Both-kernel `numRegs*384>=64512` and positive residency stay
fatal in `i4_prepare`.

Actual evidence: 23/23 source checks and 19 redirected stdlib tests, rc 0,
under `dev/gpurun` 1G with private ext4 caches. Read-only inspect and seal
verify succeeded; a zero manifest was rejected. No local nvcc, GPU, torch,
or numpy. Target bytes were unchanged. Next remote nvcc maximum is one,
cumulative at most two, under the existing host 600s cap. Feed, graphs,
stress, timing, general weights, serving, and scored gates remain unrun.
A guard rejection stays `INVALID`. A later material repair needs a new review.

Review directory: `dev/research/problem_owners_2026-10-31/bf16/i4_recipe_grok_review_v1/`.
