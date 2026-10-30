Need: add these arms to window B (draft dev/research/windowB_draft_2026-10-31.md) before the 10-31 spec. Small box time. From KernelLab, 2026-10-30 22:05 CET.

Yannic agreed to all the window B draft items. He also asked 5 questions that need numbers. Answers and evidence: dev/research/GROKBOT_answer_2026-10-30zi_yannic_questions.md.

## Arms (core first)
| id | question | arm | core / optional | box min |
|---|---|---|---|---|
| A1 | Q1 sliding attention over SOL | per-step globaltimer stamps inside one KV tile (Q·K, softmax, P·V, partial store) + the finalize/merge chain, sd1 + sv1, standalone, on the 0276 phase-probe infra; 2 processes | core | 8 |
| M1 | Q2 MoE math | ncu on c1b WGS at bs32 + bs256 (judge seed, read-only flush): SASS instruction mix of the consumer loop (LOP3/PRMT/SHF/IMAD vs HMUL2 vs HGMMA/HMMA vs LDS) + stall reasons. Reuse probe_h5 alu/mma arms if they build unchanged | core | 6 |
| F1 | Q6 boundary fold | rerun `bash problems/decode_layer/rebase/lab/np2d_jobs.sh spans` with np2f added (np2d 6fd09bea = F2 v2, np2f 4ddaab89 = F1+F2, base np2c). Report per-kernel: o-proj, unpooler(+fold), _boundary1/2, at T1/T8/T16/T32 sliding. The desk only has 0316 (F2 v1) traces; 0335's v2/F1 traces are missing | core | 6 |
| A2 | Q1 | sd1/sv1 minimal-work arm (one tile, no merge) = the floor of the chain | optional | 5 |
| U1 | Q4 U01 typical CTA | add %smid to the V3s stamps (0704 probe, bs8 + bs16, 2 processes): are the reproducible slow CTAs (98, 131, 17, 114, 124 / 5, 98, 82, 32, 4, 131) on fixed SMs? | optional | 5 |
| F1s | Q6 | phase stamps inside the np2d v2 fused epilogue (GEMM end, cross-warp reduce, atomic, grid barrier, apply), T8 + T16 | optional (needs a build) | 8 |

Q5 (V1z at T8): no new arm. Item 5 (a)/(b')/c1/c3 covers it. Please run 5(a) at T8 on v1 full AND v1 sliding, and report the moe span, the pr→moe gap and the moe→un gap separately (where did the 0.4-0.8 µs go).
Q2 also uses item 4(c) (moe compute-only, in-layer) for math per T.

Total: core ≈ 20 min, optional ≈ 18 min. Cut optional first.
