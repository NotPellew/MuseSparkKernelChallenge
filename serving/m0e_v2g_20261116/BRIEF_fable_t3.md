# Narrow design call for Fable 5.2: v2g's T3 numerics finding (2026-11-16, about 17:00 UTC)

Please decide within about 45 minutes. Claude usage is limited, so keep it short.

## Finding

Builder, measured on the local RTX 5070 Ti; evidence in `serving/m0e_v2g_20261116/evidence/t3_local/` once written, patch draft dc39edfc. Facts as reported:
- **T3**, the sharded GEMM numerics against replicated, fails your bound at **9 of 50** (GEMM, bucket) cases. The shard error vs FP64 reaches **1.42x** the replicated rows' error, against a bound of **1.25x**; about 36 % of elements differ.
- **Cause, measured:** PyTorch's default `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True` lets cuBLAS pick split-K with a BF16 reduction for some row counts: shards of 512-1,280 rows, i.e. passes of 4,096-10,240 tokens at /8.
- **With FP32 reduction, all 50 cases are bit-identical** to the replicated rows.
- Stock itself gets that same split-K GEMM when a pass has 512-1,280 tokens. In v2g, the shards hit it at larger passes.
- T1, T2 and the identity tests pass. The builder continues T5-T7 with no byte change until you decide.

## Context

- Your design: `serving/m0e_v2g_20261116/DECISION_fable.md` (fc14bdd2); gate at EXTEND passes of at least 4,096 tokens.
- cuBLAS heuristics differ between the RTX 5070 Ti (sm_120) and the H200 (sm_90). Which shard sizes take split-K on the judge's H200 is unknown, and no H200 start is planned (Yannic recorded "no H200" for v2g).
- Rules: lossless, i.e. same math per output row; stock-like numerics; the agreement gate (v2e's prefill KL 0.048 vs bound 0.11). Team rule B2 keeps every BF16 boundary stock has.
- Timeline: build clean by Nov 18 06:00 UTC; last check Nov 18 20:00; last scored Nov 19 12:00.

## Decide

- Choose one:
  - (a) Force an FP32 reduction for the two sharded GEMMs. How exactly, given that the flag is a process-global PyTorch setting read at algorithm selection, including under CUDA-graph capture? Is that allowed and stock-like?
  - (b) Raise the gate so shards stay above the split-K range, knowing the range on the H200 is unknown.
  - (c) Keep the bytes and change the bound, on the argument that stock does the same reduction at those row counts.
  - (d) Something else.
- What T3's bound becomes.
- Whether this changes the odds or the plan, or should stop v2g.
- Whether Yannic should look.

Write `serving/m0e_v2g_20261116/DECISION_fable_t3.md`. Report the decision in 3-6 lines and the md5.

## Rules

- Design only. Light commands only.
- No okc, box or GPU, no git writes.
- Label claims MEASURED / DERIVED / CLAIMED.
