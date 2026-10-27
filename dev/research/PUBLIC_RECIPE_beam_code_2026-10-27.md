# Public code recipe — code-search angle (2026-10-27)

Read-only web research for team NotPellew. No code was copied into the repo, no
kernels were run, no okc commands except `okc leaderboard`, git was read-only.
Confirmed facts are tagged **[confirmed]** with a URL; my reading is tagged
**[inference]**.

## 0. TL;DR

**Repos found (public, muse-specific):**

| repo | license (file, type) | last commit | stated best judge score |
|---|---|---|---|
| https://github.com/NathenFernandes/muse-bf16-proj (branch `solution`) | `LICENSE` (root), MIT | 2026-10-24 | bf16 1.5186× (job `66d8b007f6c641ee`), 9/9 tests |
| https://github.com/lee101/openkernels (branch `master`) | `LICENSE` (root), Apache-2.0 | 2026-10-27 | bf16 1.149× (v11, stale; v22 1.459 noted in ideas.md); moe 1.418 (v17); attn 1.599 (v38); decode 1.348 (v7); prefill 1.034 (v6) |

Both have **0 forks** [confirmed: repo pages]. No other GitHub/GitLab/HF Spaces repo
matches the muse problem names or `openkernelchallenge` [confirmed: GitHub repo
search for each problem name returns 0 results except the two above]. The top
leaderboard handles (pjmullin3, zzz0906, schrepa, abhishekgahlot2, ZhimaoL,
mgpai22, caoshiyi, sudodaksh, ericligit05, mpeng19, Abarbir12) publish no
muse-specific repo; their public repos are adjacent (see §6). NathenFernandes
publishes **no v19+** — README states "The later v19 investigations did not
produce a qualifying improvement" [confirmed: README.md]. So the field's public
level is v18 (1.5186×), exactly our #100 value [confirmed: leaderboard].

**Top 5 techniques we lack (bf16 board %, central):**

1. **Compression coverage** — `o` at every m, `qkv_gate` at m=32, unpooler slice
   at m=1/8, all with the 12-bit pack. Expected **0.8–2.5%** (central 1.5%).
   Evidence: lee101 c12 1.304→1.366 (+4.7%); Nathen's pooler m=1 = 13.29 µs is
   below the 13.99 µs uncompressed floor (so he must be packed); our `o` is
   plain BF16 at every m (4.0% of the board at current bandwidth).
2. **Small-m WGMMA/TMA kernel** (pooler first, then unpooler, then qkv m=16).
   Expected **1.2–2.2%** (central 0.8 @ 40% hit rate). Evidence: lee101 `wgb`
   router m8/16/32 = 7.7/7.9/8.1 µs vs cuBLAS 14.9–16.0; Nathen "Shape-specific
   CUDA kernels use Hopper WGMMA, TMA and cluster reductions where measured
   beneficial"; our wgmma only exists at m≥128 and lost there (0.7–2.5 µs).
3. **Router m=8/16 onto the split-K Triton kernel (`_tmap`)**. Expected
   **0.4–0.5%**. Evidence: our `_tmap` already beats both rivals at m≥32
   (m128 7.20 vs 9.9); at m=16 plain `lsk` moves 6.3 MB in 5.32 µs = 1.18 TB/s
   while `_tmap` does the same bytes in 3.5 µs at m=32.
4. **Pooler/unpooler m=32 without smem-staged x** (wider row block or x
   multicast, not smem staging). Expected **0.4–0.8%**. Evidence: r9 diagnosis —
   at m=32 the 128 CTAs re-read `x[32,8192]` (512 KB) each = 64 MB through L2
   against 50 MB of planes; the smem-staging fix (lzx) was refuted on H200
   (−2..−8 µs); multicast machinery exists in `dev/r10/cand_r10_zg4.py` but was
   never launched on H200.
5. **Freeze the two cuBLASLt near-misses** (qkv128 tile 15 / split-K 1 /
   cluster 6 = 0.9709; unpooler m256 = 0.9713). Expected **0.24%**. Evidence:
   measured confirm ratios, poison-clean, missed the 0.97 freeze bar by a hair.

**Gaming flags found:** none of the two public repos cache outputs, move work
outside the timed call, or lower precision. Both state the rules explicitly.
One self-flagged workload-specific trick exists in lee101's *attention* code
(physical-order KV scan for full layers, which assumes a densely used pool) —
not bf16, but a review risk. Nathen's solution has a correctness caveat
(nonfinite outputs for extreme finite BF16 inputs) that could fail held-out
tests. See §7.

## 1. Method

- GitHub repo search for each problem name and `openkernelchallenge` (web, no auth).
- GitHub user pages for every handle in the prompt; read public repos that touch
  serving/kernels.
- GitLab search returned 403; web search for `site:gitlab.com` returned nothing.
- Hugging Face Spaces search returned no results for both terms.
- Read lee101's `docs/ideas.md` (660 lines) and README; Nathen's README and
  repo tree. No code was executed or copied.

## 2. Repos found

### 2.1 NathenFernandes/muse-bf16-proj [confirmed]

- URL: https://github.com/NathenFernandes/muse-bf16-proj (branch `solution`)
- Last commit: 2026-10-24 (`86aff75` "docs(kernels): restore README license
  section"; 4 commits total) [confirmed: commits page].
- License: `LICENSE` at repo root, **MIT**, "Copyright © 2026 Nathen Fernandes"
  [confirmed: repo About + LICENSE link].
- Stars 2, forks 0 [confirmed].
- Stated scores: bf16 1.5186× (job `66d8b007f6c641ee`), 9/9 tests, 53.80 s
  prepare, no flags. Per-load table in README (decode 1 1.6845×, decode 16
  1.5982×, decode 32 1.4106×, verify 1 2.0339×, verify 16 1.2791×, verify 32
  1.2413×) [confirmed].
- #1 was a historical peak on Oct 24; v18 is the best measured score in the repo;
  "v19 investigations did not produce a qualifying improvement" [confirmed:
  README].
- Files: `submission.py` (exact v18 judged bytes, CUDA strings compressed to
  fit the 1 MB limit; `tools/expand_source.py` expands them), `results/v18.json`,
  `results/v18_shapes.csv`, `results/ranking-history.md`, `tools/`.
- Core techniques (from README, stated): "Shape-specific CUDA kernels use
  Hopper WGMMA, TMA and cluster reductions where measured beneficial. Small-token
  paths use lossless BF16 weight packing with exact escape restoration and FP32
  accumulation. Larger shapes selectively use pinned cuBLASLt algorithms. The
  router retains FP32 weights or the permitted BF16 hi/lo representation."
  [confirmed: README "Implementation"].
- Correctness caveat (not gaming): "An inherited limitation remains for extreme
  finite BF16 inputs outside the official generator: intermediate arithmetic can
  produce nonfinite outputs." [confirmed: README "Validation and limitations"].

### 2.2 lee101/openkernels [confirmed]

- URL: https://github.com/lee101/openkernels (branch `master`)
- Last commit: 2026-10-27 (`1daec9e` "docs: llama.cpp Q8_0 repack results…";
  225 commits) [confirmed: commits page].
- License: `LICENSE` at repo root, **Apache-2.0**, "Copyright 2026 Lee Penkman"
  [confirmed: repo About].
- Stars 4, forks 0 [confirmed].
- Stated scores (README table, `okc check`): attention 1.599 (v38), moe 1.418
  (v17), decode 1.348 (v7), bf16 1.149 (v11, but ideas.md records v22 judge
  1.459, CI 1.437–1.481), prefill 1.034 (v6). These are *below* the
  leaderboard tops (2.37/2.33/1.86/1.45/1.70) — his public repo lags the
  leaderboard row, consistent with the handle being the same person but not
  publishing the top submission [inference].
- Layout: per-problem dirs `muse_*/` with `submission.py` (working copy) and
  `submission_vN.py` (judged snapshots); `docs/ideas.md` (660-line evidence log);
  `tools/cu.py` (CUDA↔cu extract/embed), `tools/build_dl.py`, `tools/build_pf.py`;
  `okb.py` (local judge-like harness), `rp.py` (RunPod pods).
- Core techniques per problem (from README + ideas.md, confirmed):

  **bf16_proj** (`muse_bf16_proj/`): custom stream-K GEMV for non-router m≤32;
  non-router m>32 falls back to torch/cuBLAS; router always custom BF16 hi+lo.
  - 12-bit lossless packing (c12): per lane per 16×64 unit, 32 low bytes + 4 code
    words; nibble = 3-bit exponent-offset from a per-matrix 8-value window + sign
    bit, decoded with `prmt` (11 ops/8 values) then an add-based variant
    (9 ops/8 values). Natural `[tile][chunk]` layout so every geometry reads one
    pack; per-warp escape lists (cap 32, ~1.4e-4 of values) patched in registers;
    exactness proved in `prepare()` by an independent torch decoder plus one-hot
    runs of every column through each candidate kernel.
  - Register-direct swap-AB `mma.sync` GEMV (WR×WK warps, KU chunks/warp, ST-deep
    register ring), split-K over S CTAs via cluster DSMEM on sm_90 / last-arriver
    workspace elsewhere.
  - Router: `rtr` kernel — CTA = 16-row tile × 16 K-chunks, one-shot register
    loads, smem warp reduce, last-arriver across 8 K-splits, **no atomics, no fin
    kernel**. Also a hi+lo single cuBLAS mm on `[hi;lo]^T` (N=512) for m>32
    (1.54× at m128/256).
  - `prepare()` runs a cuBLASLt search over **four descriptor layouts** (row-major
    with x as A; W pre-transposed [K,N]), heuristic lists, seeded algo-66 configs,
    split-K 1–16, cluster 1×1×1/1×2×1, custom-option/stages refinement, 26 s
    cumulative deadline, cold-L2 graph replays, margin 0.97. Also a GEMV geometry
    autotune (MT/WK/RSN/CUN, WK∈{1,2,4,8}, rows/CTA∈{16,32,64}) per shape.
  - `V6=False`: deep per-CTA TMA ring was slower than v5.
  - Failed (documented): `gv` (x staged in smem) lost 2–5 µs x-staging wait;
    `lzx` (x in smem) refuted on H200; cluster WGMMA (wgg/wgc) lost to cuBLAS
    at m128; xs-slab lost; c12 hi+lo router at S=8/ST=2 lost (6–8 µs vs rtr
    4.7); x-mode-2 at m16/m32 won on 3090 but not H200.

  **attention_decode** (`muse_attention_decode/`): fused `fdec` (one CTA per
  request/split, 8 warps, both KV heads as one 128 B token row), cp.async ring
  `RBF`, online softmax, CTA merge then global/cluster split merge.
  - FP8 QK via `mma.sync m16n8k32 e4m3.e4m3` (not F2FP conversion); PV stays F16.
  - Page-table smem ring (`ptseg`/`rowss`), 3-block lookahead.
  - `NS = min(132//B, span/128)` splits; cluster path only when `B*min(NS,16)≤64`.
  - `RBF=5` for big L2, 2 otherwise; `PFF=0` (L2 prefetch hurt).
  - WGMMA only where row count fits (verify: 8 tokens × 16 heads = 128 rows).
  - Later variants: attnp (warp-specialized verify, 2 consumer WGs + 1 producer
    WG, 640 threads, 214 KB smem), attnd (wgmma decode, keys as M dimension),
    balanced full-layer splits, work-stealing (tried, dropped).

  **moe_w4a16** (`muse_moe_w4a16/`): persistent kernel, global tile queue,
  16 warps × 2 TMA stages (small M) / 8 warps × 4 stages (large M), split-K in
  shared for M≤64, per-quarter G2 dependencies, release-add tile counts.
  - NVFP4 dequant ~15–21 ops/8 values; `atom.global.inc` (not atomicAdd+shfl).
  - M1 (full weight tile residency across token passes, 36 KB tile, 72 KB
    double-buffered) — tried, local bound ~1.47×.
  - B2 (NTM=16, occupancy sweep), B3 (precomputed local route list), B4 (stage
    size/L2), fused split-K path (fs) with granule = (expert, 32 inter columns),
    cost-weighted granule ranges, epoch-flag grid barriers.
  - w4g (prefill agent's grouped wgmma GEMM) copied verbatim with the same bit
    placement; w4route/w4gath/w4swi/w4comb glue.

  **decode_layer** (`tools/build_dl*.py` + `glue.py`): composed from attention +
  moe + bf16_proj; PDL (`griddepcontrol` wait/go early) so dependents start on
  SMs freed by long kernels; router on a side stream with its own workspace.
  **prefill_layer** (`glue_pf*.py`): FA3 prefill attention after a prologue;
  SGLang Marlin MoE for 512<T≤8192; our dequant+grouped GEMM above; fused
  SwiGLU into W13 epilogue (no H [route,8192]); bf16x2 epilogue stores; resid
  in smem rings; RV_TUNE/LT_TUNE (prepare times variants per size).

- Core techniques (load path / fusion / compression / reductions / small-batch):
  - Load path: cp.async rings, TMA descriptors, TMA multicast (built, unlaunched),
    `cp.async.bulk.prefetch.L2` (tested, hurt in attention), L2 cache-hint
    policies (`evict_first` for weights, `evict_last` for x) in the wgmma
    prototype.
  - MMA: `mma.sync` for decode (16 rows), WGMMA for verify (128 rows), cluster
    DSMEM split-K reduction (last-arriver, no atomics).
  - Fusion: projection epilogue + prep, MoE combine into W2 epilogue, resid norms
    fused, router/topk fused, SwiGLU into W13 epilogue.
  - Weight compression: c12 12-bit, NVFP4 stays NVFP4, BF16 hi+lo for router.
  - Split-K / cluster reductions: stream-K over (slice,tile,chunk); last-arriver
    over 8 K-splits; cluster DSMEM reduction; no-atomic paths.
  - Small-batch fixed-cost tricks: PDL (programmatic dependent launch), persistent
    kernels, tile queues, launch counts, occupancy-sized grids, prepare-time
    autotune with cold L2.

### 2.3 Adjacent (non-muse) repos touched [confirmed]

- https://github.com/caoshiyi/K-Search — "Automated High-Performance GPU Kernel
  Generation", Apache-2.0, updated 2026-06-01. Not muse-specific; agent-driven
  kernel search methodology only.
- https://github.com/sudodaksh/qwen3.5-triton — "Pure Triton kernels for
  Qwen3.5-27B inference on NVIDIA B200", MIT, updated 2026-02-28. Not muse/H200.
- https://github.com/msaroufim/openkernelchallenge-audit — audit/evidence of OKC
  vs KernelBot similarities, no stated license, 2 commits. Not a solution.
- https://github.com/colinlikescode/Open-Inference (Apache-2.0) and
  NanoGPT-Speedrun-Winner (no root license; `src/LICENSE` MIT) — already covered
  in `colinlikescode_repos_2026-10-27.md`; neither contains muse kernels.

## 3. Concrete reusable pieces (license permits)

Under MIT (NathenFernandes): the entire `submission.py` (v18) and its helpers
(`tools/expand_source.py`, `tools/`) may be reused with attribution. The reusable
units are the whole file plus `results/v18_shapes.csv` (per-shape timings) and
`results/v18.json`.

Under Apache-2.0 (lee101): the whole `muse_bf16_proj/` tree, in particular:
- `muse_bf16_proj/submission_v13.py` … `submission_v23.py` and `submission.py`
  (working copy) — each a single-file submission.
- `muse_bf16_proj/submission_v13.py` c12 pack + escape lists (file + the pack
  constants) — reusable as a format.
- `muse_bf16_proj/` `rtr` router kernel (last-arriver, no atomics, no fin
  kernel) — the concrete reusable piece for router m≤32.
- `tools/cu.py` (`extract`/`embed`) — CUDA↔Python source round-trip for review.
- `okb.py` — local judge-like harness (`--no-time`, `--stress N`, `--kprof`).
- `docs/ideas.md` — evidence log (not code; freely quotable).

For our shapes, the directly applicable pieces are: the c12 12-bit pack with
escape lists (for E1 coverage of `o`/`qkv32`/unpooler slice), the `rtr` router
kernel (for E3 at m=8/16), and the 4-layout cuBLASLt search (already in our
r10/r12; his adds algo-66 seeded configs and a 26 s deadline pattern).

## 4. Gaming flags

- **No output caching / no work outside the timed call / no lower precision**
  found in either public repo. Nathen's README states "Timed calls allocate fresh
  outputs and compute from the supplied activations" [confirmed]. lee101's
  guardrails state "Do not cache outputs or move work outside the timed call"
  [confirmed: ideas.md "Guardrails"]. Both keep BF16 weights as BF16 (Nathen
  MIT; lee101 Apache-2.0) and router as FP32 or permitted BF16 hi+lo, matching
  the rules.
- **Self-flagged workload-specific trick (attention, not bf16):** lee101's
  "physical-order KV scan for full layers" assumes a densely used pool
  ("real SGLang pools are sized to free memory, so a scan needs a shape-only
  switch … may read as workload-specific in review") [confirmed: ideas.md].
  Flag for the attention track; not a bf16 issue.
- **Nathen correctness caveat:** nonfinite outputs for extreme finite BF16
  inputs outside the official generator [confirmed: README]. Not gaming, but a
  held-out-test risk; our own kernels should keep an all-finite guarantee.
- **Autotune robustness risk (not gaming):** lee101's `prepare()` tunes only the
  scored shapes (cuBLASLt + GEMV geometry) with a 26 s deadline; held-out nearby
  shapes fall back to default heuristics. Final review reruns on nearby shapes, so
  an entry that is much slower there gets a closer look. This is a robustness
  concern, not a rule violation.
- **Source compression (benign):** Nathen compresses CUDA strings to fit the 1 MB
  submission limit (`tools/expand_source.py` expands them). Submission-size
  compliance, not obfuscation.
- **No replay-only tricks** observed: both repos use CUDA graphs and cold L2
  (`kind="read"` flush), and lee101 explicitly documents the `flush.add_` L2-dirty
  gotcha (+1.2% on his own prepare-time picks) and switched to read-flush
  [confirmed: ideas.md v13/v14 notes].

## 5. Per-problem technique summary (where public code exists)

Only lee101 covers all five problems publicly; Nathen covers bf16 only.

- **bf16_proj:** see §2.2 (c12, rtr, stream-K, cuBLASLt 4-layout search, PDL).
- **moe_w4a16:** persistent kernel, global tile queue, NVFP4 dequant ~15–21
  ops/8 values, `atom.global.inc`, split-K in shared for M≤64, full-tile
  residency (M1), fused split-K (fs) with granule ranges + epoch barriers,
  wgmma RS (tried, lost), prepare-time autotune per M bucket.
- **attention_decode:** fdec fused 128 B rows, cp.async ring, FP8 QK MMA, page-table
  smem ring, attnp warp-specialized verify, attnd wgmma decode, L2 `evict_first`/
  `evict_last` hints, physical-order scan (self-flagged).
- **decode_layer:** composition via `build_dl*.py` + `glue.py`, PDL early launch,
  router on side stream, overlapped pooler/router.
- **prefill_layer:** FA3 prefill attention after prologue, Marlin MoE for mid
  sizes, our dequant+grouped GEMM at 16K, fused SwiGLU into W13 epilogue,
  bf16x2 stores, resid rings, RV_TUNE/LT_TUNE.

## 6. What this means for our bf16 plan

Our BF16_GAP report (§7) already ranks E1–E7. The code search confirms:
- E1 (coverage) is the largest lever and is exactly what lee101's c12 format
  enables; he ships it for router (rtr) but not broadly for `o` either — so
  covering `o` is greenfield even for him.
- E2 (small-m WGMMA) is the one technique neither we nor lee101 have made work
  at m≤32; Nathen's README claims he uses WGMMA+TMA+cluster "where measured
  beneficial", which plausibly includes small-m pooler. This is the highest
  upside, lowest confidence item.
- E3 (router m=8/16 → `_tmap`) is the cheapest win and uses only our own code.
- E5 (freeze two LT near-misses) is pure table edits with measured evidence.
- No public repo has a better m≥128 GEMM than cuBLAS either (lee101's wgmma
  lost at m128); so the m≥128 gap (1.49% of board) remains a high-effort,
  low-probability bet (E7), consistent with our own r12 findings.

## 7. Sources

- NathenFernandes/muse-bf16-proj README + commits (fetched 2026-10-27).
- lee101/openkernels README + docs/ideas.md lines 1–660 + commits (fetched
  2026-10-27).
- `dev/research/BF16_GAP_vs_public_2026-10-27.md`, `dev/research/colinlikescode_repos_2026-10-27.md`.
- Leaderboards: `okc leaderboard muse_bf16_proj --json` (ranked 1173, #1
  colinlikescode 1.6367, us rank 245 1.3763); other four problems fetched for
  handle cross-check.