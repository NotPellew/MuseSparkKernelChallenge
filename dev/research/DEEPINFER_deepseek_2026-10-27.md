# DeepInfer (DeepSeek) against our H200 boards — what actually transfers

Research answer for Yannic, 2026-10-27. Read-only study of a shallow clone; nothing was executed,
nothing was copied into our repo, no `okc` call was made, all git access was read-only.

**Source under study.** `https://github.com/deepseek-ai/DeepInfer` @ `5537415` (2026-10-25,
`fix: validate boolean environment variables…`), local clone `/home/yannic/okc_ext/DeepInfer`.
Vendored submodules at their pins:

| submodule | commit | date | license (`vendor/*/LICENSE`) |
|---|---|---|---|
| `vendor/DeepGEMM` | `1fc9c66` | 2026-10-14 | **MIT** (`Copyright (c) 2025 DeepSeek`) |
| `vendor/FlashMLA` | `2e5429f` | 2026-09-30 | MIT |
| `vendor/DeepSelect` | `bfa4507` | 2026-09-30 | MIT |
| `vendor/DeepEP` | `f6aa38f` | 2026-10-21 | MIT |
| DeepInfer itself | `5537415` | 2026-10-25 | Apache-2.0 (`LICENSE:1-3`) |

All five are license-clean for adaptation under the KB's public-code policy
(`dev/kb/README.md:79-83`): MIT/Apache-2.0, attribution required in the file header and NOTES.
The verdicts below are therefore about *value*, not about legality.

Labels: **[V]** = read in the source at the cited line. **[I]** = my inference or arithmetic on
measured numbers, not read from code. Every expected gain is labelled.

**Headline.** DeepInfer has essentially no Hopper device code of its own; its fast paths are SM100
(tcgen05/TMEM/FP4) and its model is MLA + DSA rather than our GQA. Of 18 candidate pieces, **15 are
DROP outright**. Two rows carry a **KEEP** — row 1 is a schedule to reimplement (not copy) if we pick
up the bf16 small-M items, and row 3's combine-`bias` fold is a small, dependency-free win for the
serving port. Two rows carry **NEEDS-MEASUREMENT** with a low ceiling: row 2's in-image GEMM, and
row 3's psum-layout argument, which is an unverified capability of the image's DeepGEMM fork. The
single most useful thing in this study is a *trap*, not an idea: a bare `deep_gemm.*_gemm_nt` call on
Hopper is cuBLASLt, so earlier "we tried DeepGEMM and it lost" notes are probably statements about
cuBLASLt (§5).

---

## 0. Verdict table

Ordered by expected value to us, not by source order. "Already have it?" asks whether the judge
image / SGLang `a55ab7d5` already contains the mechanism, not whether we use it well.

| # | idea or piece | where | license | Hopper OK? | our problem | already have it? | expected gain | effort | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **SM90 small-M schedule**: `block_m` 16/32 for `m≤32`, ≥4 stages when the tile is small, 128 math threads at `block_m≤64`, ≤2-CTA TMA multicast (A *or* B, chosen by which cluster dim is 2), multicast off when only one wave | `vendor/DeepGEMM/csrc/jit_kernels/heuristics/sm90.hpp:25-26,74,107,190-198,234-235`; `csrc/jit_kernels/impls/sm90_bf16_gemm.hpp:61`; `deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh:34,116-166` | MIT | **yes** (wgmma + TMA, `__CUDA_ARCH__ >= 900`) | `bf16_proj` E2/E4 (small-m WGMMA/TMA, pooler/unpooler m=32 multicast); MoE bs1–64 task granularity | no — our E2/E4 are unbuilt designs (`dev/kb/bf16_proj.md:107-121`) | +0.8–2.2% board on bf16 [I, from their own candidate set]; MoE unknown | M (2–4 d to reimplement) | **KEEP** (design; copy no code) |
| 2 | `deep_gemm.bf16_gemm_nt` as an alternative on the shapes we still run **plain** (`o` at every m, `qkv` m=32, `unpooler` m=1/8) — noting a bare call is **cuBLASLt**, so the SM90 kernel needs `set_num_sms` | `vendor/DeepGEMM/csrc/apis/gemm.hpp:500-535`; `csrc/jit_kernels/impls/epilogue_class.hpp:43-50,137-152` (why a bare call is cuBLASLt); `csrc/jit_kernels/heuristics/sm90.hpp:17-118` | MIT | **yes** | `bf16_proj` (m≤32 slice = 83% of our gap, `dev/research/BF16_GAP_vs_public_2026-10-27.md:12`) | no — the earlier probe (`dev/h200_lab/RESULTS.md:26`) measured cuBLASLt, not this kernel; the judge's tree is also a different fork (`dev/research/moe_opus.md:62-64`) | ≤0.4% board [I: cold-L2 ramp caps it, see §2.2] | S (1 lab slot, no authoring) | **NEEDS-MEASUREMENT** |
| 3 | Grouped-GEMM **prefix-sum layout** (`use_psum_layout`, `expected_m`) to skip the align/sort buffer + **shared-expert output folded into the combine as `bias`** | `deepinfer/model_executor/models/v4_modules/mlp.py:117-137,493-510` | Apache-2.0 | yes (contract, not a kernel) | serving MoE port (`serving/PORT_PLAN_moe.md`) | **no** — the branch builds `m_indices` from the psum with a kernel (`kernels/ops/moe/ep_moe_kernels.py:2568-2579`) and `use_psum_layout` appears nowhere in its Python | removes one labelling kernel per MoE layer; eliminates a separate `[T,8192]` add [I] | S for the bias fold, M for the psum arg | **KEEP** (bias fold) / **NEEDS-MEASUREMENT** (psum arg: the image's DeepGEMM fork may not expose it) |
| 4 | NVFP4 / FP4 / FP8×FP4 GEMMs, `cublaslt_nvfp4_gemm_nt` | `vendor/DeepGEMM/csrc/utils/layout.hpp:66-78` (`arch_major == 10` assert); `csrc/apis/gemm.hpp:117-131` | MIT | **no** | `moe_w4a16` (NVFP4 W4A16 at small batch) | no, and nothing public in-image (`dev/research/moe_opus.md:20-27`) | — | — | **DROP** |
| 5 | **Mega MoE** (`fp8_fp4_mega_moe`, `bf16_mega_moe`): dispatch+L1+SwiGLU+L2+combine in one kernel | `vendor/DeepGEMM/README.md:112-120`; `csrc/apis/mega_moe.hpp` | MIT | **no** — `arch_major == 10` only, needs symmetric memory + multi-process | `moe_w4a16` combine 9–20 µs; `decode_layer` | SGLang has an SM90 variant, **FP8 only** (`serving/sglang/python/sglang/srt/layers/moe/mega_moe_sm90.py:27-40`, requires `deep_gemm.fp8_mega_moe`) | — | — | **DROP** |
| 6 | Fused gate GEMM + **warp-level top-k epilogue** (sort4 + cursors + warp reduce) | `vendor/DeepGEMM/deep_gemm/include/deep_gemm/epilogue/sm100_mega_gate.cuh:97-172` | MIT | **no** (`__CUDA_ARCH__ >= 1000`, `impls/sm100_bf16_mega_gate.cuh:38`) | MoE routing | routing arrives **precomputed** in `data["topk_ids"]` (`problems/moe_w4a16/cand_r19_fc.py:2369`); decode routing kernel already fixed (`dev/kb/decode_layer.md:134`) | 0 | — | **DROP** |
| 7 | FlashMLA (sparse/dense, FP8/FP4 KV, fused norm-RoPE-attn-RoPE-cast) | `vendor/FlashMLA/README.md:3`; `flash_mla/fused_norm_rope_attn_rope_cast.py:37` | MIT | **no — Hopper support removed at this pin** | `attention_decode` (GQA sliding/full, FP8 KV, verify q8) | — | 0 | — | **DROP** |
| 8 | DeepGEMM SM90 MQA-logits kernels (paged/non-paged) | `vendor/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh` | MIT | yes | — it is the **DSA lightning indexer** scorer | our model has no indexer (`serving/sglang/python/sglang/srt/models/muse_spark.py` has no indexer; sliding/full `layer_types`) | 0 | — | **DROP** |
| 9 | DeepSelect TopK (scan/filter/compact + radix select, TMA) | `vendor/DeepSelect/README.md:7-30`; `setup.py:121-126` | MIT | only after a rebuild (`sm_100a/103a` are the only `-gencode` lines; `sm_90a` commented) | MoE routing / sampler | no | 0 — our top-8 over 256 experts is 32 B/warp, not 128 K rows | — | **DROP** |
| 10 | DeepEP V2.5 (EP dispatch/combine, FP8 dispatch, bucket collectives, Engram/PP) | `vendor/DeepEP/README.md:3-30`; `csrc/kernels/ep/{dispatch,combine}.hpp` | MIT | yes | serving EP8 combine | yes — SGLang ships DeepEP with low-latency mode (`.../layers/moe/token_dispatcher/deepep.py:238-286`) | 0 | — | **DROP** |
| 11 | TileLang per-step metadata / KV-cache ops (`prepare_v4_decode_metadata`, `swa_index`, `store_kv_cache`, `fused_sample`) | `deepinfer/model_executor/layers/tilelang_ops/` | Apache-2.0 | yes (TileLang) | serving | SGLang has equivalents (`dflash_info_v2.py`, `dspark_components/`) | 0 [I] | — | **DROP** |
| 12 | Muse MegaMoE adapter + patched DeepGEMM (`nvfp4_mega_moe`, `post_expert_norm`) | `serving/sglang/.../layers/moe/muse_spark_megamoe.py:1-10`; `docker/muse_spark/deep_gemm.patch` | Apache-2.0 | **no** (SM100 wrapper) | serving MoE | **yes, in `a55ab7d5`** — "Prefill only … Decode retains the FlashInfer TRT-LLM MoE runner and all-reduce" (`arg_groups/fields/parallel.py:245-251`); judge runs `marlin` | 0 | — | **DROP** (as a source for us) |
| 13 | DSpark / **confidence-scheduled variable-length verification** | `deepinfer/model_executor/layers/tilelang_ops/dflash.py:9-38`; `doc/inference_deployment_qa.md:240-258` | Apache-2.0 | yes (it is scheduling) | serving DFlash | **yes** — `speculative/dspark_components/` (12 files), `adaptive_spec_params.py:265` | **+1.6% at 32 seqs/rank, −1.5% at 16** by their own table (`doc/…:248-258`); negative below 32, so ≤1.6% for our c≤32 cap; and it changes the accept/reject RNG stream | M | **DROP** |
| 14 | SWA bounded replay / YOCO | `deepinfer/model_executor/models/v4_modules/yoco.py`; `doc/inference_deployment_qa.md:183-191` | Apache-2.0 | yes (concept) | serving prefill | **yes for DSV4** (`arg_groups/fields/exec_.py:99-102`, `models/deepseek_v4.py:3930`), fenced to `deepseek_v41` only (`arg_groups/deepseek_v4_hook.py:211-218`); not reachable from `muse_spark.py`, and prefill-only | 0 — their own doc calls the replayed cache **approximate** (`doc/…:183`); ours is decode-dominated | L | **DROP** |
| 15 | Asynchronous / zero-overhead batch scheduler | `deepinfer/csrc/engine/`; `doc/inference_deployment_qa.md:266-275` | Apache-2.0 | yes (CPU) | serving | **yes** — they state they followed SGLang/NanoFlow | 0 | — | **DROP** |
| 16 | PDL at every kernel entry + early trigger from the metadata kernel | `vendor/DeepGEMM/…/sm90_bf16_gemm.cuh:131`; `scheduler/sm100_mqa_logits.cuh:108-110` | MIT | yes | both tracks' launch tax | **mostly** — our K1/K2 and attention PW already use `griddepcontrol` (`dev/kb/moe_w4a16.md:98,159`); SGLang has `enable_pdl` (`moe_runner/flashinfer_trtllm.py:53-60`) | ≤0.6%/node already taken | — | **DROP** |
| 17 | Per-expert post-norm fused into the MoE epilogue | `docker/muse_spark/deep_gemm.patch` (post_expert_norm in `fp8_fp4_mega_moe` / `bf16_mega_moe`); `mlp.py:436-442` | Apache-2.0 | **no** (SM100 mega path) | `moe_w4a16` combine | our r21k/zgc variants lost (`dev/kb/moe_w4a16.md:109-114`) | 0 for now | — | **DROP** |
| 18 | Apply the routing weight inside the SwiGLU/W2 epilogue so the combine is a pure sum | `deepinfer/…/mlp.py:436-442` (`topk_weights=` into the cast kernel) | Apache-2.0 | yes (idea) | `moe_w4a16` combine | no | **does not port** — Muse multiplies `g_s` **after** a per-expert RMSNorm (`cand_r19_fc.py:1538,2381-2382`), so it cannot be hoisted before W2 | — | **DROP** |

Net: **three things worth touching** (rows 1, 2, 3), and they are small. Row 1 is a design reference
(reimplement, copy nothing), row 2 is a single lab A/B with a ≤0.4% ceiling, row 3 is one pure-gain
epilogue fold plus one API capability that has to be confirmed in the image before anyone designs
around it. Everything else is SM100-only, an architecture mismatch (MLA/DSA vs GQA, MXFP4 vs NVFP4),
or already in the image.

---

## 1. The one structural fact that decides two thirds of the table

DeepInfer is a vLLM-derived service whose *fast paths are all SM100*. On the kernel side it contains
almost no Hopper device code at all:

- `grep -rn "sm90\|ARCH >= 900\|arch == 9" deepinfer/ csrc/` returns **nothing** [V]: the
  framework's own CUDA is host-side engine code (`csrc/engine/{scheduler,block_manager,prepare_sample}.hpp`),
  and every device kernel is delegated to a vendor library or TileLang.
- The vendor libraries' arch dispatch is explicit. `csrc/apis/gemm.hpp:117-131` sends arch 9 to
  `sm90_*` and arch 10 to `sm100_*`, and refuses everything else; FP4 operands assert
  `arch_major == 10` (`csrc/utils/layout.hpp:66-78`).
- Of the 19 kernel files in `deep_gemm/include/deep_gemm/impls/`, **7 are `sm90_*`**: bf16 GEMM,
  fp8 GEMM 1d1d/1d2d, fp8 MQA logits, paged fp8 MQA logits, tf32 prenorm GEMM, batched
  syrk/symm. Every `sm100_*` file uses UMMA/TMEM/tcgen05 and is unusable on the judge.

**A caution that changes how to read §2.2.** The judge image does *not* ship this tree. Its
`deep_gemm` is `0.2.1.post1+muse` built from `sgl-project/DeepGEMM` @ `cbe1727` (2026-10-05) plus
`docker/muse_spark/deep_gemm.patch` (`dev/research/moe_opus.md:62-64`, verified there against the
Dockerfile). So anything I say about `deepseek-ai/DeepGEMM@1fc9c66` has to be re-checked in the image
before it is planned on. `moe_opus.md:66` already lists the SM90 kernel set in `cbe1727`, and the
patch "adds no SM90 code" (`moe_opus.md:66`), but it does not pin the SM90 *heuristics*.

---

## 2. Kernel boards

### 2.1 KEEP — the SM90 small-M schedule is the missing design, not missing code

Our two open bf16 items are E2 ("small-m WGMMA/TMA kernel, pooler first", `dev/kb/bf16_proj.md:107-111`)
and E4 ("pooler/unpooler m=32 without smem-staged x; TMA multicast across CTAs owning different W
rows is untested", `dev/kb/bf16_proj.md:117-121`). DeepGEMM's SM90 path is a working implementation of
exactly both, and its heuristics encode the decisions we would otherwise have to sweep:

| decision | their rule | line |
|---|---|---|
| `block_m` | 64/128, **plus 16 when m≤16 and 32 when m≤32** ("smaller block M can avoid TMA L2 OOB bound") | `heuristics/sm90.hpp:18-26` |
| `block_n` | sweep 16…256 (`160` cap for 1D1D, `192` 1D2D), step = lcm(16, block_n_multiple) | `heuristics/sm90.hpp:35-55` |
| `block_k` | fixed `128*8/elem_bits` (=64 for bf16) | `heuristics/sm90.hpp:57-58` |
| cluster | `cluster_m` and `cluster_n` each 1..2, product **capped at 2**, and `num_sms` must divide it | `heuristics/sm90.hpp:70-77` |
| tile legality | not both dims >128; swizzle ≥64 B | `heuristics/sm90.hpp:94-102` |
| stages | `≥3`, and **`≥4` when `block_m*block_n < 128*192`** | `heuristics/sm90.hpp:105-108` |
| threads | 128 TMA producer + (128 math if `block_m≤64` else 256) | `heuristics/sm90.hpp:190-198` |
| multicast | per-block validity test, ≤2 CTAs, **disabled when the grid is one wave** | `impls/sm90_bf16_gemm.cuh:161-166`; `heuristics/sm90.hpp:234-235` |
| pre-selection | an L1/L2 cycle model with wave efficiency, `l2_bw = min(64·SMs, 6.15 B/cycle)`, `l1_bw = 128·SMs` | `heuristics/sm90.hpp:205-236` |

For our pooler/unpooler at m=32 this is the concrete answer to the E4 trigger question, and it is
worth being precise about the operand. Their kernel takes one `kNumTMAMulticast` and a boolean
"multicast on A" that is literally `layout.cluster_n > 1`
(`csrc/jit_kernels/impls/sm90_bf16_gemm.hpp:61`; params at `impls/sm90_bf16_gemm.cuh:34`), so:

* `cluster_m = 2` → **B (the weights)** are multicast across two CTAs that own different M-blocks;
* `cluster_n = 2` → **A (x)** is multicast across two CTAs that own different N-blocks — i.e.
  different W rows. That is exactly our E4 sentence ("TMA multicast across CTAs owning different W
  rows"), and it is already implemented: one TMA issue per cluster, both CTAs' barriers arriving on
  it (`impls/sm90_bf16_gemm.cuh:116,161-166`).

Their cost model then switches multicast **off when the grid is only one wave**
(`heuristics/sm90.hpp:234-235`), which encodes the same intuition that makes E4 plausible: sharing an
x tile only pays when many CTAs re-read it. With `block_n=64` the pooler m=32 grid is 128 CTAs all
re-reading the same 8 KB of x, so `cluster_n=2` halves that traffic and halves the number of x
requests hitting L2 — the 64 MB diagnosis in `dev/research/BF16_GAP_vs_public_2026-10-27.md:322-328`
without a redesign. It is one line per CTA in our kernel plus a cluster launch; it is not a rewrite.
Their byte model also gives the sizing rule we lack: with `cluster_n=2` the per-block L2 traffic is
`K·(block_m/2 + block_n)` instead of `K·(block_m + block_n)` (`heuristics/sm90.hpp:220-230`).

**What it cannot do.** It is a *dense BF16* kernel: 2 B/weight, no 12-bit plane, no per-row escape
patch, no LDG x path for m=1, and the epilogue is a plain store (custom epilogues assert SM100,
`csrc/apis/gemm.hpp:524-532`). So it is a schedule to copy, not a kernel to call, for every shape
where we are compressed.

**Price of the win.** A 12-bit pooler that reaches 3.9 TB/s instead of our measured 3.24 TB/s takes
15.52 → 12.9 µs at m=16 (`BF16_GAP…:125`, 50.3 MB of 12-bit planes). That is 2.6 µs on d16, worth
**+0.8% board** at 0.309%/µs (`BF16_GAP…:75`). Their own E2/E4 estimates are +1.2–2.2% and +0.4–0.8%
(`dev/kb/bf16_proj.md:109,119`), so the two agree in order of magnitude. Effort is the honest risk:
2–4 days for a first working pooler, and the KB's kill rule is "not ≥1 µs better at m=16 → stop"
(`dev/kb/bf16_proj.md:110`).

### 2.2 NEEDS-MEASUREMENT — one lab slot, but only if it actually selects their kernel

**Trap first, and it changes the experiment.** On arch 9 a plain `bf16_gemm_nt(a, b, d)` does *not*
run their wgmma kernel. The cuBLASLt early-out only needs `epilogue_alpha.has_value()`
(`csrc/apis/gemm.hpp:517-521`), and `resolve_epilogue_class` substitutes an `IdentityEpilogue` when
the caller passes neither `alpha` nor an epilogue class — and that class reports `get_alpha() == 1.0f`
rather than `nullopt` (`csrc/jit_kernels/impls/epilogue_class.hpp:43-50,137-152`). So **the default
path on Hopper is cuBLASLt**, and the `arch_major == 9` branch (`csrc/apis/gemm.hpp:523-527`) is only
reachable when `is_cublaslt_available()` is false — i.e. after `set_num_sms()` to a different value
(`csrc/runtime/runtime.hpp:78-91`) — or in deterministic mode.

That reframes the prior result rather than contradicting it: `dev/h200_lab/RESULTS.md:26` reports
"deep_gemm `bf16_gemm_nt`: no wins at m 64–256" almost certainly as **cuBLASLt vs our kernels**, not
DeepGEMM's SM90 GEMM vs ours. The SM90 GEMM was never exercised at any m.

So the slot is: `deep_gemm.set_num_sms(n)` for n in {SMs, SMs−1} to switch implementations at a
*constant* SM budget. The branch already owns that wrapper
(`serving/sglang/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:296-311`), and
`get_num_sms()` is available so the device value can be restored. Note `num_sms` is process-global —
anything else that calls `set_num_sms` (e.g. `layers/moe/mega_moe.py:92-96`) silently changes which
GEMM runs, which is itself a hazard for any measured candidate.

Shapes to time, graph-replayed with a cold L2 exactly like the judge:
`o` m=1/8/16/32 (K=1024, 16.8 MB), `qkv` m=32 and `unpooler` m=1/8 — the two shapes we still run
plain (`dev/research/BF16_GAP_vs_public_2026-10-27.md:28`) — and the router with FP32 `d` (they accept
`d.scalar_type()==kFloat`, `csrc/apis/gemm.hpp:509`) as a single GEMM, which is only a reference point
since we need hi+lo.

**Why this is not a retry, and what needs approval.** The KB's rule is explicit: "do not repeat the
same probe without a new library or kernel" (`dev/kb/bf16_proj.md:89`). Two things changed, and one
of them is the point of this section: the recorded probe covered `m=128/256` only, and (by the
dispatch above) it measured *cuBLASLt through the DeepGEMM API*, not DeepGEMM's SM90 GEMM. A probe
that actually selects the wgmma kernel at `m≤32` is a new kernel on new shapes. Still, since the KB
says do-not-retry, this should land as a REVISIT entry with Yannic's approval rather than as a
unilateral slot.

**Why the ceiling is low.** The judge's own cold-L2 read ramp is 5.60 µs for 16 MB and 17.0 µs for
64 MB at 264 CTAs × 16 KB in flight (`dev/h200_lab/RESULTS.md` size-ramp line; 3.0 and 3.9 TB/s).
Our `o` is 6.12 µs at m=1 and 6.28 at m=16 for 16.8 MB. At the ramp rate it is already within ~0.3 µs
of a pure read of its own bytes, so DeepGEMM can win at most a few tenths of a µs on `o` unless a
deep TMA ring beats the 16 KB-in-flight ramp — which is exactly the open question, and the reason to
spend one slot. **Expected: ≤0.4% board, possibly negative. Decision rule: adopt only if it beats
*our incumbent* by >1% on at least three of the five small shapes in a paired in-process A/B **and**
beats cuBLASLt at the same SM count; do not spend a judge check.**

Note the arithmetic that kills it for the compressed shapes: the pooler is 67.1 MB BF16 vs 50.3 MB at
12 bits; to tie our 15.52 µs the BF16 kernel needs 4.32 TB/s, which is the measured ceiling of a
512 MB *contiguous copy* on the judge (4.31–4.37 TB/s, `dev/kb/moe_w4a16.md:138`). A tie at best.

### 2.3 DROP — NVFP4 W4A16, Mega MoE, launch tax, combine

- **FP4 anywhere on Hopper is refused by assert**, not merely slow: `PackedFP4` requires
  `arch_major == 10` (`csrc/utils/layout.hpp:66-78`); arch 9 accepts only FP8 with FP32 scales
  (`csrc/apis/gemm.hpp:117-126`). `fp4_gemm_nt` is an alias of that path. This is the same conclusion
  `dev/research/moe_opus.md:20-27` reached from the image's fork, so DeepInfer adds nothing here.
- **Mega MoE** needs `arch_major == 10` plus a symmetric buffer and a multi-process launch
  (`vendor/DeepGEMM/README.md:112-120`; `deep_gemm/mega/__init__.py`), and its weights are MXFP4
  with UE8M0 per-32 scales, whereas Muse is NVFP4 (per-16 E4M3 + per-tensor scale2,
  `--quantization modelopt_fp4`). Architecture *and* format mismatch.
- **Launch tax.** Their answer is a CUDA graph per bucket plus PDL at every kernel entry
  (`impls/sm90_bf16_gemm.cuh:131`), and an early `launch_dependent_grids()` in the metadata kernel
  (`scheduler/sm100_mqa_logits.cuh:108-110`). We already have the graph and `griddepcontrol` in
  K1/K2 (`dev/kb/moe_w4a16.md:98,159`). The one micro-idea left — trigger the dependent grid at
  entry of the *prologue* kernel rather than at its end — is worth ≤0.6 µs/node and only applies to
  kernels that already have PDL (`dev/h200_lab/RESULTS.md`: 0.63 µs/node at g132 with early trigger).
- **Combine.** Their fusion is the mega-kernel; their epilogue applies the routing weight *before*
  the W2 GEMM (`mlp.py:436-442`), which makes the combine a pure sum. That does not port: Muse's
  combine normalises each expert output first and applies the gate after —
  `Σ_s g_s · z_s · rsqrt(ssq_s/HD + 1e-8)` (`problems/moe_w4a16/cand_r19_fc.py:1538`, reference at
  `:2381-2382`). Hoisting `g_s` in front of the norm changes the `eps` term
  (`rsqrt(g²·ms + eps) ≠ rsqrt(ms + eps)`) and, one step earlier, the norm's own inputs, so it is not
  the same function. Our own attempts to remove K3 by other means lost 13–35%
  (`dev/kb/moe_w4a16.md:109-114`).

### 2.4 DROP — attention: there is nothing here for a GQA model

Two independent mismatches, either one fatal:

1. **FlashMLA at this pin has no Hopper code.** The 2026-09-30 release "removed support for the
   Hopper architecture and for earlier models … changed the FP8/FP4 KV cache format"
   (`vendor/FlashMLA/README.md:3`). `csrc/cuda_kernels/` contains only `sm100/` and an
   arch-independent `smxx/decode` scheduler helper; the fused kernel documents "Only support
   sm100 / sm103" (`flash_mla/fused_norm_rope_attn_rope_cast.py:37`).
2. **It is MLA + DSA, we are GQA + dense sliding/full.** `attn.py` is built on
   `LoraRopeCompressFlashMHAAutoRecomp` and `decode_mla_mqa_sparse` with `kv_lora_*` and an indexer
   (`deepinfer/model_executor/models/v4_modules/attn.py:3-21,242-298,660-666`), i.e. DeepSeek-V4.1's
   compressed-KV MLA with a lightning indexer. Muse is GQA with a config-driven head split and FP8 KV
   (`serving/sglang/python/sglang/srt/models/muse_spark.py:300,313-322` — 128 q / 16 kv heads × 64 at
   TP8 per `serving/RECON_2026-10-27.md:236-241`), and the string "indexer" appears nowhere in that
   file [V: `grep -c indexer` → 0].

The only Hopper attention-shaped kernel in the whole clone is DeepGEMM's SM90 MQA-logits scorer
(`impls/sm90_fp8_paged_mqa_logits.cuh`), which is the indexer score `relu(q·k)·w` summed over heads
(`README.md:93-110`) — again DSA-only.

**Consequence for planning:** the attention gap (GQA sliding/full with FP8 KV, verify q_len 8) has no
public help in this repo, and the `.5–1 day` that mining it would cost is better spent on the WV9 W1
role-budget item (`dev/kb/attention_decode.md:105-109`). Do not open a DeepInfer attention lane.

### 2.5 Traps that look promising and are not

- **DeepSelect** is a *vocabulary-scale* top-k (top-512 of 128 K, or an indexer's top-512 of the
  context) built for `sm_100a/sm_103a` (`setup.py:121-126`). Our MoE top-8 over 256 experts is four
  values per lane, one warp; the algorithm's whole point (threshold + compact over a huge input) is
  moot. More decisively, the MoE board's routing **arrives precomputed** — `data["topk_ids"]`,
  `data["topk_weights"]` (`problems/moe_w4a16/cand_r19_fc.py:2369-2376`) — so there is no top-k in
  our timed path to speed up.
- **DeepEP** at this pin is the full V2.5 EP library: EP dispatch/combine (`csrc/kernels/ep/dispatch.hpp`,
  `combine.hpp`), FP8 dispatch, plus the new bucket all-gather/reduce-scatter/all-reduce
  (`csrc/kernels/bucket/`) and Engram/PP primitives (`vendor/DeepEP/README.md:3-30`). It is
  multi-GPU-only, it is already what SGLang ships (low-latency mode,
  `.../layers/moe/token_dispatcher/deepep.py:238-286`), and the pieces that are *new* here are
  training-shaped: `lb_prefetch_weights` / `lb_reduce_grads` exist for redundant experts and backward
  gradient accumulation. Nothing for a single-GPU board, nothing for our 8-way EP without expert
  redundancy.
- **TileLang ops** (`prepare_v4_decode_metadata`, `swa_index`, `fused_sample`, `store_kv_cache`) are
  competent per-step metadata kernels, but they exist to feed *their* MLA/DSA model. SGLang has
  `dflash_info_v2.py` / `dspark_components/` doing the same job for our model. Nothing to lift, and
  the patch budget (720 KB) is better spent on the MoE port.
- **`bf16_mega_gate`** is a genuinely nice warp top-k (a 4-element sorting network per wave, a 3-bit
  cursor per wave, one `reduce_max`+`reduce_min` per output rank, `epilogue/sm100_mega_gate.cuh:97-172`).
  It is SM100 and, per the previous bullet, we have nothing to select.

---

## 3. Serving track (SGLang `a55ab7d5`, 8×H200, DFlash 8 drafts, T=8/32/128/256)

The short version: **SGLang `a55ab7d5` already contains the DeepInfer runtime feature set**, because
both descend from the same production design and the muse branch was cut from it. I checked each
DeepInfer mechanism against the checkout:

| DeepInfer mechanism | in `a55ab7d5`? | evidence | Hopper? |
|---|---|---|---|
| Mega MoE for Muse (patched DeepGEMM, per-expert norm, `nvfp4_mega_moe`) | **yes** | `layers/moe/muse_spark_megamoe.py:1-10` (needs the vendored `docker/muse_spark/deep_gemm.patch`); "Prefill only … Decode retains the FlashInfer TRT-LLM MoE runner and all-reduce", `arg_groups/fields/parallel.py:245-251`; call site `models/muse_spark.py:611,933-936` | no — the judge's decode runs `--moe-runner-backend marlin` |
| SM90 mega-MoE | yes | `layers/moe/mega_moe_sm90.py:27-40` | **FP8 weights only** (`deep_gemm.fp8_mega_moe`) — not our NVFP4 |
| DeepEP low-latency dispatch/combine | yes | `layers/moe/token_dispatcher/deepep.py:238-286` | yes |
| DSpark / confidence-scheduled verification | yes | `speculative/dspark_components/` (12 files, 11 modules incl. `dspark_block_accept_estimator.py`, `dspark_planner.py`), `speculative/adaptive_spec_params.py:265` | yes |
| SWA bounded replay / YOCO | yes, for DSV4 only | `arg_groups/fields/exec_.py:99-102`; consumed at `layers/attention/deepseek_v4_backend.py:2357-2361`; gated to `deepseek_v41` at `arg_groups/deepseek_v4_hook.py:211-218` | yes, but not reachable from `muse_spark.py`, and prefill-only |
| Async scheduler | yes | `managers/scheduler.py`; DeepInfer itself says it "follow[s] existing implementations (SGLang, NanoFlow)" (`doc/inference_deployment_qa.md:272-274`) | yes |
| PDL | yes | `moe_runner/flashinfer_trtllm.py:53-60`, `layers/quantization/fp4_utils.py:38-58` | yes |

So the serving value of DeepInfer is **not** a mechanism to import. It is three things:

**(a) Confirmation that the plan we have is the right one.** Their production answer to MoE is one
fused kernel per step, not a library GEMM ("Mega MoE is the general solution within a scale-up
domain … significantly faster than unfused MoE", `doc/inference_deployment_qa.md:231`), and their
decode path removes exactly the two ops our port plan removes — the align/sort step (they pass a
prefix-sum layout, `mlp.py:117-137`) and the separate finalize (the shared-expert output is the
combine's `bias`, `mlp.py:493-510`). That is independent evidence that Marlin→fused, and deleting
`moe_align_block_size` + finalize, is the right shape of patch.

**(b) Two contract details for our Marlin replacement** (row 3 of the table): (i) fold the
shared-expert output into the combine as its `bias` instead of a separate `[T, 8192]` add — pure
gain, no library dependency, inside the 720 KB patch budget (`serving/RECON_2026-10-27.md:442`); and
(ii) consume the per-expert prefix sums directly instead of labelling rows into an `m_indices`
buffer. Be careful with (ii): the branch does the labelling today
(`kernels/ops/moe/ep_moe_kernels.py:2568-2579`) and `use_psum_layout` exists nowhere in its Python,
so the DeepGEMM-side argument is an *unverified* capability of the image's fork — check
`m_grouped_bf16_gemm_nt_contiguous` / `m_grouped_fp8_fp4_gemm_nt_contiguous` signatures in
`deep_gemm 0.2.1.post1+muse` before designing around it.

**(c) Two ideas to *not* spend time on**, with their own numbers:
- *Dynamic/confidence-scheduled verify* is worth **−1.5% at 16 seqs/rank and +1.6% at 32** in
  DeepSeek's own production table (`doc/inference_deployment_qa.md:248-258`), and only turns
  positive above 32 (+3.6% at 48, +6.7% at 72, +11.0% at 96) — which is out of reach here because
  the judge caps at `--max-running-requests 32 --cuda-graph-max-bs-decode 32`
  (`serving/RECON_2026-10-27.md:176,238-241`). Our rungs are c=1/4/16/32 on one 8-way EP group, so
  the 32-row is the best case. Against that, changing the verified length
  per step changes the accept/reject RNG stream, and the judge's only correctness statement is
  "outputs agree with stock's nearly as well as stock agrees with itself"
  (`serving/RECON_2026-10-27.md:99-110`). Not worth it for ≤1.6% with the match gate as the
  existential risk.
- *SWA bounded replay* is DeepInfer's constant-cost re-prefill: replay 128 tokens, truncate the
  window to the replayed segment, and their own doc says plainly that this "yields an approximate
  SWA KV cache" (`doc/inference_deployment_qa.md:183`). It exists in two flavours — an encoder one
  that rebuilds the SWA KV on a prefix hit (`:185`) and a decoder one that "is used for decode only
  and never enters the prefix cache" (`:187`) — and both are tied to their CED split with
  `kv_source` layer boundaries. SGLang ships a `--enable-decoder-swa-bounded-replay`
  (`arg_groups/fields/exec_.py:99-102`), so the plumbing is not ours to invent, but it is fenced to
  DeepSeek-V4.1 (`arg_groups/deepseek_v4_hook.py:211-218`), it is consumed only by the DSV4 attention
  backend and only for `forward_mode.is_extend_without_speculative()`
  (`layers/attention/deepseek_v4_backend.py:2357-2361`), and it is a *prefill* optimisation while our
  judge is decode-dominated. Muse has no CED, no `kv_source` split, and is not `deepseek_v41`.
  Wiring it across would be a large patch to reach a prefill-only, approximate result. Drop.

  Note, to be fair to the SGLang version: its docstring claims the *decoder* variant is exact
  ("Main and indexer KV stay exact; nothing is replayed", `arg_groups/fields/exec_.py:99-102`), and
  that is defensible — a windowed layer's last `w` tokens are computable from those tokens alone once
  the residual stream is exact. The "approximate" label is DeepInfer's, for their own replay scheme.
  It does not change the verdict, which rests on the DSV4-only gate and the prefill-only scope.

One more negative worth recording: DeepInfer's MoE weights use a *different quantisation format*
(MXFP4 with per-32 UE8M0 scales, `doc/inference_deployment_qa.md:219-222`) from Muse's NVFP4
(per-16 E4M3). Their kernel layouts, scale-factor transforms
(`deep_gemm.transform_weights_for_mega_moe`) and `transform_sf_into_required_layout` are therefore
not usable as reference implementations of our pack — only the schedule (§2.1) is.

---

## 4. What I would do next, in order

1. **One lab slot (30–60 min, no judge check), subject to the KB's do-not-retry rule:**
   `deep_gemm.bf16_gemm_nt` on `o` m=1/8/16/32, `qkv` m=32, `unpooler` m=1/8. Cold-L2 graph replay,
   paired against the incumbent table, with `set_num_sms` used to switch between cuBLASLt and their
   SM90 kernel **at equal SM count** — a bare
   call is cuBLASLt (§2.2). This is the only zero-authoring experiment in this report and it retests
   an O6 probe that, on this reading, never reached their kernel. Decision rule in §2.2. If it wins
   on three shapes by >1% versus both cuBLASLt and our incumbent, fold it into the next bf16
   candidate; if not, close the "in-image GEMM" question for good.
2. **If and only if E2/E4 is picked up, reimplement (not copy) the §2.1 schedule**: `block_m`
   16/32, `≥4` stages, cluster-2 TMA multicast with per-block validity (on **B** when
   `cluster_m=2`, on **A** when `cluster_n=2`), 128 math threads. Use their L1/L2 cycle model to rank
   candidates before measuring, then the KB's kill rule (≥1 µs at m=16 for pooler). Attribution:
   `deepseek-ai/DeepGEMM@1fc9c66`, MIT, "site heuristic and pipeline geometry taken from
   `csrc/jit_kernels/heuristics/sm90.hpp` and `impls/sm90_bf16_gemm.cuh`" in the file header and
   NOTES.
3. **Serving: keep the plan.** Take the `bias=shared_hidden_states` fold into the combine epilogue
   now (no dependency). Treat the psum-layout GEMM argument as a capability check against
   `deep_gemm 0.2.1.post1+muse` before it becomes a design assumption. No DeepInfer code in the
   patch.
4. **Do not** open a DeepInfer attention lane, an NVFP4-MoE lane, a DeepSelect lane, or a
   confidence-verification lane. Each has a hard blocker with a citation above.

---

## 5. The reusable trap (applies beyond this study)

Worth carrying into the KB, because it can invalidate any past or future DeepGEMM A/B:

> **On arch 9, `deep_gemm.<x>_gemm_nt` runs cuBLASLt unless `num_sms` has been set to something other
> than the device value** (or deterministic mode is on). The early-out needs only
> `epilogue_alpha.has_value()`, and the default `IdentityEpilogue` reports `1.0f`, not `nullopt`
> (`csrc/apis/gemm.hpp:517-521`; `csrc/jit_kernels/impls/epilogue_class.hpp:43-50,137-152`;
> `csrc/runtime/runtime.hpp:78-91`). `num_sms` is a process-global, and SGLang toggles it
> (`layers/deep_gemm_wrapper/entrypoint.py:296-311`, `layers/moe/mega_moe.py:92-96`), so what a
> "DeepGEMM" measurement actually measured depends on call order.

Consequence for us: every "we tried the in-image DeepGEMM GEMM and it lost" note is a statement about
cuBLASLt unless it controlled `num_sms`. Their SM90 wgmma kernel is genuinely untested against our
shapes. That is the only reason row 2 survives as NEEDS-MEASUREMENT rather than DROP.

---

## 6. Limits of this study

- I read the `deepseek-ai` trees, not the image's `sgl-project/DeepGEMM@cbe1727`. Where the two
  differ (SM90 heuristics, presence of `bf16_gemm_nt`'s small-M candidates) the §2.2 measurement is
  the check, not this document. The same caution applies to the §5 dispatch rule: it is read from
  `1fc9c66`, and `cbe1727` + the muse patch must be re-read before anyone quotes it as fact.
- No GPU was touched: every "expected gain" is arithmetic on our own measured numbers
  (`BF16_GAP…:75,125`, `dev/h200_lab/RESULTS.md`) or a number quoted from the source, and is
  labelled [I].
- I did not read `tile_kernels` (the routing/gate kernel `moe_topk_gate` lives in a package that is
  not vendored — `mlp.py:18`), nor the DeepEP-Ascend / DeepGEMM-Ascend submodules (empty at this
  clone).
- Row 3's psum half rests on DeepInfer's call site, not on the image's DeepGEMM signature; I have not
  verified that `0.2.1.post1+muse` exposes `use_psum_layout`.
- Noise discipline: nothing here proposes a judge check on a <1% expectation; the only check-shaped
  proposal is §4.1, which should be answered in a lab first and needs KB approval under the
  do-not-retry rule.
