# G3 review: `cand_keell_pf.py`

**Verdict: CLEAN — OK for an `okc check`.**

Reviewed 2026-11-02 11:54 UTC (clock read with `date -u`). Target md5 verified at the start and again before writing: **`0832d9c1954913b35935199895019b46`**. The pinned inputs also matched: p `73499abe2ba0aa73ca60a7bf854e6001`, px `59510448ba066db12761b3f1b956f357`, original `50212b92f61b2bac53044c9ce22910ad`.

This was a source review plus independent CPU-only AST/generation/numerical checks and inspection of the existing compile-only receipt. No GPU code, `okc`, git, box, install, or child agent was used.

## Blockers

**None.** Sol's px blockers B1/B2/B3 are removed by eliminating every route to both custom-attention implementations, rather than merely disabling a selector. The R1 tanh-SiLU risk is also addressed without moving any BF16 boundary.

## Required checks

### 1. Attention is FA3-only and preserves the SGLang boundaries

- `kernel_fn` unconditionally calls `_attention_norm_gate` at `cand_keell_pf.py:844`. There is no shape/state alternative. `_attn_variant` returns `None` (`:742-744`), `_zh_ok` returns `False` (`:830-832`), all `ZH_FMHA` switches are false (`:826`), and neither helper is called by `kernel_fn`.
- Independent AST inspection found no `_run_attention`, `_attn_custom`, `_zh_attn`, `_zh_prepare`, `_choose_attention`, `_validate_attn`, or `_tune_attn` definition. The only attention call chain is `kernel_fn -> _attention_norm_gate -> _attention -> _fa3`. The old synchronizing `_attention_fallback` remains only as an uncalled definition; `prepare` and `_attention` both fail closed if FA3 is absent (`:395-396`, `:711-714`).
- The compiled `CPP`/`GLUE`/`_CUDA_SRC` strings contain no custom-attention launcher/kernel or ZH source. Main exports at `:1140-1143` are only QK preparation, MoE, and boundary operations. The supplied preflight receipt independently parsed here has 31 kernels, all in `okc_moe`; none is in `okc_attn`.
- The FA3 arguments at `:715-727` match `baseline.py:291-309`: paged cache and page table, final cache sequence lengths, query offsets, causal attention, full 2048-token sliding window or unrestricted full attention, softmax scale, optional K/V descales, and scheduler metadata. No shape, test, page-size, or nearby-shape branch can select custom attention.
- QKV output is BF16. Normalized Q/K are rounded to BF16 before RoPE (`cand_keell_pf.py:3186-3199`; Triton twin `:274-293`), RoPE output is BF16 before E4M3, and scaled K/V are BF16 before the FP8 stores (`:3234-3249`; Triton twin `:299-308`). This matches the QK-norm/RoPE/cache sequence at `baseline.py:275-290`.
- Completed FA3 output is explicitly BF16 before output norm/gate (`cand_keell_pf.py:733-739`), exactly the boundary at `baseline.py:310-313`. `_norm_gate_kernel` computes the per-head FP32 reduction from BF16 inputs and stores the gated result as BF16 (`cand_keell_pf.py:312-320`), followed by the BF16 O projection.

### 2. Direct SiLU is numerically sound and keeps gate/up/product boundaries

- `silu_fast` is now `x / (1.f + expf(-x))` (`cand_keell_pf.py:1498-1501`), the direct FP32 form of `x * sigmoid(x)`; the tanh approximation and its negative-tail cancellation are gone.
- Both gated epilogues round the completed, globally scaled gate and up values to BF16 before SiLU/multiplication (`:1718-1721` and `:2127-2129`). Their products are then stored as BF16. GEMM2 outputs remain BF16, and the pre-expert input and post-expert combined output boundaries are unchanged.
- An independent CPU check over all 65,280 finite BF16 inputs found no nonfinite FP32 direct-SiLU result. Against an FP64 direct-SiLU reference, maximum absolute pre-rounding error was `1.14e-6`; 17 inputs changed the final BF16-rounded value. This is ordinary FP32 evaluation rounding, not a lower-precision intermediate. It is a CPU sanity check, not validation of CUDA `--use_fast_math` or an end-to-end GPU result.

### 3. Retained non-attention code is rule- and portability-clean

- Effective `1+w` norm weights are BF16 (`g1p4`, `:1432-1439`, and the Triton kernels). Post-normalized branches are BF16 before residual addition, and post-FFN scaled input is BF16 before its RMS (`:3300-3303`, `:3311-3315`, `:3340-3343`; Triton twin `:329-337`). These match the baseline boundary calls at `baseline.py:317-318` and `:344-345`.
- There is exactly one repacked layout for each expert weight tensor, `w13r` and `w2r` (`cand_keell_pf.py:413-415`), used by every MoE launch mode. Repacking remains a lossless code/scale permutation. No alternate batch-specific expert layout was added.
- `rel_sync` emits the full `fence.proxy.async.shared::cta` with a compiler memory clobber (`:1463-1475`). Every weight-ring slot release retains fence-before-arrive ordering, including the early and final releases at `:1702`, `:1984-1997`, and `:2058-2096`. The pf device prefix is otherwise byte-identical to px except for SiLU.
- The O-projection norm remains after the conceptual all-reduce position, and the MoE combine/unpooler ordering is unchanged. There is no norm over TP partial sums before a collective and no zero-tail/N2b shortcut: tiny unpooling computes columns 0-1023, zero-pads the rest (`:599-606`), and the full vector then goes through the normal second boundary (`:917-928`).
- At `T <= 8`, the router uses the FP32 normalized stream tap and original FP32 router weight (`:867-887`), not the BF16 hi/lo pair. The effective pre-FFN weight has the same BF16 value SGLang precomputes. Above 8, the existing BF16 hi/lo FP32-output router remains. The branch is config-shape-only.
- No timed `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize()`, printing, harness access, input-derived cache, or input-value host branch was found on the live call graph. The `.tolist()` in the dead fallback and synchronization/timing in `prepare`/disabled self-tests are not timed-path operations.

### 4. px versus pf contains only the intended changes

- I reproduced p from the original in memory with all 31 assertion-guarded portability edits and matched p byte-for-byte. The complete p-to-px diff is the single `ZH_EXACT=False -> True` line. The pf generator reproduced the target byte-for-byte from px, with the reviewed md5.
- Common Python functions changed only in the expected set: `prepare`, `_attention`, `_attention_norm_gate`, `_attn_variant`, `_zh_ok`, `kernel_fn`, and `_build`. All other common functions have identical ASTs. The retained CUDA prefix is byte-identical except for the SiLU helper; both cuBLASLt source strings are identical; and `kernel_fn` from the O projection onward is identical.
- The large diff is removal of custom-attention selection, tuning, validation, source, host glue, and exports, plus the NP-PF header comments, explicit FA3 output BF16 boundary, and direct SiLU. No unrelated non-attention math change was found.

### 5. Prepare and total-time limits

The binding limits are **300 s prepare** (`TASK.md:27`) and **15 minutes for the whole run including compilation** (`TASK.md:110`). No source evidence indicates a likely exceedance:

- The supplied exact-path preflight built the retained main device TU successfully in **8.889 s**, with 31 kernels. Its nine WARN flags are exclusively `SETMAXREG disappeared with the kernel` for intentionally removed `okc_attn` kernels; no retained-kernel warning or device compile failure was reported. The 30.184 s receipt total also builds both px extensions and is not pf prepare time.
- pf removes the ZH extension/import-time build and all custom-attention prepare validation/tuning. It adds no build or prepare stage. Dense Lt tuning and weight repacking are unchanged.
- A complete cold prepare and a whole judge run have **not** been measured for this md5, so this is not a timing certification. It is a no-blocker judgment under the brief's high-likelihood standard, with the unknown retained below.

## Residual risks (6)

- The exact md5 has no full GPU numerical, FA3/Triton runtime, CUDA-graph capture/replay, freshness, or timing result. Device-only compilation does not cover host linking, the host-only Lt build, Triton compilation, or the `MOE_FAST_SCALE=0` build.
- Complete cold prepare and 15-minute whole-run consumption remain unknown. Related historical prepare measurements are not transferable proof for this file.
- The upstream README's fresh-OS-thread/default-stream mis-route report has no established root cause. Removing custom attention may remove the trigger, but that is unproven; a fresh-thread discriminator is still needed before serving qualification.
- The inherited fused MoE uses mbarriers, async proxies, and inter-CTA publication. The full fence is source-sound, but the required 2,000 queued graph replays per scored shape remain necessary before a submit; they are not a pre-check gate.
- The general slow-scale decoder is not established exact for arbitrary signed/zero/subnormal scales. The supplied judge generator uses positive normal scales (`nvfp4.py:109-123`), so this is not a current correctness blocker.
- Speed and nearby-shape behavior are unmeasured. Lt pins apply only to token counts 753/3012/16384; other counts use `torch.mm`, and FA3-only attention changes the performance profile even though it closes the precision issues.
