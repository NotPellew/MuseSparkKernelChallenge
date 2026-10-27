# Porting the `muse_moe_w4a16` kernel into SGLang (serving track)

Status: plan, 2026-10-27. Nothing here has run on an H200 yet; the commands that
will run it are in `tools/tiny_muse/H200_COMMANDS.md`, the single-H200 VM.

## 0. What this is

The judge already launches with `--moe-runner-backend marlin` (`serving/RULES.md`).
On H200 that is the only stock path for packed NVFP4 experts, and it is a
**W4A16** kernel: NVFP4 weights, BF16 activations, `_marlin_expert_outputs` →
`moe_wna16_marlin_gemm` → a separate Triton finalize that folds the post-expert
norm into the top-8 weighted sum. `problems/moe_w4a16` is exactly that workload at
exactly the serving shape: one EP8 rank = 32 local experts of 256, K = 4096,
N = 4096, top-8, and T = 128 tokens per rank on the c=16 verify step.

So this port is not an analogy — it is the same GEMM chain with the same
activation dtype, and it also removes the two ops stock runs around the GEMMs
(`moe_align_block_size` + the finalize kernel).

The integration is the deliverable; the kernel body is whichever candidate is
best at port time. Today that is `cand_r19_fc.py` (board 1.930×, L13 in-place
layout); `r20/cand_r20_fc.py` (1.9754×, pending) does not port as-is (§4). The
board's leader is at 2.62× (team `Abarbir12`), so expect the body to be swapped
before Nov 5 — §2 lists what a candidate must satisfy to be portable.

## 1. What it is worth (measured on the board, per EP8 rank)

`problems/moe_w4a16/profiles/cand_r19_fc.9578a411f18646a5.txt` — the six scored
shapes, CUDA-graph replay, H200. Serving runs both families: `verify` is the
DFlash step (T = 8 × c), `decode` is a single-token step (T = c).

| T | shape | Marlin | r19_fc | ratio | saved × 62 layers |
|---|---|---|---|---|---|
| 1 | decode c=1 | 76.9 µs | 33.0 µs | 2.33× | 2.7 ms |
| 8 | verify c=1 | 143.9 µs | 76.1 µs | 1.89× | 4.2 ms |
| 16 | decode c=16 | 188.8 µs | 106.4 µs | 1.77× | 5.1 ms |
| 32 | decode c=32 | 207.1 µs | 136.2 µs | 1.52× | 4.4 ms |
| 128 | verify c=16 (check rung) | 475.6 µs | 227.3 µs | 2.09× | 15.4 ms |
| 256 | verify c=32 | 625.2 µs | 300.1 µs | 2.08× | 20.2 ms |

62 layers × one MoE per layer per step. Step latencies at stock are 19 / 33 / 87 /
119 ms (`RECON §1.2`), and the step also contains FA3 attention, the two expert
projections, the router and the drafter, so the end-to-end fraction is smaller —
the first `okc serve check` measures it. The weakest shape is decode at c=32
(1.52×), where Marlin is already efficient; the verify shapes, which dominate a
step when speculative decoding is on, are 1.9–2.1×.

## 2. The contract a candidate must satisfy to be portable

The board harness gives a candidate a free hand (`prepare` may allocate, compile,
tune, keep copies). Serving does not. A candidate is portable iff:

1. **`prepare(weights) -> state` and `kernel_fn(data, state)` keep their meaning**,
   with `state` holding everything device-side and `data` = `{hidden_states,
   topk_ids, topk_weights, config}` (`cand_r19_fc.py:3654`; an earlier
   definition at `:2658` is shadowed).
2. **The weight layout is a pure permutation of the checkpoint bytes.** No second
   copy: per rank the 62 layers hold 52.3 GiB of experts (864 MiB/layer); H200 is
   141 GiB and the rest is KV, activations and the 6.2 GiB embed/head. A second
   full copy is +52 GiB for a ~2–3 % kernel win. (`r20`'s `wsk` engine needs one —
   §4.)
3. **BF16 activations in, BF16 out**, ids `int32 [T, 8]` (global expert ids),
   weights `fp32 [T, 8]`. That is what `_marlin_expert_outputs` already hands it.
4. **Folds the post-expert norm internally** exactly as the finalize does
   (`rms_norm(w*x)` with `eps=1e-8`, weight-first), because the fused finalize is
   where stock spends a second kernel and a slot-expert-id mask.
5. **EP-aware but contiguous**: ids are global, the layer owns
   `[local_expert_offset, +32)`. The board's `_synth` already models this
   (256-way routing with experts 0–31 busiest); the kernels take `lstart/lcount`.
6. **CUDA-graph safe**: no host sync, no data-dependent grid, allocations through
   torch's caching allocator (SGLang captures with one shared pool —
   `model_executor/runner_utils/pool.py:114`).
7. **No new Python deps.** Only torch + the image's `nvcc` (`load_inline`); the
   SGLang `sgl_kernel`/`flashinfer` wheel APIs are *not* used by the port.
8. **Patch-shaped**: the whole diff ≤ 720 KB, no added line > 400 chars
   (`r19_fc.py` is 171.7 KB with max line 220, so it fits with ~4× headroom;
   `r20_fc.py` is 246 KB and still fits).

## 3. Where it plugs in — 3 sites, ~40 changed lines + 1 new file

### 3.1 Load time — `layers/quantization/muse_spark_nvfp4_moe.py:128`

`_process_weights_for_marlin` is the hook: it is called once per layer, after the
expert tensors are on the device, and it already owns the "alias native names,
then free them" dance.

```python
def _process_weights_for_marlin(self, layer):
    for alias, native in self._MARLIN_PARAM_ALIASES:
        setattr(layer, alias, getattr(layer, native))
    fast = fast_moe.prepare_layer(layer)          # None => not portable
    if fast is not None:
        layer._fast_moe = fast
        self._drop_all_params(layer)              # aliases AND natives: fast owns the data
        return None
    result = super().process_weights_after_loading(layer)   # stock Marlin
    self._drop_alias_params(layer)
    return result
```

* `prepare_layer` must run **instead of** the Marlin repack, not after it:
  `super()` allocates a second 864 MiB/layer and would double the load time.
* Because it runs *before* `super()`, `layer.w13_weight_scale_2` is still the
  native `gate_up_proj_weight_scale_2`, **shape `[E, 2]`** (gate, up). Stock's
  base method collapses it to `[:, 0]` for Marlin; `prepare_layer` must do the
  same and pass `[E]` to the candidate (its `Weights.w13_gs` is `float32 [E]`).
  Using the up column instead is not equivalent — it would rescale the gate
  *before* SiLU, which the post-norm cannot undo (see §5).
* No `deinterleave_w13`: the base method would de-interleave an interleaved
  `[g0, u0, g1, u1, …]` checkpoint on the row dim before repacking, but only
  the Inkling layers set `inference_moe_w13_interleaved`, and Muse Spark
  rejects the flag outright (`models/muse_spark.py:1329`). The expert rows are
  therefore the block layout the kernel assumes — gate `[0, I)`, up `[I, 2I)` —
  and the port must not de-interleave on its own.
* It returns `None` (⇒ stock path) on any check failure: `group_size != 16`,
  `is_gated` false, `expert_tp`, shapes ≠ (32, 8192, 2048)/(32, 4096, 2048),
  `hidden % 64`, `intermediate % 64`, non-BF16 params.
* `layer.workspace` (set by Marlin's prepare, unused by our forward) stays absent;
  nothing outside `_marlin_expert_outputs` reads it.
* The repack is 32 experts of L13 permutation per layer — same op the board runs
  in `prepare`, ~seconds per layer on the device, and it is amortized over the
  load.

### 3.2 Forward — `layers/muse_spark_fp4_moe.py:576`, `_forward_marlin`

```python
def _forward_marlin(self, hidden_states, topk_scores, topk_ids,
                    post_expert_norm, pre_expert_norm=None):
    fast = getattr(self, "_fast_moe", None)
    if fast is not None:
        if pre_expert_norm is not None:
            hidden_states = pre_expert_norm(hidden_states)
        return fast.forward(hidden_states, topk_ids, topk_scores, post_expert_norm)
    ... unchanged stock body ...
```

**There is no runtime fallback, by construction.** Once `prepare_layer` commits,
the checkpoint-layout tensors are dropped (§3.1), so a Marlin body could not run
even if the fast path declined at forward time. The choice is therefore made
once, per layer, at load; `forward` binds the post-norm on its first call and
caches it. Guards split by where they can be evaluated:

| guard | where |
|---|---|
| `group_size == 16`, `is_gated`, `not expert_tp`, shapes (32, 8192, 2048)/(32, 4096, 2048), `hidden % 64`, `intermediate % 64`, BF16 params | `prepare_layer` — a failure here returns `None` and the layer keeps stock Marlin |
| `self._expert_map` is `None` or exactly `arange` over `[offset, offset+32)` | `prepare_layer` (needs `local_expert_offset`, all static at load) |
| `hidden_states.dtype == torch.bfloat16`, `shape[1] == 4096` | `forward`, first call: assert, because the model is BF16 by construction and a mismatch means the port's own assumptions are wrong |
| `topk_ids.shape[1] == 8`, `shape[0] >= 1` | `forward`: top-8 is the model; T >= 1 always. Chunking above 1024 is inside `kernel_fn` |
| `isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale)` and `eps == 1e-8` | `forward`, first call (the module only appears there): assert, same reason |

An assertion here is a load-time decision made too confidently, not a per-batch
choice: dying on the first batch beats a layer that silently mixes two weight
layouts. The tiny-model step (P5) is what exercises all of it end to end.

**Post-norm weight**: pass the *raw* parameter `post_expert_norm.weight` (the
zero-centred stored weight); the kernel forms `1 + w` in FP32. Stock passes
`_post_expert_norm_weight`, i.e. `bf16(w + 1.0)`. Difference: ≤ 1 bf16 rounding on
that factor, in the more accurate direction; §5 covers why that is acceptable.
The module only appears at forward, so `prepare_layer` seeds `state["norm_w"]`
with zeros (gain 1) for its self-test and `forward` overwrites it on the first
call — before any CUDA graph is captured.

### 3.3 New file — `layers/moe/muse_spark_fast_moe.py` (~170 KB)

* the candidate's `CUDA_SRC` + `PYBIND`, verbatim except the lab probes
  (`MOE_TIM`, `PR` variants) and the `_sgl_prepare` fallback;
* `_build_ext()` unchanged (it already keys the module name on
  `sha1(src + arch)`, sets `TORCH_CUDA_ARCH_LIST` = the device's arch, caches in
  `$TMPDIR`; on the node this is sm90);
* `prepare_layer(layer)` → the board's `prepare(weights)` with
  `w13 = layer.w13_weight`, `w2 = layer.w2_weight`, `w13_sf = layer.w13_weight_scale`,
  `w2_sf = layer.w2_weight_scale`, `w13_gs = layer.w13_weight_scale_2[:, 0]`
  (the pre-collapse `[E,2]` alias — see §3.1), `w2_gs = layer.w2_weight_scale_2`,
  `post_norm_w = torch.zeros(4096, float32)` — a unit-gain stand-in, because
  `prepare` dereferences it at once; the real raw norm weight is bound into
  `state["norm_w"]` on the first `forward` (the kernel forms `1 + w`, so zeros
  are gain 1 and the self-test stays valid);
* **Free the checkpoint layout.** The hook runs before stock would have rebound
  the parameters, so storing only the repacked state is not enough: the originals
  stay alive through `layer.w13_weight`/`w2_weight` *and* through `prepare`'s
  `state["weights"]`, which holds the packed inputs for its torch fallback. That
  is +864 MiB/layer = **+52.3 GiB/GPU** on top of the repacked 52.3 GiB, which
  does not fit with KV. So after `prepare_layer` succeeds: drop all twelve names
  (six aliases + six natives — stock's `copy_or_rebind_param` rebinds instead),
  and clear `state["weights"]`. The port's forward then calls the parameterized
  `kernel_fn` (so the 1024-token chunking above T=1024 stays the candidate's);
  because `kernel_fn`'s guard-failure branch would reach for that dict, `forward`
  asserts the same guards on its first call, making the branch unreachable. A
  refresh that changes those guards fails loudly on the first batch instead of
  silently entering a torch path that no longer has weights.
  Mechanically that is `_drop_alias_params`'s loop run over *both* names of each
  `_MARLIN_PARAM_ALIASES` pair (and it must leave `_fast_moe` alone).
* `forward(x, ids, w)` → the parameterized `kernel_fn` with
  `config = {bs: T, d_hidden: 4096,
  d_expert: 4096, n_experts: 256, local_start: layer.local_expert_offset,
  local_count: 32, top_k: 8, sharding: "ep8"}`. The candidate's `kernel_fn`
  guard hardcodes `lstart == LOCAL0 == 0`; the port parameterizes that check
  (the kernels themselves already take `lstart/lcount`, `build_routing` masks
  with `(unsigned)(id - lstart) < lcount`);
* `SGLANG_MUSE_SPARK_FAST_MOE=0` (registered in `srt/environ.py`) forces the
  stock path — needed for the first on-node A/B and as an escape hatch;
* the startup self-test is the candidate's own: synthetic routings at
  T = 1/5/8/16/40/128/257 against its FP32 reference, then the per-bucket
  table entries, each also captured and replayed in a CUDA graph. Failures
  degrade in the order the board file already implements — a bucket whose DF
  choice fails moves to `table_board` (DF off), then to the 3-kernel default —
  and if the extension or the graph replay check fails at all, the layer keeps
  Marlin. Never raise at startup: a run that loads slowly beats a run that dies —
  and never block either: the T>1024 one-pass engine is left out of the first
  port (chunking covers prefill) and any startup graph capture runs under a
  wall-clock watchdog (§10.5).
* disable the one-pass engine explicitly, not hopefully: set `KW_TABLE = {}`
  (and `MKW_ALWAYS_BUILD = False`) before `prepare`, so `_mkw_prepare` logs
  `[mkw] off` and returns without building its second extension. On sm_120 that
  engine is what stalls at load (`PREP_STATUS.md` §3), and skipping it also
  removes one `nvcc` build from the startup budget.

## 4. Why not r20's `wsk` engine (and what *is* portable from it)

`r20` interleaves codes and scales into a **second** 2304-byte-per-super-step
copy (`_wsk_repack`, `WS_TABLE`) and its engine reads that copy in one stream.
The speed is real (1.975× board, and 2.19×/2.32× at T = 128/256 vs r19's
2.09×/2.08×) but the copy is +52 GiB per GPU at 62 layers. Two ways forward, both
after the first port lands:

* port the *algebra* (the wsk engine's k-loop/`mma` schedule) onto r19's L13
  in-place layout, so the copy is never materialized, or
* pay for a copy only where it is cheap: a per-layer copy is 864 MiB, so a
  `--moe-runner-backend`-time switch could keep a copy for *some* layers only —
  but every layer runs every step, so this buys nothing.

r20's tuning data, its bucket table and its fused finalize are portable now;
its memory layout is not.

## 5. Numerics, and what the check actually gates

`okc`'s serving check reports, per rung: `agreement`, `first_agreement_min`,
`later_agreement`, `decode_kl_mean`, `prefill_kl_mean`, `ttft`, `tok/s`
(strings in the `okc` binary). Per `RECON §1.3` the bar is *self-calibrated*:
outputs must agree with stock as well as stock agrees with itself, so if stock is
bit-reproducible the threshold is effectively exact tokens. The check's
`agreement_min` field is where that number lands; the first check exists to read
it. It is the existential risk of this port, not the kernel speed.

Divergence sources, in order of size:

1. **Accumulation order.** Our mma chain vs stock's Marlin `m16n8k64` loop.
   Reference points: the fused post-expert-norm op alone is 1.6e-3 relative to
   FP32 at serving shapes (`local_probe.py`), and < 1e-2 against its own FP32
   reference is the candidate's gate (the number `local_moe_probe.py` reports).
2. **The norm gain rounding** (`1.0f + bf16(w)` vs `bf16(w + 1.0)`), ≤ 1 ulp.
3. **w1/w3 global scales.** The kernel takes one global scale per expert, just
   like Marlin. Stock collapses `w13_weight_scale_2` to its gate column, so the
   up half is dequantized with the gate scale and every expert output carries a
   constant gain `r = w3_sc2 / w1_sc2`, which the post-expert RMSNorm removes
   exactly (`muse_spark_fp4_moe.py:585-594`). The port uses the same column and
   therefore the same gain: this is not a new divergence, and it is why the
   column choice matters — the up column would scale the gate *before* SiLU,
   producing an error the norm cannot cancel. The tiny model has gate = up
   (`[E, 2]`, both columns one), so this axis needs the real checkpoint to be
   exercised; the check's `decode_kl_mean` is where it would show.

First check should report `agreement ≈ 1`, `decode_kl` small; if not, the port
falls back per-layer (`SGLANG_MUSE_SPARK_FAST_MOE=0`) until the cause is found.
Model rules that stay intact: 8 routed experts, 2048-token window, every norm,
BF16 activations, FP8 KV.

## 6. Memory and graphs

* Weights: 52.3 GiB/GPU packed. The repack replaces them: it allocates
  864 MiB/layer and the checkpoint-layout tensors must be dropped in the same
  step (§3.1), otherwise both copies coexist — 107 GiB/GPU, too much for KV. In
  stock this is `copy_or_rebind_param`; the hook has to do it explicitly.
* Per-call scratch: the port chunks at 1024, so its own working set is
  `1024·8·4096·2 B` = 64 MiB (inter) + 8 MiB (out) per layer. Marlin does the
  whole batch at once: `cache13` = `T·8·2I·2 B` = 2 GiB at T = 16384. Graphs share
  one process-wide pool, so the relevant number is the largest captured graph's
  peak, not a sum over 62 layers or over graph sizes.
* CUDA graphs: every shape the scheduler replays is a graph — decode `T = 1..32`
  and target-verify `T = 8..256` (bucket table covers 1/4/8/16/32/128/256/512/1024,
  the `kw` table 256…2048). `prepare` already captures and replays its own
  kernels; the port's `forward` allocates like the board version, which is what
  the graph pool expects.
* Prefill: `--chunked-prefill-size 16384` → `kernel_fn` chunks at 1024, 16
  launches, each with ~1/8 of slots live (the EP8 shape the table was tuned on).

## 7. Validation ladder (no 8×H200 rental)

| rung | what | status |
|---|---|---|
| **P0 local sm_120** | Triton glue at serving shapes, `local_probe.py` | done: rel 1.6e-3 at T = 8…256 |
| **P1 local sm_120** | the candidate's kernels at T = 8/32/128/256 vs its FP32 reference, graph-timed (`local_moe_probe.py`) | **PASS, both tables**: DF off 3.5–3.9e-04 / 450-2604 µs; DF on (with `_validate_table`) 3.6–4.0e-04 / 448-4651 µs. Only `_mkw_prepare` (T>1024 one-pass) stalls at load on this GPU — see `PREP_STATUS.md` §3 |
| **P2 1×H200 VM, judge image** | tiny model loads and serves with the judge's flags at TP1/EP1 (`H200_COMMANDS.md` steps 1–2) | commands written, VM stopped |
| **P3 1×H200 VM** | candidate vs Marlin, paired + cold L2, at T = 8/32/128/256 (`h200_battery.py --sections paired`) | command written; this is where compile time and the real ratio come from |
| **P4 EP8 masking** | ids in `[32, 64)`, `lstart=32`, same fp32 path with `local_start=32` | **PASS locally** (`--ep-offset 32`): rel 3.28e-04 / 3.77e-04 at T = 8/128; `_EXT.gemm` and `combine` both mask with `id - lstart`. On the node only the 8-rank id map is left |
| **P5 1×H200 VM** | the patched checkout on the tiny model: same 220-token turns, the patch's `[fast-moe]` log line, `SGLANG_MUSE_SPARK_FAST_MOE=0` A/B | command written |
| **P6 node, from Nov 5** | `okc serve check` at c=16 (T=128), 3/day, unscored | Yannic runs these; the first two are also the only full-model measurement |

P4 in more detail: the local check repacks the second shard at a global offset
(`prepare` on experts 0–31, then `_repack(…, 32, 32)`), feeds 256-way ids and
compares `_fused(…, lstart=32, lcount=32)` with the file's FP32 path configured
`local_start=32`. That exercises both masking sites (`_EXT.gemm` and `combine`)
and is what the port needs when it swaps `LOCAL0` for
`layer.local_expert_offset`. The node-side remainder is only the rank-to-offset
map: `expert_map[g] = g - 32·r`, `-1` otherwise.

## 8. Startup budget (the one number that can sink the run)

The judge gives a scored run up to 90 min; the check rung is much shorter. Inside
that: the 816B weight load (52 GiB of reads per GPU) + **our build**.

* Compile is `nvcc` over ~90 KB of generated CUDA, one arch: measured **30.1 s
  cold / 0.0 s cached** on the local box (sm_120, 25 variants; earlier ninja log
  said 32 s). That is `_build_ext` only — the port does not build the second
  `mkw` extension (see §10.5). One extension per process, and torch's
  build-directory lock makes the 8 ranks build once and reuse.
* `prepare_layer` runs 62 times (one per layer, per rank). Measured on sm_120:
  **2.6 s per 32-expert shard**, and that is the *whole* `prepare` — L13 repack
  plus the candidate's self-test (7 routings and every bucket above 256),
  `worst rel err 3.88e-04`, `sf_fast=True`. So ~2.7 min of the load if every
  layer pays it. The self-test is shape-only and global, so the cheap fix if
  that is too much is one global pass on layer 0 and reuse the table; the
  repack itself cannot be shared; see `PREP_STATUS.md` §3.
* If `nvcc` is missing or the build fails, every layer returns `None` from
  `prepare_layer` and the model serves exactly as stock. There is no partial
  state: the fallback is per layer but decided before any tensor is replaced.

## 9. Patch checklist

1. `python serving/tools/check_patch.py patch.diff` — path scope, deny list,
   extensions, no renames/binary/mode changes, ≤ 400-char added lines, ≤ 720 KB,
   forbidden tokens (harness calls, model-loading hooks). Measured on the real
   payload: 175,695 B, longest line 220, **CLEAN**.
2. `grep -n '.\{401\}'` on the added side of the diff (the checker does this).
3. The new file must not import `problems/`, `dev/` or anything outside
   `python/sglang/` (the node has only the patched checkout).
4. Default behaviour without the env var: fast path **on**, Marlin fallback —
   the same default the board candidate has (`mode="fused"` else `"sgl"`).
5. Keep `--moe-runner-backend marlin` semantics: the port only changes what that
   flag does, not which flags the judge passes.

## 10. Open questions the first three checks answer

1. Compile + repack time inside the window (§8).
2. `agreement` / `decode_kl` at c=16 with our roundings (§5).
3. End-to-end: is the MoE still 30–50 % of the step at stock interactivity, or do
   attention and the drafter dominate after the port? The profile is a per-layer
   number; the check is the step.
4. Do real checkpoint scale bytes all pass the fast-scale test
   (`sf_fast`: every byte 0 or a positive normal E4M3)? Random synthetic scales
   do; modelopt's are non-negative but may contain `0x80` (−0).
5. **Can `prepare` hang, rather than raise?** *Yes — measured.* On sm_120 the
   candidate's default table stalls inside `_mkw_prepare` (the T>1024 one-pass
   engine): `prepare`'s eager self-test and the per-bucket `_validate_table`
   graph capture/replay both print/pass with `--skip mkw`, and only the engine
   build never returns (host asleep, GPU ~2 %, no output). A hang is the one
   failure a `try/except` cannot catch, and it happens at load. So: (a) the port
   ships **without** `_mkw_prepare` at first — set `KW_TABLE = {}` so it returns
   instead of building; above 1024 tokens `kernel_fn` chunks into 1024-token
   pieces, which only prefill pays for; (b) any
   graph capture done at startup gets a wall-clock watchdog that abandons the
   layer to Marlin instead of blocking forever. H200 may well not reproduce the
   engine stall, but the failure mode is unbounded and the guard is cheap.
