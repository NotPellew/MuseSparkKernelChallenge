# Serving-track prep — status, 2026-10-27

> **2026-10-30 update:** the c1b port is built (`sglang/.../layers/moe/muse_spark_fast_moe.py`, patch CLEAN) and the single-H200 drafter-on rehearsal is staged as `#HOLD` box jobs: see `rehearsal_2026-10-30/README.md` and `PORT_PLAN_moe.md` (UPDATE section).

Scope of this pass: the three artefacts the port needs before Nov 5, plus the
validation that can actually run today.

| # | deliverable | state |
|---|---|---|
| 1 | `tools/check_patch.py` — patch-rule checker | **done**, `--selftest` 13/13 PASS, accepts a synthetic diff of the planned port shape |
| 2 | `tools/tiny_muse/` — 2-layer Muse Spark at the real per-layer shapes | **done and verified** (`verify_tiny: PASS`, 51 tensors, 3.00 GiB); loads only on the H200 VM (SGLang does not run on sm_120) |
| 3 | `PORT_PLAN_moe.md` — MoE port plan | **done**; 3 integration sites, 1 new file, EP8 contract, graphs, fallbacks, validation ladder |
| — | `RECON_2026-10-27.md` §5 | amended: local end-to-end removed, **8×H200 rental dropped**, single-H200 VM plan |

## 1. `check_patch.py`

```
$ .venv/bin/python serving/tools/check_patch.py --selftest
selftest: PASS                     (13 cases: clean, outside sglang/, model_loader/,
                                    bad extension, rename, mode change, binary, >400-char
                                    added line, forbidden token, not-a-diff, 720 KB,
                                    400 vs 401 char boundary)
$ .venv/bin/python serving/tools/check_patch.py /tmp/opencode/port_shape.diff
result   CLEAN                     (new file under python/sglang/srt/layers/moe/ +
                                    edit of _forward_marlin)
$ .venv/bin/python serving/tools/check_patch.py /tmp/opencode/port_payload.diff
result   CLEAN                     (the real payload: cand_r19_fc.py verbatim as
                                    layers/moe/muse_spark_fast_moe.py — 175,695 B,
                                    +3693 lines, longest added line 220, 23.8% of budget)
```

Scope is the patch rules as published: `python/sglang/` only, not
`python/sglang/srt/model_loader/`; extensions `.py .cu .cuh .h .hpp .c .cc .cpp .json`;
no renames, mode changes or binary hunks; no added line > 400 chars; ≤ 737280 B;
plus an extra token scan (assembled by concatenation, so the checker itself never
contains the strings), including the words `RECON §1.4` lists.

## 2. `tools/tiny_muse/`

| file | lines | what |
|---|---|---|
| `make_tiny.py` | 321 | builds `/home/yannic/tiny-muse` (configs + 3.00 GiB `model.safetensors`, 6 s) |
| `st_io.py` | 136 | safetensors writer/reader (no `safetensors` here) |
| `verify_tiny.py` | 229 | re-derives the loader's expected names/shapes/dtypes and fails on any mismatch |
| `launch_tiny.sh` | 54 | judge flags at TP1/EP1, `--skip-tokenizer-init`, `--moe-runner-backend marlin` |
| `client.py` | 150 | multi-turn 220-token requests over `/generate` with `input_ids` |
| `local_probe.py` | 152 | what runs on this GPU (deps, backend rule, Triton ops at serving shapes) |
| `local_moe_probe.py` | 198 | runs `problems/moe_w4a16/cand_r19_fc.py` here at T = 8/32/128/256; `--board` (DF off), `--skip validate,mkw`, `--ep-offset N` |
| `H200_COMMANDS.md` | 91 | the exact `h200/remote_dev.sh` commands (not run: VM stopped) |
| `PROVENANCE.md` | 106 | every config value with its source and sha256 (`ref/`) |
| `README.md` | 82 | the model, the deviations, what runs where |

The checkpoint keeps every per-layer shape the kernels see (hidden 8192,
moe_hidden/moe_intermediate 4096, 128/16 heads × 64, top-8, 32 local experts = one EP8
shard, sliding 2048, qk_scale, softcap) and differs only in: 2 layers instead of 62,
`vocab_size` 8192 (embed + head would be 6.6 GB of a 16 GB card), context 32768, and
both layers' experts NVFP4 (the real layers 0/61 keep BF16 experts, 5.4 GB each).
It is a **text-only** checkpoint (`muse_spark_text` / `MuseSpark1xForCausalLM`), so the
omni wrapper and the vision/audio towers are not exercised — they do no per-token work
in the judge's text-only path.

Verified against the loader rules without importing sglang: tensor count, every
shape/dtype, `scale.shape[-1] == weight.shape[-1] * 2 // 16`, attention interleave,
`hidden % 64` / `moe_intermediate % 64` (the Marlin asserts), `top_k ≤ local experts`,
quant config fields. Two things it cannot verify and the VM must: that
`MuseSpark1xForCausalLM` accepts the file (no `ValueError: Checkpoint weight … is
outside the Muse Spark text model`), and that the random-but-well-formed weights
produce finite logits.

## 3. What runs locally — measured today

`OKC_MEM=10G dev/gpurun serving/.venv-local/bin/python serving/tools/tiny_muse/local_probe.py`

```
device    RTX 5070 Ti, sm 12.0, 70 SMs, 15.5 GiB
torch     2.11.0+cu128   triton 3.6.0
sgl_kernel MISSING   flashinfer MISSING   flash_attn MISSING   transformers MISSING
auto MoE backend on sm_120 -> flashinfer_trtllm (SM100+ only)
=> --moe-runner-backend marlin is the only sane local choice; SGLang itself cannot run here
fused_post_expert_norm_weighted_sum  import ok
  T=   8  torch (<32 tokens)  rel 1.64e-03  ok
  T=  32  triton              rel 1.65e-03  ok
  T= 128  triton              rel 1.66e-03  ok
  T= 256  triton              rel 1.66e-03  ok
```

So the pure-Triton glue SGLang will run around the experts is exercised here at the
serving shapes and is accurate to 1.6e-3. `fused_norm_residual` and the routing op
need `orjson` (an SGLang-internal import), so they are VM-only.

Our own MoE kernel reaches Hopper through wgmma and emulates it with `mma.sync` off
Hopper, so it is *meant* to run here. The first two local attempts (19:58 and 20:25,
the second with `--board`) **hung before the `[build]` line**: the process sat in
`hrtimer_nanosleep` at 0.3 % CPU with the GPU idle. Cause, found by reading torch 2.11:
`load_inline` serialises builds with a `lock` file in the build directory, and
`FileBaton.wait()` only re-checks that the file *exists* — it has no dead-pid check. A
build killed mid-way (my own first attempt, terminated at 17:03) leaves `lock` behind,
so every later run blocks forever on a `.so` that is already complete. Verified:
`/tmp/moe_w4a16_3094c6d7a547/` had the finished `moe_w4a16_3094c6d7a547.so` *and* a
stale `lock`, and `fuser` showed no holder. `rm -f /tmp/moe_w4a16_*/lock` clears it.

After clearing the stale locks, the next run got past the build and **failed fast in
`prepare`'s fused path** with a shape error. Cause: the probe's synthetic weights
passed `w13_gs` as `[E, 2]` — the *pre-collapse* serving shape — while the candidate's
`Weights` contract is `float32 [E]`, one global scale per expert (the scored harness
and the post-Marlin-collapse layer both give `[E]`). `prepare` caught it, fell back to
its torch path, and returned `mode=torch` in 31.1 s. That is a probe bug, not a kernel
bug, and it produced a contract note worth keeping (`PORT_PLAN_moe.md` §3.1, §5):
`MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin` runs *before* the base
class collapses `gate_up_proj_weight_scale_2 [E, 2]` to the gate column, so the port's
`prepare_layer` must do that collapse itself and must use column 0.

With `[E]` a run of the same probe reports (values move by ±0.1 s and ±1e-4 between
runs):

```
[build] 0.0s arch=sm_120 variants=25          (30.1 s cold; .so cached)
[prepare] fused combine disabled: RuntimeError: compiled out
[prepare] fused path ok, self-test worst rel err 3.8e-04, sf_fast=True, 2.5s
prepare 2.5s  mode=fused
```

So the load-time cost is **~2.5 s per 32-expert shard** of repack + the candidate's own
self-test (7 routings + every bucket above 256), on sm_120, after a cached build; the
cold build here was 30.1 s. On the node the build is sm90 and the self-test is the same
code, so `PORT_PLAN_moe.md` §8 projects ~30 s + 2.5 s per layer-group at load.

The four serving shapes, with the file's DF-off table (`--board`, which also leaves
out the one-pass engine) and the per-bucket graph check skipped (`--skip validate`),
run to completion:

```
  T=   8  rel 3.51e-04  graph   450.1 us  ok
  T=  32  rel 3.81e-04  graph   626.5 us  ok
  T= 128  rel 3.82e-04  graph  1589.2 us  ok
  T= 256  rel 3.90e-04  graph  2604.4 us  ok
local_moe_probe: PASS
```

Against the candidate's own FP32 path, i.e. the same gate `prepare` uses (< 1e-2); the
graph times are 6–9× the H200 board numbers, about what 0.67 TB/s of HBM versus H200's
4.8 TB/s predicts, so read them as "it runs", not as a performance forecast. Note this
is the DF-off table: it is the file's own fallback, not the tuned path the score came
from.

**The hang is `_mkw_prepare`, not the DF table or its graph validation.** The default
table with only the T>1024 engine stubbed (`--skip mkw`) reaches `prepare 2.6s
mode=fused` and passes every shape *with* `_validate_table` active:

```
  T=   8  rel 3.99e-04  graph   447.9 us  ok
  T=  32  rel 3.89e-04  graph   564.6 us  ok
  T= 128  rel 3.78e-04  graph  1557.2 us  ok
  T= 256  rel 3.62e-04  graph  4650.7 us  ok
local_moe_probe: PASS
```

So on sm_120 the per-bucket graph capture/replay is fine (DF included), and the one-pass
engine for >1024 tokens is what stalls. T=256 with DF is 1.8× the DF-off time above
(4.65 vs 2.60 ms) while T≤128 is a wash — DF's win does not carry to this GPU, another
reason these timings are a smoke test. The port can drop `_mkw_prepare` entirely at
first: above 1024 tokens `kernel_fn` chunks, and prefill is the only place that pays.

**EP8 masking at the kernel level passes.** Repacking the second shard at a global
offset and feeding 256-way ids with `lstart=32` reproduces the FP32 path:

```
  ep shard [32, 64)  repacked
  T=   8  ep-offset rel 3.28e-04  graph   210.4 us  ok
  T= 128  ep-offset rel 3.77e-04  graph   787.7 us  ok
```

The times are about half the offset-0 ones because the candidate's `_synth` rotates the
*busiest* 32 experts to ids 0–31, so shard 32–63 sees ~1/8 of the routes — that is the
EP8 imbalance, not a speedup. What it proves is the part the EP1 tiny model cannot:
`_EXT.gemm` and `combine` both mask with `id - lstart`, so the port only has to pass
`layer.local_expert_offset` and stop hardcoding `LOCAL0`.

**Operational consequence for the VM**: `TORCH_EXTENSIONS_DIR=/okc_cache/torch_ext`
persists across containers, so a serve run killed during the build leaves the same
trap for the next one. `H200_COMMANDS.md` now starts every GPU step with
`rm -f /okc_cache/torch_ext/*/lock`.

`.venv-local` is a separate venv (a `.pth` to the repo `.venv` + `PYTHONPATH=serving/sglang/python`);
`.venv-judge` was not touched. It sits outside the `serving/sglang` checkout, so it can
never appear in a patch; `h200/remote_dev.sh` does not exclude it, so `sync` carries
13 MB of it. No weights were downloaded: only three small JSON files, kept byte-identical
in `tools/tiny_muse/ref/`.

## 4. Next three actions (in order)

1. Start the H200 VM and run `tools/tiny_muse/H200_COMMANDS.md` steps 1–2 (tiny model
   loads and serves at TP1/EP1), then 3 (ours vs Marlin, paired, T = 8/32/128/256) and
   5 (patched checkout). Step 4's EP check is now also covered locally at the kernel
   level (§3), so on the node it only needs the 8-rank id map, not eight GPUs.
2. Build the port itself from `PORT_PLAN_moe.md`: new file
   `srt/layers/moe/muse_spark_fast_moe.py`, the two hooks, the env flag, then
   `check_patch.py` on the real `git diff` (the payload already tests CLEAN).
3. From Nov 5, the three daily `okc serve check` runs at c=16 — the first two are
   also the only full-model measurement.

No `okc serve` command was run (no `check`, no `submit`, no `diff`); `problems/` and
`dev/` were only read; every GPU job went through `dev/gpurun` with `OKC_MEM ≤ 12G`.
