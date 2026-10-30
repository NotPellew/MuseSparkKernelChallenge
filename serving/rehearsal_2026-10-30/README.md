# Single-H200 serving rehearsal + c1b MoE port (2026-10-29/30)

**Revision 4 (2026-10-30 11:25Z), after window 3 (jobs 0687-0695; the det summary was valid: D4
STOCK-NONDETERMINISTIC/OK-RELATIVE, D5 PASS, D7 NOT-WORSE; both shard62 arms ended rc 1 on traces only):**
1. **Profiler: 0 trace files.** rehearse.py passed a repo-RELATIVE `output_dir` / `SGLANG_TORCH_PROFILER_DIR`
   (`h200/results/.../prof`) while starting the server with `cwd=/tmp`; the server wrote every trace (its log:
   "Profiling done. Traces are saved to: h200/results/...") under `/tmp/h200/...` inside the container. Fix: the arm
   directory is made absolute; the server's own "saved to" line is parsed and a mismatch fails the arm naming the
   directory. Test: a relative `--out` against the fake server (which, like SGLang, resolves the path against its
   cwd /tmp) reproduces the window-3 error with the revision-3 rehearse.py and passes with revision 4.
2. **Startup +127 s was the page cache, not the port** (MEASURED, server logs, s): shard read 308 (ours, first arm,
   cold) vs 12 (stock, second arm, warm); the port's prepare of all 62 layers ~16 s wall (sum of per-layer totals
   20.7 s incl. a 1.7 s cached build); prefill-graph capture 147 (ours) vs 364 (stock); draft load 8.5 vs 0.4 (cold);
   an unexplained 22 s (ours) vs ~0 s between the last graph capture and KV sizing (UNVERIFIED cause). DERIVED with a
   warm cache, ours would be healthy ~170 s BEFORE stock. Changes: `--prewarm` reads the model once before each arm
   (time and GB/s recorded, not hidden) so time-to-healthy compares arms; every SGLang startup phase is parsed into
   `startup_phases` and tabled by summarize.py; the port logs repack vs self-test time per layer; after a device's
   first layer passed the full sweep, a `wgs` layer self-tests at T=128 only (its routing provably touches all 32
   local experts, guarded in the self-test; T=8 ran the same build), `split` keeps T=8 + T=128.
   **Does the judge count startup?** Not as a score (RULES: throughput at stock's interactivity, TTFT <= 2x per
   request), but server start is inside the scored run's 90 min and the check's 35-min deadline (RECON:57,140).
   On the node the port adds ~16-21 s of prepare per rank plus ONE cold JIT of the WGS module (the patch may carry
   source files only, so no prebuilt extension; judge image: 90 s for 4 modules MEASURED, wgs needs 1).

**Revision 3 (2026-10-30 09:05Z), after the first box run (jobs 0669-0677, nothing measured end to end):**
1. 0671 (every "our tree" arm): the server died in the radix cache with `rust_tree_core.mem_cache is not bundled or
   cached, and Rust extension build mode is 'never'`. serving/sglang is a source-only checkout; the image builds
   SGLang's 4 Rust extensions into its installed package and sets `SGLANG_RUST_BUILD_MODE=never`. Fix:
   `make_overlay.py` builds the tree those arms run (`RH_TREE`): a copy of the image's installed `python/sglang`
   (bundled `.so` + `_version.py`), `patch_c1b.diff` applied with `git apply` (the real submission artifact), every
   other repo entry symlinked to the image's tree. It refuses unless every file equals our reviewed tree and the
   TreeCore bindings + the port import in a fresh interpreter; `rehearse.py` refuses a tree without the bundled
   TreeCore before launching. `test_overlay_image.sh` (judge image, local): TEST_OVERLAY OK, with controls (source
   tree reproduces 0671; the image's STOCK package without its `.so` fails too; a corrupt patch is refused).
2. 0673 (rh-det-image): every `/generate` returned 200; the 400 was `/flush_cache` between passes. The server log says
   `Cache not flushed because there are pending requests. #running-req: 16`: the client holds all 220 streamed tokens
   one scheduler iteration before the requests leave the running batch. Fix: `/flush_cache?timeout=120` (the route's
   own parameter: SchedulerFlushWrapper defers until idle), the response is checked, and every HTTP error now carries
   the server's response body. Found while reading the same run: the logprob accumulation kept 1 of 220 values
   (incremental streaming slices `output_token_logprobs` per chunk like `output_ids`); now accumulated per chunk,
   checked against the token ids, and a mismatch fails the turn. `image_api_check.py` (judge image, local, CPU):
   both request bodies pass the route's own contract gate and request classes, the image's SchedulerFlushWrapper
   reproduces the 0673 refusal at timeout 0 and defers-then-succeeds with a timeout: IMAGE_API OK.
3. **Nov 5 submission path**: the patch touches 4 .py files, not rust/, setup.py, the Rust loader or any env, and the
   failure needs (tree without the built `.so`) AND (build mode `never`) whether patched or not (control B). Applied to
   the image's installed tree (what the overlay reproduces) it imports cleanly (MEASURED). On a fresh checkout the
   documented `pip install -e sglang/python --no-deps` does NOT build the extensions (MEASURED: 5 s, 7.6 KB editable
   wheel, then the same ModuleNotFoundError), so stock itself could not start that way under `never`; with
   `SGLANG_RUST_BUILD_MODE=auto` a fresh tree cargo-builds the TreeCore at first load in 53 s and works (MEASURED,
   judge image, 6 CPUs). Whatever the judge does to start stock starts ours identically. NOT verified: the judge's
   actual install procedure (unknown); the first `okc serve check` shows it.
Box facts from that run (MEASURED, H200): rh-portcheck PORT_CHECK OK incl. all 5 fault cases; all 62 shard62 layers took
the fast path (layout wgs, first layer 2.4 s incl. a cached build, then ~0.3 s each, copies 0.8438 GiB/layer);
kernel graph replay ours (split builds) vs stock Marlin: T1 24 vs 88 us, T8 71 vs 160, T16 114 vs 225, T32 107 vs
166, T128 163 vs 407, T256 224 vs 594 (port-check timing harness, not a pre-registered rule).

**Revision 2 (2026-10-29 23:50Z), after Kimi's review (`dev/research/review_serving_port_kimi_2026-10-29.md`) and
KernelLab zzn / zzo / zzp:** the port's default layout is `wgs` (one weight copy; `split` is opt-in and not released);
the candidate arm is `ourswgs`; D1-D7 are now code in `summarize.py` (§4) with non-zero exits; `rehearse.py` writes
`result.json` once, after every check (`ok` true only at exit 0; an ours arm needs every layer fast in the expected
layout and zero fallbacks); a never-healthy server, a SIGTERM or the whole-arm deadline kill the server's process
group; a missing or unusable profile fails the arm; the port check's Marlin comparison and 5 fault-injection cases
gate; the extension build runs in a child process under a deadline. Tests: §2b.

Request: Yannic 2026-10-29 22:33 CET, via `dev/research/GROKBOT_answer_2026-10-29zzh_gap_audit.md` §4 B
(drafter-on rehearsal with the current MoE, per-kernel step split, determinism). Everything here was prepared on the
PC; nothing ran on the box. Labels: MEASURED (ran, numbers in `out/`), DERIVED (arithmetic on measured numbers),
ESTIMATE (judgement).

## 1. What was built

| piece | file | state |
|---|---|---|
| port module | `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py` | generated by `make_port.py` from c1b (md5 832a2eae, asserted) + `port_tail.py` |
| integration | `layers/quantization/muse_spark_nvfp4_moe.py` (load hook), `layers/muse_spark_fp4_moe.py` (forward branch + `fast_moe = None`), `srt/environ.py` (2 env vars) | patch `out/patch_c1b.diff`, `check_patch.py`: CLEAN |
| kernel-path check | `port_check.py` (local / `--with-sglang` / `--h200`) | local + judge-image runs MEASURED (`out/`) |
| judge-image build + SASS identity | `build_check.sh`, `warm_port.py`, `sass_compare.sh` | MEASURED: SASS_IDENTICAL 4/4 vs c1b's own builds |
| rehearsal model | `make_shard.py` -> `/okc_cache/rh/shard62` (62 layers, 69.4 GiB + 2.1 GiB drafter), `shard2` (determinism) | plan checked against the released configs/header; 2-layer build written and read locally |
| rehearsal driver | `rehearse.py` (one arm = one server), `jobs.sh` (box entry points) | box only |
| analysis | `analyze_trace.py` (step split), `summarize.py` (tables + rules) | `test_offline.py`: OFFLINE_TEST OK on synthetic data |

### The port, in one paragraph
`prepare_layer(layer)` runs **instead of** the Marlin repack in `_process_weights_for_marlin`. It checks every
precondition (SM90; group 16; gated, no expert TP; 32 x 4096 x 4096 x top-8; bf16; checkpoint-layout tensor
shapes/dtypes; finite positive global scales; one contiguous 32-expert block; every block-scale byte a positive
normal E4M3; the post-expert norm is the weight-first `MuseSpark1xRMSNormWithInputScale` with eps 1e-8 and a gain
that is exactly `1 + bf16(w')`), builds the extensions, repacks, and self-tests against an FP32 reference of the
stock math on the layer's own weights (full T sweep on the first layer, T = 8 / 128 on the rest). Any failure or
exception returns None and the layer runs the untouched stock Marlin path: the fallback is the stock code itself,
decided once per layer at load, never mixed. On success the six checkpoint-layout parameters are freed.

Gate/up scale handling for the real weights: the gate column of `gate_up_proj_weight_scale_2 [E, 2]` (modelopt's
Marlin collapse), **rounded to BF16** like `prepare_moe_nvfp4_layer_for_marlin` does (`global_scale.to(params_dtype)`),
w2's global scale likewise; so the port dequantizes with exactly stock's alphas. Norm: stock multiplies by
`bf16(weight + gain_center)`; the kernel forms `1 + w` in FP32, so the port hands it `w' = bf16(eff - 1)` and
requires `1 + w' == eff` exactly (it is, for bf16 eff in [0.5, 2]).

Layouts (`SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT`): **`wgs` (default since revision 2; every batch on the WGS build: 1 copy
= stock's 864 MiB/layer; the only layout that fits the real model and the Nov 5 configuration)**, `split` (opt-in;
c1b's own dispatch: TINY <= 4, TINY2 <= 8, MID <= 16 tokens on the skinny unit-order copy, WGS above: 2 copies =
1.69 GiB/layer, 2x stock, ~122 GiB on the 62-layer rehearsal model > the ~119 GiB static budget: not released),
`full` (all 5 c1b copies; debug). The port logs each layer's copy size (`copies X GiB`); summarize.py reports it.
The extension build runs first in a child process under `_BUILD_TIMEOUT_S` (1200 s, arbitrary): a compiler hang or a
stale torch build lock then means a logged fallback to stock, not a hung server. A hang INSIDE the in-process
self-test kernel is not bounded by the port (no safe way to cancel a CUDA kernel in-process); the rehearsal bounds it
with the startup timeout and fails loudly (`rehearse.py` rc 1, server group killed). c1b's packed (w[0..4])
and fat (w[8], w[9]) copies have no reader in these builds; they get 16-byte placeholders (proved: split == full
within the kernel's own noise, `out/port_check_local.log`).

## 2. Verified locally (MEASURED, 2026-10-29)

* `check_patch.py out/patch_c1b.diff`: **CLEAN**, 4 files, +4608 lines, 231.9 KB (31.5 % of 720 KB), longest added line 367.
* Judge image: the patched tree imports (`sglang.srt.layers.moe.muse_spark_fast_moe`, `models.muse_spark`, ...) and the
  image's own SGLang tree is byte-identical to `serving/sglang` except our 4 files (diff -rq), so `image` vs `stock`
  arms isolate exactly our patch.
* Judge image (nvcc 13.0): the 4 port extensions build (`PORT_WARM_OK`, 90 s) and their SASS is **identical to c1b's
  own builds** (4/4; control WGS vs TINY differs). The 9 wrapped >400-char asm lines changed nothing.
* sm_120 (RTX 5070 Ti, nvcc 13.4, 1-slot ring; skinny builds only, T <= 16): 30 cases incl. MID split, J=1, all-8-local,
  no-local-route, T=0: rel L2 vs the FP32 stock-math reference **2.30-2.39e-3**, board `check_implementation` OK,
  layouts / EP offset 32 / graph replay agree within the kernel's run-to-run noise; all 8 refusal cases refuse.
  **PORT_CHECK OK**.
* **c1b is not bitwise run-to-run deterministic**: 5 identical launches differ by up to 4.1e-5 rel (bf16 last-bit flips;
  the float-atomic per-token sum of squares). Stock Marlin uses `use_atomic_add=False`. See risk R2.
* Judge image on sm_120 (`image_smoke.py`): the real norm class passes `_check_layer`, the gain is exact,
  `prepare_layer` refuses cleanly off SM90, and stock Marlin's prepare + `_marlin_expert_outputs` + finalize run:
  rel vs the FP32 reference **4.96e-3** at T=8 (stock is ~2x further from FP32 than ours). `image_check.sh` adds
  ours-vs-Marlin agreement at T = 1/4/8/16 (`out/port_check_image.log`).

## 2b. Revision-2 tests (MEASURED 2026-10-29, PC)

| test | result |
|---|---|
| `test_summarize.py` (33 synthetic cases: every D1-D7 band edge, rc 4 on D2 / D5 gate failures, rc 1 on fallback layer, 2/62 fast layers, wrong layout, stored ok=false, stock arm with a fast layer, missing arm / rung / repeat / pass, 219-token turn, zero traces, clock 1600 MHz, port check bad / Marlin error / missing, empty dir) | **TEST_SUMMARIZE OK (33 cases)** |
| `test_rehearse.py` (23 cases: `validate`, `parse_log`, `check_traces` incl. zero / two files / 2 steps; `start_server` timeout kills the forked group; end to end against a fake `sglang.launch_server`: ok, one fallback layer -> rc 3 + ok false on disk, wrong layout -> rc 3, no trace -> rc 1, `/start_profile` 500 -> rc 1, 219 tokens -> rc 1, server dies -> rc 1, never healthy -> rc 1 + port free, whole-arm deadline -> rc 5) | **TEST_REHEARSE OK (23 cases)** |
| `test_port_tail.py` (default wgs; build child hangs -> killed with its children, RuntimeError; build child fails -> RuntimeError) | **TEST_PORT_TAIL OK (3 cases)** |
| `test_offline.py` (analyzer buckets on a synthetic trace) | OFFLINE_TEST OK |
| `port_check.py` local sm_120 (regenerated port) | PORT_CHECK OK (29 cases) |
| `image_check.sh` (judge image, sm_120): Marlin comparison 8/8 rows (gate), fault injection: wrong norm class, eps 1e-6, inexact gain, build error -> None, 6 checkpoint tensors untouched, layer output **bit-identical to stock Marlin** (stock Marlin is bitwise reproducible across separate repacks at T=8) | PORT_CHECK OK |
| `check_patch.py` | CLEAN, 234,141 B (31.8 %), longest added line 367 |
| revision 3: `test_rehearse.py` (29 cases, +6: flush with ?timeout= between passes, delta and cumulative logprobs, dropped logprob, flush refused, /generate 400 body, tree without TreeCore) | **TEST_REHEARSE OK (29 cases)** |
| revision 3: `image_api_check.py` (judge image, CPU) | **IMAGE_API OK** |
| revision 3: `test_overlay_image.sh` (judge image, CPU, 3 controls) | **TEST_OVERLAY OK** |
| revision 4: `test_rehearse.py` (31 cases, +2: relative `--out` finds the traces (the rev-3 file fails it with the window-3 error), traces saved elsewhere -> rc 1 naming the dir; prewarm recorded) | **TEST_REHEARSE OK (31 cases)** |
| revision 4: `test_port_tail.py` (+1: wgs per-layer sizes, T=128 routing touches all 32 experts at EP1 and EP8 offsets 0/32/224) | **TEST_PORT_TAIL OK (4 cases)** |
| revision 4: local `port_check.py`, `image_check.sh` (4 faults bit-identical to stock), `test_overlay_image.sh`, `image_api_check.py`, `check_patch` | all OK / CLEAN |
| judge-image import of the patched tree | IMPORT_OK, default layout wgs |

Review notes kept as constraints (not bugs under the judge flags): N1 the per-device scratch is shared by every
layer and graph size and is safe only while every fast-MoE call runs on the one forward stream (no TBO, no
concurrent forwards); N2 the gate-column global scale matches stock's collapsed-scale math, it does not "cancel
exactly" (rms_norm is not scale-invariant with eps != 0); N3 c1b's atomic-order nondeterminism is a submission risk
that D4 / D7 size: the output-agreement bar must not be relaxed to the kernel self-test's 1e-2.

## 3. Box-only (cannot run here)

SGLang itself (sm_120 has no FA3/sgl_kernel path for this model), the WGS build (T >= 17: sm_90a wgmma), real
JIT/startup time, graph capture with our kernel inside SGLang, the drafter, all end-to-end timings, determinism of
the served outputs, H200 timing of ours vs Marlin. EP8 cross-rank wiring stays untestable on one GPU (the kernel-level
EP offset is covered: lo=32 matches lo=0).

## 4. Box jobs and the pre-registered rules (fixed before any data; implemented in `summarize.py` in revision 2)

The thresholds below are unchanged from revision 1; revision 2 makes them code. Candidate arm: `ourswgs` (the
default layout). `summarize.py --mode shard62` requires `stock` + `ourswgs` (every rung x 3 turns, the c=16 repeat,
one analyzable trace with >= 5 steps per profiled rung, stored ok, `n_fast == expected_layers`, zero fallbacks,
layout wgs) and the port-check result (bad 0, 8 Marlin rows, no Marlin error); `--mode det` requires
`{image,stock,ourswgs}.{s0,s1}` with 2 passes each. Exit 1 = summary invalid (anything missing or rejected, any rule
INVALID, clock FAIL); exit 4 = valid but a gate failed (D2 FAIL or D5 FAIL); exit 0 otherwise. `jobs.sh summary`
runs both and exits 1 if either is invalid, else 4 if either gate failed.

Queue lines: end of `h200/next_window/queue.txt` (all `#HOLD`). Results: `h200/results/serving_rehearsal/`.

| job | lane | what |
|---|---|---|
| rh-prep | x (zzn F2) | preflight (df, RAM, md5 gate) + `make_shard.py` -> `/okc_cache/rh/{shard62,shard2}` |
| rh-portcheck | x | `port_check.py --h200`: every build, T up to 1024 (chunk tail 385), layouts, `prepare_layer` end to end, stock Marlin side by side (rel, agreement, graph-replay us) |
| rh-stock | x | shard62, arm `stock` (our tree, fast MoE off), c = 1/4/16/32, 3 turns, 4096-token first prompts, profiles at c = 1/16/32, repeat c=16 after `/flush_cache` |
| rh-wgs | x | **the candidate**: shard62, arm `ourswgs` (layout wgs), right after the port check (chained) |
| rh-ours | x | arm `ours` = layout split: **NOT released** (2 copies ~122 GiB > budget, zzn F1); stays #HOLD |
| rh-det-image / -stock / -ours | x | shard2, 2 server starts x 2 passes (flush between), c = 4/16, 2 turns, logprobs; rh-det-ours runs `det ourswgs` |
| rh-summary | cpu, chained to rh-det-ours | `report_{shard62,det}.md` + `summary_{shard62,det}.json`, rules decided |
| rh-summary-final | x (appended, unchained) | the same summary, FIFO after every GPU job whatever their exit codes (rh-summary is skipped if rh-det-ours fails) |

Every timing is valid only if the arm's median SM clock >= 1700 MHz (`smi.csv`, 500 ms samples; the box runs a steady
~1830; 1980 is not required). Step time = (wall - TTFT) / `spec_verify_ct` on unprofiled turns (turns 0 and 2).

* **D1 port value (end to end)**: cand (ourswgs)/stock step-time ratio at c=16 and c=32. <= 0.90 both: GO, carry the port to the
  node; 0.90-0.97: small, keep but rank below the step-overhead work; >= 0.97 either: NO-GO as is (find out why from
  the profile before the node). c=1/4 reported, not gating (the shard model over-routes small batches, see §5).
* **D2 TTFT gate**: ours/stock turn-0 TTFT per rung. <= 1.5: PASS; 1.5-2.0: RISK (judge bar is 2x); > 2.0: FAIL ->
  prefill needs another path (and the stock weights are gone, so it cannot be Marlin without memory).
* **D3 startup**: ours minus stock time to healthy, and the `[fast-moe]` build / per-layer prepare times. DERIVED
  node cost = build + 62 x per-layer prepare; > 10 min extra: RISK for the 90-min scored run and the check window.
* **D4 output agreement**: ours vs stock identical-turn fraction and first divergence, set against stock's own
  repeat (and image vs image across restarts). If stock is bit-reproducible and ours is not identical, the check's
  tolerance decides; the first `okc serve check` must then be spent measuring it.
* **D5 fallback exactness**: `stock` (our tree, flag 0) vs `image` must agree as well as `image` agrees with itself
  across restarts. Anything less is a bug in the integration edits.
* **D6 step split**: per-bucket shares (moe, attention, lm_head, target GEMMs, drafter, select, accept, idle) and the
  non-forward overhead = unprofiled step - GPU busy per step. Overhead >= 30 % of the c=16 step: promote the
  whole-step overhead work (audit idea 1) above further MoE kernel work. Stock's MoE share at c=16/32 bounds the
  port's maximum end-to-end gain (Amdahl): DERIVED max gain = 1 / (1 - share x (1 - 1/r_kernel)).
* **D7 our determinism**: ours repeat / restart identical fraction vs stock's. Lower than stock's: confirms the
  atomic-order nondeterminism end to end -> a deterministic sum-of-squares variant becomes a candidate fix if D4
  shows the check needs exactness.

## 5. What the rehearsal can and cannot tell

Model `shard62` = one judge GPU's share of the real model at TP1/EP1: 62 layers (46 sliding / 16 full, real
pattern), every per-layer kernel shape of one TP8/EP8 rank (attention 16 q / 2 kv heads, 32 NVFP4 experts with
real-format scales and differing gate/up global scales, replicated pre/post_expert_proj and router), and a DFlash2
drafter with the released tensor names at its TP8 shard (8 / 1 heads, MLP 3584; fc, conv, selector replicated at
released shapes), with the released `target_layer_ids` [1, 16, 30, 44, 59].

It CAN tell: whether the patch loads, JIT-builds, prepares 62 layers, captures every CUDA graph and serves with the
drafter on; ours vs stock step time at the real per-GPU verify shapes (T = 8c); TTFT behaviour; startup cost; the
per-step split between target kernels, drafter, selector and host overhead at one GPU; whether stock and ours are
bit-reproducible, and how often ours flips a greedy token vs stock.

It CANNOT tell: (a) comms (no all-reduce / all-gather: the real step has 2 per layer plus the head gather);
(b) the real routing density: top-8 of 32 local experts gives 8 local routes per token instead of ~1 under EP8, so
at c=1/4 our MoE touches ~4x more experts than a real rank (MoE share and the ours/stock ratio are pessimistic for
ours there; at c=16/32 nearly all 32 experts are touched either way); (c) the real acceptance length: random weights
accept ~0 drafts, so every request takes ~220 verify steps (step structure right, tokens/s not comparable);
(d) real-model agreement: random logits have tiny top-1 margins, so token-flip rates overstate what the real model
shows (pessimistic); (e) lm_head and embed at full vocab (202048) are 8x one rank's head shard (DERIVED per-rank
lm_head = measured / 8); (f) 80K-token contexts: first prompts are 4096 tokens to keep prefill affordable, so full-
attention KV reads are ~20x smaller than the judge's (DERIVED scaling given in the report); (g) EP8 load imbalance.

## 6. Box minutes (ESTIMATE, incl. startup, model load, graph capture)

| job | min | basis |
|---|---|---|
| rh-prep (cpu lane) | 4-8 | 72 GB written at ~0.8 GB/s locally (MEASURED for the 10 GB build) |
| rh-portcheck | 5-8 | 4 JIT builds 0 if pushed (else ~1.5 min, judge image MEASURED 90 s), ~60 cases x 3 layouts |
| rh-stock | 14-20 | startup ~8-10 (tiny 2-layer: 81-87 s MEASURED 10-27; prefill-graph capture scales with depth), rungs ~6-7 |
| rh-wgs (candidate) | 16-24 | + per-layer prepare/self-test (~1-2 s x 62) and JIT if not pushed (1 module) |
| rh-det x3 | 18-24 total | 6 shard2 server starts (~2-3 min each) + short runs |
| rh-summary + rh-summary-final | 1-2 | |
| **total** | **~65-90 GPU-min** (prep is now on lane x) | rh-ours (split) not released, so not counted |

## 7. Judge-image gaps

None needed at job time: no pip installs. Everything uses the image's torch, SGLang (patched tree via PYTHONPATH,
the documented equivalent of `pip install -e --no-deps`, so the shared okc_dev container is never modified), nvcc
13.0 and `nvidia-smi`. The jobs need ~95 GB free on `/okc_cache` (checked, RH_FAIL 12 otherwise) and host RAM for
`--enable-hierarchical-cache`'s host pool (2x device KV; tiny run allocated 134 GB host on 10-27). If the box lacks it,
`RH_NO_HICACHE=1` drops that flag (a recorded deviation). nsys is not used (torch profiler via `/start_profile`).
