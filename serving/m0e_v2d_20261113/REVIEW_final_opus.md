# Final review of v2d (11cb23e8, M0e on SGLang 297e54fd), Opus 5.5

- Written 2026-11-13. `date -u` read 01:15 UTC at the start and 01:24 UTC when I started writing. Independent of the
  other vendor's review: I did not read it or coordinate with it.
- **Target:** `serving/m0e_v2d_20261113/patch.diff`, md5 `11cb23e8d49abd6c166fbf2f553a08b0`, 157,274 B (MEASURED,
  `md5sum` and `wc -c` at the start; re-asserted at the end, section 7).
- **Base:** I fetched SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90` myself at depth 1, then made private trees of
  both v2c and v2d with `git apply --check --whitespace=error-all` and the apply: both clean. `diff -rq` of the two
  trees: exactly 3 files differ (`packing.py`, `admission.py`, `muse_spark_nvfp4_moe.py`).
- **Method:** CPU only, in my own dev-job session `20261113T011811-opus-final-v2d-review-2f05c7768d5a`. Its evidence
  is in `/home/yannic/.local/state/dev-job/jobs/20261113T011811-opus-final-v2d-review-2f05c7768d5a/artifacts/`,
  called `E/` below. No GPU, no VM, no okc command, no git write.
- **Notation:** `P:n` = line n of this `patch.diff`. `B:path:n` = the 297e54fd source under `python/sglang/`.
  MEASURED = run, read or counted here. CLAIMED = reasoning, or a figure from a record I did not re-derive.
- **Rules:** read as data from `serving/organizer_snapshot_20261111T2106Z/llms.txt` ("Serving", "Restrictions").
- **Review rules:** Yannic's 2026-11-13 gates. BLOCKING = could change a stage verdict, the score or rules
  compliance. Everything else is a NOTE.

## Verdict

**SUBMIT-READY** for these exact bytes. That holds once the following are in place, none of which the bytes can
supply:
- stages 2b and 3 on this md5, with Yannic's GO;
- the other vendor's review;
- Yannic's separate OK for the scored run (and his call on whether stage 4 is awaited or waived for this md5);
- a re-read of the live rules and news before the run.

**BLOCKING items: none.**

**Why not:**
- The change is host-only, 37 added lines over v2c. It moves when the banks and scratch are allocated and adds three
  `torch.cuda.empty_cache()` calls (P:187, P:2969, P:2973), all at load time. The kernel, the packers, `verify_banks`
  and the forward are untouched. The builder's device proof shows IDENTICAL, 18/18 (read, not re-run).
- Lossless still holds: the bank bytes are equal to v2c's. I checked this myself with my own seeds, full 32-expert
  layers, both scale formats (section 1.1, MEASURED).
- I found no path where the new calls change which layers are admitted, or that crashes a load that v2c would have
  finished (section 1).
- On rules, it is a strict improvement over v2c: less memory, the same runtime path.

**What is still unproven** (the bytes cannot settle it): the 60-layer judge memory number and the c=16 TTFT
(section 2).

## 1. Correctness and safety of the fix

### 1.1 Lossless, and the admission decision unchanged

**Bank bytes (MEASURED, `E/bank_equal.json` and `E/bank_equal.log`, my script `E/bank_equal.py`).**
- I loaded each tree's `packing.py` standalone (it imports only torch).
- I built full layers at the real shapes, `[32, 8192, 2048]` / `[32, 4096, 2048]` codes, from my own seeds (not the
  builder's B5 seeds):
  - seed 20261113, SC6 (scale bytes 0x40..0x7E);
  - seed 777, non-SC6 (0x08..0x7E, with bytes forced below 0x40).
- Results:

| case | `torch.equal` gate/up, down | md5 v2c = v2d | sizes (= pinned) | v2d `verify_banks` | v2d first events | `on_expert` calls |
|---|---|---|---|---|---|---|
| SC6 | true, true | `cb164297…` / `7dff9cfb…` | 587,202,560 / 293,601,280 | None | empty(587,202,560), empty(293,601,280), `_wgs_copy` | 62 = 2 × 31 (v2c 62) |
| non-SC6 | true, true | `15a84743…` / `e7d40236…` | 603,979,776 / 301,989,888 | None | empty(603,979,776), empty(301,989,888), `_wgs_copy` | 62 (v2c 62) |

Script output: `BANK_EQUAL PASS`, exit 0. Each `build_banks` took about 45 s on the CPU.

- **Why the sizes cannot drift:** `_expert_bytes` (P:2122-2127) uses the same formula as `verify_banks`' own copy
  (P:2282-2288), and `_fill_bank` keeps `assert part.numel() == per` for every expert (P:2139).
  - If the formula ever disagreed with `_wgs_copy`, the layer would raise inside `_prepare` and keep stock Marlin: a
    silent loss of speed, not of correctness.
  - Under `python -O` the slice assignment at P:2140 still raises on a size mismatch.
  - `check_layer` pins the geometry, so no other legal shape exists.

**Admission (SOURCE-READ).** Everything that decides admission is unchanged: `check_layer`, the scale checks, the
build, `verify_banks` before and after the kernel, the self-test and the mixed check.
- Only the timing of two allocations moves.
- `runner.shared_state` (P:2354-2363) is called earlier, at P:188, instead of in the first self-test launch. It
  allocates the same zero-filled scratch on the same device. Its idempotence (`if idx not in _SHARED`) is unchanged.
- Banks and scratch now start at fresh segments instead of an offset inside a reused block. Both are 512-byte-aligned
  allocator blocks either way, so the kernel's alignment preconditions are unaffected (CLAIMED from the allocator's
  512 B rounding).
- The stage 3 probe calls `build_banks(layer, sc6=sc6)` directly (`box/m0e_probe.py:212`). The signature is
  unchanged, and its memory gates check only that the records exist (`box/m0e_score.py:352-359`), so stage 3's
  verdict logic is not touched (MEASURED, read).

### 1.2 The same on every rank

- `empty_cache` is process-local and runs no collective.
- Whether a rank calls it depends only on `_fast_moe_may_run()` (the switch, CUDA, SM90). That is the same on a
  homogeneous node. It does not depend on the admission outcome: the fast path and the rejected path both call it
  (P:2969, P:2973).
- The number of calls per layer (one or two) can differ between ranks. Since there is no collective, that cannot
  hang or desynchronize anything.
- SGLang sizes the KV pool from the minimum free memory over ranks. Every rank now strands about the same nothing, so
  the minimum moves with the mean.

### 1.3 `empty_cache` semantics

| concern | finding | label |
|---|---|---|
| streams | All load work (repack, self-test) runs on the current stream. Admission's `finally` already calls `torch.cuda.synchronize(fast.device)` (admission.py, after the self-test). `empty_cache` waits on outstanding cross-stream events before freeing, and `cudaFree` synchronizes the device. No use-after-free | SOURCE-READ + CLAIMED (PyTorch allocator semantics) |
| CUDA graphs | No capture is underway during `process_weights_after_loading`. Capture starts after load (`B:srt/model_executor/model_runner.py`, after 1364). `empty_cache` does not release graph pools that are still in use | CLAIMED from source order |
| other ranks / processes | Process-local. SGLang itself already calls `torch.cuda.empty_cache()` in the same process at load, at the start and end of `load_model`, through `get_available_gpu_memory(..., empty_cache=True)` (`B:srt/utils/common.py:426-447`, `B:srt/model_executor/model_runner.py:1272, 1364`). So the call is already exercised in this exact context | SOURCE-READ |
| stock fallback | A rejected layer calls `empty_cache` once before the stock repack. Stock's repack then takes fresh exact segments instead of the previous layer's freed ones. Same bytes, same memory or less | SOURCE-READ |
| sticky CUDA errors | A pending async error would surface at the admission `finally` sync, which already raises `FastMoeIntegrityError`, or at stock's next CUDA call. The new calls add no new crash path | CLAIMED |
| memory saver / private pools | Under `--enable-memory-saver` (not a judge flag), allocations sit in an in-use private pool that `empty_cache` leaves alone. The fix is then a no-op, with v2c's behaviour | CLAIMED, NOTE |
| expandable segments | If set, there is no stranding to fix and the calls are harmless. The judge env sets only two unrelated variables (`serving_api.json` `launch.env`), and the v2c gap itself says segments are not expandable | MEASURED (env) / CLAIMED |

### 1.4 Load time

- **Local replay (MEASURED by the builder, 9 layers each, read):** 1.372 vs 1.369 s per layer.
- **Added cost per call (CLAIMED):** one `cudaFree` for each freed native and temporary segment, plus a fresh
  `cudaMalloc` for the next layer's first temporaries. That is a few ms to tens of ms per layer, so under about 3 s
  per rank over 60 layers. Against the 371 s startup and the 40-min check deadline this is noise.
- **The 1.15 × gate:** Fable's load-time gate for the box memory part is the right check (section 2).

### 1.5 Configs where the fast path never runs

| config | effect |
|---|---|
| switch off, non-SM90 CUDA, ROCm, no CUDA | `_fast_moe_may_run()` is false: no call at all, so behaviour equals v2c's, which equals stock's apart from the update refusal. M3 checks this in the fixtures (read) |
| SM90, ineligible layer (EP4 / EP16, other geometry) | `check_layer` refuses before the leading call (P:162-164 come before P:187), so one call per layer in the hook. It is harmless; stock MoE hooks do the same per layer (section 3) |
| build failure or deadline (`_GIVE_UP`) | One call per layer, then stock |

**NOTE N1.** The scratch, 164,685,344 B, is now allocated before the banks. A layer rejected later (repack mismatch,
self-test) leaves it allocated, even when no layer on that device is ever admitted. v2c already did this for self-test
rejections. Worst case +0.16 GB against stock, far under the 2 GB limit. Not blocking.

## 2. Does it bring weight memory back, and recover c=16?

**Root cause.** The mechanism is as well pinned as it can be without the box:
- **Judge gap (MEASURED, scored-run JSON `result.launch_settings.derived`):** weight 82.16 vs 69.85 GiB, KV 28.51 vs
  37.64 GiB, token capacity 1,200,288 vs 1,889,034.
- **Fable's prediction:** 59 × 232 MiB + 99 MiB = 13.46 GiB, against a 13.56 GiB gap.
- **The builder's real-allocator replay on v2c's own code:** 796.9 MiB stranded over 4 layers, against 795 predicted.
  On v2d: 3.9 MiB (`evidence/stage1/suites/m4_replay_v2{c,d}.json`, read: `reserved_minus_allocated_mib` 796.88 and
  3.88, `fast_layers` 4).
- The replay runs the tree's real hook, admission, packing, `FastMoe` and self-test temporaries. Only the kernel and
  `check_layer` are stubbed (`tests/replay_alloc_gpu.py`, read).

**Why the design holds in the real server, where other modules' hooks run between MoE layers (CLAIMED, from the
allocator's best-fit rule):**
- The leading call (P:187) means our banks cannot be carved from a block freed by an earlier module.
- The trailing call (P:2969 / P:2973) means no later module can carve a long-lived tensor from our freed natives or
  temporaries.
- The only allocations between our temporaries and the trailing call are a few sub-1 MiB small-pool tensors: the
  global scales and the `FastMoe` bookkeeping. They can pin at most one 2 MiB small segment each. The replay shows
  under 1 MiB per layer.
- If a stock module left a large free remainder in a partly used segment, our bank could land in it. That only fills
  a hole; it cannot create one.

**Expected judge numbers (CLAIMED):**
- weight about 69.85 − 1.41 (SC6 on 60 layers) + 0.15 (scratch) ≈ 68.6 GiB;
- KV about stock + 1.2-1.6 GiB, so a token capacity of about 1.95-2.0 M.

The 16-conversation working set, 1.28-1.37 M tokens, then fits again, as it does for stock.

**c=16 TTFT: plausible, not assured.**
- **Our numbers without pool pressure (MEASURED, same JSON `rungs`):** later-turn p90 0.20 s at c=1 and 0.221 s at
  c=4. The c=16 limit is 0.34 s (2 × stock's 0.17 s).
- **Stock's c=1 / c=4 TTFT** is not in our data, so the margin of our prefill path is unknown.
- **If the pool reaches parity and c=16 still exceeds 0.34 s:** the cause is the prefill path (3 launches of up to 384
  tokens per about 970-token later turn), not memory.
- **Downside is bounded (CLAIMED):** an excluded c=16 is interpolated as in v2c, and nothing at c=1, 4 or 32 gets
  worse. A larger pool only removes host-tier load-backs.
- **The +2 GB rule** is unaffected: total use stays pinned by `--mem-fraction-static 0.85`. The judge reported
  `over_stock_gb` 0 for v2c, and v2d lowers real use.

**What the next H200 memory report has to show.** Fable's section 7 and REPORT section 4 are right. Required:
1. Three fresh-process arms, stock / v2c / v2d, in the judge image, on the same consecutive real layers: 12 or more,
   60 if the cap allows.
2. At P0, P1, P2 and P2e: `memory_allocated`, `memory_reserved`, `inactive_split_bytes.all.current`, `mem_get_info`
   free, and NVML used. Also SGLang's own number: free at P0 minus free at P2e, both after `empty_cache`.
3. **The v2c positive control** at (N − 1) × 232 + 99 MiB within 10 %. Otherwise the run is INCOMPLETE.
4. **v2d** at most stock + 0.25 GiB on SGLang's number and on reserved − allocated.
5. **Load time:** hook seconds per layer at most 1.15 × v2c's.
6. `torch.__version__` and `PYTORCH_CUDA_ALLOC_CONF`, read inside the judge image.

My additions (NOTES, not blocking the run):
- **N2.** Record the per-arm fast / stock / SC6 layer counts in the report. A stock or non-SC6 layer changes both
  predictions (224 instead of 232 MiB; 0 instead of −24 MiB).
- **N3.** Interleave a stand-in for the non-MoE hooks between MoE layers, in the local M4 replay (free, no box) or in
  the box arm. For example: allocate and free a 300 MiB temporary, then keep a 4 MiB tensor. This is the one placement
  the replay does not exercise. v2d's two-sided calls should make it irrelevant; a test would show it.
- **N4.** For stage 4 or the scored run, compare `launch_settings.derived` against stock: `memory_usage.weight` at or
  below 69.85 (expected about 68.6), `token_capacity` at or above 1,889,034, `frontier.excluded` empty, and c=16
  `ttft_later_p90_s` at or below 0.34 s. Also read the cache-report load-back counters at c=16.

## 3. PR quality: per-layer `empty_cache` in a quantization hook

**Acceptable: it is an established in-tree idiom** (SOURCE-READ at 297e54fd, `B:srt/layers/quantization/`):

| file:line | context |
|---|---|
| `mxfp4_flashinfer_cutlass_moe.py:234-236` | in `process_weights_after_loading`: "SM90 creates full-size interleaved copies; release old layouts per layer." `torch.cuda.empty_cache()`. Closest analogue: an SM90 MoE repack that frees the checkpoint layout per layer |
| `mxfp4.py:1136, 1338, 1431` | end of the MoE repack hooks, including `_process_weights_for_sm90_cutlass` (1338) and `_process_weights_for_sm120_cutlass` (1431) |
| `mxfp4_flashinfer_trtllm_moe.py:343` | end of the TRT-LLM MoE weight repack |
| `quark_int4fp8_moe.py:366, 371`; `unquant.py:866, 870`; `fp8.py:2874, 2879, 2917, 2922, 2934, 2939`; `compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py:321, 326`; `quark/schemes/quark_w8a8_fp8_moe.py:248, 254` | twice per layer, once after each of w13 and w2 is shuffled |
| `B:srt/model_loader/loader.py:1064-1066` | after online NVFP4 weight loading (the loader itself; off-limits to the patch) |

**What a maintainer would likely ask** (all NOTES):
- **N5. Evidence in the PR.** KV token capacity before and after on a real model, and the per-layer load-time cost.
  `PR_DESCRIPTION.md` gives the local replay and correctly says that the 60-layer figure is pending. Add the box or
  judge numbers once they exist.
- **N6. A test.** A unit test of the allocation order (M1a-like) and of the hook's call sites (M3-like) in SGLang's
  `test/`. Today they live only in our fixtures (the old M7).
- **N7. Location of the leading call.** A maintainer might prefer all `empty_cache` calls in the hook, not inside
  `admission._prepare`, a helper that otherwise has no allocator side effects. Moving it would be a byte change for
  no functional gain. Defer it.
- **N8. Comment wording.** The hook comment at P:2968 says "SGLang counts cached memory as weight memory". That is
  loose: SGLang empties the cache first, so it counts the cached memory that `empty_cache` cannot return. The
  admission comment (P:183-186) says it correctly. A one-word edit in v3.
- **N9. Comment width.** The new comments are up to 112 characters wide. SGLang's linters pass (`ruff --select
  F401,F821,F823,UP037` plus `ruff-format`, which leaves comments alone; `B:../.pre-commit-config.yaml:29-49`), but
  the codebase wraps near 88. This is cosmetic and inherited from v2c's style.
- **Why a single call at the end would not do:** the stranding is created by the order of the allocations. That is
  why a per-layer call is needed rather than one call at the end, and `model_loader/` is off-limits to the patch
  anyway. The PR text explains the mechanism well (`PR_DESCRIPTION.md:58-70`).

The v2c mergeability items from my v2c review (M1-M10, `../m0e_v2c_20261111/REVIEW_final_opus.md` section 4) stand
unchanged. v2d adds no new one.

## 4. Regressions against v2c, and scored-run failure modes

| rule | v2d | label |
|---|---|---|
| paths, size, line length, suffixes | `check_patch.py --selftest` PASS; `check_patch.py` CLEAN on my private copy: +2,915 lines, 14 files, longest 367 / 400, 157,274 / 409,600 B | MEASURED (`E/`, light job `20261113T012205-opus-v2d-checkpatch`) |
| readable source | the 37 new lines: 0 non-ASCII, 0 tabs, 0 hits for challenge, okc, judge, leaderboard, benchmark or workload; longest 112 | MEASURED (`E/v2d_new_lines.txt`) |
| lossless | bank bytes identical to v2c's (1.1); kernel and forward unchanged | MEASURED / read |
| +2 GB per GPU | lower than v2c: about −1.25 GiB of weight against stock expected, instead of +12.3 | CLAIMED (section 2) |
| TTFT ≤ 2× | runtime path unchanged; c=16 can only improve from capacity | CLAIMED |
| PR quality | in-tree idiom; fixes a real memory defect of v2c | SOURCE-READ |

**Could v2d make a scored run fail where v2c did not? I found no way (CLAIMED).**
- **No new exception path at load:** `empty_cache` raises only on a sticky CUDA error, and that error would already
  stop v2c.
- **No OOM risk from the larger KV pool.** Headroom stays `pre_model_load × 0.15`, as for stock. Our forward needs
  less transient memory than Marlin at prefill: 384-token chunks and a preallocated scratch, against Marlin's
  T × top-k intermediate cache.
- **One honest difference.** v2c's 13 GiB of stranded cached blocks were runtime slack that only v2c had. v2d has
  stock's headroom exactly.
- **The stage 2 tiny model:** its EP1 layers fail `check_layer` before the leading call. The hook adds one call per
  layer, so the outputs are unchanged.

## 5. The builder's evidence (read, not re-run, except where marked)

- **Stage 1, 16/16:** `evidence/stage1/suites/SUMMARY.txt` and `runner_and_negative_stdout.txt` read
  `STAGE1_SUITES PASS (16 of 16)` and `NEGATIVE_CONTROLS ALL CAUGHT (22 of 22 run …)`.
  - The second `SUMMARY.txt` under `negative/N6_runner_logs/` shows FAIL lines. That is control N6, the runner without
    python, and it is expected to fail.
- **M1a/M2/M3 fail on v2c, M4 positive control:** consistent with the decision's tests.
  - MD1-MD3 each drop one part of the fix and are caught.
  - I reproduced M1a's first-event order and M1b's bytes myself (1.1).
- **Device proof IDENTICAL 18/18, compiled input equal to 79ee7d9d (= v2c):** read. Since the CUDA and C++ files and
  `build.py` / `runner.py` are byte-identical between my v2c and v2d trees (`diff -rq`, MEASURED), the compiled input
  cannot differ.

## 6. NOTES summary (none blocking)

| id | note |
|---|---|
| N1 | scratch allocated before the banks stays allocated if every layer on a device is later rejected (+0.16 GB worst case) |
| N2 | the box memory report should log fast / stock / SC6 layer counts per arm |
| N3 | add an interleaved non-MoE stand-in allocation to the M4 replay (local, free) |
| N4 | the stage 4 / scored-run read-out: weight ≤ 69.85, capacity ≥ 1,889,034, c=16 excluded empty, TTFT ≤ 0.34 s, load-back counters |
| N5 | PR text: add the real 60-layer numbers when they exist |
| N6 | upstream tests for the allocation order and the hook's call sites |
| N7 | a maintainer may want the leading call moved from `admission._prepare` into the hook |
| N8 | hook comment P:2968, "counts cached memory": say "cached memory that empty_cache cannot return" |
| N9 | new comments are 112 characters wide (linters pass) |
| N10 | the c=16 TTFT margin depends on our prefill path against stock's, which is unmeasured; if c=16 is still excluded at pool parity, the 384-token launch shape is the next item, not memory |

## 7. Close

- At the end (`date -u` 01:25 UTC), `md5sum serving/m0e_v2d_20261113/patch.diff` read
  `11cb23e8d49abd6c166fbf2f553a08b0`, and the file was 157,274 B. Both unchanged.
- I finished both dev-job sessions:
  - `20261113T011811-opus-final-v2d-review-2f05c7768d5a`: scratch removed, artifacts kept;
  - the light `check_patch` job: already clean.
