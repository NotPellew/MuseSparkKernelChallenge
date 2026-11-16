# v2f final review (Opus 5.5, independent; not the builder)

Written 2026-11-16, `date -u` 10:34 UTC at the start and 10:48 UTC at the end. This was a read-only review: no okc job, no box or VM, no GPU job, no git write. The only file written in the repository is this one. Scratch files were kept outside the repository.

- **Reviewed:** `serving/m0e_v2f_20261115/patch.diff`, md5 `8c6df265b37694a37d33a1cb352248d0`, 209,676 B (MEASURED by `md5sum` and `wc -c`). The packet's `MD5SUMS` (269 entries) verifies clean (MEASURED: `md5sum -c --quiet` printed nothing).
- **Base:** a fresh depth-1 fetch of SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90` in dev-job `20261116T104044-v2f-final-review-opus-f182eb97bc3b`. `git rev-parse HEAD` returned that commit. `git apply --check --whitespace=error-all patch.diff` passed with no error (MEASURED).
- **Comparison with v2e (`eaeb7407`):** I extracted the package files from both patches and diffed them (MEASURED).
  - The five base-file hunks are byte-identical to v2e's: `environ.py`, `muse_spark_fp4_moe.py`, `muse_spark_nvfp4_moe.py`, `scheduler.py`, `models/muse_spark.py`.
  - So are `build.py`, `finalize.py`, `packing.py` and all five `csrc/` files.
  - Changed: `runner.py`, `selftest.py`, `admission.py`, `__init__.py`. New: `decode.py`, `gemm.py`.
- **Labels:**
  - MEASURED: run or read here, with the file or log named.
  - DERIVED: read from source, or arithmetic on measured numbers.
  - CLAIMED: an inference or estimate, with its basis.
- **Line references:** `P:n` is line n of `patch.diff`. `runner.py:n`, `gemm.py:n` and `decode.py:n` are lines of the files the patch adds. Base paths are relative to `python/sglang/srt/` at 297e54fd.

## Verdict: SUBMIT-READY

I found no finding tagged VERDICT, SCORE, RULES or HANG. All findings below are untagged notes, for the next version or for this md5 if its bytes change anyway.

This verdict covers the bytes only. It is not a pass of any stage. The decoder and the GEMMs have never run on sm_90 or on real banks. T2 (real slices) was not run. Their speed, their agreement with the WGS rows and with stock, and the KV pool size are still for the H200 job and stage 4 (DECISION 4-5).

## Blocking findings

None.

## What I checked

### 1. Rank-uniform breaks and collectives (HANG): no new risk

DERIVED from source:
- The node and its predicate `_takes_large_call_node` (P:4073-4085) are v2e's bytes. The predicate reads only rank-shared facts: eligibility, token count and capture mode. v2f adds no node, no break and no collective.
- Everything new runs inside `_regroup_pass`, which only the node body reaches (`_large_call_impl` -> `forward_regrouped` -> `run_regrouped`). That covers the hot set, `DECODE_ONCE_FAILED`, `fast.prmt` and the host counts.
- Ranks may differ in their hot sets, their split depth or their `DECODE_ONCE_FAILED` state. That only changes eager work on that rank. The next collective sits outside the node, so a slow rank delays the others but cannot deadlock them.
- No new host sync:
  - `_hot_mask`, `plan_hot_rows` and `_decode_once` use the host counts that `count_routes` already copies (v2e's one sync).
  - `repeat_interleave` gets `output_size`.
  - The GEMM and decoder launchers check metadata only.
- During capture the stub runs (`_large_call_capture_stub`, unchanged), so the hot path never allocates from the graph pool.

### 2. GEMM epilogue against the WGS kernel (VERDICT/SCORE): the same operations in the same order

The WGS epilogue (P:1669-1700) against `gemm.py:105-114`:

| step | WGS (`wgs_epi_tile`) | v2f (`_expert_gemm_kernel`) | same? |
|---|---|---|---|
| first rounding | `stock_first_round(d4)` with d4 = acc x 2^-62; threshold 2^-69, grid `rintf(v * 2^76) * 2^-76` (P:1406-1408) | `_first_round(acc)` in true units; threshold 2^-7, grid `cvt.rni.f32.f32(v * 2^14) * 2^-14` | yes (DERIVED). The scaling by 2^62 is exact and only shifts the threshold and grid; `rintf` compiles to `cvt.rni`. |
| global scale | `bf16_rn(sfr * (gsA[e] * 2^62))` | `(sfr * gs[tile_expert]).to(bf16)` | yes (DERIVED). (a·2^-62)·(b·2^62) rounds like a·b while nothing is subnormal: values are at least about 2^-31 here, given the grid and real gs of at least 8.9e-6 (F5). Triton's fp32->bf16 cast rounds to nearest even. |
| gate/up scale | `gsA[e]` for both halves | `w13_global_scale[e]` for both halves. That is `_stock_gate_global_scale` (P:322-325): the gate column rounded to BF16, the same tensor the kernel reads. | yes |
| SiLU product | `__fdividef(gt, 1 + __expf(-gt)) * up`, then bf16 | `gate / (1 + tl.exp(-gate)) * up`, then bf16 | same operations. `tl.exp` is `ex2.approx` (F14), as `__expf` is. Triton's `/` is at least as accurate as `__fdividef`. The rules allow fast math "accurate to BF16 precision" (llms.txt:161). |
| down | `bf16_rn(sfr * gsB) * bf16_rn(1 + normw)`, FP32 into ybuf | `y * (1 + norm).to(bf16)`, FP32 into Y's row | yes. Finalize reads the row unchanged. |
| FMA contraction | n/a | none possible: every rounding point is a lone multiply or a lone add | DERIVED |

- The builder measured the rest on sm_120 (MEASURED in `evidence/stage1/suites/decode_gemm_gpu.log`):
  - T3 is bit for bit on exact inputs: ties both ways, both sides of 2^-7, grid ties, -0.
  - NF3 (the grid branch removed) is caught.
- On sm_90a the PTX holds `cvt.rni.f32.f32` (T10, MEASURED `xcompile_v2f.log`).
- The remaining differences from the WGS rows are the order of the FP32 partial sums and the exp/division approximation. They are the same class v2e already has between widths.
- `check_decode_once` runs on the H200 at load, on the real banks, against the chunk loop. A wrong scale, expert or slot would fail it and turn decode once off.

### 3. Decoder exactness (VERDICT): exact by construction, and checked at load on real banks

DERIVED from `decode.py`:
- **e2m1:** sign bit 3, exponent bits 2:1, mantissa bit 0. This gives {0, 0.5, 1, 1.5, 2, 3, 4, 6}, and code 8 gives -0.
- **e4m3:** `(8 + m) * 2^(E-10)`, using the FP32 exponent field `E + 117`. This is correct for positive normal bytes only, and that is what `prmt` (`packing.scales_prmt_exact`) guarantees per layer. `decode_once_experts` returns `[]` when `fast.prmt` is false (`runner.py:408`).
- **Exactness:** each product has at most 2 x 4 significant bits and lies in [2^-7, 2,688], so the BF16 cast is exact.
- **Bounds:** every index stays inside its block.
  - Code words: up to 2,047 of 2,048.
  - Plain scales: up to 1,023 of 1,024.
  - SC6: up to 767 of 768.
  - The `_CODE_BIT` gather: up to 31 of 32.
- **Offsets:** `expert_base` is at most 31 x 18,874,368 = 585,105,408 < 2^31, so it never switches Triton to an i64 signature. All offsets are multiples of 16, so one compile covers every expert.

Tests and run-time checks:
- T1 (MEASURED): bit for bit against `_unpack_expert` + `_dequant` in all four (gated, SC6) variants and for every prmt scale byte. NF1 is caught.
- `check_decode` (`P:3717`), at load on the H200: compares local experts 0 and 31 of both banks, bit for bit, with the checkpoint dequant, once per (device, defines). It also exercises `_gate_up_order` on real data. On a mismatch, decode once is off for the process and the layer stays fast and regrouped (`admission._check_decode_once`).

### 4. Hot-expert selection and the merged plan (VERDICT): correct

DERIVED from `runner.py:401-547`:
- **Hot set:** `hot` is every local expert with at least `min_routes` (> 0) routes, ascending. The `assert` in `_hot_mask` always holds: `least >= min_routes`, so "count >= least" picks exactly `hot`.
- **Masked input:** `mask_experts` turns hot routes into "not this rank's" (`LOCAL_EXPERTS`) and zeroes their counts. `plan_routes` on that input is v2e's cold plan.
- **Hot rows:**
  - `plan_hot_rows` sorts unique keys `hot_flat * n + arange(n)`, so the hot routes come first in (expert, token, slot) order.
  - Row = expert start (padded to 128) + rank within the expert. The host `first_row` (from `padded` over `hot`) and the device `start` (a cumsum over all 32 experts, with zeros for cold ones) agree.
  - `tile_slot = hot_index[tile_expert]` is the index into `hot`. The GEMM subtracts `slot_base = g0`, which is the decode slot.
- **Merged pos:** `where(pos_cold >= 0, pos_cold, pos_hot)`. Each local (token, slot) is in exactly one of the two.
- **Y:**
  - Y has `max(regroup_rows_cap(m), plan.rows + hot_rows)` rows. Hot rows start at `base = plan.rows`, and the down GEMM writes all of `y[base + r0 : base + r1]`.
  - Padding rows compute token 0, which is finite work that `pos` never reads.
  - Y comes from `torch.empty`, but finalize reads only rows that `pos` points to, and every such row is written.
- **Split:** taken before any plan or Y is allocated. Each half recounts from the unmasked `x[s]` and `ids[s]`. It terminates because a pass with fewer than 2,048 tokens cannot hold a hot expert at the default threshold (the ids are distinct per token), and at `min_routes = 1` one token needs at most 8 x 128 rows.
- **Group loop:** the scratch is reused across groups on one stream, so a group's decode cannot overwrite weights an earlier GEMM is still reading.
- **Shape checks:** `_launch`'s checks hold on every call (DERIVED). For gate/up, `out` is `abuf[r0:r1]` with `(t1 - t0) * 128` rows, w is `[slots, 8192, 4096]` and `x[s]` is contiguous. For down, `out` is a slice of Y, FP32. They cannot raise on a valid pass.

### 5. With `hot` empty, the pass is v2e's

DERIVED from the diff:
- `hot_rows = 0`.
- `mask_experts` is not called, and the split test is v2e's sum.
- `Y` is `max(cap, plan.rows)`, which equals cap because `plan.rows <= cap`.
- The launch loop and finalize are untouched, and no decode-once buffer is allocated.

At load, the regroup check (1,536 tokens) can never reach 2,048 routes per expert, so it runs v2e's path even with the default threshold. T6's call log and T9's AST identity are MEASURED by the builder (`hot_cpu.log`: 81/81).

### 6. Memory: the transient, fragmentation and the KV pool (RULES/SCORE): within bounds

- **Transient of one call:** I checked the analytic bound (DERIVED):
  - Y at the cap: 24,576 x 16 KB = 402.7 MB.
  - Decode scratch: 2 x (8,192 + 4,096) x 4,096 x 2 B = 201.3 MB.
  - `abuf`: at most 24,576 x 8 KB = 201.3 MB, because cold + hot <= 24,576 rows.
  - The m-proportional plan tensors: about 5 MB at 16,384 tokens.
  - Total: about 811 MB, so x 1.10 = 892 MB, under the 900 MB of Fable's M1.
  - The builder's measured growth agrees within 1.1 MB (REPORT 4b, `evidence/peak_transient_gpu.json`).
- **Before KV sizing:**
  - The only persistent addition is `decode._TABLES`: 32.9 KB per device, created inside the first layer's check.
  - The load-time checks' transients (about 240 MB of Y, 201 MB of scratch, 33 MB of `abuf`, 67 MB `got`) are freed when the hook returns. The next layer's `_prepare` calls `torch.cuda.empty_cache()` before its banks (`admission.py:142`; v2d's rule).
  - The M4 replay with both checks run for real stranded 17.85 MiB (< 64) (MEASURED `m4_replay_v2f.*`).
  - So the v2c failure mode (banks carved from freed check blocks) is not reintroduced.
- **After KV sizing (fragmentation):**
  - All decode-once buffers die with the pass.
  - Two of them now vary in size: `abuf` (in 1 MB steps) and, at small split passes, Y. The caching allocator can therefore hold more cached segments than v2e.
  - Every such segment is free between calls. PyTorch releases free cached blocks and retries before it reports an OOM.
  - CLAIMED: this cannot cause an OOM while live use stays under about 0.9 GB. The headroom SGLang leaves is `pre_model_load_memory * (1 - mem_fraction_static)` (`model_runner_components/kv_pool_runtime.py`). The judge reported `startup_available` 20.7 GB (F10).
- **KV pool (note N2):**
  - 297e54fd sizes the KV pool after capture from the minimum free memory across ranks (`compute_post_capture_kv_resize`, `distributed=...`).
  - The prefill graph's pool is pre-carved to the reserved-memory peak of the last eager warm-up (`runner_utils/pool.py:127-160`, `GraphPoolPrecarve.measure`/`mint`).
  - The warm-up uses one dummy input (F11, CLAIMED there). If every token takes the same 8 experts, a rank that owns k >= 1 of them runs the hot path in the warm-up.
  - DERIVED: that adds +235 MB (k = 1: one slot plus `abuf`) to +335 MB (k >= 2) to that warm-up's MoE footprint over v2e's. It could shrink every rank's KV pool by up to about 0.34 GB (about 0.9 % of 38.6 GB), but only if the MoE node sets the forward's reserved peak.
  - Rules: v2e is at -0.9 GB against stock (MEASURED, `scored_run_b304bc73...json`, `gpu_memory.over_stock_gb`), so even the worst case stays far under +2 GB.

### 7. Triton JIT and startup (note N1)

- **Load time:**
  - The first prmt layer per (device, defines) compiles the decoder for both banks and both GEMM variants, inside the layer deadline. That deadline is 1,500 s (`BUILD_TIMEOUT_S + 300`), with the hang watchdog at 1,800 s (`admission.py:44-45`, `build.py:40`).
  - A deadline or compile error inside `_check_decode_once` is caught: decode once goes off and the layer stays fast.
  - CLAIMED +10-20 s of startup (DECISION 3.7). It is not measured, but far from the deadline.
- **Run time:**
  - Triton 3.8.0 specializes integers (== 1: constexpr; % 16 == 0: 'D') and 16-byte pointer alignment (MEASURED: `native_specialize_impl` in `.venv-judge`, triton 3.8.0, gives 0 -> D, 1 -> constexpr, 2 -> plain, 16 -> D, 33 -> plain).
  - The GEMM's `num_m`, `slot_base` and the alignment of `tile_slot[t0:]` / `tile_expert[t0:]` (4·t0 bytes) therefore pick among several compile variants.
  - The load check (about 1 tile per expert, num_m 1-2) does not compile the `num_m % 16 == 0` class. The warm-up compiles it on the ranks that run the hot path there.
  - A pass in serving can still need a variant nobody has compiled yet (for example `num_m % 16 == 0` with an unaligned t0). It then JIT-compiles inside the eager node: CLAIMED a few seconds, once per variant per container (Triton's disk cache is shared by the ranks).
  - That stalls the other ranks at the next all-reduce. It cannot deadlock and cannot change outputs.
  - On R and U routing the hot path does not run at all (REPORT 4c, MEASURED from the v28 counts), so this is a rare one-off delay, not a SCORE or VERDICT risk.

### 8. Organizer rules (RULES): pass

All MEASURED on the bytes:
- 209,676 B <= 409,600.
- Longest added line 367 characters (<= 400).
- Every file is under `python/sglang/`.
- No `model_loader/`, no binary hunk, no rename, no non-ASCII added line.

DERIVED:
- **Lossless:** the BF16 weights are the exact NVFP4 values. The global scale, both stock rounding points, the BF16 SiLU product and the BF16 down output are kept. Nothing is skipped; padding adds work.
- **GPU code:** Triton is allowed and built from source at run time (llms.txt:140, 166).
- **PR quality:** no workload special-casing. The 2,048 threshold comes from a bandwidth rule, and the tiles are fixed per shape.

### 9. Team rules (AGENTS.md): pass

DERIVED:
- **One layout (B3):** the bank stays the only stored layout. The BF16 scratch holds at most 2 experts, lives for one pass and is never kept.
- **BF16 boundaries (B2):** GEMM1 output, SiLU product and GEMM2 output are rounded where stock rounds. The router is untouched (base files identical to v2e).
- **Portability:** the code is generic SGLang code, used on the SM90 fast path only.

## Notes (no impact tag; none blocks)

- **N1 (Triton specialization):** the next version could mark `num_m` and `slot_base` `do_not_specialize`, and the two tile-table pointers `do_not_specialize_on_alignment`. Then the load check would compile the only variants serving can need, and no JIT could happen inside the node (section 7).
- **N2 (KV pool):** in stage 4, compare `token_capacity` and the prefill-graph pre-carve with v2e's scored run b304bc73. A drop of up to about 0.34 GB of KV is the DERIVED worst case (section 6); at c32 the pool is the binding resource.
- **N3 (summary line):** the decode-once state reads `on` even when regrouping is off, or on a layer whose scales are not prmt (REPORT 5.4). It is cosmetic, but a reader of the log could take it as "hot experts are being decoded".
- **N4 (memory):** `abuf` is sized for all hot rows at once (up to 201 MB). Per group, it would be at most two experts' rows. That would lower the peak on the S-like routing and shrink the warm-up footprint behind N2.
- **N5 (allocator):** Y's size no longer depends on m alone, for small split passes with hot experts. This is harmless (section 6), but v2e's `regroup_rows_cap` docstring ("one size per token count") is now only true for passes without hot experts.
- **N6 (speed at the threshold):** CLAIMED rough break-even at 2,048 routes. 32 WGS jobs at 10-12.5 us each (F8) take about 0.32-0.40 ms. Decode once takes 2 x 50-70 us of decode (CLAIMED in DECISION 3.4) plus about 0.34 ms of GEMM (206 GFLOP at about 600 TF, F7). So a rank with an expert just over the threshold may gain nothing. The H200 job's L/H row measures it.

## Not verified here

- Anything on sm_90 or the H200: speed, the decoder's and GEMMs' real code paths, agreement with the WGS rows and with stock, the warm-up footprint, `token_capacity`, startup time.
- T2 (real slices). The builder did not run it either (REPORT 5.3); `check_decode` covers experts 0 and 31 at load.
- The live organizer rules: I read the 2026-11-11 snapshot only.
- The builder's GPU results (T1, T3, T4, T7, the M4 replay, the peak transient). I read their logs; I did not rerun them.
