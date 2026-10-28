# Pre-submit correctness review — `cand_vj_hard4.py`

- **Reviewer:** Kimi, independent correctness review sub-agent
- **Date:** 2026-10-28
- **Target:** `problems/attention_decode/rebase/cand_vj_hard4.py`
- **Verified MD5:** `fb98ce3132e2452e26600492be48f010`
- **SHA256:** `c97719ce8ff934cea48aa446f1fc8a7987b1eaa4892090c79171ba7d32415dd3`
- **Upstream:** vjeux `muse_attention_decode.py`, commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, Apache-2.0
- **Recorded judge result:** check `5d600ee2b2e44059`, 16/16, 2.5660× [2.527, 2.604] (from `rebase/NOTES.md`; not rerun)
- **Scope:** read-only review; no `okc`; Python and sm_90a compile checks only

## VERDICT: **BLOCKER — do not submit**

There are **three independent blockers** in the new `q_len` 2–7 route. The scored `q_len` 1 and 8 CUDA paths remain those of hard3, and the short-query causal math is sound in isolation, but the candidate as a whole is not correct or rules-safe.

| ID | Severity | Finding |
|---|---|---|
| **B1** | **BLOCKER** | The route resizes the caller's K/V cache tensors and writes padded K/V into appended rows. That is externally visible input mutation beyond the specified `cache_loc` updates, deliberately invisible to the checker. |
| **B2** | **BLOCKER** | The resized static caches are incompatible with fresh-input CUDA-graph replay. The judge-style refresh copies smaller fresh caches into enlarged captured tensors and fails for ordinary shapes. The recorded graph gate does not test fresh inputs. |
| **B3** | **BLOCKER** | `(K data_ptr, K numel)` is not a storage-generation identity. A legal recycled-pointer/numel collision returns a stale scratch base and skips the grow, corrupting logical cache rows or accessing out of bounds. V is not checked at all. |

## B1 — caller KV caches are mutated outside the workload contract

The specified update is only:

```text
cache[cache_loc[t]] = fp8(k), fp8(v)
```

(`problems/attention_decode/TASK.md:14-24`).

The new route instead:

1. derives `orig = total * page` from the caller's cache and calls `resize_` on **both caller tensors**, adding pages (`cand_vj_hard4.py:5439-5454`, especially `:5450-5453`);
2. assigns padded `cache_loc` entries to flat rows in that appended region (`:5478-5485`);
3. launches the kernel, whose global stores write every real and padded `cache_loc` row (`:2723-2729`).

Thus both the tensor shapes and storage outside the original logical cache are modified. These are not private scratch allocations. The caller observes the enlarged K/V tensors after `kernel_fn` returns, and subsequent calls observe the persistent `_SCRATCH` memo and grown storage (`:5413-5417`, `:5442-5454`).

The route's own comment says that the checker reads only real slots (`:5439-5441`). That is exactly why the normal correctness check misses the mutation: `reference.collect` gathers only `new_slots(data)` (`reference.py:340-351`). Passing 16/16 does not make unrelated cache mutations legal. It is workload/harness interaction, not a real speedup that can be upstreamed, and it also carries input-derived state between calls contrary to the fresh-input rule (`TASK.md:94-100`).

**This blocker remains even if the graph refresh and pointer memo are fixed.** Padded-query scratch must not be created by resizing or writing unrelated rows of caller inputs.

## B2 — fresh-input CUDA-graph replay is broken by the resize

The judge-style sequence in `problems/attention_decode/harness_ad.py` is:

1. warm up and capture `kernel_fn` (`:140-154`);
2. generate fresh inputs and copy every fresh tensor into the captured static tensors (`:134-138`, `:155-160`);
3. replay and check (`:158-162`). The function explicitly describes this as the judge's fresh-input graph procedure (`:140-142`).

For this route, warmup has already enlarged `data["k_cache"]` and `data["v_cache"]`. Capture takes the memo hit and uses those enlarged tensors. A fresh `reference.generate_input` always creates caches at the original shape (`reference.py:180-196`). Consequently `_copy_into` attempts:

```python
enlarged_static_cache.copy_(original_shape_fresh_cache)
```

For the normal case `total > 1`, the leading dimensions `total + extra_pages` and `total` are not broadcast-compatible, so the refresh raises before replay. A one-page source can broadcast rather than raise, but that is only a special case and does not make the route generally correct.

The recorded gates do not cover this:

- `qlen_gate.py:43-50` is eager only.
- `qlen_graph.py:57-64` captures and replays the **same input storage**; it never performs the fresh-input copies at `harness_ad.py:134-138,155-160`.
- The 16 official tests contain only default `q_len=1` or explicit `q_len=8` (`TASK.md:54-73`), so the passing exact-file check does not exercise this new route.

Therefore `QLEN_GRAPH_OK` and the 16/16 judge pass do not clear the nearby `q_len` 2–7 timed-graph path.

## B3 — `(data_ptr, numel)` has a concrete recycled-storage collision

The memo early-out is:

```python
ptr = k_cache.data_ptr()
numel = k_cache.numel()
rec = _SCRATCH.get(ptr)
if rec is not None and rec[1] == numel:
    return rec[0]
```

(`cand_vj_hard4.py:5442-5446`). It holds no tensor reference and checks no allocation generation, shape, page size, dtype, device, or V-cache identity. On a hit it does not validate or grow V at all. The claim that a fresh cache “never has that numel” (`:5414-5415`) is false across different accepted shapes.

A concrete TP8, `q_len=2`, `page=64`, batch-1 example:

- **Call A, `ctx=10`:** the original cache has 64 flat rows. `_SCRATCH_CAP=3072` adds 48 pages, so the grown cache has 3,136 rows and `3136 * 2 * 64 = 401,408` elements. The memo records scratch base 64 and numel 401,408.
- Release A and allow the allocator to recycle its K address.
- **Call B, `ctx=3072`:** its original, ungrown cache has 49 pages = 3,136 rows, hence the same 401,408 elements. If B receives A's recycled K pointer, the early-out matches and returns base **64** without growing B.
- The six padded rows are then rows **64–69**, which are ordinary logical rows in B's cache, not scratch. Full attention reads those corrupted rows. Other shape collisions can place the stale range out of bounds.

This follows directly from the cache sizing in `reference.py:180-196` and the arithmetic at `cand_vj_hard4.py:5447-5454`. Exact-size allocator reuse makes this scenario realistic, not merely a theoretical `id()` issue. The `empty_cache` ordering in job 0205 tests a different case and cannot establish generation safety.

## What is correct in the `q_len` 2–7 route

Ignoring the storage blockers above, the eager padding algorithm is internally consistent for every `q_len` 2–7 and supported power-of-two page size:

- Real QKV rows and real `cache_loc` entries are copied unchanged into the front of the padded buffers (`cand_vj_hard4.py:5472-5480`).
- Padded QKV rows are zeroed (`:5474-5477`), and only the first `L` output rows are returned (`:5490-5491`).
- The kernel leaves `seq_lens` at the original past length while using `L=8`. Its causal mask uses `vhi = min(end - 1, seq + j)` (`:3297-3312`; the non-sm90 path has the same bound at `:3795-3807`). Therefore a real row `j < L` cannot see any padded position `seq + L ... seq + 7`.
- Real new K/V entries still go to the original `cache_loc` rows. Padded new rows are patched from shared memory rather than requiring page-table entries, so the mechanism does not depend on page size 1.
- `pad_n = 8-L` is 1–6, and batch is at most 512, so `B * pad_n <= 3072 == _SCRATCH_CAP` (`:5417`, `:5481-5485`). Rounding that capacity up to whole pages is sufficient (`:5451`).

This establishes the intended eager attention math, not the legality or graph/storage safety of its implementation. `_PAD` buffers are overwritten from current inputs and do not replay cached outputs, but `_SCRATCH` and the enlarged caller tensors do carry impermissible external state.

## Occupancy guard after dropping K3

Hard4's `CUDA_SRC` is byte-identical to hard3's (SHA256 `461a2139c675b8083f7d758c3dca76b28efed00eaaec74b1bc9923bed548da91`). There is no cooperative-launch attribute.

- The first guard clears `q.coop` if the grid exceeds the queried occupancy times SM count (`cand_vj_hard4.py:4924-4927`).
- After ONE/SPEC specialization, the second guard checks the exact selected kernel and demotes to its plain split-KV variant if the grid does not fit (`:4948-4965`).
- The demoted path uses last-CTA finalize, not an in-grid wait (`:4117-4169`).
- Accepted cooperative grids still launch through the ordinary triple-chevron path unless cluster/PDL applies (`:4968-4995`).

This is an occupancy estimate, **not** a driver-enforced co-residency guarantee. If the assumption is violated by external concurrency or an inaccurate estimate, a waiting grid can fail. However, the finalize polls use `SPIN_CHECK`, which calls `__trap()` after the bound (`:618-625`, used at `:4040-4049` and `:4207-4212`), so they do not spin literally forever; they abort the run instead.

That residual risk is inherited from upstream. The new route selects the same q8 plans and the same CUDA variants as upstream q8; it introduces no new finalize or launch mechanism. On the judge's serial stream this is the same occupancy-guard behavior reviewed previously, not an additional hard4-specific blocker.

## Diff, rules, precision, and license

- Whole-file diff versus upstream contains the attribution/license header, the single K2 page-index fence at `:2144-2146`, the extension rename at `:5140`, and the new Python route at `:5413-5502`. No other CUDA math or launch-plan change was found.
- K3 and K5 are absent; there is no `barrier.sync 0`, `g_np_coopl`, `cudaLaunchAttributeCooperative`, global proxy fence, or `prepare()`.
- No lower-precision change is introduced by the Python route; it uses the existing q8 FP8-query path permitted by `TASK.md:98`. Padded activations remain BF16 and the KV cache remains FP8.
- Diagnostic/wrong-result probes remain off. Imports remain `math`, `typing`, `torch`, and `torch.utils.cpp_extension`. No new host synchronization, harness-frame access, network, process creation, or file I/O was found.
- The fresh-input and workload rules are nevertheless violated by B1, and B2/B3 are correctness failures.
- Apache-2.0 compliance is good: source and copyright attribution are retained at `:3-5`, prominent change notices at `:7-18`, and the embedded license body at `:21-221` matches `h200/vjeux_cmp/vjeux/LICENSE` exactly.

The prior upstream residuals (role-split `__syncthreads` sanitizer report and small atomic-merge bitwise drift) are unchanged because the CUDA bytes are unchanged.

## Validation performed

- Target MD5 matched before and after review.
- `python3 -m py_compile`: **pass**, via `dev/gpurun`, with bytecode directed to `/tmp`.
- CUDA 13.4.92 compile with `-gencode arch=compute_90a,code=sm_90a -DOKC_SM90=1`: **pass**, via `dev/gpurun`; warnings only, object `/tmp/kimi_hard4_review/hard4.o`.
- No `okc` command and no GPU execution were used. The judge result above is reported from the frozen notes, not independently reproduced.

## Required direction before reconsideration

Remove the route or redesign it so padded execution never resizes or writes unrelated caller cache rows. Any private padded cache must preserve fresh-input graph semantics and copy the specified real new K/V entries back to the caller's original slots; alternatively, change the kernel to suppress global stores for padded queries so no appended scratch rows are needed. Remove pointer-based storage-generation memoization. The correctness gate must include judge-style graph replay with fresh copied inputs for every `q_len` 2–7, page sizes 1 and 64 (and another supported size), varied shape sequences that exercise pointer reuse, and checks that all non-`cache_loc` input bytes and tensor shapes are unchanged.
