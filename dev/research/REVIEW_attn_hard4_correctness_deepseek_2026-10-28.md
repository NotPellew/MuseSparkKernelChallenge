# Independent correctness review — `problems/attention_decode/rebase/cand_vj_hard4.py`

- **Role**: independent pre-submit correctness review. I read no other review of `hard4`, and I ran no `okc`
  command (the provenance below is derived from the recorded content hash, not from `okc`).
- **File**: `problems/attention_decode/rebase/cand_vj_hard4.py`, md5 `fb98ce3132e2452e26600492be48f010`
  (verified locally, 5502 lines, `python -m py_compile` → rc 0).
- **Provenance**: `sha256("muse_attention_decode" \0 "NotPellew" \0 bytes)` =
  `5d5310c27ace8c0d2cc9f8cfc3d9b6b4a19f25b1b188272bc88f4b3dc7c63b1a`, i.e. **byte-identical to the bytes that
  scored check `5d600ee2b2e44059`** (2.5660× [2.527, 2.604], 16/16) in `rebase/NOTES.md`.
- **Base**: `rebase/cand_vj_base.py` md5 `5c05547772c26067c09f69a5276f0a09`. **hard3**: md5
  `8c222e4322b21dd8276caeada0aea432`. **Upstream**: `h200/vjeux_cmp/vjeux/muse_attention_decode.py` md5
  `b6fe4c7a60aa863dcccf7e3676c6ed97` (vjeux okc-2026 `3fa2f6b8c529a1107581dda54cfbb0b818223437`, Apache-2.0).

## VERDICT: **BLOCKER — scoped to the new `q_len` 2–7 route.** The `q_len` 1/8 bytes are CLEAN.

Nothing in the scored path changed. Every line of scoring/numerics code on the `q_len` 1 and 8 paths is
byte-identical to twice-reviewed upstream (structurally established in §1, including SASS), the recorded
2.5660× depends only on those bytes, and the −1.11 % versus hard3 sits inside the 2 % judge band as
`NOTES.md` says. The **only** new code is the `q_len` 2–7 route, and it is not safe to ship:

- **F1 (blocker)** it **resizes the caller's `k_cache` and `v_cache`** — a harness-owned input tensor's shape and
  storage — on the first call for every `q_len` 2–7 shape. Under the fresh-input refresh idiom this repo's own
  judge-alike documents as the judge's (`harness_ad.graph_check`: "as the judge does", `_copy_into` =
  `dst.copy_(src)`), the next refresh raises `RuntimeError` (demonstrated in F1) — and that is reachable on
  `harness_ad.NEARBY`'s own `q_len 4` shape (`batch 2, ctx 120000, ...`, line 56), which the final review reruns.
- **F2 (high, demonstrated reachable)** the `(data_ptr, numel)` scratch record is **unsound against allocator
  address reuse**: a fresh cache whose page count differs by exactly `ceil(3072/page)` is handed the recycled
  address, the record hits, and the 3,072 padded rows then land **inside the new cache's real pool** and are
  zeroed (demonstrated on this machine's allocator, F2).
- The route buys **nothing on any scored shape** (the judge's 16 tests and 12 scored shapes are all `q_len` 1/8,
  and `_q8_ok` is unreachable for them). Recommendation in §7: revert the route and resubmit the hard3-equivalent
  bytes; that is a 3-line `kernel_fn` change plus deleting the new helpers.

---

## 1. Diff inventory: what actually changed

Three independent views, all agreeing.

**(a) Textual diff hard4 vs hard3** (`diff -u`): 4 hunks — the header comment (4 added lines), the
`load_inline` name (`okc_attn_v298h3` → `okc_attn_v298h4`), and one added block of 86 Python lines
(`_PAD`, `_SCRATCH`, `_pad_buf`, `_range`, `_scratch_base`, `_q8_ok`, `_launch_q8`) plus the new `kernel_fn`
dispatch. **`CUDA_SRC` is byte-identical to hard3** (sha256 `461a2139c675b8083f7d758c3dca76b28efed00eaaec74b1bc9923bed548da91`
in both), `CPP_SRC` identical to upstream (`efae8977…`), `_launch`, `_plan`, `_TUNED`, `_supported`, `_fits`,
`_fallback`, every `OKC_*` Python flag and `LOG2E` unchanged.

**(b) Python AST + literal multiset** (`ast.dump` with long strings hash-replaced, plus every `Constant`):
`base` vs `upstream` → **identical AST and identical literal multiset** (base differs only in comments: the
Apache header). `hard3` vs `base` → the two changed constants only (`CUDA_SRC`, the module name).
`hard4` vs `hard3` → the only differing literals are the new helpers' constants and the new module name
(`okc_attn_v298h4`); no pre-existing function's AST changed except `kernel_fn`.

**(c) CUDA source vs base** (`diff` of the extracted `CUDA_SRC`): exactly one added line, the K2 fence
`fence_proxy_async();` in the `TMAPG_ON` producer page-index ring (base line 1873). Nothing else — no precision
change, no math change, no merge change, no new argument.

**Compile check (sm_90a, `dev/gpurun`, nvcc 13.4.92, `-gencode arch=compute_90a,code=sm_90a -DOKC_SM90=1 -O3`)**:
rc 0, 20 kernel instantiations, and **every one keeps the base file's register and barrier counts**
(`<1,false,11>` 120/1, `<8,false,15>` 96/16, `<8,false,11>` 112/16, `<8,false,3>` 121/16, `<8,true,0>` 80/16,
`<1,true,0>` 128/3, …). `cuobjdump -sass` on both objects: **19 of 20 functions are byte-identical to base**;
only `<1,true,0>` differs, and its only semantic addition is one `FENCE.VIEW.ASYNC.S` (3 → 4).

So the kernels the new route launches (`<8,false,*>` per-request builds and `<8,true,0>` flat) are **bit-identical
SASS to upstream**. The route is a pure host-side remapping; all of its risk is in the host code.

## 2. What the `q_len` 2–7 route does, and why the remapping is sound

`kernel_fn` sends `2 ≤ q_len ≤ 7` (with the same layout guards as `_supported`) to `_launch_q8`, which

1. copies the caller's `qkv` `[B,L,Q]` rows into a cached `[B,8,Q]` buffer and **zeroes rows `L..7`**;
2. grows `k_cache`/`v_cache` by `ceil(3072/page)` pages (`= 3072` rows) and takes the first appended row
   `orig = total*page` as the scratch base;
3. builds a padded `cache_loc` `[B,8]`: real slots for `j < L`, `base + b*(8-L) + j` for the pad;
4. calls the unchanged `q_len 8` launch with `q_len=8` and returns `out[:, :L].contiguous()`.

I verified the kernel-side preconditions this relies on, in the shipped bytes:

- **Per-query causal bound.** The L=8 paths mask with `pj = seq + <block row>`,
  `vhi = min(end-1, pj)` (flat: `seq + 2*wsub + hf`, `:3032-3033`; per-request: `:3530-3531`). So real query
  `j < L` sees keys `≤ seq+j` only; the pad rows at positions `seq+L … seq+7` are `-INFINITY`-masked for every
  real query. `end` becomes `seq+8` instead of `seq+L`; that is the only semantic difference the real rows see.
- **No page-table / cache OOB from the padded positions.** Page indices are gated
  `pos < cache_end` with `cache_end = min(end, seq)` in *both* page-index paths (`load_pages`, `fetch_pages`
  window clamp `pt_lim = (B*max_pages+3) & ~3`), and rows at `pos ≥ seq` are served from `S.kn`/`S.vn`, never
  from the cache. `n_keys = seq + L - lo` and the flat prefix sum `cum[b+1] = cum[b] + seq + L - lo` are
  computed on-device from `seq_lens`, so no plan-side `max_pages*P` bound is violated.
- **New-row writes go where they should.** The cache write is `if (pos >= start && pos < end) row = S.cloc[jj]`
  (`:2458-2462`), `jj` being the block row. Real rows are written to `cache_loc[j]` exactly once (splits
  partition `[lo, seq+L)`), pad rows to scratch. The pad rows are the zeroed qkv rows → `rms(0)=0` →
  `e4m3(0) = 0`, so the scratch rows receive FP8 zeros (not NaN/Inf).
- **Real rows are numerically the same as a native `q_len=L` run**: the same keys, the same per-row masks, the
  extra `-inf` entries contribute `0.0` to `l` and `fmaxf` ignores them; `fin_nc1` guards `lc > 0` and the pad
  rows' `gate=0` gives `sigmoid(0)=0.5` → finite garbage in rows that are sliced off.
- **Scratch range.** `base + b*(8-L) + j ≤ base + 3071`, and `B*(8-L) ≤ 512*6 = 3072 = _SCRATCH_CAP`; `page 1`
  and `page 64` both append exactly 3072 rows; my host probe confirms rows are unique and inside
  `[orig, orig+3072)` for `page 1` and `page 64` (F1).

## 3. Findings

### F1 — BLOCKER. The route resizes a harness-owned input tensor (`_scratch_base`)

`_scratch_base` calls `k_cache.resize_((total+extra_pages, page, hkv, dim))` and the same on `v_cache`. That is a
**visible mutation of `data["k_cache"]`/`data["v_cache"]`**: shape `[T, page, hkv, 64] → [T+extra, page, hkv, 64]`,
a reallocated storage, and a full device-to-device copy of the old contents (the growth is one-time per cache).

Evidence (CPU tensors, real `cand_vj_hard4.kernel_fn`, `_launch` stubbed out; `/tmp/opencode/h4/host_probe.py`):

```
--- batch 2 ctx 300 full q_len 4 page 1
PASS out shape/dtype (2, 4, 1024) torch.bfloat16 contiguous=True
PASS caller cache grew by scratch rows  pages 608 -> 3680, rows 608 -> 3680, extra_rows=3072
PASS real cache rows untouched by the host path
PASS pad qkv real rows / pad qkv pad rows zero
PASS pad cache_loc real rows / scratch rows in range [608, 615] vs [608, 3680) / unique
PASS second call does not grow again 471040 -> 471040
FAIL harness copy_ of a fresh input set after growth
     RuntimeError: The size of tensor a (3680) must match the size of tensor b (608) at non-singleton dimension 0
PASS reference.collect on the grown cache
```

(the same four shapes — `page 1` and `page 64`, `full` and `sliding`, `L` 2/3/4/7 — give the same result). So the
mutation itself is consistent, `reference.collect`/`ref_kernel` still work on the grown tensor
(`view(-1, hkv, 64)`), **but any harness that refreshes the captured input buffers with `copy_` fails**. That is
exactly the pattern `problems/attention_decode/harness_ad.py:140-164` documents as "as the judge does", and it is
the pattern the `dev/research` replay drivers use (`kimi_r9b_replay.py`, `kimi_r10e_replay.py`, …: "copied fresh
inputs into the captured tensors"). The
team's own `rebase/qlen_graph.py` does **not** exercise it: it replays with the *same* `data` dict and no fresh
input copies, so `QLEN_GRAPH_OK` cannot see this. The repo's judge-alike does, on a shape it already lists:
`harness_ad.NEARBY` (`harness_ad.py:52-62`) contains **`batch 2, ctx 120000, heads tp8, layer full, page 1,
q_len 4, dist soft`** (line 56) — a route shape — and `main` runs `graph_check` for every shape when `--graph`
is passed (`:204-205`). So `python harness_ad.py --set nearby --graph` raises on the first replay after warmup,
before any timing. This is the same script whose docstring says the copy-into pattern is "as the judge does",
and `NEARBY` is what the final review reruns. F1 is therefore not a hypothetical harness style: it is the
repository's own documented judge-alike on its own published nearby shape.

Failure modes, all on `q_len` 2–7 shapes only:
1. shape-preserving `copy_` refresh (the repo's documented judge idiom) → `RuntimeError` out of the harness;
2. a harness that checks input shapes/bytes against what it generated → mismatch;
3. if the growth happens **inside** capture (capture-on-fresh-inputs), the `resize_`'s full-cache copy is
   captured and replayed every repetition — a per-replay copy of the whole cache on that shape (≈ 8-30 µs at
   ctx 120 k-1 M, i.e. exactly the "much slower nearby shape" the final review looks at). Capture itself does
   not fail: I verified on torch 2.14.1+cu130 that a `resize_` with a reallocation captures and replays fine
   (`/tmp/opencode/h4/capture_probe.py`), so this is a performance/behaviour hazard, not an error.

Note this is *not* rule-gaming — the scratch rows are outside every real pool row the page table can reach, the
grow happens inside `kernel_fn`, and nothing derived from `data` is cached — but it is a harness-visible
side effect on an input, and the rules' "fresh inputs" clause is about inputs the harness owns.

### F2 — high. The `(data_ptr, numel)` record is unsound against address reuse (demonstrated)

`_SCRATCH[k_cache.data_ptr()] = (orig, k_cache.numel())` and the guard `rec[1] == numel`. The code comment says
"A fresh cache never has that numel" — **that is false**. The grown numel is
`(T + ceil(3072/page)) * page * hkv * 64`; a *fresh* cache of a different shape with
`T2 = T + ceil(3072/page)` pages has exactly that numel. My allocator probe
(`/tmp/opencode/h4/alloc_probe.py`, local GPU, same `_scratch_base` code) hit it:

```
T1=   4096 page= 64 grown_pages=   4144 ptr_reused=True stale_base=True base=262144
     scratch_rows=(262144, 265215) real_rows=265216 scratch_inside_real_pool=True *** HOLE ***
```

i.e. the freed, grown tensor's block is handed to the fresh cache (same size ⇒ same block), the record hits,
`_scratch_base` returns the *stale* base `4096*64`, and the 3,072 padded rows then lie **inside the new cache's
real rows** — the kernel writes FP8 zeros over 3,072 real cache rows (which that call's page table may reference),
so the call can read them before/after the write non-deterministically and disagree with the reference. The
coincidence is only in *pages*: `T2 = T1 + 3072` for `page 1`, `T2 = T1 + 48` for `page 64`, `+192` for `page 16`
— not exotic for a nearby-shape suite that tries several contexts. The fix is one line: record a weakref to the
tensor (or its storage) and require it to be alive and to still own `data_ptr`; `id()` was rightly abandoned after
job `0200`, but a weakref is exactly the identity test that `(ptr, numel)` is standing in for.

### F3 — nit. Coverage of the route is page 1 / tp8 / fixed spread only

`rebase/qlen_gate.py` and `qlen_graph.py` (recorded `QLEN_OK`, `QLEN_GRAPH_OK`, `SOAK_ALL_OK`) cover
`q_len` 2–7 on `page 1`, `heads tp8`, default `spread fixed`, plus `dist edges/soft/coherent`. No `page 16/64`,
no `heads dp`, no `kv_scale 0.015625`, no `spread mixed/agentic` for this route. I checked those paths by reading
(§2) and host-side with the stub (`page 64` and `page 1`), and they are shape-agnostic, but they are not gated on
the H200. In particular the `B=1, page 1` case selects the `OKC_SPEC` build, whose speculated
`seq = max_pages - 8 = longest + L - 8` is short by `8-L` for a `fixed`-spread request, so that shape always takes
the speculative pass and then the real one: **correct, but ~2× the work**. With a non-`fixed` spread and `B=1`
the speculative pass can read page-table columns that are `-1` and index cache row `-1`; that is an *inherited*
upstream hazard (the same shape with `q_len 8` and a shorter-than-`longest` request has it), not new, but hard4
widens the set of shapes that reach it.

### F4 — nit. Shared mutable pad buffers

`_PAD["qkv"]`/`_PAD["cloc"]` are keyed by `(B, 8, Q)` and `(B, 8)`, so two `q_len` 2–7 graphs with the same `B`
share one `buf`/`clb`. It is safe here because the copy/`clb` fill is inside each captured graph and the judge
replays serially on one stream, but it makes concurrent replays on two streams (or a re-entrant call) wrong. The
inherited `_WS`/`_CL`/`_NUM_SMS`/`_MOD` globals already assume one device/stream (nit N7 of the hard review).

### F5 — nit. `_scratch_base` raises instead of falling back

`k_cache.dim() != 4` or `v_cache.shape != k_cache.shape` → `RuntimeError` from `kernel_fn` (no fallback to
`_fallback`). `generate_input` always builds 4-D matching caches, so it is unreachable for the judge's inputs, but
a defensive `return None → _fallback` would be cheaper than a run failure.

### F6 — nit. Documentation

The header says "Padded K/V is stored in scratch rows appended to the cache", which is accurate but does not say
that appending **changes the shape of the caller's tensors** (the harness-visible part, F1). The `_SCRATCH`
comment's "A fresh cache never has that numel" is the false premise behind F2. Everything else in the header
(K2 only, no K3, no K5, `n_splits` 252) matches the bytes.

## 4. Hang analysis (no cooperative launch)

hard4 = hard3 = upstream + K2: **there is no `cudaLaunchAttributeCooperative` anywhere** and no
`g_np_coopl`; cooperative-finalize grids are launched with the triple-chevron exactly as upstream. So the
answer is "same as upstream": the host `OKC_COOPGUARD` limits `q.coop` to the occupancy estimate, and every
in-grid spin is bounded (`SPIN_CHECK` → `spin_fail()` → `__trap()` after `2^24` polls; `mbar_wait` bounded to
`2^16`). The only unbounded waits are `mbar_wait_full`'s `bra` loops (upstream, producer/consumer hand-off), and
the new route changes none of the phases, stage counts, `ntiles` bookkeeping or barrier structure — it is the
same build with `L=8` and a different `cache_loc`. No shape can hang where upstream would not; a violated
assumption traps and fails the run rather than hanging. The `q_len` 2–7 route does add a *second* full pass for
`B=1, page 1` (F3), which terminates.

## 5. Rules and Apache-2.0

- **CUDA graphs / no host sync on the timed path**: unchanged. No `.item()`, `.cpu()`, `synchronize`,
  `cudaMemcpy` or `printf` on the timed path (the only `printf` is the `OKC_SPINDBG` give-up report, compiled out).
  The new code has no host sync either; `resize_`'s internal copy is stream-ordered, and it only runs on a
  cache's first call.
- **No allocating/branching on values in the timed call**: the pad buffers are allocated once per shape
  (warmup), the per-call temporaries (`out`, the `clb` fill) are captured once; `_q8_ok`/`_launch_q8` branch only
  on shapes and `config`.
- **Fresh inputs / no caching derived from `data`**: the pad buffers hold the *current* call's copy, rewritten
  every call; nothing is reused across calls except the grown *cache capacity* and the `(ptr, numel)` record.
  (That record is F2's problem, not a caching-of-results problem.)
- **Precision**: no change — the route launches the identical upstream kernels, KV stays FP8, Q stays E4M3.
- **Camouflage checks**: no `os`, `sys`, `subprocess`, `socket`, `inspect`, `open`, `environ`, `eval`/`exec`,
  `sys._getframe`, no timing objects, no `prepare()`, no import of `reference`; imports are still
  `math`, `typing`, `torch` (+ `torch.utils.cpp_extension` inside `_build`, as upstream).
- **Apache-2.0**: `:1-18` keeps the source URL + commit, the file name, "Apache License 2.0", the copyright line,
  and an explicit change list that now includes the `q_len` 2–7 route; the full license text is retained.
  §4(b) is satisfied for these bytes. (N1 of the hard review — the stale "Not frozen" sentence — is gone.)

## 6. Hang/robustness of the route: what I could not verify

- I could not run the kernel on the H200 (no local sm_90a GPU; the local 5070 Ti is sm_120, so
  `-DOKC_SM90=1` + wgmma does not build). Kernel-level evidence for `q_len` 2–7 is therefore the team's
  `QLEN_OK` / `QLEN_GRAPH_OK` / `SOAK_ALL_OK` plus my code reading and the SASS identity with upstream.
- I could not observe the judge's actual fresh-input refresh, which is what decides F1's blast radius. Both
  plausible non-`copy_` styles (write values into the captured buffers in place; a pool of input sets) are safe
  for F1, but (c) is the one this repo's own judge-alike implements and documents.

## 7. Recommendation

1. **Do not keep the route as it is.** It contributes zero to the 12 scored shapes, and it can turn a nearby
   `q_len` 2–7 shape into a harness exception (F1) or, rarely, into zeroed real cache rows (F2).
2. **Cheapest safe action**: revert to the hard3 dispatch — delete `_PAD`, `_SCRATCH`, `_SCRATCH_CAP`,
   `_pad_buf`, `_range`, `_scratch_base`, `_q8_ok`, `_launch_q8`, and restore
   `kernel_fn = (if not _supported(cfg) or not _fits(data): return _fallback(data); return _launch(data))`.
   That reproduces the twice-reviewed, 2.5948×-class bytes; the extension name may stay `okc_attn_v298h4` (a name
   only costs a rebuild).
3. **If the route is wanted**, it needs (i) no mutation of the caller's tensors — which means a small kernel
   change instead (carry a `lnew` parameter: use it for `end`/`n_keys`/the new-row staging and the `p.qkv`
   row stride, so pad queries are outside `[start,end)` and no scratch rows are needed at all), and (ii) a
   storage-weakref identity in place of `(data_ptr, numel)`. Both need their own `okc check`, a graph replay with
   fresh inputs *copied into the captured tensors*, and the `page 64 / dp / kv_scale / spread mixed` coverage that
   F3 lists.
4. Whatever is chosen, the next graph gate should replay with fresh inputs copied into the captured buffers
   (`harness_ad.graph_check` / `dev/research/kimi_*_replay.py` style), not only with the same `data` dict as
   `qlen_graph.py` does.

---

**Artifacts** (outside the repo): `/tmp/opencode/h4/{h4_extract.py, host_probe.py, alloc_probe.py,
capture_probe.py, build_one.sh, inc/, base.cu, hard4.cu, base.sass, hard4.sass, hard4_build.txt,
base_build.txt}`.
