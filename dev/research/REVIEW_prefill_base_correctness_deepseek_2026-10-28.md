# Independent pre-submit correctness review — prefill_layer base (`cand_vj_base.py`)

**Verdict: BLOCKER.** One live memory-model defect on the hottest path (the fused MoE weight ring's
consumer-side WAR proxy fence is compiled out), inherited from upstream and identical to the K2 class already
fixed in `problems/decode_layer/rebase/make_h1.py`. Everything else I could audit is consistent: no live
two-PC `bar.sync`, the global-proxy handoff for the in-grid GEMM1→GEMM2 dependency is present on both sides,
empty key-splits are guarded in every pipeline and both merge kernels, per-call state is zeroed in-kernel, and
the file is byte-identical to the pinned upstream except for a `prepare()` timing print.

File under review: `problems/prefill_layer/rebase/cand_vj_base.py`
md5 `9a3884c8f5ac016e35815c6e7c337851`, 7,049 lines, git `0a880a6` ("Frozen: … prefill base").
Method: static audit of the embedded `_CUDA_SRC` and of the Python glue, plus the stored run artifacts.
Read-only: no `okc`, no candidate import, no edit to the frozen file. Line numbers are file lines; the CUDA
offset is `file_line - 945`.

Evidence base: `problems/prefill_layer/rebase/profiles/cand_vj_base.76bc6f9c3f55495d.{json,txt,log}`
(5/5 tests, speedup 1.7917× [1.765, 1.819], `prepare_s 54.248`, `score_us 216219.57`) and the partial
`synccheck` job `0211` (sliding q_len 300 and full q_len 753 only). No fresh GPU evidence was produced by this
review.

---

## Findings

### P1 — MoE weight ring: generic (LDS) reads of a TMA-filled stage are released with no proxy fence

**Where**

| what | lines |
|---|---|
| `#define MOE_PROXY_FENCE 0` — "not needed for a WAR on generic reads" | 970–972 |
| the comment that states the requirement ("compute-sanitizer racecheck flags the slot reuse without it") | 1043–1045 |
| `rel_sync()` — compiles to nothing (`MOE_SYNCWARP_RELEASE 0`) | 1046–1051 |
| `slot_proxy_fence()` — compiles to nothing while `MOE_PROXY_FENCE` is 0 | 1052–1056 |
| consumer generic loads of the packed codes/scales (`uint4` / `uint2`) | 1701–1702, 1765–1766, 1778–1779 |
| consumer releases of the slot, each preceded only by `rel_sync()` | 1737, 1749, 1841, 1853, 1857, 1875, 1891 |
| producer `mbar_wait(empty)` → `slot_proxy_fence()` (no-op) → `mbar_expect_tx` → `bulk_g2s` | 2524–2533 |
| same idiom, dead instantiation | 1368 (`consumer_tile`), 1472/2086 |

**Trigger** — every item that streams at least one weight stage, i.e. every GEMM1 and GEMM2 item of every timed
call (`MOE_MODE_SMALL = MOE_MODE_LARGE = "fused"` → `moe_fused_persistent`, which calls
`consumer_item<N, MOE_CB>` at 2692–2724). It is not shape- or tail-specific; it is the steady-state ring.

**Why it is wrong** — the consumers read the weight codes and scales of a stage with ordinary `ld.shared`
(`uint4 nwq`, `uint2 nsc`), then hand the stage back with `mbar_arrive` (per-lane, because
`MOE_ALLLANE_RELEASE 1`). The producer then refills that stage with `cp.async.bulk` — the *async proxy*.
`mbar_arrive`/`mbar_wait` order accesses **within the generic proxy**; they do not order generic reads before
subsequent async-proxy writes to the same bytes. PTX requires
`fence.proxy.async.shared::cta` between them, executed by the thread that releases the stage (here: every
reading lane, since every lane arrives). The file's own comment at 1043–1045 says exactly this and says
racecheck reports it; the switch that would implement the fence is off, and the one call site that exists
(2524) is on the producer side *after* the empty-barrier acquire, which is the wrong thread — it can only order
the producer's own generic accesses, not the consumers' LDS reads.

This is the same defect the team fixed as K2 in `problems/decode_layer/rebase/make_h1.py` ("Consumer-side WAR
proxy fence (`fence.proxy.async.shared::cta` by every reading thread) before each release of a TMA-filled
shared-memory stage that was read with generic loads, ahead of a bulk-async refill"), where the fix was
explicitly per-reading-lane. Here it is present, live, and universal.

**Severity** — P1. Failure mode is silent (a stage refilled while a previous-phase LDS read is still in flight
→ one k-block of weights or scales from the wrong item), it is not deterministic, and the smoke tests do not
see it: no test compares prefill MoE weights at k-block granularity, and `synccheck` models `bar.sync`
divergence, not proxy ordering. A 1.79× PASS run is no evidence of absence, and the same argument is why the
team treated K2 as a hard fix elsewhere.

**Fix direction** — make the release path fence, i.e.

```c
DEVI void rel_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // every releasing lane orders its own LDS reads
#endif
}
```

and keep `MOE_ALLLANE_RELEASE 1` so each lane's own reads are covered. Optionally also set `MOE_PROXY_FENCE 1`
(the producer-side fence at 2524 becomes real, which is harmless belt-and-braces). Measure: it is one fence per
lane per stage release; the comment at 1050 already measured `__syncwarp` at that point as expensive, so a
fence needs its own timing. If the fence turns out to cost too much, the alternative is to read the codes and
scales with the async proxy that already produced them — but that is a rewrite, not a flag.

Note on scope: on the H200 the *attention* K/V stages are read only by `wgmma`, whose operands come from the
async proxy (`kst[`/`vst[` generic reads exist only in `emul_qk` at 4123 and in the `#else` sm80 branches at
4321/4767), so `release_stage` (4787–4790) needs no WAR fence there. This finding is MoE-only; it is one entry,
not two.

---

### P3 — `moe_gemm_kernel`: `__syncthreads()` from two role-split PCs (latent)

`moe_gemm_kernel` (1428) has `__syncthreads()` in producer branches (1462, 1496, 1503) and in consumer branches
(1516, 1537, 1538). A full-CTA `bar.sync 0` reached from different instructions by different warps only
"works" because 128 producer + 256 consumer threads add up to the full CTA at barrier 0, and because the two
sides happen to arrive the same number of times. This is the K1 shape (aligned `bar.sync` from two PCs); it is
inert only because `MOE_MODE_* = "fused"` means this kernel is never launched. Same for
`moe_gemm_persistent` (2034). Fix: delete, or use `named_bar_sync` per role if it is ever revived. P3 on the
frozen file; a real trap for anyone who flips `MOE_MODE_*`.

### P3 — `qk_prep_kernel` reads `pos` / `loc` / `k_scale` / `v_scale` before `pdl_enter()`

3389–3391 (`pf = pos[t]`, `lrow = loc[t]`) and the `if (tid < 16)` body's `*ksc` / `*vsc` are read before
`pdl_enter()` at 3392, with the comment "positions / cache rows are inputs, not the predecessor's results".
That is true today only because the immediately preceding stream op is never launched with the PDL attribute
(the qkv GEMM via `torch.mm` / LT, and host-side `torch.tensor` fills). `OKC_PDL` is 1 (946), so any future
edit that inserts a PDL-launched kernel between `_mm(st, data["attn_input"], "qkv")` and `qk_prep` would make
this read stale `cache_loc` and **write KV rows to the wrong cache slots**. Cheap hardening: move
`pdl_enter()` above those two loads (it costs one `griddepcontrol.wait`, and the loads it protects are already
in the same warp).

### P3 — dead variants whose missing `pdl_enter` is currently harmless

`attn_combine_kernel` (5996) is the one kernel with no `pdl_enter`/`pdl_wait`, and it is never launched
(`nsplit > 1` always goes to `attn_combine2_kernel`, which does call it at 6029; and `nsplit == 1` writes the
output directly). `boundary2_kernel` (3243) likewise has none and is superseded (`_boundary2` is commented out
at 6537). Both are reached through plain `<<<>>>` (CPP 786 / 729), so they do not get the PDL attribute and the
missing wait is not a bug. Worth listing because they are the kernels a reader will assume are live:
`attn_fwd_sk_kernel` (5752, `ATTN_SK` all 0), `attn_prep2_kernel`, `moe_gemm_kernel`,
`moe_gemm_persistent`, `attn_combine_kernel` and `boundary2_kernel` are all dead in the frozen configuration.

---

## Verified clean (with the evidence)

1. **No live K1 (two-PC aligned `bar.sync`).** `named_bar_sync` is `bar.sync %0,%1` (1078). Every live
   non-full-CTA barrier is block-uniform at both PCs: `named_bar_sync(1, 128*NWG)` (5505, Q staging, consumers
   only, 384/512 threads), the exp-turn pair `bar.sync 4+wg, 256` + `bar.arrive 4+next, 256`
   (4212/4240, 4541/4553, 4597/4607, 4687/4699, 5092/5115), `named_bar_sync(1, 256)` at 2664, and the attention
   producer's early `return` at 5476/5850 *before* the consumer barriers at 5505/5863 (so a producer warp never
   reaches a consumer barrier). The `__syncthreads()` census (1462…5810) puts all 25 sites in block-uniform positions:
   the gather pad-fill early return is on `blockIdx.x` (2940–2946), the `attn_prep` `part` filter is on
   `blockIdx.x` (3727), `red[]` reductions are unconditional, and `moe_combine`'s `if (k0) __syncthreads()`
   (3205) has a block-uniform trip count `nl`. Hardware barrier ids never collide with the mbarrier *addresses*
   in `bars[]` (different mechanisms).
   Coverage limit: `synccheck` job `0211` verified only sliding q_len 300 and full q_len 753
   (`SYNC_DONE ok=True`), and the page-64 outlier launch never finished — so the clearance here is static
   (barrier census) plus partial dynamic. Do not read it as exhaustive.

2. **Empty key-splits are safe**, which matters because `nsplit > 1` really happens (`_attn_splits` at 6830
   returns up to `nmax` for small `B*L`). `per = ceil(ntiles/nsplit)` makes the last split(s) empty
   (`t_begin > t_end`, 5406–5413). Every consumer pipeline returns immediately on `tb > te`
   (`attn_pipe` 4857–4859, `attn_pipe_eq` 4921–4923, `attn_pipe2` 4994–4996, `attn_pipe3` 5209–5211,
   `attn_pipe2h` 5346–5348), so no `mbar_wait` on a stage the producer never fills; the producer's loop
   `for (t = t_begin; t <= t_last; ++t)` issues nothing for an empty range (`DUMMY` requires
   `PIPE && RRS && ATTN_EARLY_QK`, and `ATTN_EARLY_QK` is 0). The epilogue still writes that split's partials
   with `m = -1e30, l = 0`, and both merges skip `l == 0` (5646 in the ATTN_MERGE epilogue, dead here; 6054
   in `attn_combine2_kernel`, live), so no uninitialised `ws` is ever consumed and no `v_scale / l`
   divide-by-zero is reachable for a live token.

3. **The global-proxy handoff for the in-grid GEMM1→GEMM2 dependency is present on both sides** — this is the
   MoE-hard2 P1 class, and it does *not* recur here. Writer (publisher warp, 2580–2585): for bulk tiles
   `cp.async.bulk.wait_group 0` then `fence.proxy.async.global` then `fence.acq_rel.gpu` then `atomicAdd(done)`;
   for row tiles plain stores then `fence.acq_rel.gpu`. Reader (GEMM2 items, 2494–2511):
   `ld.acquire.gpu` on `fa.done[tile]` then `fence.proxy.async.global` before any `bulk_g2s`.

4. **Shared stores → bulk s2g are fenced**: 1948 (`fence.proxy.async.shared::cta` before `enqueue_out`), and
   5503/5882 for the attention Q staging (generic `uint4` stores into the SW64 Q buffer, then the `wgmma`
   descriptor reads it). 5492–5505 is the exact pattern that 1046–1056 is missing on the MoE side.

5. **No cooperative launch, and none needed.** Launches go through `okc_launch` with
   `cudaLaunchAttributeProgrammaticStreamSerialization` only (682–694, 795–813). The only in-grid cross-CTA
   wait is `fa.done[tile]` (2506–2511), fed by GEMM1 items taken from the work counter (2489–2492): a claimed
   tile is owned by a resident CTA that needs no help from any other CTA to finish, so progress does not
   depend on co-residency (this holds even though the grid is `multi_processor_count` with 1 CTA/SM). Matches
   NOTES.md; the conclusion does not rest on the 1-CTA/SM accident.

6. **State across calls.** `zb` (counts | work counter | tile done) is zeroed inside `boundary_kernel` block 0
   for every mode (3457–3460), ordered before `moe_route` by the side-stream fork/join
   (`side.wait_stream(main)` 6501, `main.wait_stream(side)` 6518). `data["stream"]` is **not** mutated by the
   attention boundary in MODE 1 (`if constexpr (MODE != 1)` at 3533 skips the `sout` store; only `rio[row]` and
   `nout` are written), and MODE 2 rebuilds the same fp32 stream with the same expression
   (`__fmaf_rn(av, s, bv * (f * r1p))`, 3487–3489) from `rio[row]` written by MODE 1 — both after
   `pdl_enter()` (3457), so the ordering is explicit. No cross-call buffer is left holding call-dependent
   state: `q8`, `h`, `stream2`, `ws` are per-call `torch.empty`, and `rio`/`zb` are recomputed each call.

7. **Precision / provenance.** Router keeps BF16 hi+lo with an FP32 result (`prepare` 442–445, `_mm` 6277);
   norm weights stay BF16 (`1 + w`); `MOE_FAST_SCALE` is only emitted when `fast_scales` validates (455,
   6090); GEMM accumulators are FP32 and attention output is BF16 after FP32 softmax/normalisation. I found no
   place where the timed path stores weights or activations below the TASK.md allowance. `_CUDA_SRC`, `CPP`,
   `GLUE`, `LT_CPP`, `LT_GLUE` and the two `MOE_MODE_*` strings are **byte-identical** to
   `h200/vjeux_cmp/vjeux/muse_prefill_layer.py` (raw string equality for all 8 literals); the only AST
   difference in the whole file is `prepare()`, which adds a `perf_counter` and the `prepare_s=` print. So the
   "unmodified kernel" claim holds, and every finding above is inherited from upstream rather than introduced
   by the rebase.

8. **Apache-2.0.** The full Apache License 2.0 text is reproduced verbatim in the 210-line header comment
   (normalised substring match against `h200/vjeux_cmp/vjeux/LICENSE`), with the copyright/attribution block
   above it.

---

## Risk notes (not defects, but relevant to submitting this file)

- **`prepare` time.** Observed 54.2 s against the 300 s cap, with attention tuning skipped by `ATTN_FIXED`
  (6826) — and the pin is validated (`all(v in ok ...)`, 495), so a missing variant falls back to tuning
  rather than failing. The cap risk is therefore a slow compile host, not this file's logic.
- **The scored shapes are partly outside the correctness tests.** The timed set is
  `LT_TOKENS = (753, 3012, 16384)`; the five tests are 300 / 753 / 1506 / 600 / 4096. So T = 3012 and
  T = 16384 are never compared against `reference.py`, and with `BND_RC_MIN_T = 8192` the whole
  `boundary_rc` MODE 1 + MODE 2 rebuild only runs at the scored 16384. That path is bit-exactness-sensitive by
  construction (3486–3489 vs 3533) and its only evidence is the timing run, which does not check output.
  Before this file becomes a submission, do one local numeric comparison at 3012 and 16384 (full and sliding)
  against `reference.py`.
- **Nearby shapes.** Any token count other than `LT_TOKENS` falls back to `torch.mm` (6201) — a large
  performance cliff, not a correctness one. `_attn_splits` uses only config/shape and contains no `.item()`
  (6830–6847), so nothing in that path forces a host sync inside the timed call; the only `.tolist()` in the
  file is in `_attention_fallback` (6347), which is testing-only. Page handling in `attn_prep` is generic
  (`page_table[b*max_pages + pos/page]*page + pos%page`, 3742) and `qk_prep` writes cache rows by
  `cache_loc`, so no page-size-specific constant was found — but the page-64 synccheck run never completed, so
  dynamic barrier coverage for those shapes is missing.
- **`synccheck` coverage** is the main gap in the "no two-PC defect" clearance: two shapes out of the set.
  The static census in §1 is what the clearance actually rests on.

---

## Suggested disposition

1. Apply the `rel_sync()` fence (P1) and re-time the MoE span; if it costs, consider `MOE_PROXY_FENCE` on the
   producer as the cheaper false-negative-free variant only after a racecheck run shows the slot reuse clean.
2. Move `pdl_enter()` above the `pos`/`loc` loads in `qk_prep_kernel` (P3, one line).
3. Validate 3012 / 16384 numerically before submitting anything derived from this base.
4. Do not flip `MOE_MODE_*` away from `"fused"` without deleting `moe_gemm_kernel` (P3).
