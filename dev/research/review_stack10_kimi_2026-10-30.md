# Independent pre-submission review: stack9 / stack10

**Verdict: CLEAN** — no BLOCKER, MAJOR, or MINOR defect found in the reviewed A2, V3, or V1z deltas.

Validation boundary: this was a read-only source/diff review plus CPU-only arithmetic checks and inspection of the cached sm_90a SASS. I did not run `okc` or any GPU workload. Runtime correctness and timing therefore remain to be established by the planned H200 gates; they are not claimed here.

## Scope and provenance

Verified the requested MD5 prefixes and exact diffs:

- Base `problems/decode_layer/stack/cand_stack8d.py`: `1c73881733467fb67222300e3d266b92`.
- `problems/decode_layer/stack/stack9/cand_stack9.py`: `79af7d41074e2750aeb8953ae4823312`.
- `problems/decode_layer/stack/stack10/cand_stack10.py`: `1c7a451ee56156b7d8ca58f37b3cdf97`.

I applied both generators' patches in memory, without writing files. `stack9/make_stack9.py` and `stack10/make_stack10.py` each reproduce their generated candidate byte-for-byte. The stack9 diff contains only the extension rename, V3, A2, and counter changes; stack10 contains only V1z and the module-name length guard.

## Findings

None.

## What I checked and found clean

### A2: token ownership, epochs, memory ordering, and progress

- **Every token is routed exactly once.** In `stack9/cand_stack9.py:10647-10672`, the top CTA's warp 0 routes token 0. CTAs `1..M-1` route their own token; if the top CTA is in that range, its warp 1 routes that token, avoiding both duplication and omission. Other warps do no selection. At `M == 1` the original four-warp schedule is retained. The `MT == 2` instances used above 16 tokens retain the old consumer routing path at `stack9/cand_stack9.py:11186-11193`.
- **The launch epoch is consistent across all fused instances.** The per-tile arrival records `qold` at `stack9/cand_stack9.py:10963-10970` and `stack9/cand_stack9.py:11155-11163`. Exactly the 32 tile finalizers increment the all-tiles counter on every fused launch, whether or not routing is armed, at `stack9/cand_stack9.py:10979-10986` and `stack9/cand_stack9.py:11172-11184`. The fused pooler configuration has `4096 / 32 = 128` CTAs (`stack9/cand_stack9.py:12670`), matching 32 tiles times four quarters.
- **No per-replay flag reset is needed.** `fused_cnt` is zero-initialized once at `stack9/cand_stack9.py:12914-12916`, then treated as monotonic state. The target at `stack9/cand_stack9.py:10659` and signed-difference comparison at `stack9/cand_stack9.py:10663-10666` use the same 32-bit modular arithmetic as the counters. I checked the epoch formula at ordinary values and at the all-tiles and signed-counter wrap boundaries; current-launch completion always differs from the target by zero and the prior value by `-32`. This is synchronization state, not cached input or output data.
- **The handoff publishes logits before selection.** Quarter partials are released before tile reduction; tile finalizers publish completed logits with `atom.add.acq_rel.gpu` (`stack9/cand_stack9.py:10971-10984`, `stack9/cand_stack9.py:11164-11180`). Waiters use `ld.acquire.gpu` before `__ldcg` logits reads (`stack9/cand_stack9.py:10661-10672`, `stack9/cand_stack9.py:10579-10587`). These are generic-proxy global accesses, so A2 introduces no generic-store-to-TMA-read handoff requiring a new async-proxy fence.
- **The spin does not require CTA co-residency.** Only non-top CTAs `1..M-1`, routing warp 0, spin (`stack9/cand_stack9.py:10652-10669`), and each has already performed its own quarter arrival. Tile finalizers do not wait for another tile. With PDL, a dependent cannot be released by an unscheduled primary CTA: every primary CTA must execute `griddepcontrol.launch_dependents` or exit. The consumer-side trigger is at `stack9/cand_stack9.py:11288`; in the O1 path it need not wait for that CTA's routing warps. Nevertheless, every primary CTA with an unfinished finalizer has already been scheduled and remains resident until those routing warps return. Dependent CTAs cannot evict it, so its finalizer can still run and release the waiters. Without PDL, ordinary stream completion supplies the same progress guarantee. The MoE also executes `griddepcontrol.wait` before reading routing or activations at `stack10/cand_stack10.py:8594-8598`.
- **No new predecessor-output load was placed above a PDL wait.** The added routing work remains after the existing wait at `stack9/cand_stack9.py:10833`; the V1z edit changes no PDL code.

### V3: bit-identical selection

- **The sigmoid expression and fallback are unchanged.** `stack9/cand_stack9.py:10591-10603` still evaluates `1 + __expf(-cur * constant)` and uses ordinary `1.f / y` outside the fast range. Infinity and every NaN encoding fail `np_rcp_fast_ok` and therefore take that original division path (`stack9/cand_stack9.py:10517-10527`).
- **The implemented fast sequence is the intended exact division sequence.** Inspection of the cached sm_90a SASS in `stack9/ext_cache/s9b_dl_okc_bf16proj_v86y4_90a/s9b_dl_okc_bf16proj_v86y4_90a.so` showed `MUFU.RCP`, `FFMA y*r-1`, `FADD.FTZ -e`, and `FFMA r*n+r`, matching the inline PTX at `stack9/cand_stack9.py:10521-10527`.
- **Tie order is preserved.** Each tree node chooses the right side only for a strictly larger key, so equal keys retain the lower `j` (`stack9/cand_stack9.py:10608-10617`). The cross-lane reduction still chooses the lowest expert id, and only that exact winning element is cleared (`stack9/cand_stack9.py:10618-10624`). I exhaustively compared tree and old linear per-lane selection on all 65,536 eight-element vectors over four key values, covering heavy ties; all winner keys and indices matched.
- **NaN/inf keys do not introduce a new comparison rule.** Both versions compare the same `np_rr_key` unsigned values, so even degenerate NaN cases follow the old choice. The routine always has 256 fixed candidates and selects eight (`stack9/cand_stack9.py:10575-10584`); a fewer-candidates-than-k case does not exist in this interface.
- **A2 does not change selection numerics.** It changes only which CTA/warp invokes the same deterministic routine on the same published logits (`stack9/cand_stack9.py:10672`).

### V1z: every affected shared-memory path fits

- **The new request covers the complete WS ring.** `okc_smem_bytes` now returns `base + xa` only for `OKC_SKSM && OKC_TINY && OKC_WS` (`stack10/cand_stack10.py:9053-9064`), and the macro is rejected for any other build at `stack10/cand_stack10.py:5685-5691`. On H200, `OKC_NS=3` and `UNIT_BYTES=36,864`, so the ring is 110,592 bytes; with the 36,736-byte aligned `Smem` base, the request is 147,328 bytes. `OKC_SKT == 8`, enforced at `stack10/cand_stack10.py:5683-5685`, means no x1 tail is included or needed.
- **TINY2 cannot produce a fat job for valid routes.** Each token selects an expert at most once, so at T=5..8 an expert has at most eight routes. The non-split rule creates a skinny job for `tot <= SK_T` and no fat job (`stack10/cand_stack10.py:5944-5952`).
- **MID explicitly splits every larger expert group.** `OKC_SPLIT` forces `nfj = 0` and creates `ceil(tot/8)` jobs of at most eight routes (`stack10/cand_stack10.py:5944-5967`). This covers the T=9 and T=16 edges as well as highly skewed routing where one expert receives every token.
- **The fat region is unreachable in both affected builds.** Any unexpected fat unit traps before `fat_stream` at `stack10/cand_stack10.py:8521-8532` and `stack10/cand_stack10.py:8565-8573`; it cannot silently access the removed allocation.
- **All remaining dynamic-smem accesses stay in the requested ring.** FAST1 pre-issues at most two slots at `stack10/cand_stack10.py:8636-8642` and writes slot `i` at `stack10/cand_stack10.py:8693-8710`. The WS helper and refill path address slots modulo `OKC_NS` at `stack10/cand_stack10.py:7518-7528`, `stack10/cand_stack10.py:7673-7692`, and `stack10/cand_stack10.py:7710-7738`. The separate x1 pointer used by non-WS skinny code is excluded from the WS call path at `stack10/cand_stack10.py:8550-8564`. The later xbuf reuse at `stack10/cand_stack10.py:8910-8913` is WGS-only and not present in these builds.
- **Both kernel instantiations are covered.** The launcher uses the same `sm` for `moe_fused<false>` and `moe_fused<true>` and sets both function attributes (`stack10/cand_stack10.py:9127-9164`). These T<=16 builds select `<false>` because `OKC_BIGM=64`, but the `<true>` instantiation has the same tiny-build fat trap and ring bounds.

### Module-name fix and challenge rules

- **The hash-shortened names are valid and deterministic.** `stack10/cand_stack10.py:9263-9268` produces 183 characters for names over the threshold, below CPython's 200-character lookup limit, while retaining a 12-hex-digit hash of the full original name. `hashlib` is imported during module initialization at `stack10/cand_stack10.py:15564`, before `prepare` can invoke `_ma_ext`; there is no top-level `_ma_ext` call.
- **No prohibited behavior was added.** The deltas add no host synchronization, input-value-dependent host branch, output caching, network access, or precision reduction. The only added host-side work is deterministic extension naming during the allowed prepare/build phase; no input or output computation is moved outside the timed call. A2 branches on token count and CTA id; V1z branches on compile-time build/shape configuration. The router still uses the original FP32 sigmoid/selection results, with an exact reciprocal fast path rather than a coarser approximation.
- **Nearby-shape behavior is structurally covered.** T=1 retains A2's original schedule; T=2..16 use A2; the 32-token fused instance retains consumer routing. MoE T<=4 and T>16 builds are unchanged, while T=5/8 and T=9/16 bucket edges use the audited TINY2/MID paths.

## Runtime confirmation still required

These are validation gates, not findings from this review:

1. Run the existing stack9 and stack10 bit-identity tests in both O1 states, followed by CUDA-graph replay soaks that interleave T=1, 2, 5, 8, 9, 16 and non-routing fused launches. Compare ids bitwise and outputs against the reference on every replay.
2. Exercise highly skewed routes at T=8 and T=16 (all tokens sharing local experts) and exact ties/inf/NaN in the standalone V3 unit test, comparing ids and weight bits against stack8d.
3. Run the planned synccheck/memcheck gates on the affected fused and MoE kernels, especially T=5, 8, 9, and 16, and inspect actual `cudaFuncAttributes`/launch smem for both MoE instantiations.
4. Confirm timing with the planned paired CUDA-graph A/B; V1z's smaller carveout and A2's extra polling can affect overlap even when device outputs are correct.
