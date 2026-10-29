# Independent correctness + legality review: `cand_stack_rw8_o1c_tgfinpf.py`

**Verdict: CLEAN.** No correctness or legality findings from source inspection.

Scope: read-only review of `problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py` against `problems/decode_layer/np2rr_v2b/cand_v2bw4.py`, the three generators, `problems/decode_layer/reference.py`, and the applicable task rules. The candidate MD5 is `0dbaf9eb25cf4e9f08db95fc457567c3`; the base MD5 is `7e60888d543edc5393147394516746db`. No compiles, GPU work, `okc`, or git writes were performed, and no other reviewers' reports were read.

The reported 2.1229x base result, the paired 0.9875 [0.9857, 0.9892] result, and the gate/soak outcomes are **CLAIMED**, not independently verified by this review.

## Findings

None.

## Verification by reading

### 1. Every diff hunk belongs to O1/o1c, rw8, or TG+FINPF

- TG is confined to the `OKC_UR`-gated MoE source and its TINY define: the four-range state and phase order (`problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:5653-5657`, `:5735-5739`, `:7437-7461`, `:7656-7700`, `:8542-8551`, `:8797-8803`) and `-DOKC_UR=1` (`:9200`). These match `problems/moe_w4a16/unitready/make_ur.py:79-237` as selected by `problems/decode_layer/tg_port/make_tgport.py:126-160`.
- FINPF is the existing pre-grid-barrier path enabled only by the TINY define (`problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:8863-8876`, `:8963-8987`, `:9201`).
- O1/o1c covers the one-shot host state and launch plumbing (`problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:10474-10502`, `:11504-11585`, `:15266-15320`), the o-projection epilogue (`:11369-11443`), fused-kernel scaling and `s1` (`:10801-10874`), and the o1c early loads (`:10803-10810`, `:11005-11018`).
- rw8 covers the raw-partial handoff and routing-warp epilogue at `M <= 8` (`problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:10876-10931`, `:11067-11079`) while retaining the o1c consumer path at 9-16 (`:10927-10930`, `:11080-11132`) and the 32-token path (`:11123-11132`).
- Remaining changed lines are provenance comments, extension names, declarations/stubs, and the matching Python fused-launcher/glue. No unrelated hunk was found.

### 2. Cross-CTA protocols are ordered and complete

- **O1 producer -> consumer across PDL:** every o CTA writes its four partials and both BF16 rows at `problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:11369-11441`. The fused grid waits before its x TMA and again before its other work (`:10743`, `:10771`) before reading those partials at `:10816-10818`, the x2 rows through the normal MMA path, and `o1a` at `:10808`. The s1 inputs are also read after that wait (`:10803-10810`). The pooler combination is at `:11334-11351` and s1 is written at `:10852-10872`.
- **rw8 release/acquire and replay:** raw partials are stored before the shared arrive at `:11072-11079`; the routing warps synchronize at `:10880`, store their quarter at `:10898`, synchronize again at `:10900`, and only then issue the release at `:10903`. The last quarter performs the acquire fence at `:10905` before summing quarters in fixed order at `:10908-10913`. The second-level atomic is at `:10920`. The per-tile counter advances modulo 4 and the all-tiles counter modulo 32, so replay needs no stale-data reset; all quarter slots are overwritten each launch. The 9-16 consumer path retains the equivalent original protocol at `:11081-11124`.
- **Named barriers:** `NC` is 256 and the routing warps add 128 (`problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:10642-10643`, `:10515`). Barriers 2, 4, and 5 therefore cover 384 threads; barrier 3 covers the 128 routing threads. M <= 8 uses barrier 5 (`:10880`, `:11079`) and the O1 barrier-4 handoff (`:10850`, `:11309`); 9-16 uses barrier 2 (`:10928`, `:11124`) and no barrier 5. Non-O1 launches skip barrier 4 because `o1f` is false. The 32-token path uses the consumer-only barrier 1. No mismatched or missing arrival was found on these paths.
- **TG doneA:** group ranges are formed at `problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:8797-8803`, mapped in order at `:7657-7663`, and credited once per nonempty A segment at `:7766-7773` via `:7686-7692`. B waits for all 512 A units of its job at `:7492`. Since B(G0) follows both A segments and every A unit is credited exactly once, B cannot consume incomplete `inter`; empty segments generate no credit and no invalid range. `doneA` is cleared after the grid barrier at `:8891`.
- **FINPF:** only `S.pos` and the independent `topk_w` input move before the grid barrier (`problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:8863-8876`). `ss` and `ybuf` are still read after it (`:8970-8971`), and the first item is skipped in the ordinary loop (`:8987-8989`), so there is no duplication or early consumption of phase-B data.

### 3. WAR / BAR.ARV review

The new `np_redr`, `np_o1k`, `np_o1w`, `np_rlast`, and `np_rtop` objects are CTA shared-memory objects, not addresses in the TMA ring (`problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:10703-10707`). The raw-partial write/read handoffs at `:11072-11079` and `:10889-10898` therefore cannot be overwritten by a TMA refill. The ring's existing full/empty release fences remain at `:11056`, `:10980`, and `:11182-11184`; the ring is not reused for the new O1 arrays. TG retains the per-reader proxy fence before its CTA release/refill at `:7574-7580`. No new smem-load-in-flight WAR case was found.

### 4. Numerics

- The reference forms `stream1 = a1*s + b1*rms(a)` and `h = rms(stream1) * (1+w)` at `problems/decode_layer/reference.py:450-455`; routing is at `:419-424` and the pooler at `:460-465`.
- The o epilogue computes `as = a1*s`, `ba = b1*a`, `us = (1+w)*as`, and `ua = (1+w)*ba`, with `Sa`, `Sss`, `Ssa`, and `Saa` at `problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:11418-11421`. The routing warps form `inv = 1/rho(a)`, `ss1 = Sss + 2*inv*Ssa + inv^2*Saa`, `k1 = 1/rho(s1)`, and `k2 = k1*inv` at `:10841-10848`. Thus `k1*us + k2*ua` is exactly the reference `h` in real arithmetic. The router combines at `:10884-10892`, the pooler at `:11334-11351`, and s1 at `:10866-10872`.
- These are BF16 activation rows and FP32 sums/accumulation, not a forbidden precision reduction. The separate BF16 components alter rounding/order relative to the monolithic h, but stay within the existing BF16/FP32 scheme. The top-8 selection code and its lowest-id tie rule are unchanged at `:10558-10612`; no new near-tie selection bug was found.
- TG changes work order, not arithmetic. FINPF's prefetched and ordinary paths use the same eight-term FP32 accumulation and final BF16 conversion at `:8964-9005`.

### 5. Legality

- No output or data-derived value is cached across calls. rw8's counters are phase counters, not cached outputs, and their modulo behavior is reviewed above. TG's `doneA` reset is at `:8891`; its ss/counter generation protocol is unchanged.
- All O1 work, including early loads and s1 stores, occurs inside the captured kernels. The one-shot pointer setters are consumed and cleared by launch at `problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py:11537-11551`; `sk2_o1_take` also clears all one-shot state at `:10497-10501`. There is no deferred output computation.
- BF16 activations remain BF16, FP32 stream/sums remain FP32, the router retains its BF16 hi+lo representation with FP32 accumulation, and no precision rule is narrowed. No host synchronization or input-value-dependent host branch was added to `kernel_fn`.
