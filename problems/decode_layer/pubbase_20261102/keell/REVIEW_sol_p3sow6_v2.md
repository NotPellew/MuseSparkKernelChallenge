# G3 V2 delta review: cand_keell_p3_sow6_v2.py

**Verdict: CLEAN (OK to check). Blockers: none.**

Reviewed after `date -u` on 2026-11-02 UTC (2026-11-03 CET). Target MD5 verified first and again before writing: `f5d5c02b7abd0e606655a73d24794c96`. Parent MD5: `68f7db0ff4729299fe171d0c05437820` (`cand_keell_p3_sow6.py`). This is the requested short delta review on top of the parent's CLEAN review, under `BRIEF_G3_REVIEW.md`; it gates an off-board check only.

All candidate references below are to `cand_keell_p3_sow6_v2.py`. Read the brief, root/decode TASK and AGENTS, parent and gather reviews, builder notes/generator, upstream source/audit, changed caller and its actual CUDA/Triton implementations. No OKC, git, box, install, compiler, GPU execution, or child agent was used. The only repository write is this report.

## 1. N2b and dependency ordering: passes

The new call at `:12663` reaches `b2c` only for `S=1`, BF16, full-width `P.view(T,8192)` and `nu=8192` (`:12549-12565`). Both `b2c` instantiations explicitly use `POST=true`, **`SLICED=false`**, `ROUTER=false` (`:12047-12055`). Thus the template's old sliced-tail shortcut and its pre-wait output stores are compiled out.

Before the wait, the active specialization loads only `s1`, alpha/beta and post/next gains (`:11938-11945`), then synchronizes its cluster (`:11961`). These are precisely the previous-stage stream and weight-derived quantities that `_boundary2` preloads (`:11044-11047`). The memory-clobbered `griddepcontrol.wait` at `:11962` precedes **every** branch load at `:11980`, every branch norm, and every output store. There is no partial norm or tail statistic before the wait, and no assumed zero tail.

The stable-`s1` argument remains valid with PT: the SOW helper/compute waits (`:16831`, `:17011`) and WGS entry wait (`:6377`) precede their successor triggers; SK2's wait (`:8310`) precedes both its successor trigger sites (`:8336`, `:8503`). Hence a boundary-2 preamble admitted by the unpooler's trigger follows completion of the earlier boundary-1 stream. Non-PDL/fallback paths retain ordinary stream dependencies. In a serving port, the real all-gather must complete before this boundary consumes `P`, exactly as required for the parent.

**MEASURED independent CPU mapping check:** with V=4, NW=32, eight ranks and 128 threads per CTA, the two vector repetitions cover each column 0..8191 exactly once. Every column enters both the post-FFN norm and the residual/next norm; the reduction has all 32 warp partials. Arbitrary nonzero gathered tails require no arithmetic change.

## 2. BF16 boundaries and numerical equivalence: passes for a check

Compared `_boundary2` (`:11039-11060`) with the actual cluster specialization (`:11979-12012`) and active prepare (`:16600-16608`):

- The completed unpooler result is BF16 on the admitted path. The post gain is separately rounded as `BF16(1+w_post)` in prepare; its product with the BF16 branch is rounded to BF16 before the first sum of squares (`:11984`).
- The first norm retains epsilon `1e-8`, divides the full-row square sum by 8192, and rounds the normalized branch to BF16 before beta (`:11987`, `:11995`).
- Alpha/beta use the same weight-derived gate formulas. The residual and its stored `s2` remain FP32 (`:11996-12001`).
- The next norm retains epsilon `1e-5`; its gain is separately `BF16(1+w_next)`, and the final output is BF16 (`:12004-12012`). The FP32 router and boundary 1 are unchanged.

Reduction ordering, precomputed gate evaluation and explicit FMA contraction can cause small FP32/last-bit differences; this is numerical equivalence with the same required precision boundaries, not a bit-identity claim.

**MEASURED in the retained builder receipt, independently read and summarized, not rerun here:** `glue_v/local_v2_b2c_test.json` pins the exact target MD5 and records 36 cases at T=1/2/4/8 with zero, nonzero and amplified tails. Maximum output difference is 1 BF16 ulp; the exact maximum differing fraction is **0.01220703125%** (the notes' 0.012% is rounded). Maximum `s2` difference is `1.9961442477710056e-7`, measured as `max(abs(s2c-s2t))/max(abs(s2t))`, **not** maximum elementwise relative error (`local_v2_b2c_test.py:139`). Worst output row relative L2 against its FP64 emulation is about `1.71169e-3` for both kernels (`local_v2_b2c_test.json:587-591`).

The test keeps the device implementation and cluster/PDL launch unchanged, replacing the TVM host shim with Torch and targeting sm_120 (`local_v2_b2c_test.py:50-70`). This supports the source argument and does not establish H200 numerics or TVM host execution.

## 3. Launch, buffer lifetime and fallbacks: passes at source/CPU level

`glue_launch` uses grid `(8*T,1,1)`, block `(128,1,1)`, cluster `(8,1,1)` and programmatic stream serialization, with launch errors checked (`:12018-12028`). For every T=1..8 there are exactly T complete clusters; `row=blockIdx.x/8` addresses only rows 0..T-1. All threads take the same dependency wait and cluster barriers. The two separate reduction buffers prevent the first reduction's partials from being overwritten by the second (`:11917-11922`, `:11937`). No correctness dependency on overlap, or producer wait on this consumer, was added.

The persistent gather allocation is per returned layer state, BF16 `[8,8192]`, initialized and synchronized in prepare (`:17436-17440`). `_np_gather_unpool` writes the current rank's prefix through `G[:T,:1024]` and returns the contiguous full-row `G[:T].view(1,T,8192)` (`:17410-17430`). SK2 passes the actual output row stride separately from logical N (`:8735-8737`, `:8762-8766`). Boundary 2 reads this buffer without modifying it; there is no new live-output cache or ownership change. The padded fallback remains at `:12653-12659`.

**MEASURED independent CPU controls using extracted candidate functions:** 256 dispatch cases across T=1..16, BF16/FP32, S=1/2, width=1024/8192 and nu=1024/8192 passed. Only the intended full-width single BF16 branch calls `b2c`; FP32, split and narrow branches return False. Eighteen modeled gather writes across two separate states and alternating T passed: the returned full-width views are contiguous and correctly aligned, prefix rows update, nonzero tails/inactive rows remain intact, and the new boundary dispatch receives the same storage. These controls model the SK2 writer and do not execute CUDA.

## 4. Exact delta: passes

The line diff has only the V2 header/comment and removal of `T <= 8 or` at `:12663`. **MEASURED CPU:** independently applied the generator's literal patch/header in memory to the pinned parent; the result equals all 897,632 target bytes. Python AST comparison finds only `_graft_after_attention` changed; replacing its parent condition with the retained second operand makes the ASTs equal. All embedded native source strings are unchanged. `_GRAFT_GLUE_CUDA` and `_GRAFT_B2_CUDA` additionally match the original upstream file exactly. Existing attribution is retained.

There are no new async copies, mbarriers, atomics, weight layouts, precision changes, harness interactions, or additional launches. The change selects an existing cluster launch in place of the Triton launch. Active prepare already builds both `b2c` specializations through `_graft_glue_module` (`:16608`, `:12242-12247`); there is no new prepare build.

**MEASURED independent comparison of retained compiler receipts:** parent and target preflight have identical keys and SASS hashes for all 88 recorded kernels (attention 20, main MoE 2, dense 66). Both record PASS. That preflight excludes TVM glue; its identity is therefore supporting evidence about unchanged unrelated code, not verification of this new dispatch or a new compiler run.

## Residual risks

- Exact-target H200 cluster+PDL capture/execution, full-chain correctness, cold prepare duration and speed remain unverified by this review. Source validity and local sm_120 results are sufficient for this check gate, not hardware acceptance.
- The retained 240-replay result exercises isolated T=8 `b2c` with serialized input copies and result clones (`local_v2_b2c_test.py:156-185`), not the full overlapping producer chain. The required H200 2,000 queued-versus-synced replays per scored shape remain a pre-submit gate for this newly selected cluster/PDL path and the inherited async changes.
- Numerical samples cover T=1/2/4/8; T=3/5/6/7 have source/indexing and CPU-dispatch coverage here, not new device numerical measurements. Extreme/cancellation-sensitive full-model cases remain for the judge.
- Serving must populate all gathered columns and order that collective before boundary 2; the identity-gather fixture supplies no evidence that a real collective has been integrated. Concurrent reuse of one layer state's scratch is outside this review's sequential graph-call contract.
