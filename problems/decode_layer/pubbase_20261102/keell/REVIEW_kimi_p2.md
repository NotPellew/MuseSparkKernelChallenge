# Delta pre-check review: cand_keell_p2.py

Reviewed 2026-11-02 11:40 UTC. Verdict: **BLOCKED** for this exact file/MD5.

Target MD5 verified independently: `9d218a411f2c55f4914443be2d1aa5a2` (990,660 bytes; AST parse PASS). Base `cand_keell_p.py` also matches `7cefa8b318834f2822643cec5d549f72`.

## Check blockers

All four inherited WGS issues below are present in the **active** `MOE_CUDA_SRC` path. They are check blockers, not merely pre-submit-soak risks: each can expose stale data or deadlock during an ordinary synchronized run, and the corresponding repairs already exist in the sibling MoE port.

### 1. xA/xB generic-global stores cross into the async proxy without global fences

- xA writers store at `cand_keell_p2.py:5827-5828`, then publish through the CTA barrier and `xready` release at `:5830-5836`, with no `fence.proxy.async.global`.
- The x producer acquires `xready` / `doneAs` at `:5778` / `:5781`, then issues `cp.async.bulk` at `:5784-5786`, with no reader-side global proxy fence.
- xB writers store at `:5865-5866`; their direct and split-completion publication paths release `doneAs` at `:5922` and `:5978`, again without a global proxy fence. The acquire/release counters order generic memory, not the generic-to-async proxy handoff.
- The `fence.proxy.async.global` occurrences later in the file belong to other CUDA sources and do not repair this WGS source.

**Concrete fix:** mirror the sibling repairs: every xA writer fences after `:5828` and before `CTA_SYNC`; every xB writer fences after its epilogue stores and before the barrier/release (a fence at the end of `wgs_epi_tile<false>` covers both direct and split-completion calls); the x-producer lane fences after each successful acquire at `:5778` and `:5781` and before the corresponding bulk copy.

### 2. Weight-slot release has the shared-memory WAR hazard

`cand_keell_p2.py:6009`, `:6018-6019`, `:6029`, and `:6038` load codes/scales from the shared weight slot. At `:6039-6040`, lane 0 of each warp arrives on `BW_E + ws` immediately after the final loads, without `fence.proxy.async.shared::cta` and without joining the warp. The producer can therefore reuse the slot for an async write before all generic shared reads are safely ordered.

**Concrete fix:** in the `lg == 3` branch, execute `fence.proxy.async.shared::cta` on every lane, then `__syncwarp()`, then let lane 0 call `mbar_arrive1`, exactly as in `problems/moe_w4a16/pubbase_20261102/keell/cand_keell_p.py:2408-2411`.

### 3. Both MFIN readiness loops can time out and consume unready data

MFIN and the no-grid-barrier mode are active (`cand_keell_p2.py:3912-3926`). The B4FIN loop at `:6560` and the main WGSFINSS loop at `:6618` stop after 4,000,000 polls even when `ld_acquire(cp) < target` remains true. Control then proceeds to read `ybuf` / `sspart` at `:6570`, `:6578`, `:6638-6639`, and `:6674-6675`; stale or partially written data is therefore a defined timeout outcome, not just a theoretical hang.

**Concrete fix:** remove the `n < 4000000` escape and wait until the completion predicate holds, as in the repaired sibling (`problems/moe_w4a16/pubbase_20261102/keell/cand_keell_p.py:2899`). Do not replace the escape with a trap-and-continue path; a stuck launch must fail through the external watchdog rather than emit an answer.

### 4. Grid-internal producer/consumer waits use non-cooperative launches

The WGS path waits across CTAs for xA/xB publication, split contributors, and MFIN completion (`cand_keell_p2.py:5778`, `:5781`, `:5937`, `:6560`, `:6618`). Nevertheless, the host uses plain `cudaLaunchKernelEx` without the cooperative attribute at `:6883-6884` and plain `<<<...>>>` launches at `:6887-6888`. It also ignores dynamic-shared-memory attribute failures at `:6864-6867` and performs no occupancy/grid-residency assertion. Passing `grid = state["nsm"]` at `:12539-12540` does not provide the CUDA co-residency guarantee.

**Concrete fix:** check both `cudaFuncSetAttribute` results, query occupancy with the actual block size and dynamic shared memory, reject a grid exceeding proven residency, and always launch cooperatively (including the PDL arm via `cudaLaunchAttributeCooperative`) with launch-status checks. The sibling implementation at `problems/moe_w4a16/pubbase_20261102/keell/cand_keell_p.py:3135-3166` is the direct template.

## Delta checks that passed

- **Nothing else changed:** an independent `diff -u` from p to p2 contains only the header and documented v2 edits. No undocumented arithmetic or dispatch change was found.
- **The former blocker is repaired:** `bf16r` is a real RN BF16 round trip at `cand_keell_p2.py:447-449`. Its 21 call expressions are confined to completed attention before norm-gate and Q/K norm/RoPE boundaries (`:969`, `:1130-1131`, `:1707`, `:1718`, `:1745`, `:1756`, `:1809`, `:1820`, `:2881`, `:2939`, `:3057`). The Triton completed-attention fallback now rounds before norm at `:10624`; softmax and merge accumulators remain FP32.
- **Other active BF16 boundaries:** the Gluon branch loads round the completed GEMM before POST weighting/norm at `:12164` and `:12194`. Active WGS rounds gate/up separately at `:5863`, and completed GEMM2 before the FP32 gained product at `:5882-5891`. Pooler/unpooler and residual-boundary consumers retain their completed-GEMM and post-norm BF16 casts. No new rounding of FP32 residuals, router logits, softmax intermediates, or gained expert products was found.
- **Router stays FP32 at T <= 8:** boundary 1 writes a separate FP32 normalized router input; the separate FP32 GEMV is used at `:13522`, and the fused pooler/router keeps BF16 pooled output separate from FP32 logits at `:14126-14132`. Route consumers do not cast those logits to BF16. The gain repair at `:13509` does not round the router activation.
- **N2b is gone from every final-entrypoint path:** final dispatch always selects `_graft_after_attention` (`:16427-16430`). At T <= 8, the sliced unpooler is followed immediately by plain `F.pad(P, (0, 8192-nu))` and `nu = 8192` at `:12546-12550`, matching `baseline.py:338-340`; serving can replace that materialization with the real all-gather. The general `_boundary2` then reads all splits over the full row only after its dependency wait (`:10945-10953`) and forms all norm statistics afterward. The b2s dispatch is removed at `:12446-12463`; SL configs are empty, their direct entries reject, GLE rejects, and final prepare no longer builds the tail-specialized modules. Dormant legacy source text is not reachable from final `prepare` / `kernel_fn`.

## Residual qualification and soak risks (after the blockers are repaired)

- Run the required 2,000 queued-versus-synced graph replays per scored shape before any submit, covering main WGS and B4FIN, x/weight ring reuse, split-K fixups, MFIN parity/reset, and consecutive launches with changing routes.
- Include zero-local-route, highly skewed, and multi-contributor split-unit draws; the source-level empty-range guard is not device evidence.
- H200 numerical correctness remains unmeasured for the new Q/K/cache rounding, completed-attention rounding, full-row small-T boundary, both PRMT/SC6 states, and the Marlin-only fallback.
- Cold prepare duration, total judge runtime, TVM host ABI/linking, and actual dynamic-smem occupancy remain unverified by this review.
- This was a source/CPU-only delta review. No GPU, OKC, network, install, git, or child-agent action was performed; the builder's compile-only receipts are not end-to-end correctness or replay-race evidence.
