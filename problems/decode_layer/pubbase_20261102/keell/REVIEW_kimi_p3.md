# Delta pre-check review: cand_keell_p3.py

Reviewed 2026-11-02 12:21 UTC. Verdict: **CLEAN (OK to check)** for this exact file/MD5.

Target MD5 independently verified: `fd7092e0fd372d4fe40daba6927104f1` (993,850 bytes). P2 independently verified as `9d218a411f2c55f4914443be2d1aa5a2`.

## Blockers

**None.** All four P2 blockers are closed in the active source without a source-identified hang, launch failure, or arithmetic regression.

## Delta checks

1. **WGS proxy and slot-lifetime repairs pass for every active WGS variant.**
   - The x producer fences after the xA/xB acquire predicates and before each bulk copy (`cand_keell_p3.py:5802-5811`). Every xA writer fences before CTA publication (`:5855-5862`), and every phase-A xB writer fences at the common direct/split-finisher epilogue exit before `doneAs` publication (`:5930`, `:5938-5951`, `:5993-6005`).
   - The weight-slot release now executes the shared proxy fence on every lane, joins the warp, and only then arrives on `BW_E + ws` (`:6064-6069`). All code/scale shared reads for that stage precede it; subsequent work consumes registers.
   - These edits are in the single `MOE_CUDA_SRC` used by final main and B4FIN dispatch (`:16453-16463`). SC6 and plain-scale are suffix states of that same source (`:16497-16504`), so no variant bypasses the repairs. The non-PRMT Marlin path does not launch WGS.

2. **The MFIN waits no longer consume unready data and have a progress argument.**
   - B4FIN and WGSFINSS now poll solely until `ld_acquire(cp) >= target` (`:6589`, `:6647`); the 4,000,000-poll fallthrough is gone.
   - The target is 64 per job: 16 phase-B units times one completion publication from each of four warpgroups. Full units publish through the deferred kind-4 path (`:5938-5943`, `:6135-6138`); split units publish once through the designated finisher (`:5964-6001`, `:6130`). The job count used by the wait matches the route splitting rule.
   - Every CTA completes and flushes its own phase-A/phase-B work before entering a final wait (`:6514-6521`, `:6168`). With the new cooperative, occupancy-bounded launch, all producer CTAs are co-resident and can publish while another CTA waits. A missing publication caused by a bug can still wait for the external watchdog, but a legal schedule no longer starves an unscheduled producer or falls through to stale reads.

3. **Cooperative + PDL launch is valid and matches stack10's active mode.**
   - P3 checks both smem attributes, both occupancy queries with `NTL` and actual dynamic smem, current device/cooperative support, and the selected variant's grid bound, then sets cooperative and optional PDL attributes in the same `cudaLaunchKernelEx` call and checks its status (`:6890-6925`). No plain fallback remains.
   - Stack10 uses the same two attributes in one launch (`problems/decode_layer/stack/stack10/cand_stack10.py:9142-9165`). Its default is cooperative mode 1, PDL is enabled, and its prepare sweep tries mode 1 first and retains the first successful mode (`cand_stack10.py:9073-9077`, `:14935-14966`). This is direct source precedent, not merely a similar API shape.
   - Independently expanded from P3's constants, WGS dynamic smem is 22,272 + 3×36,864 + 3×32,768 = **231,168 bytes**, below the H200's 232,448-byte (227 KiB) opt-in per-block limit, with 1,280 bytes headroom. At one 576-thread CTA per SM, the 132-CTA grid fits the new check. Thus no deterministic H200 launch failure follows from the actual smem or grid size.

4. **Attention and dense edits are synchronization-only and correctly placed.**
   - Attention L=1 and L=8 release WS stages only after their generic K/V reads, a shared proxy fence, and warp join (`cand_keell_p3.py:1991-1995`, `:2332-2336`). The L=8 QK WGMMA is already waited before release; the new fence covers the generic V conversion reads.
   - Attention's cooperative launch uses the actually selected kernel, block size and smem for a fresh occupancy/grid check, retains PDL, and checks launch status (`:3612-3656`). Existing guards can still select a non-cooperative variant instead of launching an over-large grid.
   - Dense TMA and SK2 UPW=1 early releases fence after all generic weight/x shared loads and before warp join and empty-slot arrival (`:7594-7606`, `:8363-8403`). No subsequent read from the released slot was found. No arithmetic operand, conversion, or output store changed.

5. **Nothing else changed.** Independent `diff -u` from P2 found only the header and documented synchronization/launch hunks. An independent AST comparison found exactly four changed top-level nodes: `ATT7_CUDA_SRC`, `MOE_CUDA_SRC`, `bfp_TMA_SRC`, and `bfp_SK2_SRC`; all Python arithmetic, precision, layout and dispatch nodes are identical. AST parsing and the active-WGS source screen passed.

## Residual risks

- This was a CPU/source delta review. Actual H200 driver acceptance of the combined launch, device occupancy, numerical correctness and end-to-end execution were not run here.
- Before any submit, run the required 2,000 queued-versus-synced graph replays per scored shape, covering main/B4FIN, SC6/plain-scale, PDL on/off, attention/dense slot reuse, zero-local/skewed routes and multi-contributor split units.
- Cold prepare/total runtime, TVM host ABI/linking and the Marlin-only fallback remain unverified inherited risks.
- Builder receipts report expanded compilation PASS and stock preflight WARN solely for added fence counts; this reviewer independently ran AST/source checks, not another nvcc build or any GPU kernel.
