# Delta G3 re-review: CLEAN (OK to check)

Reviewed 2026-11-02 11:38:14 UTC (`date -u`). Reviewer: Sol, OpenAI; v2 builder: Sonnet, Anthropic. Scope: the off-board **okc CHECK** gate in `BRIEF_G3_REVIEW.md`, not submit or serving qualification.

**Blockers: none.** B1 and B2 from `REVIEW_sol.md` are closed. The additional shared-WAR item is a **RISK for this check**, with the qualification below: it is not a bug that can occur *only* under queued replay.

**MEASURED:** `cand_trx_p2.py` matched **05cad7d23c91660eba19b672a84203e3** at intake and after the checks; `cand_trx_p.py` remains **fe8f62f2a77fd5fdcea1367f3ebad804**. All candidate line references below use p2. Read the brief, earlier review, builder audit/fix notes, root/decode TASK and AGENTS rules, generator, CPU proof, and the cited MoE release site. No okc, git, box, GPU execution, installs, or child agents. Only this report was written in the repo. CPU and compile evidence was generated outside the repo.

## B1 — empty local route: CLOSED

The fixes cover both independent defects:

- `cand_trx_p2.py:5906`: `wgs_split` returns before evaluating the signed-shift expression for an empty range. This also covers an empty CTA share in a nonempty launch.
- `:6325-6329`: `wgs_ranges` initializes all four ranges, both totals, and prefix element zero before returning when `nj == 0`. Its sole computing lane remains inside the x-producer protocol; this is not a kernel return. `wgs_range` independently guards its job lookup at `:6317`. The unguarded `wgs_stage_at` is reached only through the guarded range helper.

Source trace: routing writes every nonlocal `S.pos` as -1 (`:4553-4554`), and the padded-row scan writes `S.jrow[0] = 0` even with zero iterations (`:6565-6577`). Thus gather has no rows or readiness increments. The weights/x producers still perform their join, then execute zero stage iterations (`:5912-5934`, `:5942-5983`). Both consumer phases break before job lookup or `wgs_cta_of`; their pending flush has kind zero (`:6270-6293`). No full/empty mbarrier wait is attempted for a nonexistent stage. The consumers retain the grid barrier, generation update, counter resets, and output pass (`:6605-6750`). Both B4FIN and FINSS skip every absent route and store zero local expert output. No new unmatched barrier or flag wait was found.

**MEASURED CPU, independently rerun:** `python3 -I cpu_proof_empty_route.py` exited 0. Its source-extracted helpers passed 168 nonempty configurations; 1,443,600 defined split cases matched p exactly. For `nj=0`, grids 1/7/132 returned zero ranges/totals without an unwritten-job read. The old file reproduced the instrumented invalid read and the UBSan negative shift; p2 did not. This verifies helper arithmetic, not native GPU completion.

## B2 — xA/xB global publication: CLOSED

The [PTX fence specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar) defines state-space-specific proxy ordering and its composition with thread synchronization. The following writer fences execute in every actual writing thread, before the existing coordinating barrier and release. Reader fences execute in the bulk-copy issuer after its successful acquire and before the bulk read.

| Payload / path | Writer ordering in p2 | Consumer ordering in p2 |
|---|---|---|
| xA gather | Stores `:6022-6023` → global proxy fence `:6025` → consumer CTA barrier `:6026` → `red.release xready` `:6032` | Acquire `xready >= npad` `:5968` → global proxy fence `:5969` → bulk read `:5980` |
| xB complete/direct unit | `wgs_epi_tile<false>` stores `:6056-6057`, called at `:6263` → deferred `pd.kind=1` flush → global proxy fence `:6103` → warpgroup barrier `:6104` → `red.release doneAs` `:6108` | Acquire `doneAs >= 8` `:5974` → global proxy fence `:5975` → bulk read `:5980` |
| xB split-unit completion | Final summed-partial epilogue `:6152` → global proxy fence `:6157` → warpgroup barrier `:6158` → `red.release doneAs` `:6159` | Same phase-B reader fence |

Coverage details:

- The only xB store implementation is `wgs_epi_tile<false>`, and its two call paths are covered above. Nonfinishing split contributors write the generic fixup buffer, not xB. Both the atomic last-arriver and designated-finisher control paths converge on the fenced completion tail.
- A direct unit is published only after its deferred flush; pending work is also flushed at phase end. Intervening segment work does not move the fence before that unit's stores.
- The xA acquire covers the entire padded job. xA is immutable thereafter, so one issuer fence per acquired job is sufficient for all its slices; returning to a different job reacquires. xB readiness is finer: a fence follows each stage's acquire. No newly acquired xB region bypasses it.
- `OKC_WGSX` is fixed to zero in this target; the diagnostic acquire-skipping branch is inactive. Main and B4FIN share these source paths. Existing acquire/release operations, barrier counts, ring parity, and cleanup are unchanged. Weights are initialized before this kernel; generic-only fixups and outputs do not need these global source-publication fences.

## Diff and regeneration: no unrelated change

**MEASURED CPU:** replayed `make_trx_p.py` in memory without invoking its writing entry point. Original → p reproduced p byte-for-byte; applying its header replacement and eight v2 edit groups reproduced p2 byte-for-byte. The eight unified-diff hunks contain the header notice, three empty-work guard sites, and five global-fence sites. Both files parse, have the same 347 top-level AST nodes, and **only the `MOE_CUDA_SRC` assignment differs in the AST**. Other embedded CUDA strings, Python dispatch/preparation, constants, precision boundaries, and portability fixes are unchanged. No new math or rule/portability regression was found in this delta.

## Open item — shared WAR: RISK for this CHECK

**Location:** `cand_trx_p2.py:6190-6201`. Generic shared code/scale reads precede lane 0's `mbar_arrive1(BW_E + ws)`, which permits the weight producer to overwrite the slot (`:5926-5931`). There is no all-reader shared proxy fence or explicit warp join at that release. The new **global** fences do not repair this **shared** handoff. WGMMA fences/waits do not supply a general generic-LDS-to-TMA ordering guarantee for these weight reads. The portable source repair is the same as `cand_keell_p.py:2408-2411`.

**Why this is not a high-likelihood check failure finding:** I ran one additional main-WGS compile-only preflight TU under `dev/gpurun`, `MAX_JOBS=1`, `--jobs 1`, and `OKC_SKIP_STALE_LOCK_CLEANUP=1`, with MemAvailable checked at 18,472,148 KiB. It compiled both `moe_fused` instantiations; no GPU code ran. **MEASURED compile evidence:** 96 registers, zero spills, 22 view fences; each kernel's SASS hash is `1c9a49e5e6c0bcfc`, matching the builder's retained main-WGS preflight. Inspection of all 32 weight-empty release sites per kernel found the final code `LDS.128` result consumed by a register instruction before release in a straight-line block. For example, load `0x9f10` → dependent use `0xa0d0` → weight-empty arrival `0xa4b0`. This gives concrete code-generation evidence against an unresolved weight read at that release in this build; it is not a PTX proof or a failure-rate measurement.

The coarse preflight `war=1` is **not** evidence of an outstanding read of the weight slot being released. It is the weight `LDS.128` at `0x25b90` across the **x-empty** arrival at `0x25c80`. With `Smem::bars` at `0x410`, weight-empty is `+0x428` and x-empty is `+0x458`; those are different rings. Likewise, the aggregate `lda=32` counter is not an address-aware same-slot hazard proof.

**Important limit:** this is an intra-launch reuse hazard. A host-synced call can also fail if the implementation permits the overwrite to overtake a read. Queued replay increases exposure; it is not the necessary trigger. The existing [fence-stress report](../../../../h200/spec/fence-stress/README.md) records analogous failures in eager and graph modes, but its conflicted stress layout is not a measured failure rate for this candidate. Therefore I classify this as a residual source-ordering risk under G3(c), rather than claim a likely synced/judge failure. The narrower check gate explicitly allows race stress to follow the check.

**Exact minimal portable repair** (replace the `else if (lane == 0)` at `:6200`; fence/join must be outside the lane predicate):

```cpp
      } else {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);
      }
```

Every code/scale reader fences after its last shared read; the warp joins before its one arrival. The NW-arrival empty-barrier protocol is unchanged. This hardening is recommended before submit/serving; changing it requires a new hash and review/check. A successful soak alone would not establish the missing portable PTX guarantee.

## Residual risks / evidence limits

- Shared-WAR risk above remains in the exact reviewed source. Main-WGS SASS observations do not certify a different compiler or B4FIN build; the additional compile covered only the main TU.
- Empty-route GPU completion and output correctness remain UNMEASURED here; the source/helper proof does not replace that runtime case.
- Judge correctness, performance impact of the fences, full prepare duration, and whole-run timeout remain UNMEASURED here. No timing gain or cost estimate is accepted from the builder's claims.
- The required 2,000 queued-versus-synced replays per scored shape still gate any submit. This CLEAN verdict authorizes only the review side of an off-board check and transfers no runtime/serving qualification.

Compile/SASS receipt: `/tmp/trx_p2_sol_review_04gefpgi/preflight.json`; per-site inspection: `/tmp/trx_p2_sol_review_04gefpgi/weight-release-inspection.json`; raw SASS is beside them. These are local temporary evidence, not committed artifacts. The generator and candidate files were not rewritten.
