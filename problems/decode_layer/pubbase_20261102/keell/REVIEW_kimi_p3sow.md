# Delta pre-check review: cand_keell_p3_sow.py

Reviewed 2026-11-02 12:44:48 UTC. **Verdict: CLEAN (OK to check)** for this exact file/MD5.

Target independently verified: `e3c3e1ffe4c1778370b986074bd67ca1`, **889,986 bytes**. Parent independently verified: `cand_keell_p3.py` `fd7092e0fd372d4fe40daba6927104f1`. This is a source/CPU delta review on top of `REVIEW_kimi_p3.md`; no OKC, H200, or new GPU execution was performed.

## Blockers

**None.**

## Checks

### 1. The size trim is safe

- An independent line diff from p3 found only the eight-line header, replacement of the single 141,473-character `moe_helper0` assignment at target `:12672`, removal of its `_df_patch` application at `:12750`, and the 753-line SOW/trim suffix. There are no other source edits. The appended SOW block is byte-identical to the trx drop-in after trimming only trailing newlines; its CUDA is also identical to `cand_sow8_v1.py` / `sow_src.py` after that trailing-newline normalization.
- The only remaining `_MA_ALT_SRCS` subscript is the generic lookup inside `_ma_ext` at `:6996`. The `moe_helper0` / `moe_helper0df` strings survive only in comments and dormant define manipulation (`:12673`, `:12751`, `:13452-13453`). No import-time expression calls exist. At the end of import, `MOE_TINY_DEFINES = MOE_TINY2_DEFINES = MOE_MID_DEFINES = ()` (`:17304`), before any public `prepare` or `kernel_fn` call can occur.
- The active parent `prepare` is the standalone definition at `:16480`, not the superseded wrapper chain. It selects exactly WGS main/B4 for PRMT-exact weights or Marlin otherwise (`:16505-16518`). Its `_moe(1, st)` / `_moe(32, st)` calls occur before `_sow_install`; consequently the new wrapper falls through to the parent `_moe` at `:16461-16471`, whose only keys are `main` and `b4` and whose defines contain no `@moe_helper0*` selector.
- Direct `_moe_tiny`, `_moe_tiny2`, and `_moe_mid` calls exist only inside their dormant definitions. The old dispatch is additionally disabled by the empty define tuples. The active final `_after_attention` always selects `_graft_after_attention` (`:16474-16477`); Marlin avoids `_moe` entirely. Thus no scored, test, nearby-shape, PRMT/SC6, or Marlin path reaches the removed source or `_df_patch` application.
- Independent comparison of the two preflight receipts found **88 common kernels, all with identical SASS hashes**. The only parent-only kernels are `moe_tiny`, `moe_tiny2`, and `moe_mid`; there are no unexpected target-only stock kernels. Target stock preflight is PASS with no flags. The builder's local decode test also imported the trimmed module successfully.

### 2. SOW attachment, bank regime, and state

- Dispatch is shape/state only: `M <= SOW_MAX_T` (8) and non-None per-layer `state["sow"]` select SOW; everything else calls the saved parent `_moe` (`:17283-17289`). No tensor values are read by this branch. T=9/16 use parent main, T=17..32 parent B4, and larger T parent main as before.
- Installation requires `ma_ok`, the PRMT suffix, and a 14-slot WGS state (`:17266-17271`). Exact bank byte sizes select plain PRMT or SC6+PRMT (`:17272-17276`); any mismatch leaves SOW absent and the parent path selected. The native launcher repeats the size/regime check and raises on inconsistency (`:17164-17166`).
- SOW reads weight banks only from `w[12]` / `w[13]`, plus the existing global scales `w[2]` / `w[5]` and post-expert norm `w[7]` (`:17161-17181`). It introduces no second expert-weight layout. The parent bank is the same single WGS/KPERM3 bank built at `:16444-16458`.
- `_SOW_EXTS` caches compiled code only, keyed by scale defines. Each `_sow_install` creates a distinct `_SowRun` and three scratch tensors for that layer (`:17241-17246`, `:17279`). PDL is a module launch attribute, but every active MoE call sets it immediately before launch.

### 3. Router -> SOW -> unpooler PDL/cooperative chain

- The active graft path completes pooler/router and routing before `_moe` (`:12543-12578`), sets SOW's PDL attribute, then launches it (`:12579-12587`). The unpooler follows at `:12590-12596`; boundary 2 consumes its output afterward.
- SOW initializes mbarriers and prefetches tensor descriptors before `griddepcontrol.wait`, but route IDs are read only after the wait (`:16742-16756`), and compute-warps' first x prefetch/read is likewise after their wait (`:16912-16914`). Weight TMA is issued only after routing tables have been built from those IDs. Every CTA executes `griddepcontrol.launch_dependents` at `:17037`; the unpooler's own dependency wait still waits for the whole SOW grid and its writes, matching the parent's documented semantics at `:6539-6541`.
- The native launcher checks dynamic-smem attributes and occupancy, bounds the cooperative grid by current-device SM count, and sets PDL (when enabled) plus cooperative attributes in one checked `cudaLaunchKernelEx` (`:17183-17213`). Source-derived dynamic smem is **128,048 bytes SC6 / 131,120 bytes plain** with NS=3, below H200's per-block opt-in limit. Actual H200 acceptance remains a runtime risk, not a source blocker.

### 4. Scratch and parity across replay/layers/token counts

- Scratch is zero-initialized and independently owned by each layer's `_SowRun`; the parent WGS continues to use `ma_scratch`, which `_SowRun.okc_run` deliberately ignores in favor of its own scratch (`:17249-17260`). SOW does not mutate the weight bank or parent WGS readiness state. Alternating T<=8 and T>=9 therefore cannot alias counters, and separate prepared layers cannot alias SOW scratch.
- Each CTA increments a wrapping launch counter once; values below/above one grid's count select alternating parity (`:16757-16762`). Block 0 clears the *other* parity's doneA/doneB counters for the next launch (`:16817-16823`), not the parity in use. The clearing and all counter accesses occur after `griddepcontrol.wait`, so stream dependencies have completed the preceding work before a new parity cycle starts.
- Phase-A/B releases use release atomics only after the helper's stores and warp join (`:16890-16905`). Consumers acquire until the full 512 phase-A units / 256 phase-B units of a job are present (`:16948`, `:17044`). JMAX=64 covers every T<=8 route/job split, and EMAX=128 exceeds the maximum 64 sorted entries.
- MEASURED builder receipt `local/local_decode_sow_test_keell.json`: all 40 decode-shaped MoE cases pass, including empty-local, hot, and one-hot routes; 240 queued graph replays and 160 PDL early-launch replays have zero mismatches. This used sm_120 with NS=2, so it supports the protocol but does not replace the required H200 NS=3 soak.

### 5. BF16 boundaries and numerics

- The FP32 small-T router path is unchanged (`:13561-13570`, called at `:12543`). SOW starts only after the existing BF16 pre-expert activation and routing have been produced; it does not alter router logits or routing decisions.
- SOW rounds gate and up separately to BF16 before SiLU and rounds the SiLU product to BF16 (`:16851-16858`). It rounds completed GEMM2 to BF16, multiplies by BF16(1+w), and stores y/norm partials in FP32 (`:16861-16887`). Final route weighting/norm is FP32 and the expert output is BF16 (`:17050-17075`). These are the p3 semantics at `:5897-5917` and `:6704-6724`; reduction order may differ without changing activation precision.
- No N2/N2b code changed. SOW does not compute unpooler or residual statistics. The active path still materializes the full-width small-T gathered tensor with `F.pad` before full-row boundary 2 (`:12590-12602`), and the final parent dispatch remains `:16474-16477`.
- MEASURED local receipt: worst relative L2 **0.0047867** against the MoE reference and **0.00059495** against exact-semantics emulation; all cases pass. This is MoE-level sm_120 evidence, not an end-to-end H200 decode result.

### 6. Prepare time and build scope

- The wrapper runs the complete parent prepare first, then installs SOW and synchronizes in prepare (`:17292-17299`); no SOW work or compile occurs in `kernel_fn`. The extra synchronization is outside timed calls.
- A scale regime compiles at most once per process through `_SOW_EXTS`; later layers reuse that code but receive their own scratch. Marlin-only layers return before compiling SOW or allocating its scratch.
- MEASURED compile-only receipt `compile_sow_keell_p3.preflight.json`: sm_90a SC6 SOW PASS in **7.624 s**, 149 registers, zero spill/stack, 2,268 instructions. SOW scratch adds **3,278,080 bytes per WGS layer**. No new autotuner or diagnostic timing loop was added. Full cold parent+SOW prepare and the whole 15-minute judge run were not measured here.

## Residual risks

- No H200 execution has validated NS=3, grid=132, cooperative+PDL capture/launch, numerical correctness, or actual occupancy. The sm_120 replay evidence used NS=2.
- Before any submit, run the required 2,000 queued-versus-synced replays per scored shape, including PDL on/off, empty/hot routes, multiple layers, and explicit alternation of the same layer between T<=8 and T>=9.
- End-to-end decode correctness is unmeasured locally; the passing local cases exercise SOW through the file's own packer/dispatch but not the full attention/dense/router/unpooler chain.
- Cold prepare duration and total judge runtime remain unknown. The only measured incremental compile cost is 7.624 s; the parent's inherited TVM host ABI/link and Marlin fallback runtime risks also remain.
- The parent's judge job was still running during this review and is not treated as passing evidence for this different MD5.
