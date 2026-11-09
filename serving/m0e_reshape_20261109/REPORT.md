# Reshape of the Muse Spark WGS serving patch (mergeability cleanup)

Written 2026-11-09, `date -u` 00:05 UTC, by the implementation sub-agent (Opus 5.5) for T3. Yannic approved the scope.
The reshaped bytes are **not final**: the SMALL_T decision is still Yannic's (`SMALL_T_OPTIONS.md`), and under
`serving/tools/STAGES.md` any byte change restarts at stage 1.

MEASURED = run or counted here (receipts cited); CLAIMED = inference. `P:n` = line n of the starting patch
`serving/m0e_final_20261108/patch.diff`; `P':n` = line n of the reshaped `patch.diff`.

## Result

| | starting patch | reshaped `patch.diff` |
|---|---|---|
| md5 | `b40bb0c604e9512c285965d8f0f7b1e2` | **`8faf6202c17c53bdb68a417c6647518a`** |
| sha256 | `9f7a28f6…e4e9fe` | `d57fab22325403c9869d9f8c1eaa4eaeab22253cd428e3710783750071391b50` |
| size | 245,167 B (59.9 % of 409,600) | **155,117 B (37.9 %)** |
| added lines (`check_patch.py`) | +4,772 / −0 | **+2,888 / −0** (−1,884) |
| files | 14 | 14 (two csrc files renamed, see §3) |
| compiled CUDA (the assembled source) | 3,058 lines, 2,803 code lines | 1,182 lines, 1,008 code lines (−64 %) |
| package Python | 1,611 lines | 1,609 lines |
| longest added line | 367 | 367 |
| `check_patch.py` | CLEAN | **CLEAN** (`evidence/check_patch.log`; `--selftest` PASS) |
| applies to a55ab7d5 (`git apply --whitespace=error-all`, base files from `git archive a55ab7d5`) | yes | **yes** (`tests/make_tree.sh`; the applied tree equals the edited tree byte for byte, `diff -r`) |
| SASS, six builds | — | **IDENTICAL in all 6 builds** (§4) |
| host tests | 89 + OK + 8 + 21 | **89/89, dry run OK, 8/8, 21/21**, same host behaviour (§5) |

Mechanical checks (MEASURED): no non-ASCII byte, no CR, and 0 hits for the 8 forbidden tokens, even
case-insensitively. Remaining hits for "okc" / "OKC" / "board" are only in the retained upstream NOTICE (repo names
and the licence sentence, kept verbatim); "finalize" is SGLang's own name for the stock finalize kernel.

## 1. What changed

**Scope item 1, code that never runs.**
- Removed, by two mechanical passes whose output was SASS-checked:
  - the preprocessor branches no shipped build compiles;
  - every function nothing reachable calls.
- Then a short list of hand removals (inventory in §2).

**Scope item 2, names.** OKC_* macros, `okc_*` entry points, `namespace okc`, the `sgl_msfm_m0d` prefix and the
process jargon in comments are gone (rename map in §3).
- Retained as attribution: the upstream NOTICE block in `__init__.py`, verbatim, and the "idea credited to zhebrak"
  note on the per-unit cost.
- The modification notice now reads "modified for SGLang serving". The team name was dropped there because the scope
  lists "NotPellew". Apache-2.0 §4(b) requires a notice that the files were changed, not the modifier's name. Yannic
  may want the name back (§7).

**Scope item 3, structural oddities** (local, behaviour-free):

| fix | evidence |
|---|---|
| `ss_cur()` no longer spans two files | it had no live caller and was removed with the dead paths; every csrc part is now syntactically whole, opens and closes its own `namespace muse_wgs` block, and states its place in the single translation unit |
| `#define OKC_YBF 0` between `template <bool PB>` and its function | removed (unused) |
| stale roadmap ("dead branches pruned", MAIN / TINY / TINY2 / MID) | replaced by an accurate overview and the list of the three build switches (`wgs_common.cuh` head) |
| `_WGS_XROWS` called a "mirror" of the CUDA value (Opus M10) | comment now says "upper bound" and gives both numbers (3,776 vs 4,160 rows); the value is unchanged |
| `_check_blocks` "one launch" | now "one runner call: launches of 384 + 384 + 256 tokens" |
| scratch[0] docstring missing the 4,096-int flag region | added; all three scratch regions are documented as the launcher indexes them |
| mbarrier index comment (said 0..3 / 4..7 / 8..15 / 16..23) | corrected to 0..2 / 3..5 / 6..8 / 9..11, the indices the code uses |
| scale-layout comments disagreed (CUDA `[g][h][j]`, Python `[g][j][h]`) | both now give the layout the packer writes, `[warp][g][t][j][h]` |
| stale kernel-end comments (grid barrier, "flags zeroed after the barrier") | rewritten to the parity protocol the code runs |

**Decisions inside the scope**, each proved by SASS identity:
- **One kernel instead of two.** `moe_fused<false>` and `moe_fused<true>` compiled to byte-identical SASS in all six
  builds: the `BIG` template parameter was only used by the removed run_phase. They are one non-template
  `fused_moe_kernel` now, and the launcher's `p.M >= 64` choice between them is gone. The new kernel's SASS equals
  both old instantiations' (§4).
- **Launcher ABI: 5 weight tensors instead of 14.** Nine of the old slots aliased the two banks or an empty "no LUT"
  tensor that the kernel never reads.
  - `admission._weight_slots`, `_own_banks`, `runner.FastMoe` (new named accessors `w13_global_scale`,
    `w2_global_scale` and `norm_weight`) and `selftest` follow.
  - The kernel arguments the device code reads are unchanged: §4.3 lists which fields the SASS reads, and no
    `unused_*` field is among them.
- **PDL host switch removed.** `okc_set_pdl` was only ever called with 0 and the default was 0, so the launch attribute
  branch never ran. Removed: the entry point, the global and the branch. The device-side `griddepcontrol`
  instructions stay; they are in the SASS and are no-ops without the attribute.
- **`okc_attrs` removed.** It was a bound entry point with no caller in the patch or the v12 tools.
- **Constant build flags removed from the command line.** These were constant in every build:
  `-DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1 -DOKC_MRND=2 -DOKC_DET=1 -DOKC_DQ7=1 -DOKC_NS=3 -DOKC_NSF=3`.
  Their values are fixed in the source, and the code they selected is the code that remains. The three real switches
  were renamed (§3).
- **Kept for SASS identity** (each is a finding: removing it changes the SASS, MEASURED in §4.2):
  - the two overwritten assignments in `dq4()`;
  - the dead shared-memory stores at kernel start (`S.preissued`, `seq`, `fseq`, `preissuedB`, `xbuf_ptr`, `ssp`, the
    `dync` zeroing) and `S.off` in routing;
  - the full `Params` and `Smem` layouts. Unused fields are renamed `unused_*`; they set the offsets in the code.
  - the host scratch sizes. The unused 25 MB region of scratch[2] and the 4 KB of old counters keep the memory
    footprint unchanged.
  Each place is commented in the source.
- **Kept on purpose: the header check in `build.py`.** A csrc file without its one `// clang-format off` line is still
  refused at source assembly. That is host behaviour, so dropping it was not in scope. Only `_CUDA_TAIL` was removed:
  it appended two trailing newlines to the compiled text, which mattered only for M0d text identity.

## 2. Inventory of removed code (MEASURED, computed by script)

Totals (`evidence/inventory.json`; tools `tools/pp_branches.py`, `tools/cuda_reach.py`, `tools/inventory.py`). "Code
lines" are non-blank lines that are not only a `//` comment.

| layer | lines | code lines | method |
|---|---|---|---|
| CUDA compiled in no shipped build (preprocessor) | 926 | 897 | 155 conditional branches; for each of the 6 builds (`kernel_defines` × 3 scale formats, plus `_cuda_cflags`' `-D` flags), `g++ -E -P` on the assembled source with a marker in every branch. 69 branches were taken by no build: 24 groups deleted, 69 unwrapped, 11 kept (their branch differs between builds: the PRMT, SC6 and eager switches and their defaults) |
| CUDA in functions nothing reachable calls | 770 | 745 | name-based walk from the kernel and the host entry points over the pruned source (`evidence/pp/reach_pruned1.txt`), plus the fat path's `WG<1..8>` wgmma structs (95 lines). `wgs_pack8` is kept: a namespace-scope constexpr uses it, which the walk does not see. Compile and SASS confirm the result |

The removed functions, by original patch line (full table with every preprocessor range:
`evidence/inventory_table.md`):

| function | P: lines | lines |
|---|---|---|
| `skinny_ring` | 3478-3690 | 209 |
| `fat_stream` | 1589-1775 | 179 |
| `WG<1..8>` (fat-path wgmma wrappers) | 1369-1463 | 95 |
| `fat_compute_wg` | 1467-1526 | 60 |
| `fat_compute` | 1529-1587 | 36 |
| `skinny_split` | 2013-2039 | 27 |
| `run_phase` | 2818-2853 | 27 |
| `load_x_regs` | 3429-3451 | 23 |
| `load_x1_smem` | 3454-3470 | 17 |
| `epi_B` | 3328-3341 | 14 |
| `sc_load` | 3371-3399 | 14 |
| `ss_reduce_add` | 3342-3354 | 13 |
| `epi_A` | 3316-3326 | 11 |
| `fat_issue` | 1344-1353 | 10 |
| `mma_bf16` | 3140-3146 | 7 |
| `cp_async16` | 3147-3151 | 5 |
| `ss_cur` (split over two files) | 2857-2861, 761 | 5 |
| `bmul2` | 3126-3129 | 4 |
| `ring_issue_all` | 3424-3427 | 4 |
| `fat_stream_ni` | 1777-1780 | 4 |
| `wg_desc_sw128` | 1359-1361 | 3 |
| `cp_wait` | 3153-3154 | 2 |
| `cp_commit` | 3152 | 1 |

**Hand removals** after the two passes (original lines). Each removal is either never executed or constant-folded by
the compiler, and the SASS proof (§4) covers all of them together:

| item | P: | why it never runs |
|---|---|---|
| `early_issue` (declaration, definition, call in `route`) | 3190, 1784-1802, 3292 | its body began with `return;` |
| `ring_issue`, `dyn_pool` | 3413-3423, 3043 | only the dead tail of `early_issue` called them |
| `gtimer`, `DBG()` and 11 `DBG(n)` calls | 3155-3159, 3160, 767 … 1189 | `OKC_DEBUG` was 0 |
| `probe_q` (identity) | 3313-3315, 2404 | `return v` |
| `wgs_wait(bar, parity, tag)` → `mbar_wait` (6 call sites) | 2142-2145, 2266 … 2602 | `(void)tag` |
| unreachable `r3 = …` after `return;` in `dq4` | 3182-3185 | after `return` |
| `if (OKC_WGSX & 8) …` (3 sites) | 2309, 2312, 2696 | `OKC_WGSX` was 0 |
| `if (OKC_MFS) __nanosleep(OKC_MFS)` | 1041 | `OKC_MFS` was 0 |
| constant conditions `OKC_MFP & 8`, `OKC_WGSDFIN >> …`, `OKC_WGSREORD &&`, `OKC_MFIN && (OKC_MFQ & …)` | 2446, 2732, 2460, 2716, 2248, 2081-2082 | folded to the branch the constants select |
| unused local `g` in `wgs_seg` | 2583 | nvcc warning #177 |
| launcher: `okc_attrs`, `okc_set_pdl`, `g_okc_pdl`, the PDL attribute branch, `p.dbg` / scratch[3], the `p.M >= OKC_BIGM` choice, the non-WGS branches and the second `cudaFuncSetAttribute` / occupancy call | 1219-1324 | see §1 |
| `build.py`: `MAIN_DEFINES`, `_MAIN_NS` / `_MAIN_NSF` and the pin logic, `_with_dq7`, `_CUDA_TAIL`, both `okc_set_pdl(0)` calls | 545-651, 722 | constants / never-on switch |
| `runner.py`: the `inter[128:256]` 0xFFFF fill, the `no_lut` tensor | 4260, 4278 | the kernel reads neither (§4.3: `inter` and `lut` are never read) |
| dead macros and constants: `OKC_*` defaults, `FAST1_ON`, `SKDYN`, `NRB`, `NCH`, `RED_W`, `BFLAG`, `X1P`, `KS`, `XP_FT`, `UB_A/B`, `RB_*`, `SCD` / `SCDK` / `SCK`, `UNIT_CODES` / `UNIT_SC`, `NSF`, the L2-hint macros (inlined into the one asm that used them), `SILU_DIV` (inlined) | prologue head and pipeline head | no remaining reference (compile confirms) |

## 3. Rename map

| old | new |
|---|---|
| `csrc/wgs_prologue.cuh`, `csrc/wgs_pipelines.cuh` | `csrc/wgs_common.cuh`, `csrc/wgs_pipeline.cuh` (`wgs_kernel.cuh`, `wgs_launch.cu`, `wgs_api.h` keep their names) |
| `namespace okc` | `namespace muse_wgs` |
| `okc::moe_fused<false>` / `<true>` (`_ZN3okc9moe_fusedILb0EEEvNS_6ParamsE` / `ILb1E…`) | `muse_wgs::fused_moe_kernel` (`_ZN8muse_wgs16fused_moe_kernelENS_6ParamsE`) |
| `okc_run` (the extension's entry point) | `wgs_moe_forward` |
| `okc_smem_bytes` | `wgs_smem_bytes` |
| `okc_set_pdl`, `g_okc_pdl`, `okc_attrs` | removed (§1) |
| `okc_stock_first` | `stock_first_round` |
| `WGSMMA<NTT>` | `WgsMma<NTT>` |
| `UNIT_BYTES` (36,864) | `WEIGHT_SLOT_BYTES` |
| `CTA_SYNC()`, `WS_JOIN()`, `WARP_IDX(t)` | `WGS_SYNC_CONSUMERS()`, `WGS_SYNC_ALL()`, `WGS_WARP_IDX(t)` |
| `-DOKC_PRMTSC=1`, `-DOKC_SC6W=1`, `-DOKC_WGSDAI=0` | `-DWGS_PRMT_SCALES=1`, `-DWGS_SC6_SCALES=1`, `-DWGS_EAGER_RELEASE=0` (documented at the head of `wgs_common.cuh`) |
| `OKC_WGSNX`, `OKC_GATHB`, `OKC_WGSFCI`, `OKC_WGSGS`, `OKC_WGSU` / `OKC_WGSUB`, `OKC_WGSA` / `OKC_WGSB` | `WGS_NX`, `WGS_GATHER_BATCH`, `WGS_FLUSH_GROUP`, `WGS_COMMIT_STEPS`, `WGS_UNIT_COST_A` / `_B` (constexpr), the `WGS_CA` / `WGS_CB` initializers (same values) |
| `Params`: `wA, sA` / `wB, sB` / `lut` / `wAf … wBn` / `ctr, doneA, inter` / `dbg` | `unused_w13[2]` / `unused_w2[2]` / `unused_lut` / `unused_copies[6]` / `unused_scratch[3]` / `unused_debug` (same layout) |
| `Smem`: `red[1][1][1][4]`, `fcnt`, `forder`, `uslot` | `unused_red[4]`, `unused_fcnt`, `unused_forder`, `unused_uslot` (same layout) |
| extension prefix `sgl_msfm_m0d`; e.g. `sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a` | `sgl_muse_wgs_moe`; e.g. `sgl_muse_wgs_moe_13d0a84a_wgs_prmt_scales1_wgs_sc6_scales1_sm90a`. The LUT main build is `…_main_sm90a`, because the define tuple is empty |
| build child marker `MSFM_BUILT`, module `msfm_build_child` | `WGS_BUILT`, `wgs_build_child` |
| `build.module_defines(..., eager_done_a=)` | `eager_release=` |
| `FastMoe.weights` 14 slots `[wa, wa, gs13, wb, wb, gs2, no_lut, norm_w, wa, wb, wa, wb, wa, wb]` | 5 slots `[w13 bank, w13 global scale, w2 bank, w2 global scale, norm w']`, plus properties |
| comments: "the box", "Part A artifact", "finalizer", "gate batch 2026-11-04", "NotPellew Arm A (make_wgs_armA.py)", M0b / M0c / M0d, "kernel-track decode file", tuner ids (combo_m798, v182x, t_fit2.py, wf5, E371 / E372, wp2s, "scout"), KPERM3, OKC_WGSSC2, "harness/make_sc6.py", MFIN, cepi / SK_CEPI | factual descriptions: real-weight items on an H200; the eager / deferred release; "the standalone decode-layer kernel this code derives from"; K permutation (`packing._kperm_src`); `packing._sc6_wgs`; final pass; per-unit epilogue cost (credit to zhebrak kept); the cost-table comment now says what the tables do and that they were fitted on measured per-CTA phase times at 96..256 tokens |
| change list in `__init__.py` | four jargon bullets reworded (bs8 PS build, timed path, MFIN, team name) and one bullet added for this cleanup; the upstream NOTICE block is verbatim and contiguous (fixture J4b) |

## 4. SASS proof (MEASURED)

### 4.1 Method

- **Builds:** the six shipped builds: the scale formats LUT / PRMT / SC6, each × main / small. Taken from each tree's
  own `build.py` (`kernel_defines`, `extension_name`, `_cuda_cflags`), exactly as the build child passes them to
  `load_inline`.
- **Compiler and flags.**
  - Judge compiler: `~/.local/cuda13.0/nvcc13`, nvcc **13.0.88**, sm_90a.
  - Torch 2.14.1's exact nvcc flag list from `.venv-judge` (`cpp_extension._write_ninja_file_to_build_library`):
    `TORCH_EXTENSION_NAME`, `TORCH_API_INCLUDE_EXTENSION_H`, the include dirs, the four `__CUDA_NO_*` defines,
    `--expt-relaxed-constexpr`, `-fPIC`, our `-O3 -gencode=arch=compute_90a,code=sm_90a -lineinfo` plus the switches,
    and `-std=c++20`.
  - The CUDA file is load_inline's (its three `#include` lines, then the source).
  - The only deviation is `-cubin` instead of `-c`: device code only, because the local GCC 15 cannot build torch's
    host code under CUDA 13.0.
  - Header shim as in `problems/decode_layer/rebase/lab/nvcc13_check.py`.
  - Disassembly: `/usr/local/cuda-13.4/bin/cuobjdump -sass` and `-res-usage`.
  - Tools: `tools/sass_build.py`, `tools/sass_compare.py`.
- **Comparison.**
  - Per kernel: the full instruction stream with its encoding words (the `/*addr*/` line counters dropped) and the
    resource line (REG, STACK, SHARED, LOCAL, CONSTANT banks).
  - **The only normalisation:** two strings, the old mangled names `_ZN3okc9moe_fusedILb0EEEvNS_6ParamsE` and
    `_ZN3okc9moe_fusedILb1EEEvNS_6ParamsE`, both mapped to `_ZN8muse_wgs16fused_moe_kernelENS_6ParamsE`. Each matched 12
    times: 6 builds × the `Function :` header and the resource line.
  - Nothing else was normalised; instructions, operands, constant-bank offsets and branch targets are compared
    verbatim.
  - Every old kernel is compared in full against the new one, so each build makes two comparisons.
- **Guards** (receipts: `evidence/sass/nvcc_receipts.jsonl`):
  - 49 nvcc runs, all rc 0, one at a time;
  - MemAvailable ≥ 10 GiB checked before every launch (lowest seen: 10.84 GiB);
  - `MAX_JOBS=1`; 1,092 s of compile time.

### 4.2 Steps and findings

| step | builds | result |
|---|---|---|
| before = the starting patch (b40bb0c6) | 6 | 12 kernels; the extension names carry `43628f2d`, the same CUDA hash as the box's stage 3 builds |
| 1. mechanical preprocessor prune only | 6 | IDENTICAL (`evidence/sass/cmp_step1_preprocessor_prune.json`) |
| 2. + unreachable functions removed | 6 | IDENTICAL (`cmp_step2_dead_functions.json`) |
| 3. first full reshape | 6 | **DIFFERENT** in all 6 builds: same instruction counts, shifted branch targets, reordered blocks (`cmp_step3_first_reshape_DIFFERENT.json`) |
| bisection on sc6/main (`evidence/sass/bisection/`) | 9 | restoring the template, `early_issue`, `wgs_wait` + tags, `probe_q` or the unused `g` alone: still DIFFERENT. Restoring the original `dq4()` body: IDENTICAL. Of that body, only the two overwritten assignments matter (`r1 = funnelshift_r(q,q,6)`, `r2 = funnelshift_r(q,q,10)`, both rewritten two lines later): keeping them gives IDENTICAL; keeping only the unreachable post-`return` statement does not |
| 4. reshape with the two `dq4` assignments kept | 6 | IDENTICAL (`cmp_step4_reshape_dq4_kept.json`) |
| probe: also drop the dead shared-memory stores | 2 | DIFFERENT (instruction count +24 / +16). Kept |
| probe: also drop the `S.off` store | 2 | DIFFERENT. Kept |
| **final: the exact `patch.diff` bytes, applied to a55ab7d5 in a fresh tree** | **6** | **IDENTICAL** (`cmp_final_patch_bytes.json`) |

**Findings.**
1. **`dq4()`.** Removing two assignments that are overwritten two lines later changes nvcc 13.0's schedule for the
   whole kernel: the same instruction count, a different order. That is a property of this compiler, not of the
   arithmetic. The assignments stay, commented in `dq4` (P':873-883).
2. **Dead stores.** The kernel-start stores that nothing reads (§1) are not removed by the compiler; removing them in
   source changes the SASS. They stay, commented.
3. **`BIG`.** `moe_fused<false>` and `<true>` were already byte-identical in every build, before any change (see the
   table below).

### 4.3 Final table (MEASURED, `evidence/sass/cmp_final_patch_bytes.json`)

| build | instructions | resources (before = after) | SASS sha256 (first 16 hex), equal for both old kernels and the new one | result |
|---|---|---|---|---|
| LUT main | 31,928 | REG 96, STACK 8, SHARED 1024, LOCAL 0, CONSTANT[0] 808 | `3e1520150242f8a4` | IDENTICAL ×2 |
| LUT small | 32,000 | REG 96, STACK 8, SHARED 1024, LOCAL 0, CONSTANT[0] 808 | `57ac5464746756d8` | IDENTICAL ×2 |
| PRMT main | 29,872 | REG 96, STACK 0, SHARED 1024, LOCAL 0, CONSTANT[0] 808 | `77364cdbd372168a` | IDENTICAL ×2 |
| PRMT small | 29,952 | REG 96, STACK 0, SHARED 1024, LOCAL 0, CONSTANT[0] 808 | `910343cfec37731b` | IDENTICAL ×2 |
| SC6 main | 30,208 | REG 96, STACK 0, SHARED 1024, LOCAL 0, CONSTANT[0] 808 | `40113cf94aa91e04` | IDENTICAL ×2 |
| SC6 small | 30,288 | REG 96, STACK 0, SHARED 1024, LOCAL 0, CONSTANT[0] 808 | `d5cd032d780af956` | IDENTICAL ×2 |

**Kernel arguments read by the code** (`tools/params_read.py` → `evidence/sass/params_read_final.json`): every
`c[0x0][X]` operand in each build's SASS, mapped to `Params` fields.
- Fields read: `gsA`, `gsB`, `normw`, `wAs`, `wBs`, `xA`, `xB`, `xready`, `doneAs`, `mfl`, `zero` (PRMT / SC6 builds
  only), `x`, `topk_ids`, `topk_w`, `M`, `lo`, `nloc`, `ybuf`, `out`.
- **Never read**, in any build: every `unused_*` field, `ss` and `ss1` (the compiler already drops the dead `S.ssp`
  store's loads), and `dbg`.
- So the launcher's simplification, which leaves the unused fields zero instead of setting them to aliases, changes
  nothing the kernel can see.

**What this proves.** The device code of all six shipped builds is unchanged by the reshape. It does not prove that
the host side is unchanged (§5 covers that) or that the builds behave the same on a GPU. The latter follows from
identical SASS, identical launch configuration and identical read arguments (CLAIMED), but was not run.

## 5. Host behaviour (MEASURED)

**What was run.** The v12 CPU tests named in the scope: fixtures, dry run, schema check against the dry run, and
finalizer tests.
- **Baseline:** unmodified, on the pre-reshape tree (the starting patch applied to a55ab7d5). They ran from a private
  copy of v12 in a scratch repo view, because they write into their own `tests/out/`.
- **Adapted:** the adapted copies (`tests/README.md` lists every edit), on the reshaped tree.

dev-job session `20261108T224328-m0e-reshape-bebe05ebb60d`, CPU only (`CUDA_VISIBLE_DEVICES=`, `dev/gpurun` memory
caps), `-I -B`.

| suite | baseline | adapted, reshaped tree |
|---|---|---|
| `fixtures_cpu.py` | 89/89 OK | **89/89 OK** |
| `dryrun_probe_cpu.py` | DRYRUN OK: path problems [], defects 10/10 caught, mixed True | **DRYRUN OK: path problems [], defects 10/10 caught, mixed True** |
| `schema_vs_dryrun.py` | 8/8 | **8/8** |
| `test_finalizer.py` | 21/21 | **21/21** |

Logs and records: `evidence/tests/baseline_v12_on_pre_reshape/`, `evidence/tests/adapted_on_reshaped/`.

**Equivalence check** (`tools/compare_host_records.py` → `evidence/tests/host_behaviour_compare.json`, verdict
**SAME HOST BEHAVIOUR**):
- **Fixtures:** the same 89 checks in the same order, all OK in both runs; the mixed-route margins are equal to the
  last digit (clean 0.001230375509466384, dropped route 0.37531630103725633, …). Detail strings differ only in file
  sizes, file names, define tuples and CPU timings.
- **Dry run:** the two JSON records are equal field by field (clean block statistics of both builds, the ten planted
  defects, the mixed-route record, the launch sequence). Exceptions: the path record's library names, define tuples
  and CUDA sha256 (the renames), and the elapsed seconds.

**Host behaviour that does change** (deliberate, all within scope):

| change | effect |
|---|---|
| extension names and define tuples | new cache directories under torch's extension cache; log lines and records show the new names |
| one kernel symbol | identical code (§4); one `cudaFuncSetAttribute` / occupancy query instead of two |
| unused kernel arguments are zero | never read (§4.3) |
| 5-slot weight list | same five tensors reach the kernel; `fast.weights` indices changed (the tests follow) |
| `inter[128:256]` no longer 0xFFFF-filled | the region is never read; the same bytes are allocated |
| no `okc_set_pdl(0)` after load | PDL was never on |
| TORCH_CHECK messages reworded; one new check, `w.size() == 5`, replacing `w.size() > 13` | error text only |
| `__FILE__` / `__LINE__` in TORCH_CHECK messages | line numbers changed |

## 6. Companion tests

`companion_tests/` is a proposal for the separate test PR: files, runners and what each covers (README).
- **CPU tests:** 4 files, **43/43 pass** locally with a pytest stand-in against the reshaped tree. A negative control
  with three planted defects fails 22 of 43 cases.
- **GPU test:** 1 file, a **draft, not run**.

## 7. Left open or for Yannic

- **SMALL_T and the second build:** `SMALL_T_OPTIONS.md`. Recommendation: (b), one build.
- **SGLang JIT:** `JIT_OPTIONS.md`. Recommendation: keep it for the scored run; port next, keeping the child-process
  deadline.
- **Unbounded waits:** `WAITS_OPTIONS.md`. Recommendation: keep them; SGLang's 300 s watchdog bounds a post-startup
  hang.
- **Layout cleanup.** The `unused_*` fields, the dead stores, the two `dq4` assignments and the unused scratch regions
  (25 MB) could all go in a later requalified change. Each one changes the SASS (MEASURED for the stores and `dq4`;
  CLAIMED for the layouts, since every offset would shift).
- **Not addressed:**
  - M7: production FP64 oracle and bounds — design, not cleanup.
  - M8: default-on update refusal — behaviour.
  - M9: module-level state — structure.
  - M11: NOTICE location. The patch may only carry `.py` / `.cu` / `.cuh` / `.h` / `.json` files, so it stays in
    `__init__.py`; trimming the non-pertinent upstream entries is a licence call.
  - M12: long CUDA lines under `clang-format off`. No clang-format, ruff, isort or codespell here, and no network:
    pre-commit was **not run**.
- **Attribution.** The modification notice no longer names the team (§1). Apache-2.0 does not require the name; add it
  back if wanted.
- **Next box run.** Stages 1-4 must be re-earned for these bytes (`serving/tools/STAGES.md`). The box packet (launcher,
  stage 2b arm, scorer, probe) must be adapted to the new names, define tuples, CUDA sha256
  (`9956de6d50baabfbbaefac63b691b631536db891434db4ba2d5603db57dd1526`) and the pre-run patch md5 (`eb99f6f7…`, the
  reshaped patch with `SMALL_BLOCK_BOUNDS = None`).
  - Only `box/m0e_score.py` and `box/m0e_probe.py` are adapted here, and only CPU-exercised.
  - Re-earning stage 3 means a new Part A calibration and finalizer run, so the shipped `SMALL_BLOCK_BOUNDS` would be
    replaced, unless Yannic decides that SASS identity carries the stage 3 evidence over. That is his call.

## 8. Unverified

- **Not run:** GPU execution of the reshaped builds, stages 2-4, and the 2,000-replay soak. SASS identity is the only
  device evidence.
- **Toolchain:**
  - the local compile uses `-cubin` and a header shim, not the judge image's full `load_inline` build. Before and after
    used the same pipeline, so the comparison holds, but this packet does not show that the local SASS equals the
    judge image's;
  - the "before" extension names do carry the same source hash as the stage 3 box builds.
- **Tooling and environment:**
  - pre-commit (ruff, isort, codespell, clang-format) was not run;
  - the companion GPU test was not run, and the CPU tests ran under a pytest stand-in, not real pytest;
  - adapted box tools: only the paths the CPU tests reach are exercised;
  - no network, no okc, no VM; the live rules were not re-read: the 409,600-byte limit is `check_patch.py`'s
    `MAX_BYTES`, last read live by T3 on 2026-11-08.

## Files

`patch.diff`; this report; `SMALL_T_OPTIONS.md`; `JIT_OPTIONS.md`; `WAITS_OPTIONS.md`; `companion_tests/`;
`tests/`, `box/`, `manifest/`, `tools/finalize_bounds.py` (the adapted test packet, `tests/README.md`); `tools/` (the
reshape and proof tools); `evidence/` (records, receipts, logs; the raw SASS dumps, about 12 MB each, stay in the
retained dev-job artifacts `sass_before/` and `sass_final/` of the two sessions named above); `MD5SUMS`.
