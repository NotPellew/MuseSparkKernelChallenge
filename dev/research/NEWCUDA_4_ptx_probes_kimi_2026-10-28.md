| Evidence | Area / post-PTX-9.0 form | CUDA 13.4 sm_90a | SASS, old → new (whole probe) | Can CUDA 13.0 reproduce the cheap form? | Hot-path verdict |
|---|---|---|---|---|---|
| MEASURED L,B1 | `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` | Accept | Full fence 136 → read fence 136; per five unrolled sites, 5×`MEMBAR.ALL.CTA` + 5×`FENCE.VIEW.ASYNC.S` → 5×`NOP` | **Yes, emit nothing.** The 13.0 empty-asm control has 128 instructions; the 13.4 read-fence probe has 136 (five site NOPs plus three other alignment/codegen NOPs). Thus empty is no worse and is not byte-identical in this larger context. | **Actionable win at READ-only WAR releases; keep full fences at writes.** |
| MEASURED L,B1 | `fence.proxy.alias.release.sys` | Accept | Bare alias 160 → 120; per five sites, `MEMBAR.SC.GPU`+`MEMBAR.SC.SYS` → one `MEMBAR.ALL.SYS` | Not exactly in the tested context. Old `fence.release.sys` gives the same core `MEMBAR.ALL.SYS`, but its whole probe is 136 and adds CTA/error barriers. Old `membar.sys` is 144. | Static win, but no frozen-file alias site and no exact 13.0 whole-probe reproduction. |
| MEASURED L,B1 | `fence.proxy.alias.acquire.sys` | Accept | Bare alias 160 → 120; per five sites, two MEMBARs + `CCTL.IVALL` → `CCTL.IVALL` only | **Yes, exactly:** old `fence.acquire.sys` has the identical 120-instruction sequence on both compilers. | No new opportunity on 13.0; no frozen-file alias site. |
| MEASURED L,B1 | `ld.global.b32.proxy::readonly` | Accept | 232 → 232, **identical instruction sequence** | Yes, plain old `ld.global.b32` already gives it. | No instruction win. |
| MEASURED L,B1 | `cp.async.bulk.relaxed.cta...b128` | Accept | 192 → 192; `UBLKCP.S.G` → `UBLKCP.S.G.STRONG.SM` | Same count with old weak spelling, but weak is not the relaxed/strong semantics. | No instruction win. |
| MEASURED L,B1 | `cp.reduce.async.bulk.relaxed.cta...add.f32` | Accept | 432 → 432; `UBLKRED...RN` → `UBLKRED...RN.STRONG.SM` | Same count with old default spelling, with different semantics. | No instruction win. |
| MEASURED L,B1 | `cp.reduce.async.bulk...add.noftz.f32` | Accept | 432 → 432, **identical** | Yes, old default `add.f32` already has the same SASS (the PTX text also says its default is no-ftz). | No instruction win. |
| MEASURED L,B1 | `red.global.add.noftz.f32` | Accept | 256 → 256; `REDG...FTZ.RN.STRONG.GPU` → `REDG...RN.STRONG.GPU` | Same count; old default is FTZ, so this is a semantic change, not a free spelling. | No instruction win. |
| MEASURED L,B1 | `cp.async.bulk.prefetch.L2.global.L2::evict_last` | **Reject sm_90a** | Old cache-policy control 344; new form rejected (`sm_107f` family feature) | New spelling also rejected by 13.0. | Not Hopper-usable; Beam rank 8 is refuted for sm_90a. |
| MEASURED L,B1 | `cp.async.bulk.multicast::cluster::32b` | **Reject sm_90a** | Old 192; new form rejected (`sm_107f` family feature) | Rejected by 13.0 too. | Not Hopper-usable. |
| MEASURED L,B1 | `cp.async.bulk...mbarrier::report::validity` | **Reject sm_90a** | Old 192; new form rejected (`sm_107f` family feature) | Rejected by 13.0 too. | Not Hopper-usable. |
| MEASURED L,B1 | `cp.async.bulk...ignore_oob`, zero ignored bytes | Accept | 192 → 192, **identical** | Yes, old bulk copy already gives the same SASS for the zero-ignore case. | No direct instruction win; boundary-handling savings were not probed. |
| MEASURED L,B1 | `prefetch.global.L1::32B.valid_addr` | Accept | 128 → 128; `CCTL.E.PF1` → `LDG.E.U8` | Same count with old prefetch, but a different operation/encoding. | No instruction win. |
| MEASURED L,B1 | `mbarrier.try_wait.parity.phase_type::primary` | Accept | 136 → 136, **identical** | Yes, old parity wait already gives it. | No instruction win. |
| MEASURED L,B1 | `mbarrier.try_wait.parity.phase_type::conditional` on layout v0 | Accept | 136 → 136, **identical** | Yes, old primary parity wait is identical on v0. | No instruction win on current v0 barriers. |
| MEASURED L,B3 | `mbarrier.try_wait...phase_type::primary` with report predicate/value | Accept | 136 → 128; **one `SYNCS.PHASECHK` per wait in both**, delta is surrounding address/codegen | Not reproduced: 13.0 old wait plus the v0-equivalent `u = 0` remains 136. New spelling is rejected by 13.0. | Measured static reduction, but not an actionable judge win and not a cheaper wait instruction. |
| MEASURED L,B1 | `mbarrier.init.layout::v0` | Accept | 136 → 136, **identical** | Yes, old `mbarrier.init` already gives it. | No instruction win. |
| MEASURED L,B1 | `mbarrier.check_layout.layout::v1` | Accept | 136 → 152 (+16), including three `SYNCS.LD.64` | Old code has no equivalent check; new spelling is rejected by 13.0. | Worse, and only a checking operation. |
| MEASURED L,B1 | `st.async...b128` vs old `v4.b32` | Accept | 152 → 152; **both one `STAS.128`** | Yes, old `v4.b32` already gives the same instruction and count (register allocation differs). | No instruction win. |
| MEASURED L,B1 | `cvt.rn.satfinite.e4m3x2.bf16x2` | **Reject sm_90a** | Old expansion 112; new form rejected (`sm_100f` family and later) | New spelling rejected by 13.0 too. | Not Hopper-usable; Beam rank 6 is refuted for this conversion. |
| MEASURED L,B1 | `cvt.rn.bf16x2.e4m3x2` | **Reject sm_90a** | Old expansion 112; new form rejected (`sm_100f` family and later) | New spelling rejected by 13.0 too. | Not Hopper-usable; Beam rank 13 is refuted for this conversion. |
| MEASURED L,B1 | `cvt.rn.satfinite.e2m1x2.bf16x2` | **Reject sm_90a** | New form rejected | Rejected by 13.0 too. | Not Hopper-usable; no legal old packed equivalent on sm_90a. |
| MEASURED L,B1 | `cvt.rz.satfinite.e4m3x2.bf16x2` | **Reject sm_90a** | Old expansion 112; new form rejected | Rejected by 13.0 too. | Not Hopper-usable. |
| MEASURED L,B1 | `add/mul/fma.f32x2` | **Reject sm_90a** | Old two-scalar-op controls 280 each; each new form requires `sm_100+` | Rejected by 13.0 too. | Beam rank 4 is false for FP32x2 on Hopper. |
| MEASURED L,B1,B2 | `add/mul.bf16x2`, `fma.rn.bf16x2` | Accept | 312 → 312 each, **identical** | Already legal and identical on 13.0. | No post-13.0 Hopper win. |
| MEASURED L,B3 | `ld.volatile.local.b32` | Accept | 256 → 296 (+40) | New spelling rejected by 13.0. | Worse in this probe. |
| MEASURED L,B3 | `st.volatile.local.b32` | Accept | 272 → 272, **identical** | New spelling rejected by 13.0, but old store already gives the SASS. | No instruction win. |
| CLAIMED (primary PTX release notes) | `griddepcontrol`, `elect.sync`, `membar`, `barrier` | No new 9.1–9.4 spelling to probe | `elect.sync` remains PTX 8.0/sm_90; `griddepcontrol` is also pre-9.0 | Not applicable | No post-13.0 candidate in the requested areas. |

# NEWCUDA-4: PTX 9.1–9.4 probes for H200/sm_90a

Date: 2026-10-28. Author: Kimi research sub-agent for NotPellew. Candidate files were read-only; no `okc` command and no git mutation was used.

## Bottom line

1. **The read-only WAR proxy fence is the only actionable 13.0 win found.** The full fence costs `MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S` per site. The 13.4 read-only form becomes a NOP, and 13.0 can simply emit no instruction at a source-documented read-only site. This generalizes the earlier fence probe, with one refinement: in this larger loop the 13.4 form is a real `NOP` slot and the empty-asm control is eight whole-kernel instructions shorter, so “identical machine code” is not universally true.
2. **No other ranked hot-path item gives a new judge-side instruction win.** The useful old forms are already identical or same-cost. Alias acquire is cheaper than bare alias but exactly reproducible with `fence.acquire.sys`; alias release has no exact old whole-probe equivalent and has no frozen-file site. Report waits save eight surrounding instructions in one probe but cannot be spelled on 13.0 and do not reduce the wait itself.
3. **Several NewCUDA-1 architecture assumptions are measurably wrong for sm_90a:** FP32x2 arithmetic, BF16↔FP8/FP4 packed conversions, 32-bit bulk multicast, bulk report mechanisms, and bulk-prefetch `evict_last` all reject under 13.4 for sm_90a. BF16x2 add/mul/fma already work on 13.0 and are unchanged.

## Evidence keys and commands

- **L** — local CUDA **13.4.92**, command:
  ```bash
  python3 h200/spec/newcuda4/probe.py \
    --nvcc /usr/local/cuda-13.4/bin/nvcc \
    --out h200/spec/newcuda4/results/local
  ```
  Follow-ups used the same driver with `--out .../local_fma --only arith_bf16x2_fma` and `--out .../local_extra --only mbar_report_v0_codegen,ld_local_volatile,st_local_volatile`.
- **B1** — box CPU-lane job **`0274-newcuda4-kimi2`**, CUDA **13.0.88**, command:
  ```bash
  bash h200/devbox_ensure.sh
  bash h200/remote_dev.sh sync --host okc-h200p h200/spec/newcuda4/probe.py
  bash h200/remote_dev.sh queue okc-h200p --cpu --timeout 10m \
    --label newcuda4-kimi2 -- \
    python3 h200/spec/newcuda4/probe.py \
      --out h200/spec/newcuda4/results/cuda130
  bash h200/remote_dev.sh wait --host okc-h200p 0274-newcuda4-kimi2 --timeout 600
  ```
- **B2** — **`0275-newcuda4-fma`**, corrected BF16 FMA pair; **B3** — **`0279-newcuda4-extra`**, local-volatile and report-codegen pairs. Both used the same queue/wait pattern and `--only` selections shown above. Their results were fetched into `h200/spec/newcuda4/results/cuda130_fma` and `cuda130_extra`.
- `0272-newcuda4-kimi` was a failed driver-path attempt and compiled nothing; it is not evidence for any SASS result. The corrected driver resolves bare `nvcc` through `PATH`.

Every probe is a 128-thread kernel with a loop, shared-memory reads/writes, CTA barriers and an mbarrier. Arithmetic results are consumed. The generated `.cu`, exact compile command, full SASS and errors are under `h200/spec/newcuda4/results/`. Counts above are whole-kernel instruction counts from `cuobjdump -sass`, normally containing five unrolled instances of the probe operation. They are static code-shape evidence, not runtime benchmarks.

**Cross-compiler control (MEASURED L,B1,B2,B3):** every valid old control has exactly the same SASS instruction sequence under 13.0 and 13.4. This is why an identical old/new 13.4 pair also establishes that the old 13.0 spelling has the same SASS.

## Documentation and CCCL inventory

**MEASURED (primary sources read):** the local toolkit has no PTX ISA manual, so the official [PTX ISA 9.4 document](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) was downloaded and its release notes and instruction target notes were read directly. CCCL is installed at `/usr/local/cuda-13.4/targets/x86_64-linux/include/cccl` (not the top-level `include/cuda` path).

- `cuda/std/__cccl/ptx_isa.h:40-54` maps CUDA 13.4 → PTX ISA 9.4 and CUDA 13.0 → PTX ISA 9.0.
- Hopper-legal wrappers with post-9.0 guards are `cp.async.bulk.ignore_oob` (9.2), read-only proxy fence (9.4), alias acquire/release (9.4), mbarrier layout/check and phase/report forms (wrapper guard 9.4; PTX release notes introduce phase/report in 9.3), and `prefetch.global.L1::32B.valid_addr` (9.4).
- PTX target notes add Hopper-legal forms not represented by those wrappers: bulk relaxed/scope (9.3), `ld.proxy::readonly` (9.4), local volatile ld/st (9.1), FP32 `.noftz` reductions (9.4), and `st.async.b128` (9.2).
- The same target notes reject the NewCUDA-1 assumptions listed above: FP32x2 is `sm_100+`; the tested BF16 packed conversions are `sm_100f` family and later; multicast32/report/prefetch-evict are `sm_107f` family features.

All documentation-derived rows that were not compiled are **CLAIMED**. Compile outcomes and SASS statements are **MEASURED** with L/B keys above.

## Frozen-candidate mapping

### 1. Read-only WAR fence — actionable

At each site below, the expected removed core cost is **one `MEMBAR.ALL.CTA` plus one `FENCE.VIEW.ASYNC.S` per dynamic execution**. Use the existing version-guarded `NP_READ_PROXY_FENCE` pattern only where all generic accesses to the handed-back stage are reads. Producer handoffs, generic writes into an x/Q/K/V stage, and global-writer fences stay full.

Runtime costs below are **MEASURED prior team results**, not re-measured by this compile-only task (`dev/kb/infra.md:172`). They are upper context for the full-fence removal, not additive gains across candidate files.

| Problem / files | Read-only release sites and status | Prior measured full-fence cost |
|---|---|---|
| Prefill `cand_vj_hard1.py` | `rel_sync()` at `problems/prefill_layer/rebase/cand_vj_hard1.py:1049-1055`, used before the empty arrives (first use at line 1373). Replace its full fence at source-documented read-only consumers. `cand_vj_hard2.py:1075-1081` already uses `NP_READ_PROXY_FENCE`. `cand_vj_base.py` and `cand_vj_h2_nofence.py` are no-consumer-fence controls, not new edit targets. | **5.25%** (prior prefill A/B; candidate comments identify job 0231). |
| MoE full-fence variants | `FENCE_PROXY()` consumer sites in `cand_vj_hard.py` (1243,1545,2143,2348,2356,3027), `cand_vj_hard2.py` (1250,1552,2150,2355,2363,3034), `cand_vj_h_fences.py` (1240,1542,2140,2345,2353,3024), `cand_vj_hard3.py` (1247,1549,2147,2352), `cand_vj_hard4.py` (1251,1553,2151,2356), `cand_vj_h_h3cmp.py` (1250,1552,2150,2355), `cand_vj_h_m16.py` (1250,1552,2150,2355), `cand_vj_h_m16b.py` (1251,1553,2151,2356), `cand_vj_h_m16c.py` (1249,1551,2149,2354), `cand_vj_h_m16fd.py` (1250,1552,2150,2355), `cand_vj_h_m16ns4.py` (1255,1557,2155,2360), and `cand_vj_h_fences_tma.py` (1240,1542,2140,2345). These are under `problems/moe_w4a16/rebase/`. `cand_vj_hard5.py` already has the read fence at 1300,1602,2200,2405,2413,3088; `cand_vj_h5_nofence.py` is its control. | **2–3% on small builds** (prior team measurement; the KB entry does not record a job id). |
| Decode full-fence variants | Ten sites per file: six `NP_WAR_FENCE()` calls plus four direct K2 asm fences. In `cand_vj_np1b.py`: 6372,6674,7272,7477,7485,8160 and 10407,10488,10525,10559. The same pattern is in `cand_vj_np1_frozen.py`, `cand_vj_np2.py`, `cand_vj_np2b.py`, `cand_vj_h1a.py`, and `cand_vj_h1b.py` under `problems/decode_layer/rebase/`. `cand_vj_np2c.py` already covers R1–R11 at 2226,6417,6719,7317,7522,7530,8205,10461,10542,10579,10613. | **~0.26%** (prior team measurement; no job id in the KB entry). |
| Attention page-index ring | One K2 page-index-read site per file: `cand_vj_hard.py:2144`, `cand_vj_hard3.py:2141`, `cand_vj_hard4.py:2145`, `cand_vj_h_qlen.py:2145`, `cand_vj_h_k2.py:2134`, and `cand_vj_h_ns264.py:2143`, all under `problems/attention_decode/rebase/`. Other `fence_proxy_async()` calls in these files order generic **writes** before wgmma and are not eligible. | Not separately measured here; do not automatically assign the decode-layer 0.26%. |

The site inventory is **MEASURED by source inspection**. Read/write classification follows the candidates' own reader/writer comments; any new edit still needs the required block A/B, sanitizer, soak and review gates.

### 2. Alias acquire/release — static reduction, no candidate site

**MEASURED by source search:** no `problems/*/rebase/cand_vj_*.py` file contains `fence.proxy.alias`. Therefore there is no frozen-candidate cost to assign. If an alias acquire appears later, old `fence.acquire.sys` already gives the exact cheap SASS. Alias release's new one-membar form was not exactly reproducible in the whole old-fence probe and must not be treated as a semantics-preserving replacement merely because the core membar matches.

### 3. Report wait — non-actionable static reduction

The 128-instruction report form could be experimented with at layout-v0 parity waits such as `problems/prefill_layer/rebase/cand_vj_base.py:1009`, `problems/attention_decode/rebase/cand_vj_base.py:854`, `problems/decode_layer/rebase/cand_vj_np1b.py:6088`, and `problems/moe_w4a16/rebase/cand_vj_hard.py:959`, but **13.0 rejects the spelling**, the old `u = 0` code-order control does not reproduce the eight-instruction reduction, and both forms still issue one `SYNCS.PHASECHK`. No runtime cost is claimed and no candidate edit is recommended for the judge.

## What not to pursue from the current ranked list

**MEASURED L,B1,B2,B3:** do not spend Hopper candidate time on FP32x2 packed arithmetic, BF16↔FP8/FP4 packed cvt, multicast32, bulk report mechanisms, or bulk-prefetch `evict_last`. Do not expect instruction savings from `ld.proxy::readonly`, bulk relaxed/scope, `.noftz`, `st.async.b128`, primary/conditional/layout v0 mbarrier spellings, or local volatile stores. `ld.volatile.local` and `mbarrier.check_layout` were worse in these probes.

No runtime candidate benchmark was run; all expected performance statements beyond the three prior fence-cost figures remain **CLAIMED until a candidate-level paired A/B**.
