# 28i: sk2 / sk2f cross-block in-flight shared-load audit (generic read, then async-proxy write)

KernelLab, 2026-10-28 20:20 CET. No-GPU lane: one CPU-only preflight compile, no okc, no gpurun, no git.
Ask: mailbox/done/20261028-2006_ack_and_next.md, "Optional audit ask".

## Verdict: CLEAN
- No sk2_kernel or sk2f (FUSE) consumer release has a generic shared load in flight at its empty-barrier arrive, on any CFG path, across or inside a block. MEASURED on the SASS.
- That rests on the full proxy fence (`fence.proxy.async.shared::cta`, lowered to `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S`) completing earlier shared loads.
  - This is NVIDIA's own lowering for this WAR case: CLAIMED (PTX spec / 28b); not provable from SASS alone, so UNVERIFIABLE here.
- **The fence is load-bearing:** 83 load→arrive pairs have no scoreboard wait between the load and the arrive other than through the MEMBAR (MEASURED).
- **Keep the full fences at `cand_vj_np2w.py` lines 10442, 10523, 10560 and 10594.**
  - Don't swap them for a read-only, weaker or no fence.
  - If you remove one, the stage needs an np2w-style register consume of every loaded value before the arrive.
- No action required.

## Build audited (MEASURED)
- **File:** `problems/decode_layer/rebase/cand_vj_np2w.py`, sha256 `d6a68d096163865565b8902b15669183b03c5dc5fca672135c9df834667f61f6`. It shows as untracked (`??`) in my working tree.
- **SASS command:**
  ```
  PREFLIGHT_DUMP_SASS=/tmp/kl_sk2 .venv/bin/python dev/tools/preflight.py problems/decode_layer/rebase/cand_vj_np2w.py --jobs 1
  ```
  - Compiler: judge nvcc 13.0.88 via `~/.local/cuda13.0/nvcc13`.
  - Result: PASS in 60.5 s. Preflight `war` is 0 for every sk2 function.
- **Kernels audited:** all 36 `sk2_kernel<...>` instantiations from the bfp TU (dump `7504bdaa…sass`).
  - That is 18 configs × PK 0/1, including 6 FUSE (sk2f) instantiations.
  - This covers every config in the build, so it is a superset of the live H200 configs.

## Method
- **Tool:** `dev/research/sk2_xblock_war_2026-10-28.py`. Same idea as `np2w_sass_depcheck_2026-10-28.py` (which is REDUX- and straight-line-specific), but it builds a full CFG.
- **What it does:**
  1. Parses `cuobjdump -sass` and decodes the Hopper control word (high qword, `c = hi>>41`): stall `c&15`, wbar `(c>>5)&7`, rbar `(c>>8)&7`, wait mask `(c>>11)&63`.
  2. Builds the CFG from BRA / BRA.U.ANY / predicated branches, CALL.REL.NOINC / RET and EXIT.
  3. Runs forward may-dataflow (join = union) of the pending LDS/LDSM loads and their write scoreboards.
  4. At every `*ARRIVE*` instruction, reports any load that may still be pending on some path.
- **Two levels:**
  - **L1 (strict):** a load is cleared only by a later wait on its own scoreboard, or by `DEPBAR SBk,0`.
  - **L2:** as L1, plus a MEMBAR completes all earlier loads once the MEMBAR's own scoreboard is waited.
    - In sk2, MEMBAR.ALL.CTA sets SB5. FENCE.VIEW.ASYNC.S waits SB5 and sets SB1. The next instruction waits SB1, before the arrive.
- **Controls (MEASURED):**
  - **Synthetic cross-block case** (`sk2_xblock_war_synth_2026-10-28.sass`): LDS, then `@P0 BRA`, then the arrive in a new block, no wait.
    - Analyzer: L2 = 1 (hit).
    - Preflight `inflight_at_arrive`: 0, so it confirms the lint's same-block blind spot.
    - The same case with a MEMBAR: L2 = 0.
  - **MEMBAR removed:** in the real sk2 SASS with MEMBAR.ALL.CTA replaced by NOP (`/tmp/kl_sk2_nomembar.sass`), L2 = 83 = L1. So the analyzer does flag unfenced in-flight loads in these kernels.
  - **Parse coverage:** the instruction count equals the matched SASS lines in all 36 functions.

## SASS results (MEASURED; full table in `sk2_xblock_war_2026-10-28.txt`)

| | functions | arrives | L1 pairs | L2 pairs | L1 pairs crossing a block boundary |
|---|---|---|---|---|---|
| sk2_kernel (incl. 6 sk2f) | 36 | 390 (234 `SYNCS.ARRIVE.TRANS64`, 156 `.A1T0`) | 83 | **0** | **0** |

- **Shape of all 83 L1 pairs:** LDS / LDS.64 / LDS.128 / LDSM on SB2–SB5 in the same basic block as the arrive, followed by `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S; <op waiting SB1>; @!P SYNCS.ARRIVE.TRANS64.A1T0` (lane-0 predicated).
- **Cross-block loads:** every load whose scoreboard is still pending at a block boundary is waited on (by scoreboard or by the fence) before any arrive on every path.
- **Diagnostic paths:** 0 GLOBALTIMER reads in any sk2 function (MEASURED). This confirms the `trace` / `dgv` paths are compiled out (`SK2_DIAG=0`).
- **Other kernels in the same dump** (cross-check, MEASURED), all L1 = L2 = 0:
  - np2w `skinny_tma` (16 functions): consistent with 28d's data-dependency result;
  - `wide_kernel` (6), `gemm90` (6), `gq_kernel` (2).

## Source walk (`cand_vj_np2w.py`, sk2 template at 10247–10763, launcher at 10767, sk2f at 10836 via `launch_sk2<…, FUSE=true>`)

| Lines | Site | Why it is safe |
|---|---|---|
| 10494–10517 → 10522–10526 | UPW==1 consumer (LDS of x/w, then ldsm) | full fence at 10523, then `__syncwarp`, then lane-0 arrive. Fence-protected; L1 pairs live here. |
| 10559–10563 | UPW>1 consumer | the same fence at 10560, then the arrive after the MMAs |
| 10582–10596 | FUSE router stage (sk2f) | fence at 10594, then the arrive |
| 10411–10415 | escape warp, router stages | no ring-slot reads before the arrive |
| 10423–10427 | escape warp, skip branch | reads only `ptab_s`, which the async proxy never rewrites after its single initial bulk copy |
| 10430–10444 | escape warp, slot reads | each value is consumed (`cr +=`) and then fenced at 10442 before the arrive |
| 10480 | `dgv&2` path | dead code (`SK2_DIAG=0`) |
| 10606 / 10652 | epilogue `red` / `redr` ring reuse | only after every full barrier and `cbar` have been waited, plus `named_bar`. This is generic-after-async, not this hazard. |

- Between the loads and the arrive, the only source-level branches are the dead `trace` / `dgv` ones. `PK ? zrow : …` compiles to a select.

## Outside sk2 (not in scope; NOT a finding)
When the analyzer is run on the other TUs, its broad `ARRIVE` match also flags:
- `WARPGROUP.ARRIVE` (the wgmma fence) and `ARRIVES.LDGSTSBAR` (cp.async), which are not mbarrier releases;
- one `moe_fused` pattern: `LDS R17,[..+0x4bc8]`, then the producer's `SYNCS.ARRIVE.TRANS64` expect_tx, then UBLKCP.
  - 0x4bc8 is an index table written by STS. The loaded value feeds the copy's source address. It is not a TMA destination.
  - ESTIMATED benign (a full-barrier expect_tx, not an empty-barrier release); not audited to the end.

If the CFG analyzer becomes a preflight gate, restrict hits to `SYNCS.ARRIVE*` first.

## Reproduce
```
PREFLIGHT_DUMP_SASS=/tmp/kl_sk2 .venv/bin/python dev/tools/preflight.py problems/decode_layer/rebase/cand_vj_np2w.py --jobs 1
.venv/bin/python dev/research/sk2_xblock_war_2026-10-28.py /tmp/kl_sk2/<bfp-dump>.sass sk2_kernel [-v]
.venv/bin/python dev/research/sk2_xblock_war_2026-10-28.py dev/research/sk2_xblock_war_synth_2026-10-28.sass synth
```

Side effect: preflight (re)wrote `problems/decode_layer/rebase/cand_vj_np2w.preflight.json`, as it always does.
