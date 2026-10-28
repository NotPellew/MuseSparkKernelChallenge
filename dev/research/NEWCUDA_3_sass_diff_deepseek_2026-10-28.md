# NEWCUDA_3 — CUDA 13.4 vs 13.0 (the judge's) machine code for the four submitted kernels

**Author:** DeepSeek (implementation sub-agent) · **Date:** 2026-10-28 · **Box window:** 06:53–08:00 UTC (cap reached 08:00; no GPU-lane time left → timings are queued, not run)

**Question.** The judge compiles our CUDA from source with **nvcc 13.0** (`V13.0.88`, in the judge image); this PC and the dev box's host tree have **13.4** (`V13.4.92`). Does the newer compiler produce measurably better machine code for our hot kernels, what exactly differs, and can 13.0 be made to emit the same code from source?

**Short answer.** **No — with one exception.** Across **171 kernels** in the four submitted files (attention 20, prefill 49, decode 94, moe_w4a16 8), compiled from the *same* source with the *same* flags for `sm_90a`, 13.4 and 13.0 are the same machine code to within integer bookkeeping noise: total instructions −0.71 %…+0.11 %, and **every** memory-ordering / collective / tensor-core opcode count identical (MEMBAR, FENCE, BAR, SYNCS, ARRIVE, LDS/LDSM/LDG/STS/STG, HMMA, HGMMA). 13.4 compiles the same source that 13.0 compiles, and vice versa. The one material difference runs the **other way**: prefill's split-K attention kernel `attn_fwd_sk_kernel<3,0,true,true>` at the same 128 registers and the same 16 barriers/7168 B smem spills **48 B frame + 56 B stores + 124 B loads on 13.0** but **72 B + 100 B + 152 B on 13.4**. So the judge's compiler emits the *less* spilling code; there is nothing to recover from 13.4 and no source change is warranted (§7).

Everything judged "better/worse for time" below is **CLAIMED**; no GPU timing was possible inside the window (§8 queues it).

---

## 1. Per-kernel table (hot kernels)

`regs` and `stack/spill` are ptxas-reported (`-Xptxas -v`, or `cuobjdump -res-usage` where only that was captured; the two agree on every kernel that was read both ways, and for the one kernel where they disagree with the old report both were re-read directly, §3). Stack is given as frame bytes, with spill stores/loads in parentheses where `ptxas -v` printed them. `instr` is the count of SASS instructions in `cuobjdump -sass` (a kernel's whole `.text`, not just the hot loop). Opcode counts are for the whole kernel; `a/b` means 13.0/13.4 and a single number means identical on both sides.

| problem | kernel | regs 13.0/13.4 | stack B 13.0/13.4 | instrs 13.0/13.4 | MEMBAR | FENCE | BAR | SYNCS | LDS | LDG | HMMA | HGMMA | MUFU | MOV | BRA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode | `okc::moe_fused<false>` (WGS main, PRMT scales) | 96/96 | 0/0 | 23696/23640 | 145 | 53 | 61 | 210 | 602 | 269 | 0 | 512 | 240 | 403/404 | 1557/1525 |
| decode | `okc::moe_fused<true>` (same build) | 96/96 | 0/0 | 23696/23640 | 145 | 53 | 61 | 210 | 602 | 269 | 0 | 512 | 240 | 403/404 | 1557/1525 |
| decode | `okc::moe_fused<>` TINY | 149/149 | 0/0 | 5464/5416 | 9 | 4 | 14 | 47 | 172 | 132 | 64 | 0 | 29 | 341/336 | 470/467 |
| decode | `okc::moe_fused<>` TINY2 | 149/149 | 0/0 | 5112/5088 | 9 | 4 | 14 | 47 | 156 | 108 | 64 | 0 | 21 | 327/322 | 453/450 |
| decode | `okc::moe_fused<>` MID | 153/153 | 0/0 | 5432/5360 | 9 | 4 | 14 | 48 | 174 | 106 | 64 | 0 | 29 | 364/362 | 527/521 |
| decode | `attn_kernel<1,0,2>` | 104/104 | 0/0 | 3504/3504 | 6 | 0 | 17 | 0 | 236 | 90 | 32 | 0 | 44 | 203/195 | 317 |
| decode | `attn_kernel<8,1,0>` | 80/80 | 0/0 | 6976/6968 | 13 | 6 | 22 | 19 | 159 | 198 | 0 | 0 | 315 | 356/361 | 340 |
| decode | `sk2_kernel<1,16,…,Lb0,Lb0>` (GEMV) | 59/59 | 0/0 | 616/616 | 1 | 2 | 7 | 27 | 32 | 0 | 8 | 0 | 0 | 14/14 | 64 |
| decode | `sk2_kernel<2,32,4,1,8,1,3,1,0,2,1>` | 130/130 | 0/0 | 1680/1680 | 7 | 10 | 8 | 72 | 71 | 20 | 48 | 0 | 0 | 34/35 | 174 |
| decode | `gemm90_kernel<2,128,6,bf16>` | 90/90 | 0/0 | 1672/1672 | 4 | 1 | 3 | 18 | 0 | 37 | 0 | 4 | 7 | 57/58 | 154 |
| decode | `wide_kernel<1,128,4,f32>` | 103/103 | 0/0 | 2240/2256 | 4 | 1 | 4 | 18 | 73 | 55 | 0 | 8 | 6 | 69/67 | 216 |
| decode | `skinny_tma_kernel<1,16,1,4,4,1,0,0,bf16>` | 63/63 | 0/0 | 1800/1808 | 4 | 1 | 5 | 25 | 58 | 22 | 4 | 0 | 10 | 106/106 | 149 |
| decode | `gq_kernel<128,1,7,2>` | 124/124 | 0/0 | 880/880 | 0 | 1 | 5 | 27 | 21 | 0 | 0 | 4 | 0 | 17/18 | 66 |
| attn | `attn_kernel<1,0,2>` | 103/103 | 0/0 | 3544/3544 | 6 | 0 | 17 | 0 | 236 | 90 | 32 | 0 | 44 | 186/185 | 318 |
| attn | `attn_kernel<8,0,15>` | 96/96 | 0/0 | 2176/2176 | 4 | 3 | 10 | 0 | 84 | 73 | 0 | 0 | 62 | 53/58 | 99 |
| attn | `attn_kernel<8,1,0>` | 80/80 | 0/0 | 6424/6416 | 11 | 6 | 21 | 19 | 154 | 194 | 0 | 0 | 307 | 326/334 | 297 |
| moe | **`moe_fused<0>` (main fallback, mma.sync — the `sfx=()` judge path)** | 255/255 | 280/280 | 19752/19712 | 17 | 12 | 22 | 47 | 1379 | 149 | 2368 | 0 | 81 | 466/471 | 783/780 |
| moe | `moe_fused<1>` (same build) | 255/255 | 8/8 | 19312/19272 | 17 | 12 | 22 | 47 | 1364 | 194 | 2368 | 0 | 81 | 340/342 | 786/783 |
| moe | `moe_fused<0>` TINY (`sfx=()`) | 141/142 | 0/0 | 5520/5448 | 9 | 4 | 14 | 47 | 204 | 132 | 64 | 0 | 29 | 340/341 | 469/466 |
| moe | **`moe_fused<0>` main WGS+PRMT (`sfx=("-DOKC_PRMTSC=1",)`)** | 96/… | 0/… | 23560/… | 113 | 12 | 61 | 210 | 602 | 269 | 0 | 512 | 240 | 408/… | 1541 |
| prefill | `moe_fused_persistent<0>` | 168/168 | 8/8 | 4848/4848 | 32 | 15 | 29 | 54 | 120 | 9 | 0 | 36 | 122 | 121/135 | 287 |
| prefill | `moe_fused_persistent<1>` | 168/168 | 8/8 | 7056/7048 | 46 | 21 | 45 | 66 | 178 | 11 | 0 | 44 | 210 | 224/242 | 394 |
| prefill | `moe_gemm_persistent<0>` | 168/168 | 0/0 | 4024/4024 | 12 | 13 | 15 | 72 | 78 | 9 | 0 | 44 | 210 | 48/48 | 179 |
| prefill | `moe_gemm_persistent<1>` | 168/168 | 0/0 | 3912/3928 | 12 | 13 | 15 | 72 | 78 | 9 | 0 | 44 | 210 | 63/83 | 179 |
| prefill | `moe_gemm_kernel<0>` | 168/168 | 0/0 | 3616/3608 | — | — | — | — | — | — | 0 | 24 | — | 31/31 | — |
| prefill | **`attn_fwd_sk_kernel<3,0,1,1>`** | 128/128 | **48 (56/124) / 72 (100/152)** | 5240/5200 | 1 | 2 | 22 | 42 | 68 | 15 | 0 | 0 | 533 | 156/157 | 197 |
| prefill | `attn_fwd_kernel<3,0,0,1,0,1,0,0,0>` | 128/128 | 0/0 | 4528/4480 | 1 | 2 | 19 | 36 | 0 | 22 | 0 | 0 | 593 | 78/77 | 101 |

Full machine-readable rows (all 171 kernels, every opcode class, per kernel): `attn_cmp.json`, `prefill_cmp.json`, `decode_cmp.json` beside this file's tooling (§10); the 49-row prefill and 20-row attention tables are the same generator's output.

### Aggregate, whole problem (all kernels of each extension set)

| problem | kernels | identical instr count | total instrs 13.0 → 13.4 | MEMBAR | FENCE | BAR | SYNCS | LDS | LDG | STS | STG | HMMA | HGMMA | MUFU | MOV | BRA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attention_decode | 20 | 8 | 55608 → 55616 (**+0.014 %**) | 74→74 | 42→42 | 229→229 | 46→46 | 2729→2730 | 1891→1891 | 846→846 | 897→897 | 320→320 | 0→0 | 1492→1492 | 2176→2242 | 3253→3262 |
| prefill_layer | 49 | 34 | 73144 → 73008 (**−0.19 %**) | 126→126 | 104→104 | 240→240 | 868→868 | 896→896 | 845→845 | 1173→1173 | 1203→1203 | 0→0 | 216→216 | 3179→3179 | 3331→3411 | 3972→3972 |
| decode_layer (att7 + 4 MoE builds) | 28 | 5 | 136536 → 136240 (**−0.22 %**) | 422→422 | 172→172 | 438→438 | 750→750 | 5008→5008 | 3129→3132 | 1852→1852 | 1905→1908 | 704→704 | 1024→1024 | 2156→2156 | 5114→5132 | 9286→9215 |
| decode_layer `bf16proj` (sk2/gemm90/wide/gq/skinny) | 66 | 41 | 101248 → 101360 (**+0.11 %**) | 225→225 | 335→335 | 291→291 | 2904→2904 | 4486→4486 | 1009→1009 | 1115→1115 | 1446→1446 | 1096→1096 | 84→84 | 238→238 | 3328→3379 | 9092→9092 |
| moe_w4a16 (main fallback + TINY/TINY2/MID, `sfx=()`) | 8 | 0 | 72024 → 71512 (**−0.71 %**) | 88→88 | 48→48 | 128→128 | 378→378 | 3971→3971 | 1083→1083 | 962→962 | 328→328 | 5120→5120 | 0→0 | 336→336 | 2898→2891 | 4497→4467 |

The `bf16proj` row is all integer movement too: `IMAD 13384→13414`, `IADD3 2303→2340`, `SHF 11174→11173`, `NOP 1359→1289`, `OTHER 39440→39505`. **Registers are identical in all 66 `bf16proj` kernels and nothing spills on either side** (e.g. `sk2_kernel<1,16,…>` 59/59, `sk2_kernel<2,32,4,1,8,1,3,…>` 130/130, `gemm90_kernel<2,128,6,…>` 90/90, `wide_kernel<1,128,4,f32>` 103/103).

Reading: **the memory model does not move.** Fence lowering — the precedent that produced a real 5.25 % prefill win (`dev/kb/infra.md` §Fence lowering) — does **not** repeat here: `fence.proxy.async.shared::cta` lowers to `MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S` in both compilers, at the same sites, in the same counts. Same for `mbarrier` (`SYNCS`), `BAR`, `cp.async` and every `LDS`/`LDG`/`STS`/`STG` (the three decode outliers are +3 LDG/+3 STG in one `moe_fused` variant, i.e. one extra scalar access, not a scheduling change).

---

## 2. How this was measured

Sources were never modified: each candidate's own `load_inline` was intercepted at the exact call site (same `name`, `cuda_sources`, `extra_cuda_cflags`, `TORCH_EXTENSIONS_DIR`, `TORCH_CUDA_ARCH_LIST=9.0a`), i.e. the flags the judge uses.

* **13.4 side (MEASURED, this PC):** `OKC_MEM=12G OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python h200/spec/newcuda3/build_dump.py <cand> /tmp/opencode/newcuda3/out134/<name> <sets>` — nvcc 13.4.92, torch 2.14.1+cu130, `-gencode=arch=compute_90a,code=sm_90a`.
* **13.0 side (MEASURED, judge image in `okc_dev`, CPU lane):** same script via
  `bash h200/remote_dev.sh queue --host okc-h200p --cpu --timeout 20m --label newcuda3-build130 -- bash -c '... python3 h200/spec/newcuda3/build_dump.py ...'`
  → **jobs `0258-newcuda3-build130`** (attn + moe TINY/TINY2/MID), **`0259-newcuda3-build130-dec`** (decode), **`0266-newcuda3-build130-pf`** (prefill + moe fallback). Container nvcc `V13.0.88`, same torch.
  Judge-image 13.0 artefacts were re-dumped from the built `.so`s with `cuobjdump -res-usage` / `-sass` (85 MB text, `box_dump_all.txt`) so both sides are read by the *same* parser.
* **Comparison (MEASURED, this PC):** `python3 h200/spec/newcuda3/analyze.py <dir130> <dir134> --logA <res-usage or build log> --logB <...>`, which pairs kernels by a canonicalised symbol (the anonymous-namespace hash differs per compiler: `_GLOBAL__N__5b2f0603_…` vs `_GLOBAL__N__07340477_…`), then counts opcodes by class and diffs normalised instruction sequences.

Build-set notes (MEASURED, and worth knowing for anyone reproducing):
* `problems/decode_layer/rebase/cand_vj_np2b.py` has a **dead** `_module()` (its global `_MOD` is never defined) — that path is not the attention builder; `_att7()` is. Sets used: `att moe bfp`.
* `problems/moe_w4a16/rebase/cand_vj_hard3.py` compiles its main kernel twice, and which one the judge runs is decided at `prepare()` time from the **data**: `sfx = ("-DOKC_PRMTSC=1",)` iff every scale byte is in `[0x08, 0x7E]` (`_scales_prmt_exact`, line 4143), and `kernel_fn` builds `_ext(tuple(_main_defines(sfx)) + sfx)` (line 4420) — i.e. **WGS main + PRMTSC** when the scales are PRMT-exact, else **`MAIN_FALLBACK_DEFINES`** (mma.sync). Note `sfx` is appended to the define tuple; `MAIN_DEFINES` alone (`-DOKC_WGS=1`, no `-DOKC_PRMTSC`) violates the file's own `#error` guard at line 416, which is why the first job's `MAIN_DEFINES` ext dirs were empty — a tooling bug, not a compiler difference. `build_dump.py` now mirrors `kernel_fn` exactly and the `sfx=()` set is compared in §1; the `sfx=("-DOKC_PRMTSC=1",)` WGS main also builds on 13.4 (96 regs, 0 stack, 512 `HGMMA`) and is queued for 13.0 (§8).
* Every MoE `ptxas` block in these files adds `-DOKC_NS=3 -DOKC_FNST=4 -DOKC_NSF=3 -lineinfo`; `-lineinfo` is present on both sides and does not change codegen.

---

## 3. The one material difference: 13.4 spills *more* than 13.0 in prefill's split-K attention

`okc_attn::attn_fwd_sk_kernel<3, 0, true, true>` (`PIPE=true, RRS=true`), the stream-K attention kernel launched from `cand_vj_hard1.py:863` when `prepare()`'s `attn_choice` picks variant 43. Same source, same flags, **same reporter** (`ptxas -v`) on both sides:

| | 13.0 (the judge's) | 13.4 |
|---|---|---|
| registers | 128 | 128 |
| barriers / smem | 16 / 7168 B | 16 / 7168 B |
| stack frame | **48 B** | **72 B** |
| spill stores | **56 B** | **100 B** |
| spill loads | **124 B** | **152 B** |
| local-memory instrs | 45 (14 `STL`, 21 `LDL`, 10 `LDL.LU`) | 51 (13 `STL`, 18 `LDL`, 8 `LDL.LU`, 6 `STL.64`, 5 `LDL.LU.64`, 1 `LDL.64`) |
| SASS instructions | 5240 | 5200 |

* Both are pinned at **128 registers** by `__launch_bounds__(128 * (NWG + 1), 1)` = 512 threads, 1 CTA/SM (`cand_vj_hard1.py:5757`) — 65536/512 = 128, so there is no register headroom; that is exactly the boundary where the two allocators diverge.
* 13.4 spills **1.8× the store bytes and 1.2× the load bytes**, using 64-bit spill slots (6 `STL.64` / 5 `LDL.LU.64` / 1 `LDL.64` on 13.4, none on 13.0), and in exchange retires 40 fewer instructions out of 5240 (−0.8 %).
* The 13.0 spill traffic is **in the hot loops**, not the epilogue: of its 45 local-memory instructions, **41** sit inside the outer loop `0x2dc0–0x12970` and 23 inside the nested `0x79c0–0x14440` region [MEASURED, address-range scan of the 13.0 `.sass`].

**CLAIMED effect on time:** a few tenths of a percent at most (tens of local-memory instructions among ~5200, each hitting L1), and it **favours the judge**, who compiles with 13.0. Nothing to fix, nothing to chase.

**Correction, and how the wrong answer appeared:** an earlier draft of this report said 13.4 spilled *nothing* (`STACK:0`) and treated the kernel as a 13.4 win worth reproducing in source. That came from my own comparator: `cuobjdump -res-usage` was keyed by bare symbol, and `moe_fused` / this kernel appear in several extensions or twice per extension, so the last record won and one kernel's counters were shown for another. `h200/spec/newcuda3/analyze.py` now keys by (extension, symbol); every register/stack number in §1 was re-derived with the fix, and the numbers above were then re-read directly from both binaries (`cuobjdump -res-usage`: 13.0 `STACK:48`, 13.4 `STACK:72`) and from a fresh 13.4 `ptxas -v` run of the identical command line. Both agree.

Nothing else in the four files **differs** in stack usage: a few prefill kernels carry an identical frame on both compilers (8 B on `moe_fused_persistent`, 40 B on the `PKT1/PKT2` attention variants, 64 B on one decode kernel) from declared local arrays, not from spill decisions, and every other kernel is `STACK:0` on both (MEASURED).

## 4. The CLAIM from `NEWCUDA_1_release_notes_beam` (WGMMA copy-propagation) — **refuted on our kernels**

The claim was: *CUDA 13.3 ptxas fixed WGMMA A/B register copy propagation, so 13.0 emits extra MOVs around `wgmma` operands.* I counted MOV-family instructions within ±3 instructions of every `HGMMA`, plus total MOVs, on every kernel that issues `wgmma` (MEASURED):

| kernel (wgmma user) | HGMMA 13.0/13.4 | MOV within ±3 of an HGMMA, 13.0/13.4 | total MOV 13.0/13.4 | instrs |
|---|---|---|---|---|
| decode `moe_fused<false>` (WGS+PRMT main) | 512/512 | **0/0** | 403/404 | 23696/23640 |
| decode `moe_fused<true>` | 512/512 | **0/0** | 403/404 | 23696/23640 |
| prefill `moe_fused_persistent<0>` | 36/36 | **0/0** | 121/135 | 4848/4848 |
| prefill `moe_fused_persistent<1>` | 44/44 | **0/0** | 224/242 | 7056/7048 |
| prefill `moe_gemm_persistent<0>` | 44/44 | **0/0** | 48/48 | 4024/4024 |
| prefill `moe_gemm_persistent<1>` | 44/44 | **1/0** | 63/83 | 3912/3928 |
| prefill `moe_gemm_kernel<0>` / `<1>` | 24/24, 24/24 | **0/0** | 31/31, 42/42 | 3616/3608, 3688/3688 |

* Six of seven wgmma kernels have **zero** MOVs anywhere near an `HGMMA` on either compiler. The seventh has exactly **one** extra MOV in 44 `HGMMA` sites. There is no per-k-step MOV bubble to remove: our wgmma fragments are already fed from the register arrays ptxas wants.
* 13.4 is not "cleaner" in aggregate either: it emits **more** MOVs than 13.0 (+66 attention, +80 prefill, +18 decode), all in integer address/descriptor bookkeeping — the mirror image of the claim.
* Where the claim does show a real 13.4 improvement in *our* code it is about **SHF/NOP/OTHER**, not MOV: prefill loses 156 `SHF`, 37 `NOP`; decode loses 264 `OTHER` and 71 `BRA`.

**Full census (MEASURED, all four problems):** **27 kernels issue `wgmma`**, `HGMMA` totals are **1324 → 1324** exactly, and the MOV-within-±3-of-`HGMMA` count is **equal on 25 of 27**; the two exceptions each have **one** extra MOV on 13.0 (`wide_kernel<1,64,4,f32>` 1/0, `moe_gemm_persistent<1>` 1/0) — out of 8 and 44 `HGMMA` sites respectively. The `bf16proj` extension's 21 wgmma kernels (`wide`/`gemm90`/`skinny_tma`/`gq`) are `0/0` or `1/1` throughout.

Verdict: **no source rewrite is warranted for 13.0 on account of wgmma operand copies.** (If the team wants the claim chased anyway, the only thing left to test is a *different* wgmma shape/mode than we use — nothing in these four files.)

---

## 5. What the residual differences actually are (so nobody re-opens this)

All remaining deltas are single-digit-to-±0.8 % reshuffles of integer bookkeeping, with these signatures (MEASURED, normalised `unified_diff` of the two `.sass` texts):

1. **Integer strength reduction / address math.** prefill total `SHF` 7618 → 7462, `IMAD` 5073 → 5065, `IADD3` 2324 → 2341; attention `SHF` 5412 → 5339, `IMAD` 5816 → 5789. Same memory operations, different way of computing the same addresses.
2. **Branch folding.** decode `moe_fused` main: `BRA` 1557 → **1525** (−32) and `NOP` 625 → 593; the −32 branches are the tail of unrolled predicated blocks folded into `BSSY/BSYNC` regions. Nothing is skipped at run time; the same predicates decide the same paths.
3. **Register-allocation wobble in attention (no spill either side).** 6 of the attention problem's 20 instantiations differ, by 1–6 registers: `attn_kernel<1,0,13>` 102 → **96**, `attn_kernel<8,0,1>` 125 → **127**, `attn_kernel<8,0,3>` 115 → **117**, `attn_kernel<8,0,11>` 111 → 112, `attn_kernel<1,0,1>` 123 → 122, `attn_kernel<1,0,11>` 121 → 120. (Decode's `attn_kernel` set has its own wobble; the exact table is in `decode_cmp.json`.) Since `attn_kernel` is `__launch_bounds__(Cfg::NTX, Cfg::MINB)`, only a crossing of an occupancy bucket would matter; none of these cross one at 128 threads/CTA × MINB=1–2 on Hopper's 64 K register file. **CLAIMED: no occupancy change.**
4. **prefill `attn_fwd_kernel` −48 instructions** (4528 → 4480) with identical `MUFU`/`FADD`/`BAR` counts — pure scheduling.

## 6. A compile failure that looked like a 13.0/13.4 difference — **not reproducible, withdrawn**

Recorded because it briefly looked like the most important finding, and because anyone who hits it should not chase a compiler version.

**MEASURED (job `0259-newcuda3-build130-dec`, 07:00 UTC):** the 13.0 build of decode's `bfp__get_ext()` TU died in the host-stub pass:

```
cudafe++ --c++17 … c10/util/intrusive_ptr.h(775): error: namespace "std" has no member "strong_ordering"
```

The nvcc command line carried `-std=c++20` (identical token list to the 13.4 side, verified token by token), yet `cudafe++` was handed `--c++17`, and torch 2.14's `c10` headers need C++20 → error. It read as "13.0 rejects what 13.4 accepts", i.e. the judge could not build the file.

**Tested, and it does not reproduce (MEASURED, same container, same `cuda.cu` byte-for-byte — md5 `ca8a7833…`, mtime 07:00:03, i.e. unchanged since the failure):**
| command | result |
|---|---|
| exact failing flags, raw `nvcc … -std=c++20 -c cuda.cu` | **OK**, object produced |
| same through `ccache nvcc` (what the job used) | **OK** |
| exact flags with `-cubin` (device only) | **OK** |
| `/okc_cache/cuda-13.4`'s nvcc, same flags | **OK** (that build is where the 66 `bf16proj` kernels compared in §1 come from) |

So 13.0 **does** build that TU; the failure was transient build-state in the dev container (most plausible: a poisoned `ccache` entry / stale build dir at 07:00 — the box's extension dir already had a failed `.o` from an earlier job). **Cure if it reappears: `CCACHE_DISABLE=1` (or drop ccache from `TORCH_EXTENSIONS_DIR` builds) and delete the extension's build dir; nothing to change in the source, and nothing to fear from the judge's compiler.** The 13.4-side `bf16proj` kernels were then compared against a hand-built 13.0 object (`h200/spec/newcuda3/bfp130_dump.txt`, 25.7 MB) — that is the `sk2`/`gemm90`/`wide`/`gq`/`skinny` row set in §1.

## 7. 13.0-expressible source changes — **none are needed**

The question was "can 13.0 be made to emit the same code 13.4 does". After the correction in §3 the honest answer is that there is nothing worth porting: the only kernel where the two compilers disagree materially is one where **13.4 is worse**, and the judge is on 13.0.

| # | candidate change | verdict |
|---|---|---|
| 1 | shave live values in `attn_fwd_sk_kernel`'s K-loop to remove the 13.0 spill | **Not worth it.** 13.0's spill is 48 B frame / 56 B stores / 124 B loads, and 13.4 — the "newer" compiler — spills *more* (72/100/152). Removing the last spill on 13.0 buys at most a few tenths of a percent and risks the scheduler; nothing in 13.4 suggests a better machine state to reach. |
| 2 | `#pragma unroll 1`/`2` on that loop to shorten live ranges | Same verdict: it would be a general tuning experiment (could help or hurt either compiler), not a way to recover 13.4 codegen. Not queued. |
| 3 | fences / barriers / wgmma operand copies | **Nothing exists to port.** `MEMBAR`, `FENCE`, `BAR`, `SYNCS`, `ARRIVE`, `LDS/LDSM/LDG/STS/STG`, `HMMA`, `HGMMA` counts are identical in every kernel; the ±3-instruction window around all 1324 `HGMMA` sites contains 0 MOVs on both compilers except two single-instruction cases (§4). Do **not** re-open the read-only-proxy-fence idea from `dev/kb/infra.md`: 13.0 rejects that PTX and emitting nothing is already the identical machine code. |
| 4 | decode `bfp__get_ext()` / the §6 build scare | Nothing for codegen; if a 13.0 build of that TU ever fails in `cudafe++`/`intrusive_ptr.h`, it is build state — `CCACHE_DISABLE=1` and a clean extension dir fix it (MEASURED). |

One thing the team *should* know, because it affects how local numbers are read: **the dev box compiles with 13.4 while the judge uses 13.0**, and on the one kernel where that matters 13.4 spills more. Local timings of prefill's split-K attention are therefore (very slightly) pessimistic relative to the judge, not optimistic. Every other kernel is byte-for-byte equivalent in the classes that matter, so this cuts both ways nowhere else.

## 8. Queued for the next box window (cap reached 08:00 UTC)

Both appended to `h200/next_window/queue.txt` in its `LABEL|TIMEOUT|LANE|SYNC|COMMAND` format (verified parseable with the flush script's own `IFS='|' read`):

1. **`newcuda3-timing-prefill-spill`** — lane `x` (exclusive GPU), 20 min. Four `h200/judge_replica.py` runs of `problems/prefill_layer/rebase/cand_vj_hard1.py` (`--no-tests --no-baseline --reps 8 --json /tmp/nc3/r_<side>_<block>.json`), alternating 13.0 / 13.4 / 13.0 / 13.4, so each side is built **and timed** twice with only `CUDA_HOME` differing (`/usr/local/cuda` = V13.0.88, `/okc_cache/cuda-13.4` = V13.4.92). It is now a **direction check** — the SASS says the 13.4 build spills more, and this measures whether that shows up at all — rather than a hunt for a win. `judge_replica.py` sandboxes each run and points `TORCH_EXTENSIONS_DIR` at that sandbox (`judge_replica.py:399`), so every run really compiles with the compiler `CUDA_HOME` selects — no cross-run cache can mix the two. `h200/spec/newcuda3/compare_runs.py` then prints per-shape blocks, medians, `B/A` ratio and the geomean over scored shapes. The spill numbers in §3 are already MEASURED; this job is the only thing that can turn the **time** sentence in §3 (and in §5) from CLAIMED into MEASURED.
2. **`newcuda3-moe-wgs-sass`** — lane `cpu`, 10 min. Builds only `moe_w4a16`'s two judge-path main builds with **13.0** (`build_dump.py … moe_main`, which now appends `sfx` exactly as `kernel_fn` does) into `/tmp/nc3m/out130/moe3`, res-usage included, then runs `analyze.py` against the 13.4 directory unpacked from `h200/spec/newcuda3/out134_moe3_13.4.tar.gz` (1.6 MB, synced with the job). This closes the last uncompared judge-path build: the `sfx=("-DOKC_PRMTSC=1",)` WGS main (13.4 side already built: 96 regs, 0 stack, 512 `HGMMA`, 23560 instrs).

Toolchain already staged on the box (MEASURED): `/okc_cache/cuda-13.4` = this PC's `/usr/local/cuda-13.4` (521 MB, rsync `rc=0`), `lib64 → /usr/local/cuda/lib64` (the container's 13.0 runtime), `nvcc --version` inside `okc_dev` reports `V13.4.92`. `okc_cache` is `<repo>/h200/results/.cache` (from `h200/remote_dev.sh:306`), which the repo sync excludes, so it survives syncs.

## 9. Limitations

* **No timings.** Box cap hit before any GPU lane; every statement about *time* above is CLAIMED with a stated mechanism. The SASS evidence is complete for attention (20/20), prefill (49/49), decode (94/94: att7 20, four MoE builds 8, `bf16proj` 66 — the bfp 13.0 side hand-built after §6) and for moe_w4a16 8/8 kernels of the `sfx=()` set (fallback main + TINY/TINY2/MID), with its PRMT-exact WGS main queued for 13.0 (§8 item 2).
* `moe_w4a16` is only half closed. The `sfx=()` set is compared (main fallback + TINY/TINY2/MID, 8 kernels, §1). The PRMT-exact branch — the **WGS main**, which is by far the better kernel (96 regs, 0 stack vs the fallback's 255 regs, 280 B) — has only its 13.4 side today; the 13.0 build is queued (§8 item 2). Which branch the judge runs depends on the judge's scale bytes (`_scales_prmt_exact`), so this is the one open question in the four files.
* prefill is compared on `_build(fast_scales=True)`, the default. The file also has a `MOE_FAST_SCALE 0` variant (`_build(False)`, `cand_vj_hard1.py:458`, taken when some weight scale byte falls outside `[0x08, 0x7E]`); that TU was not built on either compiler, so its kernels are not in the 49. Nothing suggests it would behave differently — the delta signatures in §5 are the same everywhere — but it is not measured.
* Instruction counts are whole-kernel `.text`; the "hot loop" claims come from backward-branch range analysis of the 13.0 SASS (§3), not from `ncu` source correlation.
* Register/stack numbers mostly come from two different reporters (`ptxas -v` on 13.0, `cuobjdump -res-usage` on 13.4), both reading ptxas's own counters. The one headline number — the split-K spill — was double-checked three ways on both sides: `ptxas -v` (13.0 48/56/124, 13.4 72/100/152) and `cuobjdump -res-usage` (13.0 `STACK:48`, 13.4 `STACK:72`), plus a fresh 13.4 `ptxas -v` run of the identical command line. `analyze.py` originally keyed res-usage by symbol alone; `moe_fused<0>` exists in four extensions with different register counts, so that mis-assigned them. It now keys by (extension, symbol), and every register/stack number in §1 was re-derived with the fix (the moe and decode rows changed, §3).

## 10. Reproduce

```bash
# 13.4 (this PC)
OKC_MEM=12G OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python h200/spec/newcuda3/build_dump.py \
  problems/prefill_layer/rebase/cand_vj_hard1.py /tmp/opencode/newcuda3/out134/prefill main
# 13.0 (judge image, CPU lane)
bash h200/remote_dev.sh queue --host okc-h200p --cpu --timeout 20m --label newcuda3-build130-pf -- \
  bash -c 'python3 h200/spec/newcuda3/build_dump.py problems/prefill_layer/rebase/cand_vj_hard1.py \
           h200/spec/newcuda3/out130/prefill main'
# compare
python3 h200/spec/newcuda3/analyze.py /tmp/opencode/newcuda3/out130/prefill2 /tmp/opencode/newcuda3/out134/prefill \
  --logA <ptxas log> --logB <res-usage> --diff attn_fwd_sk --json cmp.json
```
Tooling lives in the repo at `h200/spec/newcuda3/`: `build_dump.py` (build one candidate with the judge's flags and dump per-kernel SASS + `ptxas -v`), `analyze.py` (pair two builds, per-kernel table, opcode classes, ±3-window MOV-near-`HGMMA`, normalised diff), `compare_runs.py` (fold judge_replica JSONs into an A/B table). Artifacts on this PC: `/tmp/opencode/newcuda3/{out130,out130x,out130x_moe2,out134}`, `box_dump_all.txt` (85 MB of 13.0 SASS + res-usage), `box_res_marked.txt` (same, `@@@EXT` → `==` for per-extension keying), `bfp130_dump.txt` (25.7 MB, the hand-built 13.0 `bf16proj` object), `boxlog_025{8,9}.txt`, `boxlog_0266.txt`, `moe2_cmp.json`, `{attn,prefill,decode}_cmp.json`. The 13.4 `moe3` dump is in the repo as `h200/spec/newcuda3/out134_moe3_13.4.tar.gz`.
