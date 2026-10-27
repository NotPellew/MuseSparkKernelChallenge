# Review: cand_r11_frozen_b.py (attention_decode, round 11)

**Verdict: CLEAN**

Candidate `problems/attention_decode/cand_r11_frozen_b.py` (md5 `bdb24acdf74b8032582ddb39506dbf14`) against board `cand_r10_frozen_fp.py` (md5 `ac1e5031f1d91b619799760d2c7c4988`). Judge check fd926a5f3cfe44fb (2.1218x, 16/16) was not re-run. This review did not read `dev/research/kimi_presubmit_attention_r11b.md`.

No correctness defect. The notes at the bottom are bounds and evidence limits, not required fixes.

## 1. Diff

Kernel source strings, extracted without executing the modules:

| string | board bytes / md5 | candidate | |
|---|---|---|---|
| `_C1_CU` | 56061 / `848b2cb76988` | same | identical |
| `_SL_CU` | 42019 / `c90231523f20` | same | identical |
| `_WV_CU` | 31416 / `1d97e676ffb1` | same | identical |
| `_WV8_CU` | 42110 / `cdf54d35c82d` | same | identical |
| `_MT_CU` | 10556 / `318b95893da6` | same | identical |
| `_WV9_DECL`, `_MT_DECL` | unchanged | unchanged | identical |
| `_WV9_CU` | 49455 / `448f6436b556` | 59563 / `703cfac4dce3` | **only kernel that changed** |

Python outside that string (unified diff of the two files, CUDA body elided):

1. Module docstring: round-11 paragraph (VAR 15136 / 14848 / 4864 and the B33–64 route).
2. `_choice0` full-layer verify (`cand_r11_frozen_b.py:3232-3238`): after the B≤32 token-uniform arm, `33 ≤ B ≤ 64` and `_mt_ok()` selects `("wv9", (132 // b, (128, 4, 2, 0, 0), "t"))`.
3. `_R11_UP` / `_r11_up` (`:6954-6965`).
4. `_run_wv9` (`:6969`) passes the config through `_r11_up`.
5. Import-time print that each upgrade id is in `wv9_cfgs()`.

`_WV9_CU` itself is 31 hunks. CUDA line N in the string is file line `5532 + N` (`_WV9_CU = r'''` is line 5533).

| # | what |
|---|---|
| 1 | `tree_max_step` / `tree_max` (`:5686-5698`) |
| 2 | `desc_a16` (`:5712-5714`) |
| 3 | `wg_pv9` m64n72k32 (`:5750-5758`) |
| 4–5 | `emu_pvn<N>` and the N==36 ones-row MMA (`:5787-5806`) |
| 6 | `Lay` TS fields: `VTH` 9216, `VTB` (`:5846-5856`) |
| 7 | VAR flags TS/DS/LZW/TR/LD/TM and `Lay<..., TS>` |
| 8 | ones-row init, once, before the role split (`:5901-5910`) |
| 9 | LD 32-bit loader (`:6069-6085`); the size_t path remains the `else` |
| 10–11 | TR hoist (`:6139-6147`) and the per-tile TR loop (`:6191-6219`) |
| 12 | non-TR `vth` uses `LY::VTH` (`:6234`) so a TS build without TR still strides 9216 |
| 13 | DS broadcasts `kh` (`:6270`) |
| 14 | `NO = 36` when TS; DR/LZ state |
| 15 | DS stage index is unsigned `(kf0+k) % ST` (`:6312-6328`) |
| 16 | `pv_issue` TS/DS (`:6364-6385`) |
| 17 | DR/LZ softmax (compiled, not routed) |
| 18 | TM tree vs the linear `fmaxf` chain (`:6435-6452`) |
| 19 | skip the FP32 row sum when TS (`:6473-6481`) |
| 20 | rescale `o[32]` / `o[34]` with the output (`:6508-6511`) |
| 21 | per-segment reinit uses `POF` / `NO` |
| 22–25 | SYNC and OVL call rescale when `!(DR\|\|LZ) \|\| up` (always true on shipped vars) |
| 26 | TS epilogue: `l0`/`l1` from `o[32]`/`o[34]` of lane `lane & ~3` (`:6619-6621`) |
| 27 | lse subtracts `POF` (8; LZW is off on every shipped var) |
| 28 | host dynamic smem uses `Lay<..., TS>` |
| 29 | `WV9_CFGS`: the three board configs plus 14848 / 4864 / 15136, and the same three remapped for `WV_EMU` (`:6806-6823`) |
| 30–31 | `cfgid` switch and `wv9_cfgs()` are `int64` so `var << 20` does not collide with BN/ST/NLD/MODE |

Shipped VAR values: `15136 = TU|TS|DS|TR|LD|TM`, `14848 = DS|TR|LD|TM`, `4864 = TS|DS|LD`. DR (64), LZ (128) and LZW (1024) are not in any compiled config.

## 2. CUDA

### Descriptors (`desc_a16`, `:5712`)

`desc_sw128` puts `(saddr & 0x3FFFF) >> 4` in bits [13:0], LBO = 1 (16 B) at bit 16, SBO = 64 (1024 B) at bits [45:32], swizzle mode 1 (128 B) at bit 62. `desc_a16(a16)` is that value for every 16-byte address below 2^18. A CPU sweep of all such addresses found 0 mismatches (`/tmp/grok_rev_att_r11b/cpu_proof.py`). At address 2^18 the unmasked form diverges; `desc_a16` does not apply the `0x3FFFF` mask.

QK adds `4*kh` and `+2` in 16-byte units (`:6340-6347`), which is `+64*kh` and `+32` bytes. PV adds `2*ks` (`:6373`), which is `+32*ks` bytes. Bases are 16-byte aligned: `sb` is forced to a 1024-byte boundary (`:5878-5880`), and `SB`, `TB`, `VTH`, `cb0` (0 or 64) are multiples of 16.

Highest descriptor on the judge layout (TU, TS, BN128, ST4, `sb = 1024`, static smem reported as 1024 B by cuobjdump so dynamic smem starts at 1024): Q second slot, `kh = 1`, second K step, a16 = **13382**. 2^14 is 16384. V^T’s last stage/head/k-step is lower. `Lay::BYTES` for that config is 222984; plus 1024 B static is 224008, under Hopper’s 232448. Emulation layouts: TU+TS BN64 ST3 = 94960, SYNC+TS BN128 ST1 = 60464, BN64 ST3 = 83040, all under the 99 KiB local cap. Confirmed by the same CPU script.

`desc_a16` is under `#ifndef WV_EMU`. The RTX 5070 Ti build never executes it. Functional evidence for the real wgmma descriptors is the identity proof plus judge fd926a5f, which ran these VAR bits on sm_90a.

### Transposer hoist (`:6139-6219`)

TR is on 15136 and 14848 only. 4864 (the B33–64 kernel) keeps the original per-unit loop, with `vth = vtt + kh * LY::VTH` (`:6234`).

`NTR == 2` is asserted. The hoist adds `2048 * tw_` to the load offsets and XORs `tw_ << 4` into the store offsets, then per `(kh, ks)` XORs `kh << 6` into the load and adds `4096 * ks`, and XORs `cc = ((BN==128 ? 0 : 4*kh) + 2*ks) << 4` into the store. `cc` is 0, 32, 64, or 96, all below 128, so the XOR stays inside the 128 B row. `ho = kh * VTH` (9216 when TS and BN128) is added outside the XOR. `vr` and `vtt` depend on `s = k % ST` only. A split or TU segment boundary does not change the address.

CPU comparison against the original formula, both warps, all 32 lanes, stages 0..7, `sbase` in {0, 1024, 4096}, BN128 with `VTH` 8192 and 9216, BN64 with and without the TS pad: **0 mismatches**. Every 4-byte store ends at offset ≤ 8188, so the ones rows at offset 8192 are not written by the transposer. FUSE is off on every shipped var, so the FUSE tile path inside the transposer is not compiled for these routes.

### 32-bit loader (`:6069-6085`)

`off = (uint32)pv << (lg+7) + ((rb + 4*NLD*i) & pmask) << 7`, pointer `kc + 16*c`. That equals the board’s `row * 128 + 16*c` when the add does not wrap. The cache is FP8 (`reference.py` `torch.float8_e4m3fn`), so `numel() == nbytes`. `_r11_up` (`:6961-6965`) keeps bit 4096 only when both caches have `numel() < 2**31`. A legal page id then has byte offset `< numel < 2**31`, so the `uint32` add cannot wrap. If the guard fails, the stripped VAR is not in `WV9_CFGS`, and `_r11_up` returns the board config (the whole upgrade, not only LD).

Shift `lg+7` is 7 / 11 / 13 for pages 1 / 16 / 64. It is undefined for `lg ≥ 25` (page ≥ 2^25). The pre-existing `pmask = (1 << lg) - 1` (`:6003`) is already undefined for `lg ≥ 31`. No route in the local suite or the scored set uses such a page.

Executed CPU bounds, fixed spread, page 1, `q_len` 8, first `ctx` where `numel ≥ 2**31` and LD turns off:

| B | ctx |
|---|---|
| 1 | ≥ 5000000 |
| 16 | ≥ 1048568 |
| 32 | ≥ 524280 |
| 33 | ≥ 508393 |
| 48 | ≥ 349518 |
| 64 | ≥ 262136 |

B64, ctx 100000, page 1, agentic: 880705536 bytes, LD stays on. B64, ctx 110000, page 64, agentic (a stress shape): numel 968884224, LD stays on. Signed `rb + 4*NLD*i` can overflow only for a token index above `2**31 - 1 - 127`. `seq` is int32 and the routes’ contexts are far below that. The board’s `ntile` math has the same class of `int` add.

### Ones row (`:5901-5910`, `wg_pv9` `:5751`)

Written once per launch, before `__syncthreads` (`:5931`) and before `griddepcontrol.launch_dependents` (`:5932`), not once per tile. For each stage and each BN128 head block, row 64 is `st.shared.v4.b32` of `0x38383838` (E4M3 1.0) and rows 65..71 are 0. The 8 rows are 1024 bytes and end exactly on `VTH = 9216` (BN128) or on `VTB = TB + 1024` (BN64). A uniform row is unchanged by the 128 B swizzle. CPU check: the stores are unique, sit in `[8192, 9216)`, and do not cross into the next stage. `fence.proxy.async.shared::cta` runs after the writes; consumers fence again in `wait_full` (`:6329`) because NOFC (bit 4) is clear on 15136, 14848 and 4864.

`m64n72k32` writes four extra accumulators. The existing n8 store pattern puts columns `8*nt + 2*t` and `+1` in `o[4*nt]` and `o[4*nt+1]` for thread `t = lane & 3`. The 9th group is `o[32..35]`, so column 64 is `o[32]` / `o[34]` of the thread with `t = 0`. The epilogue (`:6620-6621`) broadcasts that lane with `lane & ~3`. Columns 65..71 are the zero rows. Rescale multiplies `o[32]` by `al0` and `o[34]` by `al1` (`:6509-6510`) on the same side of the PV issue as the rest of O, in both the SYNC loop and the OVL overlap loop. The first tile’s alpha multiplies zeros. Later tiles scale the previous sum by `ex2(m_old - m_new)` and the next PV adds the new tile’s sum of E4M3 P. `lse = m + log2(l) - 8`.

On sm_120, `emu_pvn<36>` (`:5801-5805`) does one extra `mma.m16n8k32` from `ldmatrix` of row `64+rr`, using `b0, b1` only. That path is what the local reference checks execute. A wrong column would zero or scramble the output; the checks below passed.

### Tree max (`:5686-5698`, used at `:6435-6445`)

In-place `fmaxf(a[i], a[i+W])` for `i < W`, steps 16, 8, 4, 2, 1. No index is both read and written in one step. For TM, `N = BN/8` (16 or 8), then the same quad `shfl_xor` of 1 and 2 as the linear chain. `fmaxf` is exact, and CUDA `fmaxf` returns the other argument when one is NaN. Masked lanes are set to `-inf` before the max (`:6390-6398`). CPU model, 2000 trials including `-inf`, NaN, `+0` and `-0`, N = 8 and 16: **0 mismatches** against the linear chain. TM is only in the `else` of `DR || LZ`. Shipped TM configs are 15136 and 14848. 4864 uses the linear chain, which is also exact.

### I1 (PRESUBMIT_opus_r10e.md, section 5)

| invariant | still holds |
|---|---|
| (a) `wv9_kernel` is not PDL-launched. `launch_dependents` is still immediately after the init `__syncthreads` (`:5931-5932`). `wv_merge` / `merge_t` / `merge_tu` read gate and `v_scale` before `griddepcontrol.wait` (`:7068`, `:7143`; `_MT_CU` is byte-identical to the board). `_run_wv9` still passes `nomerge=1` and then calls `wv9m_launch` with no work in between (`:6986-6993`). | yes |
| (b) `setmaxnreg` 64/216 (TU) and 56/224 (static) unchanged (`:5969-5971`, `:6267-6269`). `64*128+216*256 = 63488`, `56*128+224*256 = 64512`, both within 65536. sm_90a cubin of all six configs (three board, three upgrades): **REG 168, STACK 0**. | yes |
| (c) `static_assert(MODE == 0 \|\| ST >= 2)` unchanged (`:5873`). | yes |
| (d) `empty` is still initialized to `256 + 32*NTR` (`:5894`). Each consumer calls `release` once per tile on the SYNC path (`:6565`), the OVL prologue/loop/epilogue (`:6602`, `:6614`), and the D_LO path. Each transposer arrives `full` and `empty` once per tile after both the TR and non-TR arms (`:6248-6249`). The loader does one `cp_arrive_noinc` per tile on both LD and non-LD (`:6102`). `qempty` is arrived once per TU segment (`:6644`) and is not arrived on the static route. DS’s unsigned phase equals the signed phase for `k ≥ 0`. | yes |
| (e) `tu_bn` passed to `wv9m_launch` is `_cid9(c) & 255` (`:6993`). On sm_90 that is 128; on this machine `_cid9` maps TU BN128 to BN64, and `merge_tu` is given 64. | yes |
| (f) `nslot = ns + batch` when VAR bit 32 is set, else `batch * ns` (`:6982`). | yes |
| (g) `tu_bn != 0` still `TORCH_CHECK`s `B ≤ 32` (`:6857`). `_wv9_ok` (`:6942`) still rejects TU when `batch > 32`. B33–64 does not set the TU bit. | yes |

V^T write-after-read: the loader waits on `empty` before reusing a stage (`:6051`); the transposer waits on `landed`, writes V^T, fences, then arrives `full`. Consumers wait `full`, fence (NOFC is off), issue wgmma, then arrive `empty`. The ones rows are not part of that handshake; nothing rewrites them. Racecheck on the emulation build reported 0 hazards (below), including the SYNC TS route and the TU TS route. That run is sm_120 (SYNC emulated as ST1, OVL as ST3). It does not execute sm_90a QGMMA or a 4-stage ring.

## 3. Routing for B33–64

B33–64 full-layer verify is **static SYNC**, not token-uniform. Token-uniform scheduling and `merge_tu` stay on the B≤32 full-verify routes.

`_choice0` (`:3226-3240`), only when the shape missed the table, the layer is full, and `q_len > 1`:

- B = 1: `(132, (64, 6, 2, 1, 0))` → upgrade **14848**, `wv_merge`. No TS.
- B = 2..4: `(128 // B, (128, 4, 2, 0, 0))` → upgrade **4864**, `wv_merge`.
- B = 5..32 and `_mt_ok()`: `(132, (128, 4, 2, 1, 32), "t")` → upgrade **15136**, `merge_tu`.
- B = 33..64 and `_mt_ok()`: `(132 // B, (128, 4, 2, 0, 0), "t")` → upgrade **4864**, `merge_t<4>`.
- Otherwise the arm is `None` and the board path runs (h128 when FA3 is present, else c1/k1). This machine has no FA3, so B≥65 landed on c1.

`132 // B` for B in 33..64 is 4 at B33, 3 at B34–44, and 2 at B45–64. `merge_t` launches `<4>` when `nsplit ≤ 4` (`:7227-7228`). `MT_MAXP` is 16. Indices past `nsplit` reread split 0 and get weight 0 (`:7074-7086`).

Static coverage (`:5951-5955`): `t_lo = (sp * ntile) / nsplit`, `nt = ((sp+1) * ntile) / nsplit - t_lo`, `slot = b * nsplit + sp`. Integer division telescopes. CPU check over `nsplit` in {1,2,3,4,8,16,32,42,64,132} and `ntile` 0..4999: **0 gaps, 0 overlaps**. An empty split still stores `o = 0` and `lse = -inf` (`:6619-6642`, `l0` stays 0). `nslot = B * nsplit` because bit 32 is clear (`:6982`). `merge_t` reads `base = b * ncl * 128 + row`, slot `c` adds `c * 128` (`:7070-7075`), the same formula.

Token-uniform, unchanged and still B≤32 only: one warp’s exclusive scan, CTA `c` owns tiles `[c*T/G, (c+1)*T/G)`, request `b`’s partials are slots `off_b .. off_b+n_b-1` (`:6810` area and `merge_tu` at `:7106-7145`). `nslot = ns + B`. `tu_bn` is the compiled BN. `TORCH_CHECK(B ≤ 32)` when `tu_bn != 0`.

`_wv9_ok` is called on the **pre-upgrade** tuple (`:3239`). Those three tuples are still in `WV9_CFGS`, so a missing upgrade cannot make `_choice` accept a config the module cannot launch. `_r11_up` then substitutes the VAR bits only when `_cid9(u)` is compiled.

Fallbacks, read and observed by forcing `_M2["mod"] = None` inside the route dump (choice only, not a second reference run):

- B40 and B64 full `q_len` 8 with `_mt_ok()` false: **c1** (the local board path; h128 on a judge with FA3).
- B4 full `q_len` 8 does not need `merge_t` and stayed on SYNC 4864 + `wv_merge`.
- B16 full `q_len` 8 is a table entry, so it stayed WV9 TU. `_run_wv9` then sets `mt` false and `wv9_launch` runs `wv_merge` (`nomerge = 0`). `_fmt` still prints `/mt` because it looks at the `"t"` flag. That label bug is the pre-existing r10e m3.
- `q_len == 1` never enters the arm. Stress: B48 and B64 decode routed to **c1** and passed.
- Page 3 is not a power of two, so `_wv9_ok` fails. Stress: B40 page 3 routed to **c1** and passed.
- Sliding B33–40 is the earlier sliding arm (`:3215-3221`), BN64 OVL, upgrade 14848, not the new full-layer arm. Sliding B48 routed to **c1**.
- Scored full B16/B32 `q_len` 8 page 1 stay on the table’s TU entry (upgrade 15136). Scored full B1 `q_len` 8 stays BN64 OVL (upgrade 14848). The table is consulted first (`:3212`).

Route dump (this machine, emulation ids) is `/tmp/grok_rev_att_r11b/gpu/routes.log`. Every upgrade printed `ok`.

## 4. Local tests (sm_120, no wgmma)

GPU lock via `dev/gpurun`. Python `.venv-judge/bin/python`. `CUDA_HOME=/usr/local/cuda-13.4`. Logs: `/tmp/grok_rev_att_r11b/gpu/`. Extension cache was already warm (M2 built in 0.0 s).

| run | result |
|---|---|
| `harness_ad.py --set tests --graph` | 32 PASS, ALL OK. Includes B1 ctx 1048576 full `q_len` 8 and B2 ctx 100000 full `q_len` 8 page 1. |
| `--set scored --graph` | 24 PASS, ALL OK. B1/16/32, ctx 80000, decode and verify, sliding and full. |
| `--set nearby --graph` | 22 PASS, ALL OK. Includes B24 ctx 60000 full `q_len` 8 (off-table, so TU 15136) and B2 ctx 120000 full `q_len` 4. |
| `o12/attn_stress.py`, 6 replays, fresh input and reference check every replay, 26 shapes | 26 OK, ALL OK. |

Stress shapes that hit the new arm, all `route=wv9`, 0/6 mismatches: B33 ctx 80000 `q_len` 7 (4 splits) and ctx 200 (empty splits); B36; B40 ctx 50000; B44 (`nsplit` 3) and B45 (`nsplit` 2); B48 ctx 20000 and ctx 100000 page 64; B64 ctx 3000 page 16 mixed and ctx 110000 page 64. Also B1, B16, B32 at ctx 80000 and above 100000, B4 and B2 SYNC 4864, sliding B16/B32/B40. Fallbacks B48/B64 `q_len` 1, B65, and page 3 passed on c1.

compute-sanitizer, kernel regex `wv9`, shapes covering TU 15136, SYNC 4864 at B4/B33/B45/B48/B64, BN64 14848, and sliding B16. `san_wv9.py` prints the upgraded config on each PASS.

| tool | summary |
|---|---|
| memcheck | ERROR SUMMARY: 0 errors, done ALL OK |
| synccheck | ERROR SUMMARY: 0 errors, done ALL OK |
| racecheck | 0 hazards (0 errors, 0 warnings), done ALL OK |
| racecheck, `-DWV9_SYNC_LOAD` rebuild | `merge_t off: True` (merges run as `wv_merge`), 0 hazards, done ALL OK |

sm_90a `nvcc -cubin -Xptxas -v` via `r11/sass_cfgs.py` on the candidate device source, six instantiations: each `wv9_kernel` is REG 168, STACK 0. `wv_merge` is REG 80, STACK 0. This compile does not run the kernel.

## Notes (not required fixes)

1. **info.** `desc_a16` (`:5712`) is not bit-identical to `desc_sw128` at or above address 2^18, because it does not mask with `0x3FFFF`. The layouts this file launches stay at or below a16 13382 when the shared base is 1024. Confirmed by exhaustive compare below 2^18 and by the layout walk in `cpu_proof.py`.
2. **info.** If either cache has `numel() ≥ 2**31`, `_r11_up` (`:6961-6965`) drops the entire upgrade and runs the board config. Results stay correct. The first fixed page-1 `q_len` 8 contexts are in the table in section 2. B64 ctx 110000 does not trip it.
3. **info.** Local tests do not execute wgmma or `desc_a16`. DS on sm_90a rests on the descriptor identity and on judge fd926a5f. Sanitizer coverage of the 4-stage sm_90a ring was not available on this GPU. Same limit as r10e m2.
4. **info.** DR/LZ/LZW code is in the CUDA string and is `constexpr` false for every compiled config.
5. **info, pre-existing (r10e m3).** `_fmt` prints `/mt` from the `"t"` flag even when `_run_wv9` uses `wv_merge`.
