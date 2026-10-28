# WAR triage, 2026-10-28

Correctness triage of `inflight_at_arrive` (`war`) on the three submitted files. Read-only. No candidate kernel was edited.

MEASURED facts are job 0393 (`dev/research/FENCE_STRESS_2026-10-28.md`) and the SASS bytes in `dev/research/war_audit/`. Everything mapped from CUDA source (barrier identity, what the load reads, whether TMA refills that address) is CLAIMED.

`war` is a lower bound: shared loads still in flight at `SYNCS.ARRIVE` in the same basic block, with no use of a destination register and no `MEMBAR`. A register move of a destination retires the load. Overwriting the address register does not. `WARPGROUP.DEPBAR` waits the wgmma scoreboard, not the LDS scoreboard. `detail.py` dedupes globally by arrive text plus pending-load text, so identical SASS is printed once. Counts below are source sites, not unrolled copies.

Rule used: REAL-HAZARD only when the in-flight loads read the stage whose empty barrier the arrive releases, and a TMA (async-proxy) write refills that stage. `NP_READ_PROXY_FENCE` is not a fix. On CUDA 13.0 it emits no opcode, and nvcc 13.4's PTX read fence lowers to nothing on sm_90a.

## Counts

| File | REAL-HAZARD source sites | Kernels that contain one |
| --- | --- | --- |
| `problems/decode_layer/rebase/cand_vj_np2b.py` | 1 | 16 `skinny_tma_kernel` instantiations. MoE tiny / tiny2 / mid / main: 0 |
| `problems/moe_w4a16/rebase/cand_vj_hard5.py` | 0 | — |
| `problems/prefill_layer/rebase/cand_vj_hard2b.py` | 0 | — |

## Table

| File | Kernel | SASS addr | Barrier | Loads read | Verdict | Source line | Fix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| np2b | `skinny_tma_kernel`, 16 instantiations (both the bf16 and the float HL forms). One source site. war = NL | representative: `<1,16,1,4,4>` arrive `0x2990` `A1T0 [R21+0x20]`, loads `0x2950/0x2960/0x2970`; `<1,4,1,4,8>` arrive `0x2e40 [R17+0x40]`; `<4,1,8,4,3,float>` arrive `0x2640 [R45+0x18]` (8× `LDS.128`); `<4,9,1,8,4>` arrive `0x29e0 [R13+0x20]` (6×). Full list under the fix | consumer empty of this slot. `empty0 = full0 + NSTAGE*8`, so NSTAGE 8 → `+0x40`, 4 → `+0x20`, 3 → `+0x18`. Lane 0, `A1T0`. Count is NW | `ld.shared.v4.u32` of `ring + slot*SLOT + warp*CHUNK + lane*16`, stride 512. That is the TMA stage. Producer waits `empty0+8*slot` and `cp.async.bulk` into `ring+slot*SLOT` | REAL-HAZARD | `skinny_tma_kernel` loads L9658–9662, `__syncwarp` L9664, lane-0 `mbar_arrive(empty0+8*slot)` L9665. Refill L9564–9572 | no-membar dependence, or `fence.proxy.async.shared::cta` on every reading lane. Both below. `__syncwarp` does not retire LDS (job 0393 `fence.nop`) |
| np2b | `moe_fused<false\|true>` in moe_tiny (war 8), moe_tiny2 (war 8), moe_mid (war 10). Both bools. Many PCs, one source | e.g. load `0x9310 LDS [R12+0x4bc8]`, arrive `0x9350 [R19+0x44d0]` with a count register | producer `expect_tx` on `S.bars[sl]` (WS skinny/fat full). No `A1T0`. Count immediate `0x9000` = `UNIT_BYTES` | `S.jE[j]` (int, index×4). CLAIMED offsetof: WS `bars` at `0x44d0`, `jE` at `0x4bc8` (`Smem` L5713, `JMAX=88`). TMA dest is `ring+sl*UNIT_BYTES`, not `jE` | NOT-A-HAZARD | `ring_issue` L6125–6134 (`S.jE[j]` then `expect_tx` + bulk into `slot`) | none |
| np2b | `moe_fused<false\|true>` in moe_main (WGS). war 3 = two of these plus the next row. Both bools, two PCs | load `0x26a80 LDS.64 [R2+UR4+0x2100]`, arrive `0x26e10 A1T0 [R80+0x458]`; second PC `0x480a0` / `0x48480` | consumer `mbar_arrive1(S.bars+BX_E+prev)`, x-empty. `bars` at `+0x410`, `BX_E=9`, `+0x458`. No weight-empty arrive (`+0x428`) in the window | second scale `uint2` of the weight piece (`pc+8192`, `LDS.64 +0x2000` is the one whose dest is used; `+0x2100` is the prefetch still live). Same base as the code `LDS.128`. Weight slot `ws*0x9000+0x2100` stays inside the weight ring. The arrive lets TMA refill X (`xring`, stride `WGS_XS`), not this weight piece | NOT-A-HAZARD | prefetch L8183–8185; arrive L8226 and the final L8242. Weight-empty arrive L8189 is a different barrier and is not the flagged one | none. Residual: flip to REAL-HAZARD only if a later pass shows the x ring is also addressed as `*0x9000+0x2100`. The paired code `LDS.128` and scale `LDS.64 +0x2000` match L8177–8178 |
| np2b | same moe_main kernels, one PC each bool | load `0x586a0 LDS [R3+0x13c0]`, arrive `0x58730 [UR9+0x410]` count `0x9000` | producer `expect_tx` on `S.bars[BW_F+ws]` (weight full, `bars[0]`) | `S.jE[j]` (int ×4). TMA dest is `ring+ws*UNIT_BYTES` | NOT-A-HAZARD | `wgs_wproducer` L7914–7917 | none |
| hard5 | `moe_fused<false\|true>` in moe_tiny, moe_tiny2 (war 9), moe_mid (war 10). Both bools | e.g. load `0x9270 LDS [R7+0x4bc8]`, arrive `0x9290 [R8+0x44d0]` count `0x9000` | same WS `expect_tx` as np2b tiny | same `S.jE[j]`. Mid's extra count is one more unrolled copy of this issue | NOT-A-HAZARD | `ring_issue` L1026–1035 | none |
| hard5 | `moe_fused<false\|true>` in moe_main_fallback. war 21 / 19. Both bools, many PCs | load `LDS [R+0x2af8]`, arrive `[UR+0x2400]` or `[UR+0x2428]`, count `0x9000` (seen at `0x21000`) | producer `expect_tx`. CLAIMED: non-WS `bars` at `0x2400` = `S.bars[0]` skinny full; `+0x2428` = `S.bars[5]` fat full. `jE` at `0x2af8` | `S.jE[j]`. TMA dest is `ring+sl*UNIT_BYTES` | NOT-A-HAZARD | `ring_issue` L1026–1035 and `fat_issue` (expect_tx L1761, call L2135) | none |
| hard5 | `moe_fused<false\|true>` in moe_main_wgs. war 3. Both bools, two PCs | same window as np2b moe_main: `LDS.64 [R+0x2100]` then `@!P1 A1T0 [R+0x458]` after `WARPGROUP.DEPBAR.LE gsb0, 0x1` | x-empty `S.bars[BX_E+prev]` | weight-scale prefetch, not the x stage | NOT-A-HAZARD | prefetch L3084–3086; arrive L3127 and L3143. Weight-empty L3090 is not flagged (`NP_READ_PROXY_FENCE` there is empty on CUDA 13.0; the copies `cwg=cwn` retire those loads) | none. Same residual as the np2b WGS row |
| hard5 | same moe_main_wgs kernels, one PC each bool | `LDS [R+0x13c0]`, arrive `[UR+0x410]` count `0x9000` | weight-full `expect_tx` | `S.jE[j]` | NOT-A-HAZARD | `wgs_wproducer` L2815–2818 | none |
| hard2b | all 4 persistent kernels, prologue copy. war contribution 1 | fused`<0>` `0x530 LDS [UR4]` / arrive `0x570 [UR4]`; fused`<1>` same `0x530/0x570`; gemm`<false>` `0x430/0x460`; gemm`<true>` `0x430/0x460` | the address register is redefined between the two ops. Load address is smem base `+0x200`. Arrive address is base `+0x50`. `TRYWAIT` is base `+0x40` | `iring[0]`, a `volatile int` at `base+512`. Producer refill is the generic store `iring[k] = item` (L2105), not TMA | NOT-A-HAZARD | `moe_gemm_persistent` / fused sibling, consumer L2170–2173 | none for the proxy hazard. Residual below |
| hard2b | all 4 persistent kernels, one PC each | fused`<0>` load `0x1780 LDS.64 [R21+0x2200]`, arrive `0x18c0 A1T0 [R11+0x20]`; fused`<1>` `0x114c0 [R228+0x2200]` / `0x11590 [R16+0x20]`; gemm`<false>` `0xa360 [R228+0x2200]` / `0xa410 [R20+0x20]`; gemm`<true>` `0x9dc0 [R23+0x2200]` / `0x9ea0 [R16+0x20]` | `empty[prev]`. `+0x20` is `8*NSLOT`. Predicate is `prev >= 0` (`ISETP.GE` on the index, then `LEA << 3` into the arrive address) | next k-block scales of the current slot. The same register has a consumed `LDS.64 [R+0x1000]` (scale base 4096) earlier in the block; `+0x2200 = +0x1000 + WBLK 0x1200`. Paired `LDS.128 [R+0x1200]` is the next k-block's codes and its dest is used before the arrive. `0x2200` is not a k-block base (those are `0 / 0x1200 / 0x2400 / 0x3600`) and not `prev` (`NSLOT=4`, `SLOT=0xA800`) | NOT-A-HAZARD | prefetch `sbase+(kk+1)*WBLK` L1809–1810; arrive `empty[prev]` L1888 (`kk==0 && prev>=0`, GROUP4, `wg_wait<1>`). `DEPBAR gsb0` does not retire the LDS | none |
| hard2b | all 4 persistent kernels, loop copy of the prologue | fused`<0>` load `0x102e0 LDS [UR11+0x200]`, arrive `0x10300 [UR12+0x50]` after `TRYWAIT [UR12+0x40]`; fused`<1>` `0x18b10/0x18b30`; gemm`<false>` `0xdfd0/0xdff0`; gemm`<true>` `0xd850/0xd870` | `iempty[k]`. `ULEA << 3` is the barrier (`+0x40` ifull, `+0x50` iempty). `ULEA << 2` is the int index | `iring[k]`. 4-byte stride, not a TMA stage. Refill is the generic store | NOT-A-HAZARD | same source as the prologue, L2170–2173, compiler copy for variable `k` | none for the proxy hazard. Residual below |

`BAR.SYNC` between the `iring` load and the `iempty` arrive does not scoreboard the LDS (job 0393). The location the load reads is refilled by a generic store after `iempty`, not by TMA, so it is outside the measured async-proxy hazard. That residual is CLAIMED and is not counted as REAL-HAZARD.

## skinny_tma_kernel instantiations (the one real site)

All sixteen are `bfp`'s `skinny_tma_kernel<MT, RG, WS, KS, NSTAGE, COMP, HL, WGM, OutT>`. `NL = CHUNK/512` with `CHUNK = COMP ? (KS/4)*1536 : KS*512*(HL?2:1)`. war equals NL.

| Instantiation | war | empty offset |
| --- | --- | --- |
| `<1,16,1,4,4,true,false,false,bf16>` | 3 | `+0x20` |
| `<1,1,8,4,3,false,true,false,float>` | 8 | `+0x18` |
| `<1,1,8,4,8,true,false,false,bf16>` | 3 | `+0x40` |
| `<1,2,8,4,4,true,false,false,bf16>` | 3 | `+0x20` (same SASS text as a sibling; `detail.py` prints it once) |
| `<1,4,1,4,8,true,false,false,bf16>` | 3 | `+0x40` |
| `<1,4,4,4,4,true,false,false,bf16>` | 3 | `+0x20` (deduped) |
| `<1,9,2,4,4,true,false,false,bf16>` | 3 | `+0x20` (deduped) |
| `<2,16,1,4,4,true,false,true,bf16>` | 3 | `+0x20` |
| `<2,1,8,4,3,false,true,false,float>` | 8 | `+0x18` |
| `<2,4,4,4,4,true,false,true,bf16>` | 3 | `+0x20` (deduped) |
| `<2,8,2,4,4,true,false,true,bf16>` | 3 | `+0x20` (deduped) |
| `<2,9,2,4,4,true,false,false,bf16>` | 3 | `+0x20` |
| `<4,16,1,4,4,true,false,true,bf16>` | 3 | `+0x20` |
| `<4,1,8,4,3,false,true,false,float>` | 8 | `+0x18` |
| `<4,4,4,4,4,true,false,true,bf16>` | 3 | `+0x20` |
| `<4,9,1,8,4,true,false,false,bf16>` | 6 | `+0x20` |

Float HL (`KS=4`) is 8 `LDS.128` at stride `0x200` (one kernel uses `0x100`). COMP `KS=8` is 6 `LDS.128`. COMP `KS=4` is 3 `LDS.128` at `+0,+0x200,+0x400`.

## Fix for the real site (not applied)

The empty barrier is arrived by lane 0 only, and its count is NW (one arrive per warp). A dependence or a fence on lane 0 alone does not drain the other lanes. `__syncwarp` stays; it does not retire the loads.

No-membar form. Job 0430 is measuring whether an address dependence is enough. This is the proposed shape, not a measured result. `zmask` has to be a kernel argument the host passes as 0, so ptxas cannot fold `dep & zmask`. Do not use `dg` (it is a diagnostic switch, 0/1/2/3) or a folded `(x-x)`. `base4` is not always 0. There is no `Params::zero` on this kernel.

```cuda
uint32_t dep = 0;
for (int q = 0; q < NL; ++q) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w)
               : "r"(src + q * 512));
  dep |= wr[q].x;
}
#pragma unroll
for (int m = 16; m > 0; m >>= 1)
  dep |= __shfl_xor_sync(0xffffffffu, dep, m);
__syncwarp();
if (lane == 0)
  mbar_arrive((empty0 + 8 * slot) | (dep & zmask));
```

Full-fence alternative, the one job 0393 measured (`fence.proxy.async.shared::cta` = `MEMBAR` + `FENCE.VIEW.ASYNC`). On every reading lane, then the existing warp sync, then the lane-0 arrive:

```cuda
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * slot);
```

## Offset notes (CLAIMED)

WS builds (`OKC_WS=1`, `NW=8`, `NRB=4`, `RED_W=4`): `lut` `0x400`, `red` `0x4000`, `wse/wsrf/wsre` `0xC0`, `wsr[4]` `0x10`, so `bars[12]` sits at `0x44d0`. `JMAX = 32 + 3072/64 + 8 = 88`. Four `int[88]` arrays are `0x580` bytes, so `njF` is at `0x5148`. `jE` is at `0x4bc8`. Same `Smem` field order in np2b L5713 and hard5 L614.

Non-WS fallback (`OKC_WS=0`, `OKC_WGS=0`, `NRB=2`): `red` ends at `0x2400`, which is `bars[0]`. `bars[5]` is `0x2428`. `jE` is at `0x2af8`.

WGS (`OKC_NW=16`, `OKC_WGS=1`): `bars[24]` at `0x410`. `BW_F=0`, `BW_E=3`, `BX_F=6`, `BX_E=9` (`6+OKC_WGSNX`, `OKC_WGSNX=3`). `+0x410` is weight full. `+0x458` is x empty. `UNIT_BYTES=36864=0x9000`. `WGS_PIECE=9216=0x2400`. Scales at `pc+8192`. `xring = ring + WGS_NS*UNIT_BYTES`, `WGS_XS = WGS_NT*4096`.

Prefill persistent (`NSLOT=4`, `SLOT=43008=0xA800`): after the 1024-align pad, `full[4]` at `+0x00`, `empty[4]` at `+0x20`, `ifull[2]` at `+0x40`, `iempty[2]` at `+0x50`, `iring` at `+0x200`, ring at `+1024`. `WBLK=4608=0x1200`. Scale lane base inside a weight block is `4096=0x1000`.
