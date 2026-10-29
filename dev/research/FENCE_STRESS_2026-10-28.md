# Fence stress on H200, 2026-10-28

**Bottom line (MEASURED, this job).** A consumer that issues `LDS`/`ldmatrix` reads against a shared-memory stage
and then arrives on the empty mbarrier *without* `fence.proxy.async.shared::cta`, while a TMA overwrites that stage
immediately afterwards, **does read refill data**: every conflicted no-fence cell in the matrix is dirty, and every
logged hit is the refill that came after the release (distance = ring depth). Adding the proxy fence makes all 16
fenced cells zero. The two cheap substitutes behave differently: making the arrive *consume* every loaded word is
zero in 12/12 cells and costs no fence, while the PTX 9.4 read-only fence and a bare `bar.warp.sync` are **both
dirty** on this toolchain (the read-only form lowers to nothing). Conflict-free reads (stride 16) are zero, so the
effect needs a deep read queue at the release, but real ring code with 32-way-conflicted `ldmatrix` is squarely in
the dirty regime.

Job `0393-nw-notpellew-fence-stres` finished rc 0 on `computeinstance-e00vwce8ptjwj23dad` (16:37:48Z–16:46:19Z). GPU: NVIDIA H200, sm_90, 132 SMs, 143771 MiB, SM clock locked at 1980 MHz. Toolchain: `cuda_13.0.r13.0/compiler.36424714_0`. Driver script: `h200/spec/fence-stress/h200_run.sh` (build sm_90a, SASS gate, then two full-matrix passes).

- `out/results1.json`: `--target-ms 1200 --reps 2 --graph-reps 2`
- `out/results2.json`: `--target-ms 1200 --reps 1 --graph-reps 1`

Grid is 132 CTAs. `words` is the harness count of 32-bit words checked in that launch mode (`iters × nwg × 128 × BATCH × 4 × grid`). `n_new` / `n_unk` / `n_stale` are the device counters: a later iteration's pattern, no known pattern, and an earlier iteration's pattern. Both runs have `n_unk = 0` and `n_stale = 0` on every variant, eager and graph. The 115 logged sample records in each of `results1.txt` and `results2.txt` are all positive distances, and those distances are the ring depth (`dist=2` five times, `dist=4` twenty-five times, `dist=8` eighty-five times).

## SASS gate

`out/sass.json` covers 41 kernels. Every verdict is `ok` or `POSCTRL(deliberate)`. No kernel has `lds_after_arrive > 0`.

Non-POSCTRL no-fence kernels have `MEMBAR = 0` and the load batch immediately before `ARRIVE` (`lds_before_arrive` is 2, 7, 8, or 16, matching BATCH and the ldmatrix encoding). `fence_view = 1` on those kernels is the prologue `FENCE.VIEW.ASYNC.S` that every instantiation emits before mbarrier init. It is not a consumer release fence. A `fence.full` kernel adds `MEMBAR = 1` and a second view fence.

The two POSCTRL kernels have `lds_before_arrive = 0` and `lds_after_arrive = 0`, with `lds_total = 13`. The scan stops at the next barrier, so the deliberate delay between arrive and the later reads is not counted as `lds_after_arrive`. Their runtime counters below are what show the detector is alive.

`fence.readonly` (PTX mode 2) and `fence.nop` (`bar.warp.sync`) both have `MEMBAR = 0` and eight `LDS` before the arrive. nvcc 13.0 does not emit a proxy fence for the read-only form.

## Counts

41 variants. `n_new` is mismatches. `words` is reads checked. A name is `nwg{N}_{reader}_{fence}_clob{0|1}_b{BATCH}_c{stride}_ns{stages}_pw{0|1}`, plus `_POSCTRL` when the arrive is issued before the reads. `pw0` is `mbarrier.test_wait`. `pw1` is `try_wait`.

| variant | r1 eager n_new | r1 eager words | r1 graph n_new | r1 graph words | r2 eager n_new | r2 eager words | r2 graph n_new | r2 graph words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nwg1_lds.asm_nofence_clob1_b8_c128_ns8_pw0` | 2655663700 | 48262004736 | 2374962388 | 48262004736 | 6109245552 | 108623167488 | 6354203736 | 108623167488 |
| `nwg2_lds.asm_nofence_clob1_b8_c128_ns8_pw0` | 3855221960 | 82228641792 | 3498999384 | 82228641792 | 8912443272 | 184057724928 | 7931170232 | 184057724928 |
| `nwg4_lds.asm_nofence_clob1_b8_c128_ns8_pw0` | 1099890468 | 603738144768 | 1143390844 | 603738144768 | 732699824 | 392091009024 | 787435976 | 392091009024 |
| `nwg1_ldmatrix_nofence_clob1_b8_c128_ns8_pw0` | 7132018768 | 137149562880 | 7074031492 | 137149562880 | 7100424724 | 136262320128 | 7077397968 | 136262320128 |
| `nwg2_ldmatrix_nofence_clob1_b8_c128_ns8_pw0` | 6812436112 | 262957989888 | 6827100040 | 262957989888 | 6945081304 | 266688626688 | 6936037836 | 266688626688 |
| `nwg4_ldmatrix_nofence_clob1_b8_c128_ns8_pw0` | 5513515972 | 392497594368 | 5473052780 | 392497594368 | 5506580792 | 391872577536 | 5475325540 | 391872577536 |
| `nwg1_lds.cpp_nofence_clob1_b8_c128_ns8_pw0` | 7906382824 | 105254780928 | 7917521760 | 105254780928 | 7127810556 | 105013100544 | 7241560472 | 105013100544 |
| `nwg2_lds.cpp_nofence_clob1_b8_c128_ns8_pw0` | 7755931708 | 187772141568 | 7788712336 | 187772141568 | 6892006668 | 174631649280 | 7893689988 | 174631649280 |
| `nwg4_lds.cpp_nofence_clob1_b8_c128_ns8_pw0` | 771566688 | 384285868032 | 993671120 | 384285868032 | 1657119368 | 291830956032 | 203004476 | 291830956032 |
| `nwg1_lds.asm_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 641072627712 | 0 | 641072627712 | 0 | 553231269888 | 0 | 553231269888 |
| `nwg2_lds.asm_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 785461248000 | 0 | 785461248000 | 0 | 784714039296 | 0 | 784714039296 |
| `nwg4_lds.asm_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 889779585024 | 0 | 889779585024 | 0 | 494308294656 | 0 | 494308294656 |
| `nwg1_ldmatrix_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 603181252608 | 0 | 603181252608 | 0 | 431984492544 | 0 | 431984492544 |
| `nwg2_ldmatrix_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 289112457216 | 0 | 289112457216 | 0 | 638861279232 | 0 | 638861279232 |
| `nwg4_ldmatrix_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 927280594944 | 0 | 927280594944 | 0 | 927659065344 | 0 | 927659065344 |
| `nwg1_lds.cpp_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 291417341952 | 0 | 291417341952 | 0 | 641462452224 | 0 | 641462452224 |
| `nwg2_lds.cpp_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 575100911616 | 0 | 575100911616 | 0 | 305296932864 | 0 | 305296932864 |
| `nwg4_lds.cpp_fence.full_clob1_b8_c128_ns8_pw0` | 0 | 872233697280 | 0 | 872233697280 | 0 | 681240231936 | 0 | 681240231936 |
| `nwg1_lds.cpp_nofence_clob0_b8_c128_ns8_pw0` | 5682525980 | 94209392640 | 6055969288 | 94209392640 | 4446598444 | 86279356416 | 5782869300 | 86279356416 |
| `nwg2_lds.cpp_nofence_clob0_b8_c128_ns8_pw0` | 7037535488 | 187980840960 | 8068055432 | 187980840960 | 8051124256 | 187713748992 | 8251205252 | 187713748992 |
| `nwg4_lds.cpp_nofence_clob0_b8_c128_ns8_pw0` | 299689580 | 170629595136 | 287363736 | 170629595136 | 473071448 | 711682228224 | 2549506440 | 711682228224 |
| `nwg1_lds.cpp_fence.full_clob0_b8_c128_ns8_pw0` | 0 | 658065948672 | 0 | 658065948672 | 0 | 649718513664 | 0 | 649718513664 |
| `nwg2_lds.cpp_fence.full_clob0_b8_c128_ns8_pw0` | 0 | 575642664960 | 0 | 575642664960 | 0 | 302537342976 | 0 | 302537342976 |
| `nwg4_lds.cpp_fence.full_clob0_b8_c128_ns8_pw0` | 0 | 871796834304 | 0 | 871796834304 | 0 | 870862553088 | 0 | 870862553088 |
| `nwg4_lds.asm_nofence_clob0_b8_c128_ns8_pw0` | 682585968 | 390220283904 | 779697256 | 390220283904 | 722680396 | 393068544000 | 686654540 | 393068544000 |
| `nwg4_lds.asm_fence.full_clob0_b8_c128_ns8_pw0` | 0 | 888343560192 | 0 | 888343560192 | 0 | 888436555776 | 0 | 888436555776 |
| `nwg4_lds.asm_fence.readonly_clob1_b8_c128_ns8_pw0` | 1098773880 | 606783209472 | 1090574448 | 606783209472 | 691205652 | 391342718976 | 761306036 | 391342718976 |
| `nwg4_lds.asm_nofence_clob1_b2_c128_ns8_pw0` | 8652663192 | 415320981504 | 8652611692 | 415320981504 | 8639641240 | 414796529664 | 8641753836 | 414796529664 |
| `nwg4_lds.asm_nofence_clob1_b16_c128_ns8_pw0` | 4129686252 | 170021879808 | 4066075800 | 170021879808 | 4057764624 | 169528786944 | 4039079148 | 169528786944 |
| `nwg4_lds.asm_nofence_clob1_b8_c32_ns8_pw0` | 6341756 | 2197059600384 | 5510596 | 2197059600384 | 5703712 | 2273357070336 | 5493976 | 2273357070336 |
| `nwg4_lds.asm_nofence_clob1_b8_c16_ns8_pw0` | 0 | 2391662592000 | 0 | 2391662592000 | 0 | 2594018820096 | 0 | 2594018820096 |
| `nwg4_lds.asm_nofence_clob1_b8_c128_ns4_pw0` | 1424126260 | 688178135040 | 1435859560 | 688178135040 | 1089565532 | 687161671680 | 1087760680 | 687161671680 |
| `nwg4_lds.asm_nofence_clob1_b8_c128_ns8_pw1` | 533231068 | 269462274048 | 559350172 | 269462274048 | 847287908 | 413040967680 | 862177772 | 413040967680 |
| `nwg4_lds.asm_fence.nop_clob1_b8_c128_ns4_pw0` | 1266270904 | 612670046208 | 1267824856 | 612670046208 | 1065395652 | 685349339136 | 1063680456 | 685349339136 |
| `nwg4_lds.asm_nofence_clob1_b8_c128_ns2_pw0` | 1415098644 | 724240957440 | 1413900692 | 724240957440 | 1121835820 | 722058805248 | 1112501380 | 722058805248 |
| `nwg4_lds.asm_fence.full_clob1_b8_c128_ns2_pw0` | 0 | 388159242240 | 0 | 388159242240 | 0 | 885930000384 | 0 | 885930000384 |
| `nwg4_lds.asm_fence.full_clob1_b8_c128_ns4_pw0` | 0 | 887441719296 | 0 | 887441719296 | 0 | 888722030592 | 0 | 888722030592 |
| `nwg4_lds.asm_fence.readonly_clob1_b8_c128_ns4_pw0` | 1240045632 | 591960145920 | 1242796032 | 591960145920 | 1088921144 | 684793528320 | 1079519044 | 684793528320 |
| `nwg4_lds.cpp_fence.full_clob1_b8_c128_ns4_pw0` | 0 | 865860255744 | 0 | 865860255744 | 0 | 871176142848 | 0 | 871176142848 |
| `nwg4_lds.asm_nofence_clob1_b8_c128_ns4_pw0_POSCTRL` | 122803912704 | 122812563456 | 100475928576 | 122812563456 | 122873118720 | 122881769472 | 109841121280 | 122881769472 |
| `nwg4_ldmatrix_nofence_clob1_b8_c128_ns4_pw0_POSCTRL` | 122207010816 | 122215661568 | 103690797056 | 122215661568 | 118567093132 | 122377863168 | 12236991016 | 122377863168 |

## How the matrix splits

Sixteen `fence.full` variants are zero in both runs, both launch modes, including `lds.asm`, `ldmatrix`, and `lds.cpp`, clobber 0 and 1, and ring depths 2, 4, and 8. Each of those cells is 3×10^11 to 9×10^11 words.

The two POSCTRL variants (plain LDS and ldmatrix, arrive then read) are not zero. Eager `n_new` is 96.9% to 99.99% of `words`. Graph replay is also nonzero (about 82% to 89% on run 1; on run 2 the ldmatrix graph cell is 12,236,991,016 / 122,377,863,168). Logged distance is 4, the ring depth. The detector reports refill data when the read is ordered after the arrive.

Every other no-fence cell is nonzero, except one. `nwg4_lds.asm_nofence_clob1_b8_c16_ns8_pw0` (conflict-free stride 16) is zero across 2,391,662,592,000 + 2,391,662,592,000 words on run 1 and 2,594,018,820,096 + 2,594,018,820,096 words on run 2. Its SASS is the same shape as the dirty `c128` sibling: `MEMBAR = 0`, eight `LDS` before `ARRIVE`, zero `LDS` after. The 32-way (`c128`) and 8-way (`c32`) siblings of that kernel are nonzero. `c32` is the smallest dirty rate in the matrix (about 5.5×10^6 / 2.2×10^12 eager on run 1) and it repeated on run 2.

`fence.readonly` and `fence.nop` are nonzero on both runs, both modes, at the same order of magnitude as the bank-conflicted no-fence kernels. The refill was observed with a warp barrier, and with the read-only PTX form as lowered by nvcc 13.0.

Clobber 0 and clobber 1 both show the effect. The no-fence C++ rows and the no-fence asm `clob0` row are nonzero. The full-fence `clob0` rows are zero. `pw1` (`try_wait`) is nonzero. BATCH 2, 8, and 16 are nonzero. Ring depths 2, 4, and 8 are nonzero when the fence is absent and the addresses conflict.

## What a zero does and does not prove

A zero means that on this H200, this driver, nvcc 13.0, this instruction mix, and this schedule, no checked 32-bit word returned a later iteration's pattern. Each `fence.full` cell is 3×10^11 to 9×10^11 words, and that zero repeated on the second run, eager and under CUDA-graph replay. The conflict-free no-fence cell is the same kind of observation, about 10^13 words across its four launch cells.

A zero does not prove that the hardware orders a generic shared read before a later async-proxy write. It does not cover other stage sizes, other load shapes, other architectures or drivers, other occupancies, or a different instruction schedule. The matrix shows that dependence directly: the same no-fence kernel is zero at stride 16 and nonzero at stride 32 and 128, with the SASS load/arrive window unchanged. `fence.readonly` and `fence.nop` are nonzero here. The numbers stay per variant.

## Round 2 (job 0437, 18:15 UTC write-up; h200_run2.sh, variants 41–57, two passes, eager + graph)
- **consume** (NO fence; the arrive address depends on one destination register of every load through a runtime-zero mask, so the arrive cannot issue before every load has returned): **12/12 variants clean in both passes**, 1.27–2.12 ×10^12 words each (lds.asm / ldmatrix / lds.cpp, 1/2/4 warpgroups, clobber 0/1, batch 8/16, ring 2/8, 32-way conflicts).
- **fence.acq_rel.cta** (MEMBAR only, no proxy part): 3/3 clean.
- Same-run controls: nofence ldmatrix nwg1 **DIRTY 6.94e9 + 6.97e9 of 274 G words (~2.5 %)**; its fence.full twin clean.
- Reading: the measured failure is the load still in flight at the release. Waiting for the loads (consume, or MEMBAR) removes it. Consume is also sound without the measurement (CLAIMED — reasoning, not measured): once a dependent instruction has the loaded value, the read is complete and no later write can change it.
- (0430 ran only variant 41: --only takes ONE index.)

## Where the data is

- Round 1 raw output: `h200/spec/fence-stress/out/{results1,results2}.{json,txt}` and `out/{sass.json,sass.txt,stress90.cubin}` (VM `okc-h200p`, job `0393-nw-notpellew-fence-stres`).
- Round 2 raw output: `h200/spec/fence-stress/out2/r{1,2}_<idx>.json` (job `0437`), variants 41–57.
- Rebuild/re-run: `h200_run.sh` (round 1) and `h200_run2.sh` (round 2); the latter loops `--only` because it takes one index.

Reproduction note: the matrices run one CTA per SM with `--target-ms 1200`, so each cell is 10^11–10^12 checked words in
both launch modes. A cell that is within a few units of zero but not exactly zero would be a detector artefact; every
dirty cell here is 10^5–10^10, i.e. far outside any such noise, and every clean cell is exactly 0 in all four launch
cells of a variant.
