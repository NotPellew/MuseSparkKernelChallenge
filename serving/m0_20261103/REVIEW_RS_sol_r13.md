# R-S (Sol), Round 13 independent review

**Blockers: NONE found for this source admission or the proposed diagnostic batch.**

**M0d: CLEAN-WITH-RISKS. Single-H200 box batch: OK TO RUN.** The hybrid merge fixes the identified arrival-order reduction for finite, accepted outputs, without a new scratch alias or publication-order defect found in this review. The bit-exact gates are effective. Two evidence corrections below remain: the supplied SASS inventory mislabels the real LUT build, which does spill, and the CPU arithmetic test does not prove NaN-payload identity. Neither requires weakening a gate or prevents running this qualification batch.

Written after `date -u`: **2026-11-03 17:56:01 UTC** (MEASURED). Paths below are relative to `serving/m0_20261103/` unless absolute. `K` denotes `out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`. MEASURED(source), MEASURED(CPU), and MEASURED(compile-only) are distinguished from native execution. No H200 or serving result was produced here. Kimi's review output was not read.

## Nonblocking findings and concrete corrections

### R13-S1 — P2: the inventory omits the actual serving LUT kernels; the all-six-states spill-free claim is false

**Locations:** `tests/m0d_sass_inventory.py:68`; `preflight/compile_m0d_lut.py:19-20`; `box/README.md:107-116`. **Confidence: high.**

MEASURED(source/CPU): `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/tools/preflight.py:654-657` appends `-DOKC_PRMTSC=1` to the `moe_main_wgs` extraction unless the adapter overrides its suffix. The LUT adapters do not. Consequently their `moe_main_wgs` is the plain PRMT build again. Their `moe_main_fallback` is the **actual WGS LUT serving build**, with `OKC_WGS=1` and without PRMT; the inventory explicitly discards it. Fresh extraction reproduced the identical plain/LUT nominal-WGS key `d5955056...` and the distinct actual-LUT key `802ada9b...`. Calling that fallback “non-serving” is incorrect: compare `K:3650-3653` and `box/m0_box.py:421-428`.

MEASURED(compile-only, fresh): I compiled the exact actual states independently, including LUT without PRMT, rather than relying on those adapter labels. All **19 translation units / 38 kernels** compiled. Both real LUT Arm A states use **96 registers, 20 B spill stores / 20 B spill loads, 8 B stack**, versus M0c's **8 / 28 B** spills. SC6 and plain PRMT, both Arm A states, use **96 registers and zero spills**. The retained receipt already exposes this at `preflight/compile_m0d_lut.vs.compile_m0c_lut.r13.preflight.log:24-32`.

The desired atomic-inventory conclusion still holds after this independent coverage repair: the **only floating atomic is `REDG.E.ADD.F32x4.FTZ.RN.STRONG.GPU`, 72 static sites per kernel**, including the real LUT kernels. Thus this is a measurement/coverage correction and a LUT performance risk, not an identified merge correctness blocker.

**Concrete correction:** give every LUT adapter `_MA_SFX_IF_PRMT = ()`, or select its non-PRMT extraction by actual flags instead of the misleading tag. Assert each inventory state's expected defines, distinct layout coverage and two kernel records. Correct the README's LUT resource cells and the “non-serving” statement; regenerate its inventory/receipts before relying on the all-states claim. The original script's default raw-SASS directory `/tmp/m0d_sass_r13` is also absent here, so its initial fresh invocation failed rather than independently authenticating the retained report. Fresh replacement evidence is retained under `/tmp/rs13_review/compile/`.

### R13-S2 — P3: the arithmetic test deliberately treats different NaN payloads as equal

**Locations:** `tests/r13_analysis/det_merge_emulation.py:344-354`; the unqualified bitwise commutation claim at `K:1966-1967`, `box/README.md:29-31`. **Confidence: high.**

MEASURED(source/CPU): the special input list contains no input NaNs; its final predicate accepts any pair of NaN results regardless of bits. An independent CPU payload probe through its own `add_ftz_rn` gave `0x7fc00001` versus `0x7fc12345` for the two arrival orders, while that predicate accepts them. This is **not** a measurement of H200 REDG behavior. NVIDIA specifies single-precision NaN results as unspecified and warns against relying on their payloads: [PTX floating-point instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions).

For finite partials, the pair argument is sound: adding to positive zero preserves a normal finite operand exactly, canonicalizes signed zero in this sum, and flushes subnormal inputs; the remaining RN/FTZ two-operand sum is symmetric. Finite overflow produces the same signed infinity in both orders. Opposing infinities and input NaNs fall outside this finite-domain proof. A NaN reaching the candidate's output is rejected even when every replay has the same NaN bits (`box/m0_box.py:631-655`, `:2999-3011`).

**Concrete correction:** state the proof's finite/non-NaN scope explicitly. Separate numeric NaN equivalence from payload-bit identity in the CPU report and add distinct quiet/signalling/signed payload probes. If arbitrary-NaN bit identity is actually required, define and implement canonicalization or eliminate the remaining unordered pair; the current CPU test cannot establish it. This does not block finite-output qualification.

## Merge protocol assessment

MEASURED(source), with the following memory-model reasoning; this is not a native race-detector result.

- **Middle publication and visibility.** `K:2541-2551` writes each thread's partial with `st.global.cg.v4.f32`, then defers publication. Every flush begins with the warpgroup's `bar.sync 3+wg,128` (`:2285-2286`). Thread zero publishes on the counter with GPU release (`:2305-2308`) or acquire-release RMW (`:2321-2324`). Phase B's finisher performs an actual `ld.acquire.gpu` (`:490-493`, `:2311-2314`); phase A's finisher performs an actual acquire-release atomic. The acquired counter value is propagated through shared memory and another participating barrier before any slot loads (`:2316-2336`). Counter RMWs link earlier publications to that acquire through observation order. Importantly, the phase-B `red.release` is a publisher, not mistakenly used as an acquire. This establishes visibility of the plain middle stores before `ld.global.cg` at `:2351-2357`; `.cg` itself supplies no synchronization. Slots use the generic proxy throughout. This reasoning follows [PTX observation order and synchronization](https://docs.nvidia.com/cuda/parallel-thread-execution/#observation-order), including its CTA barrier rules.
- **Completeness and integer encoding.** Routing, job ordering and range assignment are deterministic (`K:518-635`, `:2613-2659`). A split unit's positive stage counts partition its fixed stage interval. The low five bits cannot reach the completion target early or carry upward. A middle CTA owns only one segment in that phase; its own slot is not any unit's first-stage slot. Each distinct CTA contributes one distinct high presence bit (`:2550`), so their addition cannot carry between those bits. The minimum phase has sixteen same-cost units per job; together with grid below 160 this bounds the CTA-index span conservatively by eleven. The grid guard is present on both admission and native launch (`:3891-3896`, `:3179-3181`). No signed counter overflow is approached. Phase A reserves mask bit zero for the finisher; a middle share has positive offset, so there is no collision (`:2324-2331`).
- **Exactly one merge and read per element.** Phase A selects its last counter contributor; phase B uniquely selects the stage-zero holder (`K:2559-2562`). The first and last FP reductions target one slot. Every marked middle slot is selected once by `__ffs` and removed once by `m &= m-1`, in increasing CTA order (`:2355-2359`). Each thread handles disjoint elements. The <=two-share branch retains M0c's original paired-load loop (`:2339-2349`). Native vector atomicity need only be per FP32 component here, not across the entire vector.
- **Reset and scratch lifetime.** Both phases have separate fixup/counter regions (`K:1902-1910`). Each split unit has one first-stage CTA slot, and a middle CTA's slot is otherwise unused in that phase. Consequently a slot is not reused for another unit during this launch. The finisher zeroes every tile it reads (`:2346`, `:2352`, `:2358`) and resets that unit's counter (`:2408`). Counter reset need not wait for other threads' zero stores to authorize a second unit: there is no second user. The next launch waits for the whole prior launch, including all those stores. Initial scratch is zeroed (`:3536-3550`); unused tiles stay zero. This supports the launch-to-launch zero invariant.
- **PDL and residency.** `PDL = False` at `K:177`; both extension creation and import set the native flag from this constant (`:3308`, `:3726`). The only programmatic-serialization attribute is conditional on that flag (`:3248-3251`). The serving call uses the current CUDA stream and always requests a cooperative launch, checks occupancy and checks the launch result (`:3227-3258`); `_run` queues chunks on that stream (`:3795-3810`). The remaining `griddepcontrol` instructions do not themselves enable PDL. Thus queued calls in the supported one-forward-stream serving path cannot overlap their scratch lifetimes.
- **Shared `S.wglast`.** Each warpgroup has its own cell and named barrier. Its publisher writes between the flush's two barriers, and consumers read after the second (`K:2314-2331`). Before the next flush can overwrite the cell, all participating threads must reach that flush's initial barrier. That barrier orders the preceding reads. No shared-memory reuse race was found.

MEASURED(CPU): the full merge emulation passed with **zero problems**, **241 inventories at each of five grids**, maximum observed middle offset **nine**; arithmetic covered **200,289 pairs** with the NaN qualification above. Its generated JSON equals the retained JSON exactly. These ports check the assignment/slot invariants and arithmetic, not hardware memory-model execution.

## Determinism completeness and identity

MEASURED(source): each WGMMA share accumulates stages in a fixed instruction order (`K:2511-2536`). The hybrid reduces first/last together and then middles in increasing index. Routing scatter uses warp-prefix/popcount offsets, not arrival-dependent FP accumulation (`:554-635`). The active post-expert norm uses fixed per-thread sums, a fixed shuffle butterfly and then a fixed warp-index loop; top-k accumulation is in slot order (`:2970-3054`). The epilogues are elementwise. The apparent `atomicAdd(ss_cur(),...)` sites belong to inactive skinny/fat paths. I found no remaining scheduling-dependent floating reduction on the active finite-output serving path.

MEASURED(compile-only, fresh): the nineteen builds comprised M0c, M0d DET=0 and M0d DET=1 in every actual layout/Arm A state, plus DET absent in SC6 Arm A on. A second direct scan of raw SASS confirmed the sole floating atomic independently of the inventory's state selection. Every DET=1 kernel also contains the explicit FTZ add and middle-store markers. Normalized instruction hashes match M0c for **all six DET=0 states** and the **absent-define SC6 state**. Retained SASS claims were therefore checked with new binaries, not inferred from logs. No binary was loaded or executed.

MEASURED(CPU): `m0d_token_proof.py` passed on generated files: resolving all **five** DET conditionals for zero gives M0c's CUDA text byte-for-byte; reversing those and the **six** enumerated Python edits gives the full M0c module byte-for-byte. The six edits are the description, library namespace, variant label, serving define, SM-count guard and log label. The unchanged default applies the same argument when DET is absent.

MEASURED(CPU): patch checking returned CLEAN: **229,966 B**, four allowed files, longest added line **367**. Without Git, I reconstructed the a55ab7d preimages from the authenticated frozen R12 overlay by reversing its patch, in `/tmp` only. Their blob hashes match the R13 patch's three old-file headers (`e6cf0dd...`, `97b1474...`, `f6d450a...`). Applying M0d with `patch --batch --fuzz=0 -p1` reproduced all four current overlay files exactly. The current `serving/sglang` working files differ from those preimages; I did not use or modify them as the patch target.

## Box batch and CPU checks

MEASURED(source/CPU): the candidate is M0d throughout the driver, launcher tree and pins. The single-layer soak checks every synced repeat and every queued replay against that input's first synced output, including signed-zero differences (`box/m0_box.py:1488-1541`). Mixed synced references and queued outputs are bit-exact checked (`:1583-1590`, `:1615-1630`); prefill repeats likewise (`:1643-1660`). Existing oracle, finite-output and no-local controls remain active.

The startup stage requires both chain structures at **T1/T8/T32/T256** (`:2831-2851`). Every layer's saved output, the final output, and residual h_L are compared with synced replay zero (`:2921-2936`, `:2997-3011`). Defaults are **twenty synced / twenty queued replays**; the non-local launcher supplies no reduced arguments (`box/run_m0_qual.sh:200-205`). No tolerance can rescue a differing candidate element. Rules A/B remain diagnostic only. Saved outputs are distinct from scratch, and copies of queued observations precede the next replay on the replaying stream.

Stock soak determinism and stock chains are measured in report-only functions whose exceptions are recorded (`box/m0_box.py:1729-1748`, `:2754-2787`); their repeatability does not enter either candidate verdict. Mandatory timing evidence is `m0d/stock`, candidate A/A and configuration/default comparisons; `m0d/m0c` and `m0c/stock` are report-only controls (`:1807-1820`). The strict correctness-stage chain, mandatory stock capture validation, clock rules, timing evidence re-derivation, nsys inventory/content checks, hardware/local-mode refusal and fresh-directory behavior remain intact. The launcher delta otherwise only changes the candidate overlay path and documentation.

**Fresh MEASURED(CPU): 385/385 fixtures passed, exit zero**, under `.venv/bin/python -B -I`, CUDA hidden, one CPU math thread, private temporary directories, and a Python audit guard refusing repository writes. The early **5e-4 / 9e-4** queued-only injections fail at layer one in raw and residual chains, with deterministic and nondeterministic backgrounds. The fixtures also reproduce the old rules passing the problematic background cases. One-ULP synced/queued errors, signed zero, identical NaNs and residual-only h_L errors fail; deterministic positive controls pass. The real `run_chain` is exercised with inert graphs. `bash -n` passed for both batch shell scripts.

MEASURED(retained/source): local preflight A/B/D concludes `LOCAL_PREFLIGHT OK` (`box/local_preflight_r13.log:361-667`); those are stub-kernel plumbing results, not native M0d. Run C's retained matrix contains **30/30** successful full host/device builds and its seven input hashes still match. This removes R12's outstanding preflight condition for the current inputs.

## Reviewed pins and receipts

MEASURED(CPU), authenticated at entry and again before writing: current manifest **442/442**, box pins **19/19**, frozen R12 **326/326**, and M0d's output/provenance manifest **9/9** match.

```text
MD5SUMS_ALL          619aea4563351328769e5938fc2a6799
box/PINS.md5        07fd0b7438dcab551db87ea56ed5e5ab
MD5SUMS_R12         ad5d5eade1d9e0e62feef430a2d8f546
M0d module          36e9d2b9711455b78be3d1de0f9525e4
patch_m0d.diff      d3dc7926f67935872d8a0234ffd25c6b
make_port_m0d.py    36b60afced0f9f3fd8f3440dbc7b47f3
box/m0_box.py       65a867d716b99ea4140c6e798d6fd2ca
run_m0_qual.sh      cfe7e43f05b67d705e7080912647a49e
```

Fresh reviewer evidence is under `/tmp/rs13_review/`: `fixtures.log`, `emulation.log`, the regenerated emulation JSON, `compile_all.py`, `compile.log`, and `compile/results.json` plus its source/cubin/raw-SASS files. MEASURED: **nineteen actual nvcc attempts, all successful, serial**; MemAvailable before every attempt was at least **16,713,280 KiB**. Compilation used `dev/gpurun`, `OKC_SKIP_STALE_LOCK_CLEANUP=1`, `MAX_JOBS=1`, a **6 GiB** cap and CPU-only mode. Nothing ran on sm_90a.

## Residual risks

1. Native determinism, progress, correctness rates and cost remain UNKNOWN until this exact candidate passes the bit-exact H200 soak/chains. Source reasoning and compilation are admission evidence; an observed mismatch remains a failure requiring investigation.
2. Bit-exact replay checks cannot detect a reproducible common-mode numerical defect or an unsampled race. The independent single-layer numerics remain necessary; instrumented chain copies also alter launch spacing.
3. The shared scratch proof requires the supported single forward stream, PDL off and the existing mode exclusions. Concurrent external forwards are outside that contract. Full real-weight TP8/EP8 serving and token agreement remain unqualified here.
4. Actual LUT spills and the extra merge work have unmeasured runtime cost. The finite-domain/NaN distinction and the inventory correction above must accompany any determinism or resource claim; the old failed M0c chain still has no exclusive root-cause proof.

No Git command, OKC, VM/box action, install, child agent or GPU execution was used. Fixture shell probes exercised refusal paths and image inspection; they started no containers. All scratch work and new compilation outputs stayed in `/tmp`; the only lasting repository write is this review.
