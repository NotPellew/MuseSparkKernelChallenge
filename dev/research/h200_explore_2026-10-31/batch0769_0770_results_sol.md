# Batches 0769 / 0770 — local receipt analysis (Sol)

**0769 XP1 v3: INVALID, with no qualified performance result. 0770 C1: sampled decoder-differential SMOKE_PASS.** These are independent job groups; XP1's failed timing control does not invalidate C1's numerics, and C1 supplies no performance evidence.

The exact CPU analysis of the fetched receipts reproduces the recorded XP1 verdict and every saved cell. Its only recorded/reproduced invalidators are the two B1 U2 A/A cells below. All other checked release, identity, numerical, finite-count, clock and trace controls pass. No H1 hidden/exposed classification, ALU knee, KPERM3 benefit or whole-expert speed inference is accepted from this attempt. No rescue, changed thresholds, automatic retry, GPU execution or further device test was performed.

This sub-agent wrote only this report and `dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/`. Read-only inputs were the requested Sol reviews, their preregistered source closures, relevant task/template/KB context and the local receipts. No Opus/Astra/KernelLab research reports or scratch were read. No GPU, compiler, SSH, VM, queue, okc, git, network, external message or sub-agent action was taken. Warm throwaway timing values were never parsed or quoted; that raw file is hashed only as opaque bytes for the inventory.

## Receipt collection and operational closure

MEASURED local [watch.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1v3_imad_c1_20261031/watch.log) records both job completions, then `fetch try 1: rsync rc=0, logs complete` at **2026-10-31 15:22:58 UTC**, and `vmctl stop rc=0` at **15:23:37 UTC**. The skipped combined directory is explicitly logged as absent on the box; the two actual raw trees were fetched. There is no transport rc23 or recovery requirement. The script hashes **68 raw files**; the full file/size/SHA256 inventory is in [audit.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/audit.json).

**ROOT-REPORTED operational receipt, not my VM query:** root confirmed live `vmctl status` **STOPPED at 2026-10-31 15:24:45 UTC**, with **HOLD_START armed**. Thus the local log establishes a successful stop request; the independent live stopped-state confirmation is attributed to root's message. No further operational input is needed for this report. No subsequent VM state is asserted here.

## Exact releases and execution scope

MEASURED locally: XP1 manifest MD5 **`aaea4634db04b12e128e4fa882be5a07`**, prereg MD5 **`3b9c9932ebbd56af457c8723f91048f2`**, all **22 entries** match, and fetched `MD5SUMS.pinned` is byte-identical. Fetched pre/post closure receipts both record that same seal, all entries and `ok=true`. Launcher MD5 is **`a111ddcb8635c057e17f782ccd0fcede`**, equal to the sealed launcher. Root's timing scope is the reviewed whole-attempt cap, not a requirement to consume the whole cap: fetched launcher deadline **1800 s**, total elapsed **70.5 s**. All stages ran once; final containment has no recorded events or descendants. See [launcher receipt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/launcher_receipt.json), [pre closure](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/closure_pre.json) and [post closure](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/closure_post.json).

| stage | rc | stage wall seconds (not kernel time) |
| --- | --- | --- |
| hw_receipt_q | 0 | 0.2 |
| hw_receipt_csv | 0 | 0.2 |
| build | 0 | 10.0 |
| warm | 0 | throwaway stage; not quoted |
| measure_B1 | 0 | 13.6 |
| measure_B2 | 0 | 13.6 |
| profile | 0 | 21.0 |
| nsys_stats | 0 | 0.2 |
| profile_report | 0 | 0.2 |
| analyze | 3 | 5.6 |

MEASURED locally: C1 prereg MD5 **`a88a4f6a70e73ec2edb9e2993c0f5a1e`**, operational review MD5 **`0f86211cfc8d434db1d3626936cb533d`**, root manifest's entries all match, reviewed wrapper SHA256 **`3e711c5788b4a0b97839a08a868af321137bb1c0ca4af13e6921bed7edaa2c08`**. The wrapper is the reviewed **compile + separate-process warm exactness + final exactness** release with a **180 s** outer cap. Both numeric command lines end in literal mode **`0`**. The sealed transport script asserts the wrapper SHA before execution; the fetched receipt tree copies the package and binary, not a separate runtime copy of the wrapper. Thus wrapper execution provenance is the sealed/asserted launch path plus root's queue receipt, rather than a separately fetched on-device wrapper hash.

The copied package's manifest/source MD5s agree with source and the wrapper's pins: `MD5SUMS` `ce33e0f7ea6f175f0c7068a328ac811e`, `kopt.cu` `0bf0812ca35caa3fa4bf56a3a3a1e16e`, `test_gpu.cu` `a4fadb523889ed77c13e92ece1efa7c7`, `run_h200.sh` `558cd205d0a3b78d711b91bc99e69fc6`. The stock timing runner was not invoked. Compiled benchmark symbols appearing in SASS/resources are not evidence that mode 1 ran. Mode 1, IMAD counters, Option A, adoption/drop thresholds, candidate/J2/serving changes remain **HELD**.

## XP1 build, load, numerical and timing controls

MEASURED [build pins](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/build_pins.json): nvcc **13.0.88**, cuobjdump **13.0.85**, Nsight Systems **2026.4.1.191**, Python **3.12.3**, torch **2.14.1+cu130**, CUDA **13.0**, driver **580.173.02**. The build command is sm_90a only. Saved source MD5 matches the release; built and fetched shared object MD5 **`82af32769e6183342f7a5bf7500e85ce`** matches every process load receipt, and every process records that path in `/proc/self/maps`. Fetched hardware identifies **NVIDIA H200**; all process receipts report the same SM inventory. Full SASS MD5 **`461b0131845fd6f3b35df052876dcb05`** is recomputed equal across all processes. Normalized instruction/encoding bodies of every control/twin match, including operands and immediates. This is stronger than opcode-count equality.

| process | PID | device SMs | distinct size/arm numeric pairs | SASS arm rows | emulation steps | errors / twin-body mismatches |
| --- | --- | --- | --- | --- | --- | --- |
| warm | 232 | 132 | 540 | 90 | 32 | 0 / 0 |
| B1 | 257 | 132 | 540 | 90 | 32 | 0 / 0 |
| B2 | 282 | 132 | 540 | 90 | 32 | 0 / 0 |
| profile | 328 | 132 | 540 | 90 | 32 | 0 / 0 |

Each process has exactly the five named adversarial/ragged patterns (`random`, `zeros`, `ones`, `alt80`, `max7f`), each over the full arm inventory with strict `ok=true`. Sized numeric identities match the fixed Cartesian inventory; there are no duplicate-replacement gaps. These are synthetic XOR/emulation checks, not elementwise qualification of a real MoE.

MEASURED `raw_B1.json` / `raw_B2.json`: each block contains **540 size/arm arrays × 100 finite positive gross samples = 54,000 samples**; **108,000 total**, all adjusted samples positive. The fixed size/byte/arm inventory, launch metadata and per-block schema agree; both blocks use separate recorded PIDs. SOURCE-VERIFIED `xp1v2_run.py:87–92` flips full arm order each repetition and uses the opposite start in the second block; each block has equal counts in either direction. There is no per-replay execution-order receipt for clean timing, so order is established by the pinned producer and successful process record, not an independently logged schedule. Clean commands have no profiler; profiling has its own process/log/capture after both clean blocks.

MEASURED sampled P4 controls (UTC parsing matched remote epoch windows):

| pass | window s | in-window samples / busy | busy SM MHz | busy memory MHz | busy slow flags | errors |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 7.074709 | 71 / 71 | 1830..1830 | 3201..3201 | 0 | 0 |
| B2 | 7.052126 | 70 / 70 | 1830..1830 | 3201..3201 | 0 | 0 |
| profile process | 14.622706 | 146 / 18 | 1830..1830 | 3201..3201 | 0 | 0 |

All timing-window log coverage/liveness checks pass, including supported/read-back **1830/3201 MHz**, busy-sample clocks and slowdown-mask checks. Fetched idle `clock_precondition.txt` is **1830/3201**; the hardware CSV labels idle P0. “P4” here names the project's clock-validity protocol, not a claim of hardware P-state P4. Profile clock coverage includes the numeric lead-in/process window; sampling does not prove the clock of each individual kernel. No clock fault is shown by these receipts.

The adjustment is the median before+after **null-reader CTA graph**. It includes launch and minimal CTA/shuffle/barrier/store work, and is **not an empty graph** or a proof of removing fixed replay cost alone. Gross samples are the CUDA-event interval of one graph replay; the L2 flush runs before the start event. Informational empty-graph values are not used here.

| block | null before us | null after us | subtraction us | mid median range us |
| --- | --- | --- | --- | --- |
| B1 | 3.103999887 | 3.103999887 | 3.103999887 | 3.103999887..3.103999887 |
| B2 | 3.103999887 | 3.103999887 | 3.103999887 | 3.087999998..3.103999887 |

The sealed >10% **AND** >1 us baseline-drift check passes. Baseline stability is not sufficient to pass the independent A/A test.

## Actual XP1 failure and bounded conclusion

MEASURED, recomputed directly from the raw paired samples with the pinned median/bootstrap code:

| block / size / U | adjusted twin/control median [95% CI] | gross twin/control median [95% CI] | adjusted deviation | paired gross delta (us) |
| --- | --- | --- | --- | --- |
| B1 / unpool_slice_bf16 / U2 | 1.020947583 [1.000000000, 1.033333425] | 1.010390245 [1.000000000, 1.016042825] | 2.094758% | 0.064000 |
| B1 / o_bf16 / U2 | 1.016849394 [1.006600782, 1.027210894] | 1.010188149 [1.004024192, 1.016393448] | 1.684939% | 0.080000 |

These adjusted A/A medians exceed the **1.5%** preregistered limit on the unrounded values. The rule is a median bound, not “reject only if the CI excludes one.” The two failures invalidate the entire attempt even though they occur outside H1. Dropping those sizes/U2 after seeing the data would change the sealed rule. The smaller gross deviations do not waive an adjusted A/A rule. `net_ratio` is the median of paired adjusted ratios, not a ratio of independently computed medians.

The failing controls have byte-equal normalized SASS bodies and the same launch metadata; gross paired differences are in the table. Subtracting a common positive baseline magnifies a fixed time difference on small net intervals. That mathematical sensitivity is established; these receipts do **not** identify whether the underlying difference came from host/launch jitter, event granularity, drift, scheduling or another cause. No pipe/stall/thermal explanation is measured. The full A/A table, including gross/adjusted CIs, is [aa_cells.csv](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/aa_cells.csv). Other A/A cells pass the median bound; no extra failure was hidden by rounding.

The nominal **4.8 TB/s** floor check has no violation. This is a logical-byte alarm, not measured DRAM traffic or proof of HBM saturation:

| size | logical bytes | nominal floor us | minimum adjusted arm median B1 / B2 us | floor violations |
| --- | --- | --- | --- | --- |
| unpool_slice_bf16 | 8388608 | 1.747626667 | 2.928000176 / 2.880000044 | 0 |
| o_bf16 | 16777216 | 3.495253333 | 4.768000450 / 4.672000185 | 0 |
| qkv_12bit | 28311552 | 5.898240000 | 7.375999819 / 7.247999776 | 0 |
| qkv_bf16 | 37748736 | 7.864320000 | 9.567999747 / 9.536000434 | 0 |
| pooler_12bit | 50331648 | 10.485760000 | 12.096000370 / 12.096000370 | 0 |
| pooler_bf16 | 67108864 | 13.981013333 | 15.871999320 / 15.744000208 | 0 |

**All clean samples and their derived ratios remain UNBLESSED datapoints.** The recorded and independently recomputed verdict are exactly `INVALID`, with the same reasons and saved cell inventory. [unblessed_h1_datapoints.csv](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/unblessed_h1_datapoints.csv) retains gross and null-CTA-adjusted medians/CIs for inspectability and deliberately carries no H1 classification. No HIDDEN/EXPOSED decision, knee, falsification of real KPERM3/WGS, expert speedup or adoption decision follows. The direction remains unqualified rather than closed by a failed diagnostic. No rerun or revised release is proposed by this report.

## Separate profile evidence and actual stream lanes

MEASURED raw [trace CSV](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/nsys_cuda_gpu_trace.csv) and a read-only CPU recheck pass the exact predeclared sequence: **1152 operations / 384 groups**, each `memset → float sum reduction → scheduled reader`, with device/context/stream equality, positive finite durations, chronological nonoverlap, exact reduction/reader XYZ dimensions, full scheduled-arm equality and no filtered/missing/extra work. The source-derived reduction launch contract was accepted by this actual trace. Both controls, twins and both integer mixes at both H1 U settings are present across the full H1 shape schedule. Profile A/A maximum deviation is **1.066930598%**, within its separate **5%** bound; full values are in [profile_aa.csv](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/profile_aa.csv). Passing this separate pass cannot rescue clean A/A.

The package already produced these artifacts before the final timing invalidation; no profiler was rerun:

- [profile_ops.csv — every operation and both adjacent gaps](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/profile_ops.csv)
- [profile_report.md — package per-size/arm operation medians](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/profile_report.md)
- [profile_lanes.svg — actual measured stream lane](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/profile_lanes.svg)
- [profile_ops_audited.csv — independently checked raw operation/gap numbers and reader floor](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/profile_ops_audited.csv)

The lane artifact uses actual stream **7**, time-scaled measured boxes, and measured blank gaps for the representative replay chosen by the package. It depicts a single representative group, not the entire experiment. The trace has no cross-stream wait to draw. Every lowest-level operation, including semaphore initialization and flush reduction, is retained in the CSV; no separate hardware-queue identity is exposed by this trace. Gap lengths are MEASURED; their causes are **unmeasured**. Same-stream ordering explains why the next operation cannot precede its predecessor, but does not identify the source of idle gaps. The audited table assigns the reader's logical-byte/4.8-TB/s floor only to the reader; no invented compute/memory floor is assigned to the semaphore or reduction. Profile durations and clean CUDA-event intervals are separate measurements, not an additive decomposition. These trace artifacts are descriptive evidence within an overall INVALID attempt.

![Package-produced measured stream lane](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/xp1_v3_20261031_attempt1/profile_lanes.svg)

## C1 final exactness receipts

MEASURED [run.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/kperm3_imad_c1_20261031_attempt1/run.log) and [final exact.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/kperm3_imad_c1_20261031_attempt1/receipts/exact.log): **`KPERM3_C1 VERDICT SMOKE_PASS`**, device **NVIDIA H200**, **sm_90**, **132 SMs**. The same-file separate-process warm exactness and final exactness commands both use mode 0, and both pass the host comparison, all expected variants and every positive no-repack mutation control. No benchmark/counter data is present. The final binary SHA256 **`3fe1b87de36ad355e2ad730a111bb51a31ee335a618e4725cce5131ae92509f5`** agrees with `t90.sha256` and the runtime `[path]` line.

The actual build is nvcc **13.0.88**, C++20, `-O3`, sm_90a, with saved compiler/tool paths+hashes, compiler log, full SASS and resource output. Each scoped materialization symbol uses **32 registers/thread**, with zero recorded stack/shared/local bytes in [resources.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/kperm3_imad_c1_20261031_attempt1/receipts/resources.log); these static resource facts are not timing or achieved occupancy. No separately printed NaN/Inf census exists; zero bit mismatches are the recorded comparator result and are not reported as an independent finite-output scan.

Final exactness counts copied by script from the actual raw log:

| exactness symbol | mismatching regs | regs compared | no-repack mutation mismatching regs |
| --- | --- | --- | --- |
| k_cur_kp3 vs host | 0 | 4194304 | not this comparison |
| k_opt_l6 | 0 | 4194304 | 524935 |
| k_opt_l5w | 0 | 4194304 | 524935 |
| k_opt_l5p | 0 | 4194304 | 524935 |
| k_opt_l6s | 0 | 4194304 | 524935 |
| k_opt_l5wf | 0 | 4194304 | 524935 |
| k_opt_l6f | 0 | 4194304 | 524935 |
| k_opt_l5pf | 0 | 4194304 | 524935 |

Final log: **1,049,116 raw BF16 subnormal halves checked**. The warm process independently prints the same count and the same positive mutation counts, without supplying any timing result. **Accepted scale-pair count/list is not emitted in the raw log.** It is therefore not asserted here as measured device coverage; source enumeration is not a substitute for a logged pair census. The subnormal count is of tested raw decoder operands, not unique logical cases or an exhaustive floating-point domain.

This is a **sampled decoder-differential SMOKE_PASS**, not an independent exhaustive logical-decoder gate. As the scoped review records, the host oracle reuses GPU-probed scale words and base-style bit operations; alternatives compare against that GPU base. No assertion of full pair×code×slot coverage, all-domain subnormal behavior, signed-zero exhaustiveness, real W13/W2 packer integration, MoE correctness, KPERM3 performance or serving eligibility follows. Option A, mode 1, counters and adoption remain held. No timings from a synthetic loop, real expert or whole MoE are inferred.

## Reproduction and report seal

All numerical tables above are assembled from raw receipts by [analyze_receipts.py](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/analyze_receipts.py) and [make_report.py](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/make_report.py). The CPU check uses the existing repository virtual environment (the system Python lacks numpy), disables bytecode output and sets UTC to match the remote timestamp/epoch receipts. It calls the analyzer/trace parser's pure read-only APIs; it does not run their output-writing CLI against the raw tree. Reproduction from repository root:

```bash
TZ=UTC .venv/bin/python -B dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/analyze_receipts.py
python3 -B dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/make_report.py
```

The [full audit JSON](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/audit.json) retains input SHA256s, exact replayed verdict, process/schema/seal checks, finite counts, full numerical/clock/A/A values and C1 counts. Own artifacts are sealed in sibling [SHA256SUMS](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/h200_explore_2026-10-31/_scratch/batch0769_0770_results_sol/SHA256SUMS) (report included). No missing input remains. Final state: **XP1 INVALID; C1 sampled SMOKE_PASS; performance/adoption held; VM STOPPED confirmed by root.**
