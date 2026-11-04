# R-S / Sol — round-4 box delta review

Written **2026-11-03 05:06:54 UTC**, after `date -u`. All source paths below are relative to `serving/m0_20261103/` unless stated otherwise.

**Box-batch verdict: OK TO RUN. Blockers: none.** B-R3-1 and B-R3-2 are closed for the reviewed single-H200 batch. This is permission from a source/CPU review to run the qualification experiment under the operator's existing gates; it is not a measured H200 PASS, serving admission, or authority to start a VM.

**Evidence labels:** MEASURED(source/CPU) means independently inspected source or executed CPU controls. MEASURED(retained) means a supplied, hash-authenticated receipt, not hardware execution by this reviewer. Configured counts/caps are source measurements; unexecuted hardware behavior remains UNKNOWN. Builder runtime estimates remain CLAIMED.

The 8-GPU helper is excluded. No OKC, Git, Docker operation, compiler, GPU execution, box/VM action, install, network request or child agent was used. Only this report was written in the repository. Reviewer scripts and receipts are in `/tmp/rs_m0_r4_cb2hbD/`; CPU commands used `.venv/bin/python -I -B`, CUDA hidden, and inert CUDA stand-ins where needed. No sm_90a code was executed.

## Blocker closures

### B-R3-1 — CLOSED: empty/incomplete numerical inventories cannot PASS the shipped producer/verdict path

**MEASURED(source):**

- `box/m0_box.py:685-705` defines the generated names, classes and input makers together in `case_specs()`. `:708-724` derives the expected inventory from that list and `numerics_plan()`, including the large-prefill special case. `:800-812` specifies the configurations, weight kinds and EP offsets. `:818-819,826-857` records that inventory and measures the same run/case names.
- `:883-915` rejects an absent expected inventory, missing/extra/duplicated M0b observations, wrong classes, missing stock comparators for board/early/late, stock labels on oracle-only layouts, and an unlabelled tiny stock-defect case. The full-plan count is pinned at **MEASURED(source) 453** (`:77,891-892`). `:918-920,963` includes inventory failures in the numerical verdict before returning PASS.
- The oracle and stock error gates remain at `:933-962`; the accepted tiny-case oracle-only policy is preserved.

**MEASURED(CPU):** the independently enumerated full inventory has **453 unique keys**: default board **289**, swapped board **72**, early **24**, late default/swapped **24 each**, plain/LUT **10 each**. Symbolic CPU inputs reproduce the frozen round-3 route names, classes and input values across **23 declared runs**, covering both full and quick plans. This checks the refactor without invoking any native kernel.

The supplied **eight inventory negatives** all PASS incorrectly on frozen round 3 and all FAIL on current code: empty M0b cases, M0-only cases, missing case, duplicate case, lost stock comparator, lost tiny-defect label, absent expected inventory, and shortened full plan. Additional reviewer controls reject an incorrect isolation class, EP offset and Arm A configuration. A deliberately malformed oracle-only observation relabelled as stock without stock metrics raises a `KeyError`; it fails closed rather than yielding PASS. See `fixtures_r4.log:46-55`, `fixtures_on_r3.log:3-12`, and `delta_cpu.log:1-6` in the scratch directory.

**Fix required:** none for this batch. The validator consumes the producer's recorded expected inventory; it is not an independent authenticator of arbitrarily edited result files.

### B-R3-2 — CLOSED: synchronized-only and queued mixed failures retain their inputs and observations

**MEASURED(source):** `box/m0_box.py:1096-1113` compares both synchronized observations, then saves `first`, `second`, `x`, `ids`, `tw`, slot, layer, T, mode and input index before releasing the observations. Queued witnesses carry `queued`, `synced` and the same input/identity fields at `:1139-1143`. `save_witness()` writes detached CPU tensors next to the stage JSON (`:556-562`). Both paths preserve the existing witness cap (`:88`).

**MEASURED(CPU):** the supplied synced-only NaN fixture now leaves a readable witness containing the actual failing observation; frozen round 3 leaves no witness. Independent inert-CUDA executions also cover finite synchronized disagreement and queued-only NaNs. Every saved witness was loaded and checked for both observations, all three input tensors, and the required metadata. Synced-only faults FAIL with **zero queued failures**; the queued-only fixture FAILs with **12 queued failures** and saves **4 capped witnesses**. These are injected CPU controls, not observed GPU races (`delta_cpu.log:27-30`).

**Fix required:** none.

## Extras and qualification propagation

**MEASURED(source/CPU):** no new false-PASS path was found in these changes.

- **Stage-specific verdicts:** launcher `box/run_m0_qual.sh:186-204` accepts PASS only for correctness stages and REPORT only for timing/nsys, with rc zero. Summary `box/m0_box.py:1653,1687-1700` enforces the same classes and rejects an empty nsys report. Reviewer executions of the actual extracted shell functions tested both verdicts on every qualification stage. Independent summary controls rejected the wrong class for every stage and an empty report (`launcher_cpu.log:1-14`, `delta_cpu.log:7-14`).
- **Report-only scan:** launcher `box/run_m0_qual.sh:251-258` runs it after the chain only with `--real-ckpt`, records its exit without setting `STATUS` or `GATE`, then runs the ordinary summary. It is absent from the qualification inventory (`box/m0_box.py:1648-1650`). Summary computes qualification before appending the optional report fields (`:1768-1787,1802-1816`). Executing the actual shell scan/summary tail with inert scan CRASH/timeout results leaves a clean chain at PASS/exit zero and a failed numerical chain at FAIL/exit nonzero. Missing, absent, present, CRASH and FAIL scan receipts cannot promote a failing chain (`launcher_cpu.log:15-21`, `delta_cpu.log:15-24`).
- **Scan file effects:** checkpoint/config/shards are opened for reading (`box/m0_box.py:1587-1607,1633-1634`); the launcher mounts the checkpoint read-only (`box/run_m0_qual.sh:130-135`). The scan adds no file writer outside its stage/result outputs. The common main writes its JSON into the fresh supplied `--out`, atomically (`box/m0_box.py:117-120,1851-1865`); launcher log/exit/command records stay within this batch's results. Existing task-owned `/tmp` tree/cache paths remain the common container infrastructure. This is source evidence, not an OS sandbox claim: the common launcher still mounts the repository writable. Without `--real-ckpt` the launcher skips the scan; direct invocation without an index returns REPORT/`present=False`, independently checked with the environment probe stubbed (`:1586-1593`).
- **Stock A/A vector:** `box/m0_box.py:739-742,785-788` retains `experts_stock_aa` in the raw vectors while keeping JSON fields scalar. An independent CPU isolation case verified the expert vector and its propagation through `measure()` (`stock_vector_cpu.log:1`).
- **Floor documentation:** comments at `box/m0_box.py:66-69` and `box/README.md:189-198` now distinguish the calculated basis from the stricter accepted batch floor. The threshold constants are unchanged by the diff.

## Executed controls and retained receipts

**MEASURED(CPU):** reran the supplied `tests/box_fixtures_cpu.py` box functions through `run_box_fixtures.py` in the scratch directory. The wrapper uses `runpy`, preserves the actual fixture functions/assertions and the file's `main()`, and skips only the four 8-GPU fixture entry points, as required by this review's scope. It does not edit the test file. Thus these are scoped counts, not claims that the entire combined box/helper suite was rerun:

```text
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -I -B /tmp/rs_m0_r4_cb2hbD/run_box_fixtures.py
  exit 0; BOX_FIXTURES current: 45/45 OK

CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -I -B /tmp/rs_m0_r4_cb2hbD/run_box_fixtures.py --r3
  exit 1; BOX_FIXTURES r3 (expect BAD): 3/12 OK
```

The latter's **9 BAD assertions** are exactly the eight inventory regressions plus the lost-witness regression. The positive full/quick inventories and correct failure verdict remain green on round 3. Additional reviewer receipts: `delta_cpu.py/.log`, `launcher_cpu.py/.log`, and `stock_vector_cpu.py/.log`. The first delta probe stopped on the intentionally malformed stock record's `KeyError`; that attempt is preserved as `delta_cpu_attempt1.log`. The corrected reviewer harness recognizes the fail-closed exception and completes. This was no hardware retry.

**MEASURED(retained):** authenticated `box/local_preflight_r4.log` records scan REPORT on the fake checkpoint (`:259-274`), a passing local chain (`:297-299`), the fake scan's structural check (`:319`), and injected numerical failure/LOCAL_PREFLIGHT OK (`:375-384`). I did not rerun this GPU/container preflight. Its fake-weight/random-row measurements do not establish real activation ranges.

## Delta, integrity and box safety

**MEASURED(source/CPU):** used `diff -r -q` against `reviewed_r3/` plus full per-file diffs. Box implementation changes are the announced driver, launcher and local preflight changes. Also observed: the root README's round-4 summary, regenerated `tests/out/box_fixtures_cpu_on_r2.log` (mode header, timestamps and temporary paths), the announced receipts/manifests, and the excluded helper changes. No unexpected box implementation or candidate change was found. Both candidate trees, the generator, tail and preflight sources match the frozen tree apart from excluded existing bytecode directories. Python AST and shell syntax checks passed. No helper behavior is certified here.

Current and frozen manifests and box pins matched before and after the review; the start/end integrity logs are identical:

| Artifact | MEASURED MD5 / count |
|---|---|
| `MD5SUMS_ALL` | `529de9970c8a87d99c6f6c1d7578cb3e`; 106 entries, no mismatch |
| `reviewed_r3/MD5SUMS_R3` | `c05f6d76fdc32f53da33b1fd2a9c280c`; 98 entries, no mismatch |
| `box/PINS.md5` | `2666cf00cf418bb553ab91ffd7112d5e`; 15 entries, no mismatch |
| `box/m0_box.py` | `f246da3c6f391116c32e56a21ce28506` |
| `box/run_m0_qual.sh` | `4d8cda24a63f1b5ab7d2db5f9e74bf67` |
| `box/local_preflight.sh` | `61c6ea359479f461c9916d6c8e0edf90` |
| `box/README.md` | `29fc3b668f1d09004114999c309b59f6` |
| `tests/box_fixtures_cpu.py` | `b3f63eb07fc486c99d2389bf9b238aed` |
| M0b module / patch | `7af36a5da90cd6a4e7c3a1116cf182cd` / `6688354c97e3bca2e1c7dcb0437f6799`; unchanged |

**MEASURED(source):** writable host results and container write/build probes remain (`box/run_m0_qual.sh:65-81,143-160`); results/tree/cache are fresh `mktemp` allocations (`:83-88`); reused stage outputs are refused (`box/m0_box.py:1851-1852`). Every stage command retains its timeout plus kill grace (`box/run_m0_qual.sh:132-140,223-255`). Image-presence preflight and `--pull=never` remain (`:55,134`); no VM control, credential access, installation or explicit network-fetch operation was introduced. The local fake-checkpoint generator is CPU-only in a no-pull container and writes its own temporary checkpoint (`box/local_preflight.sh:19-33,85`). These scripts were inspected, not launched.

## Residual risks — five

1. **Native H200 qualification remains UNKNOWN.** CPU fixtures, source closure and the retained local stub preflight do not establish native correctness, replay-race safety, timing, startup memory, or serving acceptance. The operator must retain all actual run outcomes without silently retrying failures.
2. **Numerics remain synthetic.** Real-weight execution, intermediate gate/up/down comparisons, TP8/EP8 collectives and full-depth token agreement remain outside this box evidence. The accepted tiny-case policy is unchanged.
3. **Mixed-soak agreement is self-comparison.** The second layer has different weights, but its mixed observations are compared to its own synced outputs, not an independent second-layer oracle. Consistently wrong outputs can agree.
4. **Realscan is diagnostic only.** Random normalized rows and recognized checkpoint layouts do not measure actual serving activations or prove the tiny regime impossible. A valid CRASH or missing scan receipt leaves qualification unchanged by design; malformed externally damaged JSON is not tolerated by the summary parser (`box/m0_box.py:1804`).
5. **Caps are not a whole-batch deadline.** MEASURED(source/calculated): qualification stage caps sum to 8,640 s (144 min); optional scan adds 900 s (15 min), probe 600 s and summary 300 s, before starts, lock waits and termination grace. The CLAIMED completion estimate is not a measured guarantee of the operator's three-GPU-hour budget. No VM-stop action is supplied by these scripts.
