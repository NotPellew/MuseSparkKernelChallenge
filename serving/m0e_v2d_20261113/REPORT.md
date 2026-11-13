# M0e v2d (the allocator fix; host-side only) on SGLang 297e54fd: report

Written 2026-11-13 (`date -u` 00:25 UTC at the start, 01:12 UTC at the end) by the implementation sub-agent (Opus 5.5) for T3, under
Yannic's approval of the memory fix after the research round. Revised 01:50-02:35 UTC for Sol's B1 (section 1b); the
patch bytes did not change.
- **Inputs:** `dev/research/memory_gap_v2c_20261113/RESEARCH.md` and `DECISION_fable.md` (Fable 5.2), implemented as
  that decision's builder spec (section 5), tests (section 6) and confirm step (section 2).
- **Base:** v2c, `75f5bab8` (`../m0e_v2c_20261111/`, not edited).
- **Sessions:** builds and the confirm step in dev-job session `20261113T002909-m0e-v2d-memory-fix-9c7e7b9e1fce`
  (`<J0>`); the first stage 1 run (16 suites) in `20261113T005350-m0e-v2d-stage1-final-28e4f9745fd5` (`<J>`); the
  companion port and its probes in `20261113T013946-m0e-v2d-companion-c1d00c055101`; the final stage 1 run (18 suites)
  in `20261113T021042-m0e-v2d-stage1-companion-8924ce7f5fde` (`<J2>`).
- **Limits:** no VM, no okc command, no git write. Built with umask 022.
- **Labels:** MEASURED = run or read here, with a file or log named. CLAIMED = inferred, with the basis given. `P:n` =
  line n of this directory's `patch.diff`; `C:n` = line n of v2c's.

## 0. The confirm step first: H1 reproduced (MEASURED; `evidence/m4_confirm/`)

**What ran.**
- **The replay:** `tests/replay_alloc_gpu.py` on the local RTX 5070 Ti, through `dev/gpurun`, which holds the GPU
  lock; torch 2.14.1+cu130, `PYTORCH_CUDA_ALLOC_CONF` unset.
- **The layers:** 4 at the real shapes, with checkpoint tensors created up front as after `load_weights`.
- **Real code:** the tree's own hook (`_process_weights_for_marlin`), admission, packing (`build_banks`, `verify_banks`
  twice), `runner.run` with its real buffers and `shared_state`, the self-test and the mixed check with their FP64
  references.
- **Stubbed:** the kernel. A stand-in extension writes the self-test's own reference for the rows it is given, found by
  address through a weakref, so no tensor lives longer. Also stubbed, as the decision lists: `check_layer`,
  `build.load_kernel`, `_check_norm_semantics`, and the hook's device facts (the GPU is sm_120).
- **Reading:** after the last layer, `empty_cache`, then the allocator stats and the snapshot's partly used segments.

| tree | cuBLAS workspace pre-created | reserved − allocated | allocated delta | free-memory drop (what SGLang counts) | hook s/layer, layers 1-3 |
|---|---|---|---|---|---|
| v2c (75f5bab8) | no | **828.9 MiB** | 93.1 MiB | 932 MiB | 1.37 |
| v2c | yes (x4 runs) | **796.9 MiB** (predicted 795; accept 700-850) | 61.1 MiB | 858 MiB | 1.369 mean of 9 |
| v2d (this patch) | no | **3.9 MiB** | 94.1 MiB | 108 MiB | 1.36 |
| v2d | yes (x4 runs) | **3.9 MiB** (spec: under 64 MiB) | 62.1 MiB | 66 MiB | 1.372 mean of 9 |
| tensor arithmetic | | | 4 × (−24 MiB) + 157 MiB = 61.06 MiB | | |

**What the snapshot shows on v2c** (`replay_v2c*.json`, `partly_used_segments`):
- three 512 MiB segments, each holding only a 280 MiB down bank (3 × 232 MiB, H1);
- one 256 MiB segment holding the 157 MiB scratch (99 MiB, H2);
- without the pre-created workspace, also a 64 MiB segment holding 32 MiB. That is cuBLAS's workspace, which the first
  FP64 matmul creates inside a freed 64 MiB temporary. It is the process's allocation, not the patch's.

So the stop rule (under 500 MiB) does not apply: **H1 is right.** On v2d only the scratch's fp32 segment keeps a split
rest (70 MiB holding 68 MiB, 1.98 MiB); 3.9 MiB is left in total.

**Notes.**
- **Allocated delta.** v2d's is 1.03 MiB above the tensor arithmetic. This is allocator rounding: the 89 MiB bf16
  scratch now gets a fresh segment, rounded to 90 MiB, and a rest of 1 MiB is not split off. M4 therefore allows one
  2 MiB rounding unit.
- **Pre-created workspace.** M4's pass runs pre-create the cuBLAS workspace with one FP64 matmul, so they measure the
  patch only.
- **Script version.** The confirm-step JSONs were written before I added `--prewarm-blas` and that tolerance; the
  measurement code is the same. The stage 1 suites `m4_replay_v2d` / `m4_replay_v2c` re-ran it with the final script.
- **Load time** is unchanged within noise: 1.372 against 1.369 s per layer, 9 layers each. One early v2d run read
  1.7 s; the three repeats did not reproduce it.

## 1. v2d

| | v2c | **v2d (this `patch.diff`)** |
|---|---|---|
| md5 | `75f5bab8c5508f7b3e2645d2ce5fa42a` | **`11cb23e8d49abd6c166fbf2f553a08b0`** |
| sha256 | `80aed9bc…` | `2aa7501347fb9b481c118b9fb6e3ff6bea5d8b6f571b4d17914a00a482ab23ba` |
| size | 155,628 B | **157,274 B** (38.4 % of 409,600) |
| added lines / longest | 2,889 / 367 | 2,915 / 367 |
| files changed against v2c | | 3: `packing.py`, `admission.py`, the hook `muse_spark_nvfp4_moe.py` |
| CUDA sha256 / tag / C++ sha256 | `b3a158ce…` / `738f2613` / `a768b442…` | **identical** (section 3) |

Built by `tools/v2d_edits.py` on a v2c tree: 3 exact single-occurrence replacements. It checks `verify_banks` and 11
other files byte-unchanged. Then `tools/make_patch.sh`.

**The three edits (DECISION_fable.md section 5):**
1. **`packing.py` (P:2122-2163; was C:2116-2143).**
   - The new `_expert_bytes` (P:2122-2127) gives an expert's bank bytes from its codes tensor and `sc6`, with the
     decision's formula.
   - `build_banks` (P:2145-2163) allocates `wa` and `wb` with `torch.empty` as its first two allocations (P:2154-2159),
     before `_gate_up_rows` and before any `_wgs_copy`.
   - `_fill_bank(bank, pack, on_expert)` (P:2130-2143) fills the given bank. It keeps `assert part.numel() == per` for
     every expert, expert 0 included, and calls `on_expert` before experts 1..31 only.
   - `verify_banks` is byte-identical.
2. **`admission.py` `_prepare` (P:183-188; between C:182 and C:183).** The decision's comment, then
   `torch.cuda.empty_cache()`, then `runner.shared_state(layer.gate_up_proj.device)`, then `build_banks`. The scale
   checks and the kernel build stay before it, because `sc6` sets the bank size.
3. **The hook `_process_weights_for_marlin` (P:2967-2973; was C:2943-2947).**
   - On the fast path, one `torch.cuda.empty_cache()` after the six checkpoint tensors are deleted, then `return None`.
   - On a rejected layer, the same call before the stock repack.
   - It is not called when `_fast_moe_may_run()` is false.

**Unchanged:** `csrc/`, `build.py`, `runner.py`, `selftest.py`, `verify_banks`, `environ.py`, `__init__.py` and
`muse_spark_fp4_moe.py`. The comments give the allocator reason and do not mention the challenge.

**Bank bytes equal v2c's (MEASURED, fixture M1b).** Both formats use B5's seeded full 32-expert layers. v2c's own
`packing.py` comes from its md5-pinned patch. `torch.equal` holds for both banks, and the md5s of all four banks are
recorded in `fixtures_cpu.json`. The proof's item 12 shows every other statement of `packing.py` AST-identical to
79ee7d9d's.

## 1b. Sol's B1: the CPU companion, fixed in the test (no patch change; MEASURED)

**The failure** (`REVIEW_sol.md` B1). ev4's CPU companion (`serving/m0e_20261112_ev4/companion/`, 72 cases) passed on v2c.
On v2d, `_prepare` calls `runner.shared_state(device)` before `build_banks` (P:188). ev4's `test_admission.py` stubs the
device work (`build_banks`, the self-test, the mixed check, `synchronize`) but not `shared_state`. Its fake layer holds
CPU tensors, so the real `shared_state` reaches `torch.cuda.current_device()` (P:2357) and raises. Admission keeps stock
Marlin, `prepare_layer` returns None, and `assert fast is not None` fails (`test_admission.py:124`, Sol's case).

**Why no patch change is needed.** The patch does what the decision asks: the scratch comes first, on a real device. The
test predates that order. On a GPU the real `shared_state` runs (M4 exercises it). The three other companion files
that reach the scratch already stub it the same way (`test_runner_dispatch.py:32`, `test_selftest_launches.py:46`,
`test_muse_spark_nvfp4_moe_fast_moe.py:170`).

**The fix** (`tests/companion/test/`): a copy of ev4's `companion/test/`, ev4 not edited. One file differs:
`test_admission.py`'s `_stubs` gains one entry, after the `synchronize` stub:
```python
        # The shared device scratch, now allocated before the banks (the same stub as the other companion tests use)
        (adm.runner, "shared_state", lambda dev: {"scratch": [], "grid": 132}),
```
No assertion, no other test and no other file changed (`diff -r`: one file, two added lines).

**The runner** `tools/companion_cpu.sh` runs it as ev4 ran it (`box/run_ev1.sh:310-317, 383, 394`; the seven files of
`companion_args.sh`):
- in the judge image by digest (`lmsysorg/sglang@sha256:f832b5c3…`), `--network none`, CUDA hidden;
- PYTHONPATH = the tree's `python/`, on a read-only copy of that and the companion's `test/`;
- it judges pytest's JUnit XML. `pass` needs exit 0 and 72 of 72 passed. A list of names needs exactly those to fail
  as assertion failures, all others to pass, and at least that many "stock Marlin (RuntimeError: Found no NVIDIA
  driver | No CUDA GPUs are available)" lines in the log.

**Results** (`evidence/stage1_r2/`):

| tree | companion | result |
|---|---|---|
| v2d | ported (one stub added) | **72 passed of 72**, rc 0 (`suites/companion_cpu/`) |
| v2c | ev4's, unchanged | **72 passed of 72**, rc 0 (`suites/companion_cpu_v2c/`) |
| v2d | ev4's, unchanged (N12) | **66 passed, 6 failed** as predicted, rc 1; 7 cause lines "Found no NVIDIA driver" (`negative/N12_companion/`) |

N12's six failures are the six `test_admission.py` cases whose stubbed admission reaches the scratch call:
- `test_success_owns_banks_as_non_persistent_buffers` (Sol's, line 124);
- `test_numeric_rejection_keeps_stock_for_that_layer_only`;
- `test_bank_damage_after_the_kernel_ran_fails_loudly[False]` and `[True]`;
- `test_cuda_error_during_preparation_fails_loudly`;
- `test_mixed_check_runs_once_per_build_and_a_failure_sticks`.

Sol saw "No CUDA GPUs are available" in a host venv; the judge image prints "Found no NVIDIA driver". The runner
accepts both.

**The GPU companion** (141 cases) is not rerun; it needs an H200. It passed on ev4 for v2c
(`h200/results/m0e_20261112T123739Z/raw_results/COMPANION.md`). v2d's device code is identical (section 3) and its
banks are bit-equal (M1b). CLAIMED: the GPU result carries over, as Sol's N5 also says. `PR_DESCRIPTION.md` says this.

## 2. Stage 1 on `11cb23e8` (all MEASURED)

**Final run:** `tools/run_tests_v2d.sh` from a private copy, 02:10:42-02:18:07 UTC in `<J2>`.
- The copy step verifies the packet's MD5SUMS and ev4's companion against `MD5SUMS_ev1`. After the run, every
  packet input (28 files: everything except REPORT, PR_DESCRIPTION, REVIEW_*, MD5SUMS and evidence/) is byte-identical
  to the private copy's (MEASURED, `cmp`, 0 differences).
- Fresh depth-1 fetch of 297e54fd. `.venv-judge` with CUDA hidden, except:
  - the two M4 suites run on the GPU through `dev/gpurun`;
  - the two companion suites run in docker with the judge image.
- Result: `STAGE1_SUITES PASS (18 of 18)` (`evidence/stage1_r2/suites/`).
- The first run (16 suites, 00:53-01:12 UTC) stays in `evidence/stage1/`.

| item | result | evidence (`evidence/stage1_r2/suites/`) |
|---|---|---|
| private copy | COPY_OK | `copy.log` |
| patch md5, size | `11cb23e8d49abd6c166fbf2f553a08b0 157274` | `patch_md5.log` |
| `check_patch.py --selftest` | PASS, 32 checks ok | `check_patch_selftest.log` |
| `check_patch.py` | CLEAN; +2,915 lines, 14 files, longest 367 / 400 | `check_patch.log` |
| make_tree, v2d, 79ee7d9d and v2c | strict apply on full 297e54fd archives, 14/14 md5s each | `make_tree*.log` |
| `fixtures_cpu.py` | **117/117** (M1a, M1b × 2, M2, M3 new; every v2c fixture kept) | `fixtures_cpu.log`, `.json` |
| dry run, schema | DRYRUN OK (10/10 defects, mixed and selftest controls true); 8/8 | `dryrun_probe_cpu.log`, `schema_vs_dryrun.log` |
| compiled input against 79ee7d9d (= v2c's) | IDENTICAL; it reproduces `evidence/compiled_input_rebase_vs_v2d.json` | `compiled_input.log` |
| device proof | **IDENTICAL, 18/18** | `device_code_proof.json` |
| lint | PASS (codespell: only the three known `ue` in compiled CUDA) | `lint/` |
| M4 on v2d | PASS: reserved − allocated **3.9 MiB**, allocated delta 62.09 MiB (arithmetic 61.06) | `m4_replay_v2d.*` |
| M4 on v2c (positive control) | PASS: **796.9 MiB** stranded | `m4_replay_v2c.*` |
| CPU companion on v2d (ported) | **72 passed of 72**, rc 0 (section 1b) | `companion_cpu/` |
| CPU companion on v2c (ev4's, unchanged) | **72 passed of 72**, rc 0 | `companion_cpu_v2c/` |

**Bank md5s from M1b** (v2d = v2c for each):
- SC6: `4912de29…` / `681835be…`;
- without SC6: `440e65df…` / `44dae2c9…`.

**Negative controls:** `NEGATIVE_CONTROLS ALL CAUGHT (23 of 23 run; 23 in this script)` (`evidence/stage1_r2/negative/`,
02:18-02:28 UTC). The v2c set, plus N9, N10, N11, N12 and MD1-MD3. N3 was caught inside the script, unlike Sol's
independent run, which had to reconcile it separately (`REVIEW_sol.md`).

The free-memory drop in the M4 JSONs is device-wide, so other processes on this shared GPU move it: v2d read 43.6 MiB
in the first run and 66.0 MiB in the final one; v2c read 858 MiB. Reserved and allocated are per process and the same
in both runs (3.88 MiB, 62.09 MiB).

**The decision's tests.** Each fails on v2c's tree and passes on v2d's:

| id | what | v2c | v2d |
|---|---|---|---|
| M1a | the first two events of `build_banks` are the two bank allocations at the pinned sizes, both formats; `_fill_bank` asserts every expert's size, expert 0 included, and calls `on_expert` 31 times | FAIL (its first event is a packing call) | PASS |
| M1b | the bank bytes equal v2c's packer's (full run) | (same packer) | PASS |
| M2 | admission runs `load, empty_cache, scratch, banks, verify`, with `empty_cache` once | FAIL (no `empty_cache`) | PASS |
| M3 | the hook calls `empty_cache` once after a fast layer's six checkpoint tensors are gone, once on a rejected layer before the stock repack, and never with the switch off, without SM90, without CUDA or on ROCm | FAIL (never called) | PASS |
| M4 | the GPU replay: reserved − allocated under 64 MiB and the allocated delta equal to the tensor arithmetic within 2 MiB | FAIL (796.9 MiB; N10) | PASS |

**Negative controls:**
- the decision's three:
  - MD1, without the leading call: M2 fails;
  - MD2, without the trailing call: M3 fails;
  - MD3, v2c's pack-before-allocate `packing.py`: M1a fails;
- N9: the v2c tree fails M1a, M2 and M3;
- N10: v2d's M4 criterion fails on v2c's tree;
- N11: one string in `verify_banks` makes the proof report DIFFERENT, with the CUDA pins still true;
- N12: ev4's unstubbed companion on v2d fails exactly the six cases of section 1b, Sol's B1;
- every v2c control is kept.

**Harness edits** (`tests/README.md`):
- `load_hook`'s fake `torch.cuda` gains a no-op `empty_cache`;
- the fault rig records `empty_cache` and `shared_state`;
- the proof's item 9 no longer requires `packing.py` to be byte-identical, because v2d changes it by design. The new
  item 12 replaces that: AST identity of every other statement, with M1b for the bytes;
- the CPU companion's `test_admission.py` gains the `shared_state` stub (section 1b).

**Two defects in my own harness, found and fixed during the build:**
- the first run of the proof's item 12 keyed statements by index, so a false difference followed the inserted
  function; it now compares the ordered statements;
- the first M4 criterion allowed 1 MiB of allocator rounding, against the 1.03 MiB measured.

Neither was a patch defect. Sol's B1 was a third gap, in the companion fixture (section 1b).

**Proposed line for T3** (write it only after review):
```
STAGE 1 PASS md5=11cb23e8d49abd6c166fbf2f553a08b0 2026-11-13T02:18Z serving/m0e_v2d_20261113/evidence/stage1_r2/ (v2d = v2c + the allocator fix of DECISION_fable.md: banks and scratch allocated first on an emptied cache, empty_cache after the checkpoint tensors are freed and on a rejected layer; host-side only, base 297e54fd; confirm step: the local GPU replay of 4 real-shape layers strands 796.9 MiB on v2c (predicted 795) and 3.9 MiB on v2d; tools/run_tests_v2d.sh from a private copy, exit 0, 18 of 18: patch md5 + 157,274 B, check_patch --selftest PASS, CLEAN, make_tree on full 297e54fd archives (v2d, 79ee7d9d, v2c), fixtures_cpu 117/117 (M1a, M1b bank bytes = v2c's, M2, M3), dryrun_probe_cpu OK 10/10, schema 8/8, compiled input identical to 79ee7d9d/v2c, device proof IDENTICAL 18/18 (CUDA b3a158ce, tag 738f2613, C++ a768b442), lint PASS, M4 v2d 3.9 MiB (< 64), M4 v2c positive control 796.9 MiB, CPU companion in the judge image 72/72 on v2d (ev4's tests + one shared_state stub, Sol's B1) and 72/72 on v2c (ev4's unchanged); negative controls 23 of 23 caught, incl. MD1-MD3, v2c failing M1a/M2/M3/M4, N12 ev4's unstubbed companion failing the six scratch-reaching admission cases on v2d; GPU companion 141 cases not rerun, carried over from ev4 on identical device code)
```

## 3. Device proof

MEASURED (`evidence/stage1_r2/suites/device_code_proof.json`, `compiled_input.log`; the same in `evidence/stage1/`):
IDENTICAL, 18/18.
- **Compiled input:** the CUDA and C++ text, the `load_inline` dicts per family (names, flags, defines) and the g++
  `-E` token streams are equal to 79ee7d9d's, which equal v2c's.
  - CUDA sha256 `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`, tag `738f2613`;
  - C++ `a768b442d615d349c891cd42c19c26868a39a95d332d75b26eb742dd5ab5a740`.
- **Byte-identical files:** `build.py`, `runner.py` and the five csrc files.
- **packing.py (item 12):** only `_expert_bytes`, `_fill_bank` and `build_banks` differ. Its 29 other top-level
  statements, `verify_banks` included, are AST-identical. N11 shows this check fails on any other change.
- **Limit:** no SASS was recompiled, as before.

## 4. The v24 box job: v23 re-pinned to v2d, plus the memory part (not built)

**Re-pin** (v23 = `serving/m0e_20261111_v23/`, which pins v2c `75f5bab8`; MEASURED by grep):
- **The patch:** `patch.diff` gets v2d's bytes, and every `75f5bab8` literal becomes `11cb23e8d49abd6c166fbf2f553a08b0`.
  The sites are `PINS_m0e.md5:2`, `box/m0e_score.py:30` and `box/stage2b_score.py:59`, the seal tool, the literals in
  its tests, PREREG and SESSION_DIFF. v23's `tools/repin_v23.py` already lists them.
- **`manifest/tree_m0e.md5`** becomes this packet's `evidence/tree_v2d.md5`. Three lines differ from v2c's: the hook,
  admission, packing.
- **The stage 1 suite:** `serving/m0e_v2d_20261113/tools/run_tests_v2d.sh`, required to print
  `STAGE1_SUITES PASS (18 of 18)` (v23 called v2c's, 13 of 13). It runs on the sealing PC and needs:
  - a CUDA GPU through `dev/gpurun`, for the two M4 suites;
  - docker and the judge image by digest (`f832b5c3…`, 56 GB, now pulled on this PC), for the two companion suites.
    Without the image they print `COMPANION_CPU NO_IMAGE` and fail; they are never skipped.
- **`manifest/proof_dependencies.md5`** gains the files v2d's proof, fixtures and companion suites read:
  - v2c's `patch.diff` and `evidence/tree_v2c.md5`;
  - this packet's `evidence/compiled_input_rebase_vs_v2d.json` and `evidence/tree_v2d.md5`;
  - ev4's `companion/` (9 files) and `MD5SUMS_ev1`, which the runner's copy step already checks.
  Then re-seal: PREREG, PINS, MD5SUMS, sync list.
- **If v24 runs the GPU companion on the box** (141 cases, ev4's `box/run_ev1.sh`), it uses this packet's
  `tests/companion/test/`: the GPU files are byte-equal to ev4's, and `test_admission.py` is CPU-only. CLAIMED; not run.
- **Unchanged:** `BASE_MODIFIED`, the CUDA pins and extension names, the tiny-model lines (admission still runs on the
  EP1 tiny layers; the trailing `empty_cache` only adds a call), the stage 3 refusal-prefix check, the items, the fetch
  plan, the bounds.
- **What stage 3 cannot show:** it prepares one layer per item and empties the cache between items
  (`box/m0e_probe.py:469`), so it cannot see the fix. Hence the memory part.

**The memory part** (DECISION_fable.md section 7). Build it on `serving/m0e_20261112_ev1/box/ev1_mem.py` phases
P0-P2e.
1. **Three arms, each a fresh process in the judge image:** stock (the 297e54fd tree), v2c (the positive control) and
   v2d. `--arm` gets the choices `stock|v2c|v2d`, and the run script sets each arm's PYTHONPATH tree. The same real
   rank-0 layers run in layer order through `process_weights_after_loading`: at least 12 consecutive layers, all 60 if
   the fetch fits the cap.
2. **Drop the graph phases P3-P4:** stop after P2e.
3. **At P0, P1, P2 and P2e** (P2e after `empty_cache`): `memory_allocated`, `memory_reserved`, `mem_get_info` free and
   NVML used, as now. **Add** `memory_stats()["inactive_split_bytes.all.current"]` to every snapshot.
4. **SGLang's own number:** free at P0 minus free at P2e, both after `empty_cache`.
5. **Also record:** hook seconds per layer (already there), `torch.__version__`, `PYTORCH_CUDA_ALLOC_CONF`, and whether
   cuBLAS ran before P2.
6. **Pre-create cuBLAS's workspace in every arm** with one FP64 matmul before P1. My replay shows it otherwise strands
   up to its 32 MiB once in v2c. Without it, v2c's prediction must allow +32 MiB.
7. **Written down before the run:**
   - v2c: reserved − allocated at P2e = (N − 1) × 232 MiB + 99 MiB within 10 %. That is 2,651 MiB for N = 12 and
     13.46 GiB for N = 60. If v2c does not show it, the result is INCOMPLETE, not a pass.
   - v2d: SGLang's number at most stock's + 0.25 GiB (expected stock − N × 24 MiB + 157 MiB), and reserved − allocated
     at most stock's + 0.25 GiB.
   - Load time: v2d's hook seconds per layer at most 1.15 × v2c's.
   - A plain three-line report, not a new fail-closed scorer.
8. **GO and reviews:** a new md5, so Yannic's own GO, two different-vendor reviews and a re-seal; under $3 per GPU-hour.

**Opus's notes for the v24 builder** (`REVIEW_final_opus.md` N2-N4; listed here, not built, decision in section 5):
9. **N2: count the layers per arm.** Log, per arm, how many layers took the fast path, how many kept stock, and how
   many fast layers use SC6. The predictions in item 7 hold for all-fast SC6 layers. Per layer:
   - a non-SC6 fast layer strands 224 MiB on v2c, not 232;
   - a stock layer changes v2d's allocated delta by 0, not −24 MiB.
   The report adjusts both predictions from the counts before it compares, and says which counts it used.
10. **N3: a stand-in for the non-MoE hooks between MoE layers.** After each MoE layer, allocate and free a 300 MiB
    temporary, then keep a 4 MiB tensor. That is the one placement the replay does not test. Two places:
    - the local M4 replay (`tests/replay_alloc_gpu.py`, free, no box): a new flag, run on v2d and v2c. v2d must still
      read under 64 MiB;
    - optionally the box arm, between MoE layers.
    CLAIMED: v2d's `empty_cache` on both sides of each layer makes the stand-in irrelevant. Only the test would show
    it.
11. **N4: read-out for stage 4 or the scored run**, against stock's `launch_settings.derived`:
    - `memory_usage.weight` ≤ 69.85 (expected about 68.6);
    - `token_capacity` ≥ 1,889,034;
    - `frontier.excluded` empty;
    - c=16 `ttft_later_p90_s` ≤ 0.34 s;
    - the cache report's load-back counters at c=16.

## 5. Unverified, decisions

- **Unverified:**
  - no H200, no full 60-layer load, no live server, no judge memory reading. The local replay covers 4 layers, on sm_120,
    with the kernel stubbed;
  - the judge image's allocator settings are unchecked (RESEARCH.md: probably not expandable segments);
  - the c=16 effect is unmeasured.
- **Decision:** M4 pre-creates cuBLAS's workspace, so it measures the patch only (stated above). I also recommend this
  for the box memory arms.
- **Decision:** M4 allows one 2 MiB segment-rounding unit (measured +1.03 MiB).
- **Decision:** proof item 9's `packing.py` byte-identity is replaced by item 12 plus M1b, because the spec changes
  `packing.py`.
- **Decision (B1):** fixed in the test, not the patch. The stub is the one three other companion files already use; no
  assertion changed. N12 keeps the unstubbed fixture as a control that must fail on v2d.
- **Decision (B1):** I pulled the judge image by digest to run the companion as ev4 did. `.venv-judge` lacks SGLang's
  import dependencies (orjson and others). The image is 56 GB; `docker rmi` it if the disk is needed, and the two
  companion suites then fail with NO_IMAGE.
- **Decision (Opus N2, N3):** listed for v24 in section 4, not built here. Building N3 now would change the stage 1
  inputs after this run.
- **Decision:** `MD5SUMS` excludes `REVIEW_*.md`, which reviewers write after sealing; it covers everything else,
  `evidence/` included. Files written by the Write tool were set to `go-w`, as umask 022 gives.
- **Sessions:** all finished at the end; the old cancelled session `20261113T004419-m0e-v2d-stage1-e1517389b878`
  expires on its own.
