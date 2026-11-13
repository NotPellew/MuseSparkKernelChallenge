# M0e v2d (the allocator fix; host-side only) on SGLang 297e54fd: report

Written 2026-11-13 (`date -u` 00:25 UTC at the start, 01:12 UTC at the end) by the implementation sub-agent (Opus 5.5) for T3, under
Yannic's approval of the memory fix after the research round.
- **Inputs:** `dev/research/memory_gap_v2c_20261113/RESEARCH.md` and `DECISION_fable.md` (Fable 5.2), implemented as
  that decision's builder spec (section 5), tests (section 6) and confirm step (section 2).
- **Base:** v2c, `75f5bab8` (`../m0e_v2c_20261111/`, not edited).
- **Sessions:** builds and the confirm step in dev-job session `20261113T002909-m0e-v2d-memory-fix-9c7e7b9e1fce`
  (`<J0>`); the final stage 1 run in `20261113T005350-m0e-v2d-stage1-final-28e4f9745fd5` (`<J>`).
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

## 2. Stage 1 on `11cb23e8` (all MEASURED)

**Final run:** `tools/run_tests_v2d.sh` from a private copy, 00:53:51-01:01:56 UTC in `<J>`.
- The packet's MD5SUMS at run time verifies in the copy, and its test inputs are byte-identical to the sealed packet's
  (MEASURED, `md5sum -c` after sealing).
- Fresh depth-1 fetch of 297e54fd; `.venv-judge` with CUDA hidden, except for the two M4 suites, which run on the GPU
  through `dev/gpurun`.
- Result: `STAGE1_SUITES PASS (16 of 16)` (`evidence/stage1/suites/`).

| item | result | evidence (`evidence/stage1/suites/`) |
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

**Bank md5s from M1b** (v2d = v2c for each):
- SC6: `4912de29…` / `681835be…`;
- without SC6: `440e65df…` / `44dae2c9…`.

**Negative controls:** `NEGATIVE_CONTROLS ALL CAUGHT (22 of 22 run; 22 in this script)` (`evidence/stage1/negative/`,
01:02-01:12 UTC). The v2c set, plus N9, N10, N11 and MD1-MD3.

The free-memory drop in the M4 JSONs is device-wide, so other processes on this shared GPU move it: the final v2d
reading was 43.6 MiB. Reserved and allocated are per process and exact.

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
- every v2c control is kept.

**Harness edits** (`tests/README.md`):
- `load_hook`'s fake `torch.cuda` gains a no-op `empty_cache`;
- the fault rig records `empty_cache` and `shared_state`;
- the proof's item 9 no longer requires `packing.py` to be byte-identical, because v2d changes it by design. The new
  item 12 replaces that: AST identity of every other statement, with M1b for the bytes.

**Two defects in my own harness, found and fixed during the build:**
- the first run of the proof's item 12 keyed statements by index, so a false difference followed the inserted
  function; it now compares the ordered statements;
- the first M4 criterion allowed 1 MiB of allocator rounding, against the 1.03 MiB measured.

Neither was a patch defect.

**Proposed line for T3** (write it only after review):
```
STAGE 1 PASS md5=11cb23e8d49abd6c166fbf2f553a08b0 2026-11-13T01:02Z serving/m0e_v2d_20261113/evidence/stage1/ (v2d = v2c + the allocator fix of DECISION_fable.md: banks and scratch allocated first on an emptied cache, empty_cache after the checkpoint tensors are freed and on a rejected layer; host-side only, base 297e54fd; confirm step: the local GPU replay of 4 real-shape layers strands 796.9 MiB on v2c (predicted 795) and 3.9 MiB on v2d; tools/run_tests_v2d.sh from a private copy, exit 0, 16 of 16: patch md5 + 157,274 B, check_patch --selftest PASS, CLEAN, make_tree on full 297e54fd archives (v2d, 79ee7d9d, v2c), fixtures_cpu 117/117 (M1a, M1b bank bytes = v2c's, M2, M3), dryrun_probe_cpu OK 10/10, schema 8/8, compiled input identical to 79ee7d9d/v2c, device proof IDENTICAL 18/18 (CUDA b3a158ce, tag 738f2613, C++ a768b442), lint PASS, M4 v2d 3.9 MiB (< 64), M4 v2c positive control 796.9 MiB; negative controls 22 of 22 caught, incl. MD1-MD3, v2c failing M1a/M2/M3/M4)
```

## 3. Device proof

MEASURED (`evidence/stage1/suites/device_code_proof.json`, `compiled_input.log`): IDENTICAL, 18/18.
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
  `STAGE1_SUITES PASS (16 of 16)` (v23 called v2c's, 13 of 13). Its two M4 suites need a CUDA GPU, so it runs on the
  sealing PC through `dev/gpurun`.
- **`manifest/proof_dependencies.md5`** gains the files v2d's proof and fixtures read:
  - v2c's `patch.diff` and `evidence/tree_v2c.md5`;
  - this packet's `evidence/compiled_input_rebase_vs_v2d.json` and `evidence/tree_v2d.md5`.
  Then re-seal: PREREG, PINS, MD5SUMS, sync list.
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
- **Sessions:** finished at the end (section 2).
