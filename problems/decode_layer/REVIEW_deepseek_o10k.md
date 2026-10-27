# Independent review — o10k cold-Marlin guard (`muse_decode_layer`)

**Verdict: CLEAN**

Reviewed files (read-only, no existing file modified):

- `problems/decode_layer/cand_o10k_cz_frozen.py`, md5 `1b5a2e4a8e30954f17e3b8f9789e094f` (matches the brief)
- `problems/decode_layer/cand_o10k_frozen.py`, md5 `94efd089a4201743644af6fa8036c2d2`
- base `cand_o10j_cz_frozen.py` `721a9754c395df3b0e30dd363e69f8a0`, `cand_o10j_frozen.py` `e4018908ec5ef027958c5d9874a16dd2`
- generator `o13/make_o10k.py`, plus `o13/test_marlin_guard_o10k.py`, `o13/fault_inject_o10j.py`,
  `local_check.py`, `o11/budget_sim_o11.py`, `o13/gate_o10i.sh`, `dev/gpurun`

Scratch work is confined to `/tmp/ds_rev_o10k/`. I did not run `okc`, did not read `PRESUBMIT_*`,
`REVIEW_*` or `dev/research/kimi_presubmit_o10k.md`, and did not touch the working tree.

Line numbers below are for the CZ twin; the plain twin's `_marlin_*`/`_warm_plans` block is 14 lines
earlier and its `_a9_gate` 11 lines earlier (`_marlin_jit_ready` at `cand_o10k_frozen.py:11224`,
`_a9_gate` at `cand_o10k_frozen.py:8958`).

---

## 1. Delta vs o10j (both twins)

`o13/make_o10k.py` regenerated both files byte-for-byte (md5s reproduce). The generator's
exactly-one-match assertions hold for all three edits on both bases.

`diff -u o10j o10k` is **two hunks per twin** (35 removed / 49 added lines, identical in both twins
after ignoring the filename header and the 11/14-line offset):

| hunk | location (cz) | content |
|---|---|---|
| `@@ -8974,6 +8974,12 @@` | `_a9_gate` 8977-8982 | new early return: MS missing + Marlin cold → zero all `a9_*` keys, one log line, `return` |
| `@@ -11230,72 +11236,84 @@` | `_marlin_jit_ready` 11238-11248 | body replaced: in-process `lru_cache` probe only; the `.so` disk scan (`os` import, `SGLANG_JIT_CACHE_DIR`, `~/.cache/sglang/jit`, `cache_root()`, `os.walk`, `getsize`) is deleted |
| (same hunk) | 11251-11272 | three new helpers `_marlin_route`, `_board_moe`, `_cold_chain` |
| (same hunk) | `_warm_plans` 11275-11322 | `marlin_cold`; `base = plan`; not-admitted branch uses `_board_moe` when cold; SAFE_PLAN reference suppressed when cold; chain = `_cold_chain`; empty-chain branch; all-failed/selected-Marlin fallback is `_board_moe(base)` instead of `dict(SAFE_PLAN)` |

Independent structural check (not the generator's): I compared the two files per top-level definition
(`ast.unparse` + `ast.dump`, docstrings stripped, non-def module statements compared as a multiset):

- CZ: 413 → 416 top-level units; **changed**: `_a9_gate`, `_marlin_jit_ready`, `_warm_plans`;
  **added**: `_marlin_route`, `_board_moe`, `_cold_chain`; **0** other module-level statements differ.
- plain: 389 → 392; exactly the same three changed and three added; 0 other statements differ.

So `kernel_fn`, `_layer`, `_fallback_chain`, `SAFE_PLAN`, the plans/tables and every kernel are
untouched. Only prepare/warm-up Python control flow changed.

**CUDA source strings are byte-identical** (independent checker, wider than the generator's marker
list: every non-docstring string literal containing `__global__`, `__device__`, `__shared__`,
`mma.sync`, `wgmma`, `#include`, `cp.async`, `cuda_runtime`, `torch/extension`, `PYBIND11`,
`asm volatile`, `triton`, `tl.load`, `T.ptx`, `nvcc`, `-arch=`):

| pair | device/C++/Triton literals | bytes | equal |
|---|---|---|---|
| o10j_cz → o10k_cz | 19 vs 19 | 346,041 | yes (multiset of sha256) |
| o10j → o10k (plain) | 18 vs 18 | 331,525 | yes |
| other multi-line / >4 KiB literals | 29 vs 29 (cz), 28 vs 28 (plain) | 3,478 / 2,866 | yes |

The only string changes are the two docstrings (`_marlin_jit_ready`, `_warm_plans`) and comments.

---

## 2. Can prepare() still reach Marlin while cold? — No

Call-graph facts (CZ twin, identical in plain):

- The only Marlin JIT entry is `_experts_marlin` (:6567) → `moe_wna16_marlin_gemm` (:6587, :6592),
  which calls `_jit_moe_wna16_marlin_module(...)`.
- `_experts_marlin` has exactly **one** caller: `_layer` at :6811, under
  `if _HAS_MARLIN and not state.get("force_fallback")` with
  `use_ms = plan["moe"] == "ms" and state.get("ms") is not None and T <= 1024` (:6724).
- `_layer` is called in prepare only through `_snapshot` (:11183). `_snapshot` callers:
  `_a9_gate`:9002, `_warm_plans`:11302 (the SAFE_PLAN reference) and `_run_checked`:11217
  (called from `_a9_gate`:9003 and `_warm_plans`:11309). The remaining `_layer`/`_snapshot` uses
  (:11405-12082) are the `_tune*` sweeps, and every one of those is behind a flag that is `False`
  in this file (`TUNE` :173, `TUNE3` :11483, `TUNE3B` :11612, `TUNE3C` :11732, `TUNE4` :11776,
  `TUNE5` :11911, `TUNE8` :11954, `TUNE11` :12097).

`_warm_plans` (:11275-11322), cold branch:

- `marlin_cold` (:11286) is equivalent to `_HAS_MARLIN and not _marlin_jit_ready()` for every
  combination of `_HAS_MARLIN`, `_HAS_FA3`, readiness (checked by truth table; the `(_HAS_FA3 or not
  _marlin_jit_ready())` term is redundant but harmless and short-circuits, so `_marlin_jit_ready()`
  runs exactly once per call in every case).
- Reference: `_snapshot(data, state, dict(SAFE_PLAN))` is only taken when `not marlin_cold`
  (:11301-11302). SAFE_PLAN is `moe="marlin"` (:10944-10947), so this was the o10j compile.
- Chain: `_cold_chain(plan, state)` (:11303) filters **every** `_fallback_chain` entry for which
  `_marlin_route` is true (:11268) and appends `_board_moe(plan)`, which forces `moe="ms"`
  (:11261). The other chain entries are `_no_lsk(a)`/`_no_lsk(b)` and `dict(SAFE_PLAN)`, all
  `moe="marlin"` (`_fallback_chain`:11229-11235), so they are dropped; only `plan`/`_no_lsk(plan)`
  survive, and only when `moe == "ms"` **and** `state["ms"] is not None`.
- Empty chain (MS unavailable): no snapshot at all, `plan = _board_moe(base)` then `continue`
  (:11304-11307).
- All candidates fail (`ok == False`): `plan = _board_moe(base)` (:11313-11314). The only
  `dict(SAFE_PLAN)` assignment (:11316) is on the non-cold branch.
- `_run_checked` can only return a chain candidate or `_shrink_stages(cand)` (:11214-11226), which
  preserves `moe`; `_layer` does not mutate `plan` (no `plan[...] =` in :6620-6845).

`_a9_gate` (:8969-8982): returns before any snapshot when
`_HAS_MARLIN and state.get("ms") is None and not force_fallback and not _marlin_jit_ready()`.
Otherwise the plans it hands to `_snapshot`/`_run_checked` are the bucket plans; every bucket of
`DEFAULT_PLANS` (after the R3/R3B/R4/R5/O8/O8E/O9 updates) has `moe="ms"`, and `SWEEP_SHAPES` is at
most `(32, 8)` = 256 tokens (:11350-11351), so `use_ms` is true whenever `ms` is present. If `ms` is
`None` and Marlin *is* loaded, the module is already compiled by definition.

`force_fallback` is never assigned anywhere in either file (only read at :6486, :6726, :6810,
:8978, :11253), so it cannot mask a cold Marlin; when it is false the guard applies.

Result: **no path inside `prepare()` (plain or CZ twin, first or second `_warm_plans` call, every
except/fallback/all-failed branch) calls `_experts_marlin`, `moe_wna16_marlin_gemm` or
`_jit_moe_wna16_marlin_module` while the module is cold.** The only Marlin-adjacent work left in
prepare is `_marlin_bank` (:12237) → `prepare_moe_nvfp4_layer_for_marlin` / `gptq_marlin_repack`,
which is a *different*, short JIT (~6.3 s in the o10j cold H200 trace), unchanged from o10j.

Confirmed twice, independently of the implementer's test:

- reviewer probe `/tmp/ds_rev_o10k/probe_cold.py` (CPU only; the candidate's real
  `_warm_plans`/`_fallback_chain`/`_cold_chain`/`_run_checked`, only `_snapshot` recorded):
  cold + MS present (primary ok / first candidate raises / all candidates raise), cold + MS missing,
  cold + `moe="marlin"` plans, cold + `SELF_CHECK_LOCAL`, cold without FA3, cold + not-admitted —
  **no Marlin snapshot in any case**, adopted plans as expected. **ALL PASS** on both twins.
  Reverting one line (`chain = _fallback_chain(plan)`) makes 4 of those checks fail, so the probe is
  sensitive to the bug it is meant to catch.
- reviewer probe `/tmp/ds_rev_o10k/probe_a9.py`: `_a9_gate` cold/ms-missing does zero snapshots and
  zeroes the routes; cold/ms-present runs only `moe="ms"`; ms-missing/Marlin-loaded still runs.
  **ALL PASS**; deleting the early return makes it fail.

---

## 3. Warm case (module loaded) — identical to o10j

With `_marlin_jit_ready() == True`, `marlin_cold` is `False` (short-circuit at :11286), so:

| branch | o10j | o10k warm |
|---|---|---|
| SAFE_PLAN reference | `if marlin_ref or SELF_CHECK_LOCAL` | `if not marlin_cold and (marlin_ref or SELF_CHECK_LOCAL)` → same |
| chain | `_fallback_chain(plan)` | `_fallback_chain(plan)` (cold branch not taken) |
| empty-chain branch | n/a | not taken (`marlin_cold` false) |
| adoption | `plan = ran if ok else dict(SAFE_PLAN)` | same (`:11313` condition false) |
| not admitted | `_board_route(plan)` | `_board_route(plan)` (`marlin_cold` false) |
| log line | `[warm] marlin JIT not built: SAFE_PLAN reference skipped...` when FA3+Marlin and not ready | not printed (not cold) |

Order of the chain, SAFE_PLAN usage and plan selection are therefore the o10j behaviour;
`_cold_chain` and `_board_moe` are only reachable under `marlin_cold`. `base = plan`
(:11292) is used only in the two cold branches.

Also identical when Marlin is ready but FA3 is missing (`marlin_ref` false, `marlin_cold` false →
o10j's chain, including its Marlin entries) — the W-c4 case.

My probe's warm checks match: reference built, plan kept; and with a disagreeing MS candidate the
real chain still runs Marlin and adopts its **first** Marlin entry (o10j).

---

## 4. Tests run (all via `dev/gpurun`, `CUDA_HOME=/usr/local/cuda-13.4`, `.venv-judge/bin/python`)

| # | command | result |
|---|---|---|
| 1 | `o13/test_marlin_guard_o10k.py cand_o10k_frozen.py` | **ALL PASS** (33/33 lines: U1-U8 ready probe, chain shape, W-a, W-ready-fail, W-cold-fail, W-cold-ok, W-cold-noms, W-c, W-c2, W-c3, W-c4, W-d, W-d2, A9 x3), exit 0 |
| 2 | `o13/test_marlin_guard_o10k.py cand_o10k_cz_frozen.py` | **ALL PASS** (same 33), exit 0 |
| 3 | `o13/fault_inject_o10j.py cand_o10k_cz_frozen.py --where k1` | **ALL PASS**, 3/3 trials: fault fires, bucket 128 DF OFF, `nonzero_counters=0/32 sum=0`, victim T32 rel L2 `0.000e+00`, rdy 0/0/0 |
| 4 | `o13/fault_inject_o10j.py cand_o10k_cz_frozen.py --where combine` | **ALL PASS**, 3/3 trials, same numbers |
| 5 | `local_check.py cand_o10k_frozen.py --graph --cases <12 tests>` (the 13-test set minus the 1M-context case, which OOMs locally when the GPU is shared) | **12/12 PASS**, every line `| graph PASS`, `ALL OK` |
| 6 | `local_check.py cand_o10k_cz_frozen.py --graph --cases <same 12>` | **12/12 PASS** + graph, `ALL OK` |
| 7 | `local_check.py cand_o10k_frozen.py --graph --cases scored` | **12/12 PASS** + graph, `ALL OK` |
| 8 | `local_check.py cand_o10k_cz_frozen.py --graph --cases scored` | **12/12 PASS** + graph, `ALL OK` |
| 9 | `o11/budget_sim_o11.py cand_o10k_cz_frozen.py --scale 0 --cases tests --cz-nocores` (the o10i gate's CZ stage) | **13/13 PASS** (this run *did* include `batch 1, ctx 1048576`), graph PASS, `adopted T1/T8/T16` CZ routes, `SIM_RESULT ... "tests": "13/13"` |

Notes on these runs:

- In all harness runs the plans after prepare are the frozen ones (`moe=ms` at every bucket, 8 a9
  checks `ok`, CZ routes adopted at T1/T8/T16 for the CZ twin) — i.e. the new code did not perturb
  plan selection on this (non-SGLang) box.
- Logs: `/tmp/ds_rev_o10k/guard_{plain,cz}.log`, `fault_{k1,combine}.log`,
  `tests_plain.log`, `tests_cz.log`, `scored_{plain,cz}.log`, `small_cz.log`, `budget_cz.log`.
- `sglang` is not installed locally, so `_HAS_MARLIN` is `False` in every harness run: the harness
  exercises the *unchanged* path. The cold branch is covered by tests 1-4 and by the two reviewer
  probes above, not by the GPU harness.
- Local prepare times are meaningless (builds are cached/emulated on the 5070 Ti): 1.8-2.1 s.

---

## 5. Risks and untested items

Nothing blocks the stated goal: prepare() can no longer trigger the ~217 s
`moe_wna16_marlin` compile. The following are worth knowing.

**MINOR — MS unavailable + cold still compiles Marlin, just later (not in prepare).**
`_ms_setup` returns `None` on any build failure (:3598-3599). The cold all-failed/empty-chain paths
adopt `_board_moe(base)` = `moe="ms"`, but with `state["ms"] is None` `use_ms` is false (:6724), so
the first `kernel_fn`/graph capture still calls `_experts_marlin` and pays the ~217 s compile inside
the 15-minute run budget. This is inherent (the only non-Marlin MoE route is
`state["force_fallback"]`, which nothing sets) and o10j behaved the same *after* prepare; o10k only
moves the cost out of the 300 s prepare window, which is exactly what was asked. Not a defect, but
the run can still be slow on such a node.

**MINOR — the cold "every candidate failed" plan keeps the configs that just failed.**
`plan = _board_moe(base)` (:11314) is `_board_route(base)` (unwraps `lt`/`lskc`, zeroes `a9`) with
`moe` forced to `"ms"`; it does **not** fall back to cuBLAS projections the way o10j's
`dict(SAFE_PLAN)` did. If the failure was `OutOfResources` for all four `_shrink_stages` attempts
(:11214-11226), the adopted plan can raise the same OOR at `kernel_fn`. Likelihood is low (the frozen
plans are judge-verified on H200 and small-smem GPUs are pre-shrunk at :12266, and the not-admitted
branch of o9j/o10j already adopts `_board_route(plan)` the same way), but it is a regression in that
one failure path versus o10j. A guaranteed-safe body would be
`_board_route(dict(SAFE_PLAN, moe="ms"))` (or at least `_shrink_stages(base)`), still Marlin-free.

**INFO — the guard depends on the judge SGLang's internal name/shape.**
`_marlin_jit_ready` (:11238) reads `_jit_moe_wna16_marlin_module.cache_info().currsize` from
`sglang.kernels.ops.moe.moe_wna16_marlin`. SGLang is not installed on this box, so this name is only
exercised by mocks (mine and the implementer's). A renamed attribute, a `cache_once` without
`cache_info`, or a per-dtype cache key all make the guard answer `False`: safe (cold path), but it
silently disables the SAFE_PLAN numerical warm check — and, when `ms` is `None`, the a9 gate — on
that judge. Worth one line in the submission log on the first real judge run (`[warm] marlin JIT not
built: ...` present or absent tells you which branch prepare took).

**INFO — `_marlin_route` omits `_layer`'s `T <= 1024` MS cap.** Correct for its only uses (prepare
tokens ≤ 256, stated in the docstring), wrong if it is ever reused at larger T; the probe shows the
two predicates diverge exactly at T > 1024.

**INFO — cold warm-up verifies nothing numerically** (`ref = None`), so the categorical check
"plan vs SAFE_PLAN" that the unrelated warm path performs does not happen on a fresh judge. That is
the same as o10j on the judge's empty cache (its disk probe also answered false), so there is no
regression; the other self-checks (`_a9_gate` vs the same plan without the route, `_ms_df_check`,
`_lt_setup`, `_cz_check`) still run.

**INFO — cosmetic:** the CZ twin prints the cold banner twice (its `prepare` calls `_warm_plans`
twice, :12341 and :13023); one line per call is intended, so this is just noise. Cold + not-admitted
still logs the old "board route, unchecked" wording.

**Untested locally:** any interaction with a real SGLang (import, in-process cache filled by a
baseline call, the actual 217 s compile, the `gptq_marlin_repack` JIT) — none of that exists on this
GPU; and prepare timing on a slow judge node (the harness rebuilds are cached/emulated).
