# Stage 1 tests for the v2g patch (v2e + row-sharded MoE projections in prefill; base SGLang 297e54fd)

Copies of `../../m0e_v2e_20261114/tests/` (themselves copies of the v2, rebase and earlier packets' tests). Every v2
edit is marked `V2`, v2b `V2B`, v2c `V2C`, v2d `V2D`, v2e `V2E`; the v2g tests are new files (section "v2g" below).

Run every offline test of stage 1 in one command, from a private copy of the repo paths the tests read (never in
place), pinned:
```bash
SGL_REPO=<git repo with commit 297e54fd> LINT_BIN=<bin dir of ruff 0.15.1, isort 7.0.0, codespell 2.4.1, clang-format 20.1.7> \
  taskset -c 6,7,14,15 nice -n 19 ionice -c 3 bash serving/m0e_v2g_20261116/tools/run_tests_v2g.sh <empty work dir> <empty log dir>
```
Its 31 suites are listed at the top of `../tools/run_tests_v2g.sh`; the negative controls are
`../tools/negative_controls_v2g.sh`. T6 (the tiny model at TP1, stage 2a) runs with `../tools/tiny_t6.sh`.

## What changed against the rebase packet's tests

| file | edit | why |
|---|---|---|
| `fixtures_cpu.py` | `--patch` (default `../patch.diff`) for the J static checks | the negative control runs the fixtures on the 79ee7d9d tree with its own patch |
| `fixtures_cpu.py` J4, J4b (**superseded**), J4d (**new**) | J4 now checks that the NOTICE items that pertain to this code are kept verbatim (project and copyright lines, the vjeux and alygg77 sentences, which are also the upstream MoE source's header lines 17-18; both upstream files md5-pinned). J4b checks that no notice of code the package lacks is left, and that the code those notices cover is absent (no `ctypes`, `cuCtx`, `_bind_context`, cuBLAS in any package file; the dropped items name no part of the upstream MoE source). J4d checks the license reference and the statement of changes, in at most 20 lines | change C3 (Yannic 2026-11-11, Opus C3): the attribution block is shortened to what Apache-2.0 section 4 requires. The old J4 (every M0d NOTICE line retained) and J4b (the full upstream NOTICE contiguous) asserted the opposite on purpose |
| `fixtures_cpu.py` K2 | a fourth case: ROCm (`torch.version.hip` set) with capability (9, 0): updates and restore stay allowed; a refusing restore is now a FAIL line, not a crash | change C2 |
| `fixtures_cpu.py` K3 (**superseded**) | was: restore refuses whenever the fast path may run, on any layer (also a fresh one). Now: restore refuses with the patch's message on layers that carry the update refusal (fast and fallen back), and runs stock's restore on a layer without one or with a lifted one | change C1 (Sol's audit C, Opus M6): stock-only layers keep stock's update behaviour |
| `fixtures_cpu.py` U1-U6, U4b (**new**) | online weight updates through the tree's real hook, its real admission (`check_layer` runs for real with faked SM90 device facts; its sub-checks return the simulated model's structural verdict; build, self-test and watchdog stubs fail per layer) and SGLang's real update guard (`weight_updater.py`) | change C1: stock-only (U1), mixed (U2) and all-fast (U3) layer sets; rank uniformity over 7 eligible and 5 ineligible rank kinds (U4); the known residual (U4b); the EP-local global-scale check does not lift (U5); the message (U6) |
| `fixtures_cpu.py` R1, R2 (**new**) | ROCm with capability (9, 0): the hook never calls admission; `admission.check_layer` refuses ROCm by itself | change C2 |
| `prove_device_code.py` | `--ref-tree` (a 79ee7d9d tree, checked against the rebase packet's tree md5s): build.py, packing.py, runner.py and the five csrc files are byte-identical; each family's load_inline keyword dict is equal; this packet's `evidence/compiled_input_rebase_vs_v2.json` is md5-listed and equal; item 5 also runs on v22's harness (md5-checked against its `MD5SUMS_m0e`); the rebase record (item 8) is read from the rebase packet | the device proof against 79ee7d9d (the brief) |
| `make_tree.sh`, `dryrun_probe_cpu.py`, `schema_vs_dryrun.py` | default patch path / usage lines only | identity |
| `box/m0e_score.py` | `EXPECTED_PATCH_MD5` = the v2 patch | identity (CUDA pins unchanged) |

Every other fixture and expectation is unchanged; the F fixtures still stub `check_layer`, which `_prepare` still calls.
The superseded rows above are requirement changes approved for v2, not loosened checks: each replacement is at least as
strict, and the negative controls show that the 79ee7d9d tree fails every new or replaced check that encodes a change.

## v2b (Sol's stage 1 review of v2, B1: the update policy must not depend on a rank-local result)

| file | edit | why |
|---|---|---|
| `fixtures_cpu.py` load_hook, HookLayer | the hook's policy function `_fast_moe_eligible` and its `_FAST_MOE_*` constants are extracted with the hook; the stub layers carry Muse Spark's EP8 configuration (`MUSE_EP8`, as `MuseSpark1xFp4Experts.__init__` sets it) | the policy reads that configuration; an ineligible model is now made by its configuration |
| `fixtures_cpu.py` AdmissionRig, UpdateLayer | `check_layer` and all four of its sub-checks run for real: `_check_shapes` on meta-device natives at their real shapes (`CudaParam` reports `is_cuda`) and real global scales, `_check_ep` with a real EP view (outcome `ep_context` makes this rank's `get_parallel` raise), `_check_norm`, `_check_serving_mode` on the runtime context's overlap flag; new outcome `local_shape` (a non-contiguous `gate_up_proj`) | Sol: the v2 rig replaced every sub-check with a chosen answer, so it could not show that real refusals are uniform |
| `fixtures_cpu.py` U1 | ineligible models by configuration (EP1, another hidden size, not gated); the two-batch-overlap case moved to U7 | v2b decides from configuration; server modes are not part of the policy |
| `fixtures_cpu.py` U4 | 9 eligible rank kinds (adds EP group unreadable and local tensor metadata) and 5 ineligible ones (adds hang guard and import failure) must decide alike | the uniformity claim, without exclusions |
| `fixtures_cpu.py` U4b (**superseded**) | was "KNOWN RESIDUAL: such a rank keeps the refusal" (it passed exactly when the defect was present); now asserts that a rank whose hang guard cannot start or whose import fails allows updates like a healthy rank on an ineligible model | Sol's B1 test gap |
| `fixtures_cpu.py` S1-S4 (**new, fail-first**) | one per site of Sol's B1 (v2 `patch.diff:121-128`, `:161-169`, `:343-348`, `:2996-3008`): a healthy rank and one rank with that local failure on the same model must reach the same verdict | each fails on v2's tree and passes on v2b's (negative control N7) |
| `fixtures_cpu.py` U7, U8, J13 (**new**) | U7: Muse EP8 with two-batch overlap refuses on every rank (conservative); U8: a fast state for a layer the policy calls ineligible fails loading; J13: the policy function has no import, runtime-context, tensor, parameter or admission access, and its constants equal the kernel's | the policy's scope and its guarantees |
| `prove_device_code.py` | the record is `evidence/compiled_input_rebase_vs_v2b.json` | identity |
| `make_tree.sh`, usage lines, `box/m0e_score.py` | the v2b paths and md5 | identity |

## v2c (Sol's re-check of v2b: the policy read the rank's own GPU; T3's option (a))

| file | edit | why |
|---|---|---|
| `fixtures_cpu.py` X1 (**new, fail-first**) | one Muse EP8 model, the same switch and configuration, ranks on SM90, SM80, SM100, ROCm and without CUDA: every rank must refuse alike and restore refuse; only the SM90 rank runs fast | Sol's mixed-architecture reproduction; fails on v2b's tree (negative control N8) |
| `fixtures_cpu.py` K2 (**superseded**) | was: on a non-SM90 GPU, without CUDA and on ROCm updates and restore stay allowed. Now: admission is never attempted there, every layer is stock, and the policy refuses exactly as on SM90; with the switch off updates stay allowed | option (a): the policy reads no device or build fact; this is its documented cost |
| `fixtures_cpu.py` R1 (**superseded**) | was: on ROCm the update guard allows. Now: no admission call, every layer stock, the same refusal as on SM90 | the same |
| `fixtures_cpu.py` J13 | also bans device and build reads (`cuda`, `get_device_capability`, `version`, `hip`, `_fast_moe_may_run`, ...); the only call besides getattr / bool / isinstance / all / items is the switch's `get` | the policy's inputs, checked on its AST |
| `prove_device_code.py` | the record is `evidence/compiled_input_rebase_vs_v2c.json` | identity |
| `make_tree.sh`, usage lines, `box/m0e_score.py` | the v2c paths and md5 | identity |

## v2d (the allocator fix, `dev/research/memory_gap_v2c_20261113/DECISION_fable.md` sections 5-6)

| file | edit | why |
|---|---|---|
| `fixtures_cpu.py` M1a (**new**, also in `--quick`) | with recorders on `torch.empty` (1 MiB or more) and `packing._wgs_copy`, the first two events of `build_banks` are the two bank allocations at the pinned sizes (SC6 587,202,560 + 293,601,280 B; without SC6 603,979,776 + 301,989,888 B); `_fill_bank` fills the given bank, calls `on_expert` 31 times and asserts every expert's size, expert 0 included | the decision's M1; fails on v2c (its first event is a packing call) |
| `fixtures_cpu.py` M1b (**new**, full run, next to B5) | the banks' bytes equal v2c's packer's for the same layer, both formats (v2c's `packing.py` taken from its md5-pinned patch; md5s of all four banks recorded) | bank bytes unchanged |
| `fixtures_cpu.py` M2 (**new**) | on the all-pass path admission runs `load, empty_cache, scratch, banks, verify` in that order, `empty_cache` once (the fault rig records `torch.cuda.empty_cache` and `runner.shared_state`) | the decision's M2; fails on v2c |
| `fixtures_cpu.py` M3 (**new**) | the hook calls `empty_cache` once after a fast layer's six checkpoint tensors are gone, once on a rejected layer before the stock repack, never with the switch off, without SM90, without CUDA or on ROCm | the decision's M3; fails on v2c |
| `fixtures_cpu.py` load_hook | its fake `torch.cuda` gains a no-op `empty_cache` | harness port: v2d's hook calls it |
| `replay_alloc_gpu.py` (**new**, M4) | the GPU replay: 4 real-shape layers through the tree's real hook and admission, the kernel stubbed (it writes the self-test's own reference), the real caching allocator; `--expect v2d`: reserved minus allocated under 64 MiB and the allocated delta equal to the tensor arithmetic within 2 MiB (one segment-rounding unit); `--expect v2c`: 700-850 MiB stranded (the positive control) | the decision's M4 and confirm step |
| `prove_device_code.py` item 9 (**superseded in part**) | `packing.py` leaves the byte-identity list (now 7 files); new item 12: every top-level statement of `packing.py` except `_expert_bytes`, `_fill_bank` and `build_banks` is AST-identical to the reference tree's, `verify_banks` included | v2d changes `packing.py` by design (the bank allocation); `packing.py` is not compiled, and M1b compares the bank bytes |
| `prove_device_code.py`, `make_tree.sh`, usage lines, `box/m0e_score.py` | the v2d record (`evidence/compiled_input_rebase_vs_v2d.json`), paths and md5 | identity |
| `companion/test/` (**new**, Sol's v2d review B1) | ev4's companion (`serving/m0e_20261112_ev4/companion/test/`, md5-listed in its `MD5SUMS_ev1`), copied unchanged except one stub: `test_admission._stubs` also patches `runner.shared_state`, with the stand-in the other companion tests already use (`lambda dev: {"scratch": [], "grid": 132}`). No assertion changed. | v2d allocates the scratch before the banks, so ev4's fixture, which stubbed only the later device work, reached `torch.cuda.current_device()` on CPU and `test_success_owns_banks_as_non_persistent_buffers` failed |
| `../tools/companion_cpu.sh` (**new**) | runs the seven CPU companion files (72 cases) as ev4 did: the judge image by digest, `--network none`, CUDA hidden, PYTHONPATH = the tree's `python/`, cwd = `python/` plus the companion's `test/`; judged from pytest's JUnit (72 passed, or exactly one named failure for the negative control) | the stage 1 suites `companion_cpu` (v2d, this port) and `companion_cpu_v2c` (v2c, ev4's unchanged copy); negative control N12 (ev4's copy on v2d) |

## v2e (the large-call path, `../DECISION_fable.md` section 3.8)

| file | test | what | where |
|---|---|---|---|
| `regroup_cpu.py` (**new**) | T1 | `plan_routes` on uniform, skewed, hot, empty, one-route and all-local routing, 12 sizes from 1 to 16,384 tokens, ranks at expert offsets 0 / 64 / 224: every local (token, slot) once in `pos`, distinct rows, each row's token and expert; rows in expert order; slots of 64 rows of one expert; within an expert the routes first, in entry order; padding rows token 0 with their slot's expert; `row_tw` zero, columns 1-7 -1; the pass bound `regroup_rows_cap` (a padding-heavy case shows 3.3's formula would be exceeded); the threshold rule; the split at 16,384 all-local, 16,384 uniform and 2,821 all-local (passes within the cap, every token once, launches of at most 384 rows with one route each in slot 0, every job 64 tokens, depth at most 3) | CPU |
| `regroup_cpu.py` | T2 | `FastMoe.forward_regrouped` with `standin_wgs.StandInExt` (exact per-route arithmetic, route()'s expert sort, ybuf at the csrc offset) and `RefFinalize` (a torch stand-in for the Triton kernel): equal bit for bit to the direct per-token formula on 11 calls, 5 of them split (REGROUP_MAX_ROWS lowered to 1,536 / 2,048, and all-local at 4,096 tokens with the real cap); an empty call writes +0 and launches nothing; with `REGROUP_FAILED` set the chunk loop's result; wrong outputs refused | CPU |
| `regroup_cpu.py` | T4a | the predicate's reads by AST (only `_fast_moe_eligible`, `top_k`, `global_num_experts`, the token count, `regroup_min_tokens` and the three capture-mode getters), with three mutants that must fail the audit; the getters return process flags; the hook stores the policy value before admission and the policy function is v2d's; the dispatch order and the node body | CPU |
| `regroup_cpu.py` | T6 | `JOB_TOKENS == FT_T`, `CHUNK_TOKENS == MMAX`, the ybuf view at `EMAX` in `scratch[1]`, `HIDDEN == HD`, the kernel's sorted-position write, parsed from csrc; csrc md5s equal v2d's | CPU |
| `regroup_cpu.py` | T8 | T2 fails with a shifted `pos`, one skipped ybuf copy and a swapped expert slot, injected by wrapping `runner.plan_routes` / `runner.copy_route_rows` (the harness hooks) | CPU |
| `node_image.py --mode cpu` (**new**, via `../tools/node_image.sh`) | T4b | in the release image with SGLang's own `eager_on_graph`: an admitted and a fallen-back layer take the same breaks and barriers (one per call; four layers: 4 on all-fast, all-stock and mixed ranks); the capture pass runs the stub, the replay function the real body; no node below the threshold, when ineligible, under a non-breakable or tc_piecewise capture; inline body in eager and warm-up forwards; the summary line's exact text (`admission.SUMMARY_FORMAT`) and states; the model's `log_startup_summary`; the scheduler call after the post-capture KV sizing block; the entry class imports | release image, CPU |
| `finalize_gpu.py` (**new**) | T3 | `finalize.route_norm_weighted_sum` equal bit for bit to stock's `_post_expert_norm_weighted_sum_kernel` as stock Marlin calls it (weight-first, BF16 expert outputs, the norm weight), 7 cases from 1 to 1,537 tokens, garbage in unread rows, dead slots with large scores, tokens without a live slot exactly +0; stock's own no-weight variant on FP32 rows is report only (it differs from stock's weight-first call in about 1 row in 10) | local GPU |
| `node_image.py --mode gpu` | T5 | a real `BreakableCUDAGraphCapture` of [op, fast layer's node, stock layer's node, op] at 8,192 tokens: 3 segments, 2 breaks, 2 barriers, no launch in the capture pass; 6 replays over 3 fresh input sets bit-identical to the eager forward; a non-breakable capture takes the chunk loop; `selftest.regroup_statistic` returns a float below half the bound | release image, local GPU |
| `standin_wgs.py` (**new**) | | the stand-in launch for T1, T2, T5, T8 and the M4 replay | |
| `replay_alloc_gpu.py` | M4 | `--expect v2e`: v2d's criterion with the 6 MiB of launch buffers, and the regroup check run once and passed; unreferenced launches run `StandInExt` | local GPU |
| `prove_device_code.py` item 13 (**new**) | | `runner.py` leaves the byte-identity list (now 6 files): every reference statement but the docstring, `shared_state` and `FastMoe` AST-identical in order (`run` included), only the listed v2e names added, `shared_state` changed only by its two buffer keys, `FastMoe.forward`'s checks moved unchanged into `_check_call` | CPU |
| `companion/test/.../test_muse_spark_nvfp4_moe_fast_moe.py` | | `test_forward_takes_the_fast_path_only_for_an_admitted_layer`'s stand-in experts object gets the real `_takes_large_call_node` and `_marlin_finalized` bound to it, with the configuration they read; no assertion changed | release image, CPU |
| `make_tree.sh`, `../tools/lint_v2.sh` | | 17 files (scheduler.py, models/muse_spark.py, finalize.py added) | |
| `fixtures_cpu.py`, `dryrun_probe_cpu.py`, `schema_vs_dryrun.py` | | unchanged (v2d's bytes), run on the v2e tree | |
| `box/m0e_score.py` | | `EXPECTED_PATCH_MD5` = the v2e patch | identity |

## v2g (row-sharded MoE projections, `../DECISION_fable.md` section 3.4)

| file | test | what | where |
|---|---|---|---|
| `rows_cpu.py` (**new**) | T1 | the tree's `_group_size_rank`, `shard_token_rows`, `all_gather_token_rows`, `reduce_scatter_token_rows` (by AST, with the tree's `ceil_align`) under a W-rank lockstep group (threads, barrier), W 2 / 4 / 8, T 8, 4,096-4,103, 8,704, 16,384, integer data, NaN-poisoned fresh buffers: both pipelines bit-identical to the replicated one on every rank, shards = padded rows; 5 planted defects caught | CPU |
| `forward_tp_image.py` (**new**) | T2 | the tree's real `MuseSpark1xMoE.forward` on 8 lockstep ranks (stand-in experts, router and exact GEMM): row-sharded = stock path = direct formula bit for bit at 4,096, 4,100, 8,704; the stock path at 4,095 and in DECODE; the gate's truth table (192 cases), the `__init__` flag's (32), the switch, the `[row-shard]` line | release image, CPU |
| `gemm_shard_image.py` (**new**) | T3 | the tree's `_row_shard_gemm` on all 8 shards against `bf16_gemm_dispatch`'s replicated rows and FP64, pooler and unpooler, all 25 buckets; the flag at its default after every call; controls: the plain dispatch at 4,096, the helper without its restore (DECISION_fable_t3.md 6) | release image, local GPU |
| `gemm_capture_image.py` (**new**) | T3c | `_row_shard_gemm` captured (torch and breakable) and replayed over 3 inputs at 512 / 1,024 (pooler) and 512 (unpooler) rows against the eager replicated rows; control: the captured plain dispatch differs; report: replay times | release image, local GPU |
| `gemm_shard_probe_image.py` (**new**, report) | T3 diagnosis | every bucket 4,096-16,384, with and without PyTorch's reduced-precision BF16 reduction | release image, local GPU |
| `sumorder_cpu.py` (**new**, report) | T4 | ring / tree / sequential BF16 sums of 8 sparse partials | CPU |
| `identity_cpu.py` (**new**) | T5, I1-I7 | v2e's other 15 files byte-identical; `layernorm_sp.py` = 297e54fd's + main 48e35583's lines 136-190 byte for byte; `environ.py`; I2 (the module minus the additions AST-identical to v2e's), I1 (allow-list), I7, I3-I5 | CPU |
| `capture_image.py` (**new**) | T7 | the real forward in a real `BreakableCUDAGraphCapture`, rank 3 of 8 with a loopback group, buckets 4,096 and 8,192 (with an `eager_on_graph` node), 6 replays over 3 inputs; graph pool at 16,384 on / off | release image, local GPU |
| `../tools/tiny_t6.sh` (**new**) | T6 | the tiny model at TP1 in the judge image: v2e twice, v2g once; 220 tokens per turn at c=1 and c=4, ids against v2e's, the `[row-shard] ... off (TP1)` line | local GPU |
| `../tools/image_run.sh` (**new**) | | runs a test in the release image (as `node_image.sh`) | |
| `make_tree.sh`, `../tools/lint_v2.sh`, `../tools/make_patch.sh` | | 18 files (`layers/layernorm_sp.py` added) | |
| `prove_device_code.py` | | item 10 reads `evidence/compiled_input_rebase_vs_v2g.json` | |
| every other v2e test | | unchanged (v2e's bytes), run on the v2g tree; the M4 replay keeps `--expect v2e` (the MoE package is v2e's) | |
