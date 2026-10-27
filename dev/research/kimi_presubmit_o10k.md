CLEAN

## Issues

No blocking issues found. The o10j cold-Marlin prepare risk and the false-positive disk probe are fixed for the expected judge path.

Non-blocking residual, as disclosed by the implementer: if `_ms_setup` returns `None`, o10k avoids Marlin throughout `prepare`, but a later `kernel_fn` can still reach `_experts_marlin` (`cand_o10k_cz_frozen.py:6724`, `:6810-6813`) and pay the cold MoE JIT cost outside prepare. Thus MS-build-failure robustness is not complete, and that exceptional run may be very slow or time out overall. It does not reintroduce the 300 s prepare violation on the normal judged path, where MS is present.

## Delta and source integrity

- Exact CZ file MD5 verified: `1b5a2e4a8e30954f17e3b8f9789e094f`. Plain twin: `94efd089a4201743644af6fa8036c2d2`.
- Regenerated both twins from their o10j bases with `o13/make_o10k.py`; both outputs compared byte-for-byte equal to the supplied files. Each delta has 92 changed diff lines.
- The generator's AST assertions passed: every CUDA source string is byte-identical to o10j. Manual diff inspection found only the intended `_marlin_jit_ready` / cold-chain helpers, `_warm_plans`, and `_a9_gate` Python control-flow changes.
- The o10j counter reset remains intact at `cand_o10k_cz_frozen.py:3532-3539`.

## Cold-path assessment

- `_marlin_jit_ready` no longer walks the disk and fails closed on missing attributes or exceptions (`:11238-11248`). The stale/foreign `.so` false-True route is gone.
- SGLang's [`cache_once`](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/kernels/jit/utils/common.py) is indeed a handwritten wrapper without `cache_info`; the [MoE JIT getter](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/kernels/ops/moe/moe_wna16_marlin.py) uses it. Consequently the guard returns False on that implementation, even after the getter has run. A direct mock probe confirmed False before and after a simulated load, with no getter invocation by the guard.
- Always-False is acceptable here: it selects the conservative cold path rather than causing a compile. It does suppress SAFE_PLAN/Marlin warm validation on the judge, but normal plans use MS, not Marlin. A9 and DF validation remain active when MS is present. The all-bucket mock run kept every no-failure cold plan identical to its original/o10j plan.
- With MS present, `_cold_chain` removes every route that could enter Marlin and appends `_board_moe`; a failed chain or unexpectedly selected Marlin route becomes `_board_moe` (`:11251-11272`, `:11303-11316`). With MS absent, the chain is empty and no layer snapshot runs.
- Cold prepare never builds the SAFE_PLAN reference, including when `SELF_CHECK_LOCAL=True`. `_a9_gate` skips and clears A9 routes only when MS is absent and Marlin is cold (`:8977-8982`). When MS is present, A9 still executes the MS plans.
- Static call-site inspection found only one `_experts_marlin` call, in `_layer`. All tuning sweeps that could otherwise reach `_layer` are disabled, so the remaining prepare layer calls are A9 and the plain/CZ warm-ups covered by these guards.

## Other disclosed unguarded paths

- `_marlin_bank` (`:12161-12183`) still invokes `gptq_marlin_repack` through `prepare_moe_nvfp4_layer_for_marlin`. That is a separate small JIT module (about 6 s as measured by the implementer), not `moe_wna16_marlin`; it does not recreate the approximately 217 s build.
- All sweep-enable flags are False: `TUNE`, `_ms_TUNE`, `TUNE3`, `TUNE3B`, `TUNE3C`, `TUNE4`, `TUNE5`, `TUNE8`, and `TUNE11`. Adopt/budget constants do not enable the sweeps.
- `_synthetic_input`'s `get_scheduler_metadata` (`:11127-11136`) is an SGLang FlashAttention scheduler call, not a MoE Marlin entry point, and its exceptions are caught. It adds no MoE JIT path.

## Validation results

- `o13/test_marlin_guard_o10k.py`: **ALL PASS** on both CZ and plain twins. This covered the U1-U8 guard cases, warm/cold fallback success and failure injection, missing MS, missing FA3/Marlin, `SELF_CHECK_LOCAL`, and A9 gating. Since the suite is fully mocked, it was run on CPU under `dev/gpurun` with only its unused device sentinel changed to CPU.
- The same mock matrix with `BUCKETS` expanded to all seven token buckets: **ALL PASS**. This adds explicit all-bucket no-failure plan-preservation and failure-path coverage.
- Real GPU `local_check.py --graph --cases tests` on the exact CZ file: **13/13 PASS, every graph PASS, ALL OK**.
- Real GPU `r4/stress.py --reps 20` on all 12 scored shapes: **0/20 bad on every shape, 240/240 reference-checked graph replays passed, ALL OK**. Each replay used a fresh input, an L2 flush, and the reference check. Prepare logs showed all eight A9 checks passing and the DFL checks running/passing with MS present.
- `o13/fault_inject_o10j.py --where k1 --trials 3`: **ALL PASS**. Every injected fault fired, bucket 128 fell back to DF-off, all 32 release counters were zero after the handler, and the victim DFL result had relative L2 `0.000e+00` versus DF-off.
- The same fault injection with `--where combine --trials 3`: **ALL PASS**, with the same zero-counter and exact-victim results.

Local real-GPU coverage used the available RTX 5070 Ti environment, which lacks SGLang Marlin; the judge-only cold-Marlin behavior is covered by the mock matrix and static call-path review above. No `okc` command was run. The exact-file judge check remains the orchestrator's queued job `41ad4f5f68214f10`.
