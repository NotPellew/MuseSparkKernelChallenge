# R-S (Sol), round-6 delta review

Written after `date -u`: 2026-11-03 08:23:40 UTC.

**Box-batch verdict: BLOCKED. Rule A verdict: UNSOUND as implemented and justified.**

Two blockers follow. The subnormal diagnosis has substantial supporting evidence; the problem is the claim that its admission test excludes shared numerical bugs. This review does **not** find that the unchanged M0b kernel has the synthetic bug below.

Scope: round 6 versus frozen `reviewed_r5/`; CPU-only, isolated Python; existing H200 and sm_120 receipts read offline. No OKC, Git, box/VM, installs, GPU execution, compiler launch, or child agents. No Kimi review output read. Only this review file was written in the repo.

## Blockers

### B-R6-1 — P1: stock rounding can erase a shared oracle/kernel error, so both admission conditions can pass a wrong result

Locations: `serving/m0_20261103/box/m0_box.py:552`, `:556`, `:591`, `:593`, `:597`; the incorrect assurance is in `serving/m0_20261103/box/README.md:97`. The new must-FAIL fixture at `serving/m0_20261103/tests/box_fixtures_cpu.py:669` tests only a bug that **survives** stock rounding.

`stock_scale_models` reuses the module's `_dequant` and `_bf16`. Identity between its exact output and the module oracle therefore does not independently validate those operations. More fundamentally, BF16 rounding at stock's scale is many-to-one: a wrong accumulator can round to exactly the same stock value as the correct accumulator. It does not follow that a shared bug prevents the stock-scale model from reproducing stock.

**MEASURED independent CPU counterexample**, using the actual module's five oracle functions extracted by AST and the actual round-6 `stock_scale_models`, with the real dimensions (32 experts, hidden/intermediate 4096, T32):

- A legal synthetic NVFP4/BF16 construction produces a SiLU product of `9/256`. Down-projection block scales are `2^-9` on 820 output channels and 16 elsewhere; only one input feature contributes. Global scales and norm effective weights are one.
- Inject an intentional shared decoder error: multiply the first 820 down-projection rows by `10/9` in `_dequant`, and let the synthetic wrong kernel return the resulting wrong oracle. Both module and box models inherit that helper error. This is deterministic scale corruption, with affected final output lanes about 11.19% high, rather than accumulation-order variation.
- On those channels the correct down accumulator is `1.125 * 2^-14`; the wrong one is `1.25 * 2^-14`. Stock's first rounding sends **both** to `1 * 2^-14`. The subsequent norm and BF16 output preserve the stock-model identity.

| Metric | MEASURED CPU mutant |
|---|---:|
| reimplemented oracle vs module oracle, bit share | 1.0 |
| wrong stock-scale model vs correct stock-scale model, bit share | 1.0 |
| wrong kernel vs its wrong oracle, batch / worst-row L2 | 0 / 0 |
| wrong kernel vs stock-model output, batch L2 | 1.3666552569068407e-5 |
| wrong kernel vs stock-model output, worst-row L2 | 1.3666552569067511e-5 |
| wrong kernel / wrong exact oracle vs stock-model output, bit share | 0.7998046875 |
| round-6 bit floor | 0.6998046875 |
| round-6 verdict / round-5 verdict | PASS / FAIL |

The stock comparator in this CPU counterexample is the correct stock-rounding model, **not an executed Marlin GPU kernel**. That suffices to disprove the admission argument even in its favorable case of a perfect stock model. All new comparison shares were computed from tensors, not simply supplied as favorable constants. The complete numerical pipeline includes both GEMMs, SiLU, post-expert norm and BF16 output.

I also placed the measured mutant case into an otherwise clean full **453-case metric fixture**: round 6 returned `PASS, []`; round 5 returned FAIL on that case's bit gate. This checks the unchanged inventory and per-configuration median gates as well. It is a mutation test of the validator, not a claim that 453 synthetic kernel executions occurred. The appendix reproduces the tensor counterexample without importing or executing the CUDA module.

**Concrete fix:** keep the r5 floor until admission uses a separately trusted arithmetic reference. Implement and validate checkpoint decoding and BF16 boundaries independently of the candidate module, derive both the exact and stock-scale models from that reference, and require the independent exact result to match the module oracle per case before relaxing. Add this shared decoder-scale mutation as a must-FAIL test, including the full inventory. A stock-bit floor alone, or an extra M0b-to-its-own-oracle comparison, cannot fix this shared-error case. Correct the README's universal assurance. The reference and rounding proof need to be reviewable independently, rather than assuming any shared error must survive the stock quantizer.

### B-R6-2 — P2: the timing clock rule accepts an incomplete serving-size inventory

Locations: `serving/m0_20261103/box/m0_box.py:1545`, `:1546`, `:1589`, `:1646`, `:2034`, `:2219`.

The final predicate requires only a nonempty list of serving buckets, not all of `SERVING_T`. `--sizes` accepts a subset, and neither the timing stage nor summary authenticates the required size inventory.

**MEASURED CPU proof:** `clock_rule([T8_block_with_30_clean_rounds], local=False)` returns VALID with `per_T` containing only T8. Running the actual `stage_timing` with inert CUDA/Timer/ClockReader substitutes and `sizes=(8,), rounds=30, prefill_rounds=0` returns REPORT and a valid median, also with only T8. T32/T128/T256 have no rounds. `stage_status` checks the aggregate `clock_rule.verdict` alone, so it does not repair this omission. The shipped nonlocal launcher currently uses defaults containing all sizes; the exposed stage path and its summary are still fail-open against the stated qualification rule.

**Concrete fix:** on nonlocal runs require every required serving T exactly once, with at least `max(20, ceil(0.5 * rounds))` clean rounds for each. Reject missing/duplicate serving buckets before issuing REPORT. Have summary validate the same inventory and counts against the recorded shapes/per-T records. Add missing-one, only-one and duplicate-bucket must-FAIL fixtures. Preserve the explicitly reduced local plumbing inventory.

## Rule A: implementation checks and diagnosis

For valid bit shares in [0,1], the formula and its two per-case conditions are implemented as proposed. `numerics_verdict` recomputes the floor at `m0_box.py:1164`; it does not trust the stored `stock_bit_floor`. Nonidentity of the reimplementation or insufficient stock-model agreement restores the r5 floor. Missing round-6 fields additionally fail the inventory. The model cache is scoped to the weight/offset block and keyed by variant/kind/offset/case; sharing the same reference between Arm A configurations is appropriate for identical inputs and weights.

**MEASURED CPU:** 37,044 combinations of valid shares/reimplementation states matched the proposed formula exactly, with no floor above r5. Twelve missing/NaN/infinite-field probes restored r5. This establishes “never stricter” for the **bit floor**; the new required-field inventory can intentionally fail an old r5 record.

The unchanged batch, row, expert, zero/nonfinite, per-configuration median and inventory checks remain in place. They bound aggregate errors relative to the assumed oracle; they do not establish the cause of small errors or independently establish that oracle's correctness. B-R6-1 gives a concrete new acceptance relative to r5 despite all of them passing.

**Malformed measurements:** scalar NaN/empty-comparison means cannot lower the floor: `stock_bit_floor` checks finiteness and falls back (or returns a NaN floor for invalid stock A/A, which fails comparison). There is no range/type contract beyond numeric finiteness: a supplied `oracle_marlin_bit_equal=-1` produces floor -1.1 and PASS; supplied reimplementation share 1.1 is treated as identity. Also `bit_equal` at `m0_box.py:494` reinterprets any dtype as int16: all-ones versus all-twos tensors return bit shares 0.5 in FP32 and 0.75 in FP64, rather than the BF16 result 0.0. **MEASURED CPU.** In the present producer path both model outputs and the module oracle explicitly end as BF16, and normal inputs are nonempty, so I did not find a current wrong-dtype/negative-share production path. Add shape, BF16, nonempty and [0,1] checks as hardening; identity should require exactly 1.0. These are separate from the genuine shared-model counterexample.

### Offline H200 cross-check

All numbers below are **MEASURED by parsing existing H200 JSON**, not newly executed GPU results. Source prefix: `h200/results/m0qual_20261103T065326Z/02_numerics/run/stage_numerics.json`; the source line identifies each default-config case at offset 96.

| Case | JSON line | M0b/oracle bit share | M0b/Marlin bit share | `oracle_vs_marlin` L2 |
|---|---:|---:|---:|---:|
| board, x2^-8_T32 | 8942 | 0.9853515625 | 0.9881591797 | 3.9835846181e-4 |
| early, x2^-8_T32 | 18661 | 0.9821166992 | 0.9760894775 | 4.4549296193e-4 |
| late, x2^-8_T32 | 19803 | 0.9808197021 | 0.8846435547 | 8.7581483059e-4 |
| late, T1 | 18803 | 0.9309082031 | 0.9304199219 | 7.4524580883e-5 |

The two failures are the same late scaled case in default and swapped configurations, not two different numerical cases. Stock A/A bit share is 1.0 for the listed cases. The late scaled case has vs-oracle batch/row `6.7580093992e-4 / 1.3072116451e-3`, and vs-stock batch/row `8.8638648979e-4 / 1.8807266570e-3`. The builder's failing-case numbers reproduce.

**MEASURED from retained sm_120 receipt**, `serving/m0_20261103/tests/out/stock_subnormal_probe.json:3507`: exact-model/stock bit share `0.873504638671875`; stock-scale-model/stock `0.9931869506835938`; flushing model `0.611297607421875`; down-GEMM subnormal share `0.30124080882352944`. Its element counts reproduce the claimed explanation: 15,777 of 16,580 exact/stock disagreements are recovered by the stock-scale model (95.1568%). These are existing local measurements, not a fresh reproduction of stock Marlin during this review.

**MEASURED offline from `numerics_rows.pt` and that receipt:** Spearman of box M0b-to-stock rows with local exact-model-to-stock rows is `0.9342636798`, confirming 0.934. The box M0b-to-stock versus box M0b-to-oracle Spearman is `0.2897539479` with average ranks for ties (README gives 0.291; a minor rank-convention difference). Row 6 reproduces `2.4191913e-5` to the oracle, `1.7813459e-3` to stock, and local model-to-stock `1.7007246e-3`.

The scale-offset explanation also matches the inspected sources: `marlin_utils_fp4.py:55` applies exponent-bias minus 7, and `kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:1534` converts the accumulator before the global-scale multiply at `:1549`. Thus the diagnosis is credible. It does not establish B-R6-1's missing implication.

The H200 r5 JSON does **not** contain exact-oracle/Marlin bit shares or the new model admission fields, and `numerics_rows.pt` retains row distances rather than raw output tensors. Those new H200 metrics cannot be recomputed from these files. From the two recorded M0b bit shares, set inclusion only bounds oracle/Marlin agreement to `[0.8654632568, 0.9038238525]`; a prospective admissible floor would be in `[0.7654632568, 0.8038238525]`. These are calculated bounds, not measured H200 model shares. The claimed H200 admission/pass remains unverified. The completed r5 run remains FAIL; this amendment is prospective and was selected after seeing that failure.

## Clocks, remaining delta and reproduction

Apart from B-R6-2, the new clean masks use the intended inclusive [round-start - 0.25 s, round-end + 0.25 s] window and a global modal SM clock. A required block present with too few clean rounds makes the stage INVALID. The same mask selects every arm and paired ratio; all-round statistics are separate. Correctness-stage numerical verdicts are unaffected by P4 data; summary records it without gating under the accepted switch.

**MEASURED CPU:** the existing single-dip fixture retains 743/1000 clean rounds; the two-dip fixture retains 485/1000 and invalidates its bucket. Persistent caps, off-mode serving buckets and absent NVML reads reject. Injected ClockReader initialization failure makes the actual timing stage INVALID with zero clean rounds and empty clean medians. A later NVML `read()` exception propagates to `main`'s CRASH/exit 4 instead of INVALID/exit 3; it still stops the chain and cannot PASS, but should be classified as INVALID while retaining partial clock/timing evidence.

I compared every existing non-review file in the frozen r5 tree: the only changed payload files are README.md, box/README.md, box/m0_box.py, box/run_m0_qual.sh, box/local_preflight.sh and tests/box_fixtures_cpu.py, plus the two manifests. No other r5 payload disappeared or changed. The new probe is diagnostic tooling; its shell script was inspected, not run. The new matrix/preflight/probe receipts were inspected offline.

**MEASURED identity checks:**

- `MD5SUMS_ALL`: `cc928c8ef792733e58132bd6feda1f46`, 169/169 entries match.
- `box/PINS.md5`: `8f0330c705393fcd93654acc48d17b22`, 15/15 entries match.
- Frozen `MD5SUMS_R5`: `830c6a20c921c8cd6b7b380a2c7bbf2a`, 127/127 entries match.
- M0b module `b3c522868335d0232812f2584137616b` and patch `3697f3f7ac2b1b3960c317d26235c69b` are byte-identical to r5. The other supplied delta hashes also match.

**MEASURED fresh verification:**

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-judge/bin/python -I -B serving/m0_20261103/tests/box_fixtures_cpu.py
# BOX_FIXTURES current: 102/102 OK, exit 0
```

`bash -n` passed on both changed box shell scripts and the new probe shell script. The fixture's subprocesses use inert models/inputs and deliberate early-refusal paths; they did not run a server, container GPU job or compiler. Python bytecode writes were disabled. Temporary fixture outputs are outside the repo.

Build-diagnostic changes are appropriately scoped: `ChildOutputs` records the original extra-build output, and the rewritten failure fixture confirms one build child and the full original compiler message. The former diagnostic rebuild is gone. Existing retained build-matrix JSONs each have 12/12 successful entries and their per-build logs, plus run.log; this verifies the receipts, not fresh compilation. `local_preflight.sh` now copies those receipts to a new requested directory and checks the new model/clock fields. I did not rerun that GPU preflight.

## Residual risks / nonblocking limitations

1. Model-comparison tensor contracts and scalar share ranges need hardening as described above; invalid values outside the current producer contract should not create an artificial floor.
2. NVML read errors currently become CRASH rather than INVALID. Also the PCI lookup falls back to index zero; appropriate only while this remains the specified single-GPU batch.
3. Endpoint NVML reads are sampled evidence, not continuous clock observation. Sub-round dips can be missed; discarded rounds can change order balance. Keep raw reads, all-round sensitivity and the separate P4 report visible.
4. The rank build-output wrapper at `m0_box.py:682` emits original output after `communicate` returns with nonzero status; a timeout raises before that print. Extra builds retain TimeoutExpired output, but timed-out racing ranks do not have the same complete-output guarantee. This affects diagnosis, not false acceptance.
5. No new H200 numerics/admission, soak, timing or nsys evidence was generated. Real weights, TP8/EP8 collectives, 60-layer token agreement and serving timing remain unqualified. T1 spread being accumulation-order noise is a plausible explanation, not established causally by its percentile or the cross-device comparison.

## Appendix: CPU-only tensor counterexample for B-R6-1

Run from the repo root using the same isolated CPU environment above, feeding the following Python through stdin. It reads source and defines only the oracle functions; it never imports the CUDA-bearing module or launches its kernel. The candidate `K` is intentionally a synthetic mutant. No repository files are changed.

```python
import ast, importlib.util, pathlib, types, typing, torch
r = pathlib.Path('serving/m0_20261103')
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m
B = load('rs_box', r/'box/m0_box.py')
R5 = load('rs_r5', r/'reviewed_r5/box/m0_box.py')
F = load('rs_fixtures', r/'tests/box_fixtures_cpu.py')
p = r/'out_m0b/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py'
tree = ast.parse(p.read_text())
names = {'_dequant', '_bf16', '_oracle_gemm', '_oracle_expert', '_reference'}
env = dict(torch=torch, Optional=typing.Optional,
    _E2M1=(0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.),
    _ORACLE_DTYPE=torch.float64, _STOCK_DOUBLE_ROUNDING=True,
    _HIDDEN=4096, _INTER=4096, _LOCAL_EXPERTS=32, _POST_NORM_EPS=1e-8)
def compile_functions(selected, namespace):
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in selected]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(p), 'exec'), namespace)
compile_functions(names, env)
good = types.SimpleNamespace(**env)
bad = dict(env)
def corrupt_decode(codes, scales, global_scale):
    w = env['_dequant'](codes, scales, global_scale)
    if codes.shape == (4096, 2048):
        w[:820] *= 10.0/9.0
    return w
bad['_dequant'] = corrupt_decode
compile_functions(names - {'_dequant'}, bad)
wrong = types.SimpleNamespace(**bad)
gc = torch.zeros((32, 8192, 2048), dtype=torch.uint8)
gc[0, 0, 0] = gc[0, 4096, 0] = 2  # E2M1 +1 on one gate/up feature
gs = torch.ones((32, 8192, 256), dtype=torch.float8_e4m3fn)
dc = torch.zeros((32, 4096, 2048), dtype=torch.uint8)
dc[0, :, 0] = 2
ds = torch.full((32, 4096, 256), 16., dtype=torch.float32)
ds[0, :820] = 2.**-9
ds = ds.to(torch.float8_e4m3fn)
layer = types.SimpleNamespace(gate_up_proj=gc, gate_up_proj_weight_scale=gs,
    down_proj=dc, down_proj_weight_scale=ds)
scale = torch.ones(32, dtype=torch.bfloat16)
norm = torch.zeros(4096, dtype=torch.bfloat16)
fast = types.SimpleNamespace(weights=[None, None, scale, None, None, scale, None, norm],
    local_start=96)
x = torch.zeros((32, 4096), dtype=torch.bfloat16)
x[:, 0] = .25
ids = torch.tensor([[96, 128, 129, 130, 131, 132, 133, 134]], dtype=torch.int32).repeat(32, 1)
tw = torch.zeros((32, 8), dtype=torch.float32)
tw[:, 0] = 1.
M = B.stock_scale_models(good, layer, fast, x, ids, tw)[1]
O = B.oracle(wrong, layer, fast, x, ids, tw)
Ore, Os, _ = B.stock_scale_models(wrong, layer, fast, x, ids, tw)
K = O.clone()
c = F.case(kind='late', case='x2^-8_T32', T=32,
    vs_oracle=B.rel(K, O), row_vs_oracle=float(B.row_rel(K, O).max()),
    oracle_bit_equal=B.bit_equal(K, O), vs_marlin=B.rel(K, M),
    row_vs_marlin=float(B.row_rel(K, M).max()), marlin_bit_equal=B.bit_equal(K, M),
    oracle_marlin_bit_equal=B.bit_equal(O, M),
    oracle_reimpl_bit_equal=B.bit_equal(Ore, O), stock_model_marlin_bit_equal=B.bit_equal(Os, M))
print(B.stock_bit_floor(c))          # 0.6998046875, round 6
print(F.verdict_of(B, [c]))          # PASS
print(F.verdict_of(R5, [c]))         # FAIL: share 0.7998046875 < 0.9
```
