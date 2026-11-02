# FA3-only prefill derivative

Written 2026-11-02 11:35 UTC, after reading `date -u`.

Candidate: **`cand_keell_pf.py`, md5 `0832d9c1954913b35935199895019b46`**.
Input: `cand_keell_px.py`, md5 `59510448ba066db12761b3f1b956f357`.
The input and the board file were read only and their hashes were rechecked.

## Changes and reproduction

Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python problems/prefill_layer/pubbase_20261102/keell/make_cand_keell_pf.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python problems/prefill_layer/pubbase_20261102/keell/verify_pf.py
```

The generator requires the complete pinned px md5, applies assertion-guarded edits, and writes only the new pf file. Attribution, LICENSE and NOTICE are retained. Its input is px, including `ZH_EXACT=True`, rather than the earlier p file.

- `kernel_fn` calls `_attention_norm_gate(data, q8.view(FP8), qkv, cfg)` directly for every config (`cand_keell_pf.py:844`). `_attn_variant` unconditionally returns `None` (`:742`), `_zh_ok` unconditionally returns `False` (`:830`), and all ZH class switches are false. Stale/custom selections in supplied state cannot override this route.
- Removed ZH CUDA/C++ source, its import-time build thread, its launcher and its prepare validation. Removed the other custom attention implementation's CUDA, host wrappers, exports, initialization, synthetic validation/tuning, staging and selection. No custom attention TU or custom attention kernel is built, including as part of the main extension.
- FA3 is required. `prepare` fails before compilation if FA3 is absent (`:395`), and `_attention` also fails closed (`:713`). The inherited synchronizing FP32 attention helper remains an uncalled definition; no route selects it.
- Q/K preparation and both its CUDA and Triton BF16 boundaries are unchanged. Normalized Q/K are BF16 before RoPE; completed RoPE is BF16 before FP8 E4M3; scaled K/V pass through BF16 before the FP8 cache stores. The qkv GEMM output remains BF16. FA3's completed attention output is explicitly converted to BF16 before output norm/gate (`:736`), matching `problems/prefill_layer/baseline.py:312`. The norm/gate Triton kernel and its BF16 output are unchanged.
- **R1 applied:** `silu_fast` now returns `x / (1.f + expf(-x))` (`:1499`). This is a one-helper replacement. The inherited BF16 gate/up round-trips and BF16 product stores in both MoE epilogues remain (`:1718`, `:2127`). `--use_fast_math` remains inherited, so this removes tanh and negative-tail cancellation; it does not assert correctly rounded transcendental arithmetic.
- Dense GEMMs, Lt sources/tuning, MoE layout, non-attention launch structure, router overlap, residual boundaries and the full weight-ring reader fence remain. The retained CUDA prefix is byte-identical to px apart from the SiLU helper. Both Lt source strings and 25 retained Python functions are unchanged, as checked in `verify_pf.json`. The non-attention suffix of `kernel_fn` is unchanged.

The long algorithm narrative inherited from upstream still describes its original optional attention paths; the NP-PF header and implementation above define this derivative's behavior.

## Attention routes

All rows are source-established routes, not GPU execution measurements. FA3 uses causal attention, `(2047, 0)` on sliding layers and `(-1, -1)` on full layers. Full attention visits the whole context; sliding attention visits the whole 2048-token window. Page layout, sequence lengths, optional K/V descales and scheduler metadata are passed through the existing FA3 call.

| Scored load | B | q_len | ctx | layer | pf route | hard2b pinned route / splits |
|---|---:|---:|---:|---|---|---|
| turn 1 | 1 | 753 | 80000 | sliding | FA3 + BF16 output + norm/gate | v8 / 2 |
| turn 1 | 1 | 753 | 80000 | full | FA3 + BF16 output + norm/gate | v43 / 2 |
| turn 4 | 4 | 753 | 80000 | sliding | FA3 + BF16 output + norm/gate | v8 / 1 |
| turn 4 | 4 | 753 | 80000 | full | FA3 + BF16 output + norm/gate | v43 / 1 |
| first turn | 1 | 16384 | 0 | full | FA3 + BF16 output + norm/gate | v43 / 1 |
| first turn | 1 | 16384 | 32768 | sliding | FA3 + BF16 output + norm/gate | v8 / 1 |
| first turn | 1 | 16384 | 32768 | full | FA3 + BF16 output + norm/gate | v43 / 1 |
| first turn | 1 | 16384 | 65536 | full | FA3 + BF16 output + norm/gate | v43 / 1 |

All scored pages are size 1. Hard2b split counts were evaluated from its actual Python selector/split functions at 132 SMs, without importing it. They assume its fixed picks pass prepare validation. The saved board log confirms those variants passed validation (`problems/prefill_layer/rebase/profiles/cand_vj_hard2b.7ea4a2e9681a419c.log:16`).

The five test families also use FA3: `(B,L,ctx,layer)` = `(1,300,0,sliding)`, `(1,753,3000,full)`, `(2,753,2500,sliding)`, `(3,200,5000,full)`, `(1,4096,4096,sliding)`. The outlier/page-64 case and non-power-of-two nearby pages cannot select a custom implementation. Source probes exercised **229 configs**, including nearby lengths, B=1/2/4/5, pages=1/3/64, both full/sliding, and deliberately stale state selecting custom attention. More generally the direct call has no shape-dependent custom branch.

## Local checks and compile effect

MEASURED: `py_compile` and AST parsing PASS. `verify_pf.py` executes the actual `kernel_fn` attention prefix with CPU spies, verifies qkv -> QK prep -> FP8 view -> FA3 norm/gate ordering, and checks source preservation. This is not a numerical GPU test.

The requested unchanged preflight was run once, under the default 8 GB `dev/gpurun` cap and shared lock, with `MAX_JOBS=1`, `--jobs 1`, `OKC_SKIP_STALE_LOCK_CLEANUP=1`, Python bytecode writes disabled, and TMPDIR inside this directory. The memory guard ran after acquiring the shared lock: **MemAvailable 18,697,776 kB**, above the 10 GiB requirement (`preflight_pf.log:1-8`).

```bash
MAX_JOBS=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 PYTHONDONTWRITEBYTECODE=1 \
TMPDIR="$PWD/problems/prefill_layer/pubbase_20261102/keell/.pf_tmp" \
dev/gpurun bash -c '
set -eu
date -u
available_kb=$(awk "/^MemAvailable:/ {print \$2}" /proc/meminfo)
printf "MemAvailable_kB=%s MAX_JOBS=%s\n" "$available_kb" "$MAX_JOBS"
if [ "$available_kb" -lt 10485760 ]; then exit 76; fi
exec .venv/bin/python dev/tools/preflight.py problems/prefill_layer/pubbase_20261102/keell/cand_keell_pf.py --base problems/prefill_layer/pubbase_20261102/keell/cand_keell_px.py --jobs 1
'
```

| Device compile/screen | MEASURED seconds | Kernels |
|---|---:|---:|
| pf main extension | 8.889 | 31 |
| px ZH exact extension, baseline only | 8.6 (rounded log) | 12 |
| px main extension, baseline only | 11.2 (rounded log) | 46 |

The entire comparison took **30.184 s**. Actual ledger: **one preflight invocation, three nvcc device compilation calls, one nvcc version query, maximum compiler concurrency one, zero GPU executions, zero full extension builds**. The candidate itself requests one device TU rather than px's two; its main TU no longer instantiates the custom attention kernels. These are local device-compile/screen times, including tool work, not complete cold prepare times. Complete prepare still includes host compilation/linking, weight repacking and Lt tuning. **CLAIMED prepare improvement:** remove the ZH build/join and both custom-attention validation/tuning paths; total judge prepare savings remain UNKNOWN because px overlapped its import-time ZH build with other work.

**Raw preflight verdict: WARN, exit 2. Do not report it as an overall PASS.** All three device builds succeeded. Its only nine flags say `SETMAXREG disappeared with the kernel` for intentionally deleted `okc_attn` kernels. No retained-kernel warning was emitted. The unmodified receipt is `cand_keell_pf.preflight.json`; `preflight_pf_interpretation.json` records this classification without suppressing warnings. Four gated/fused MoE kernels grew by 120-208 SASS instructions with direct SiLU, below the screen's growth threshold; the QK kernels have differing SASS bytes but matching counts. This does not prove identical runtime or numerics.

Not tested: host pybind linking, host-only Lt build, slow-scale `MOE_FAST_SCALE=0` device build, full prepare, FA3/Triton runtime, correctness, fresh-thread behavior, graph capture/replay, 2000-replay soak, timing or serving. No okc, git, box, installation, external message or child agent was used. No existing board file was changed.

## Read-only hard2b precision audit

Target: `h200/candidates/prefill_layer/board1030_hard2b/cand_vj_hard2b.py`, md5 **`ee8a93c75a106333db0f57da9adab355`**. Line numbers below refer to that file. This is a scoped source audit of the requested patterns, not a complete compliance certification or an organizers' ruling.

| Pattern | Finding / locations | Scored reachability |
|---|---|---|
| FP16 split-KV partial O (px B1) | **Absent.** Workspace is FP32 (`:7007-7009`); the struct holds `float* ws` (`:3950`); partial O is stored as `float2` with FP32 max/sum (`:5638-5644`). Merge kernels consume `const float*` (`:6057`), including the unused stream-K family (`:5962`). | B1 does not apply. Two-way KV splitting is selected for B1/L753 sliding and full, but their partials are FP32. Other scored rows are unsplit. |
| FP8-P-derived softmax denominator (px B2) | **Present.** V includes an E4M3 ones row (`:3812`, `:3904`); P is rounded to E4M3 (`:3981-3986`, `:4530-4533`); the same N72 PV MMA accumulates column 64 as the denominator (`:3654-3660`, `:4774`); `lA/lB` are read from `o[32]/o[34]` (`:5628`). No independent pre-FP8 denominator is computed. | **All eight scored shapes**, under the validated v8/v43 picks. This is the same conservative-policy blocker as px B2. FP32 accumulation does not undo rounding of its P inputs. |
| FP16 QK accumulation / softmax intermediates (px B3) | **No active scored instance found.** QK uses `.f32.e4m3.e4m3` WGMMA into float arrays (`:3633`, `:4117-4135`, `:5567`). The active v8/v43 exponential paths use FP32 `exp2f` (`:4262`, `:4552`). An alternate half2 helper exists, discussed next. | Neither scored v8 nor v43 selects an FP16 QK accumulator or half2 exponential path. |
| `ex2.approx.f16x2` on scores | **Present as an alternate helper, inactive for scored picks.** `exp2_e4m3x4` converts scaled FP32 scores to half2, runs half2 exp, then packs E4M3 (`:3995-4004`). Its only callers are guarded by `if constexpr (EXPMODE < 0)` (`:4229-4236`). Every default launch, including v8/v43, has nonnegative EXPMODE (`:890-910`); there is no launch with EXPMODE=-1. | **No scored shape reaches it** in this exact board file. Its mere textual presence is not evidence of active score quantization. |
| tanh SiLU | **Present and active.** `silu_fast` uses FP32 `tanh.approx.f32` (`:1113-1117`). Gated GEMM1 epilogues call it (`:1422`, `:1956-1957`), including the fused/persistent MoE path selected for both size classes (`:262-263`). | **All eight scored shape families** exercise it for local expert work. This is the R1 risk, distinct from FP16 tensor intermediates. |

The builder audit's summary that our board has none of the attention denominator concerns must not be carried forward: **hard2b has the FP8-derived denominator on scored paths.** Conversely, its half2 exp helper is not selected on those paths. The existing board row or passing checks do not settle the conservative-policy question for Yannic. No withdraw or board action was taken.

## CLAIMED runtime cost versus px

**Incremental runtime per shape and total score change: UNKNOWN.** There is no exact px versus FA3-only timing pair in the inspected artifacts. `h200/candidates/prefill_layer/` contains no saved judge profiles; `dev/kb/prefill_layer.md` contains no applicable FA3/ZH pair and its active-board summary is older. The saved hard2b judge profiles under `problems/prefill_layer/rebase/profiles/` show our other custom attention, not ZH exact or FA3 in isolation. SGLang whole-layer times cannot be substituted for FA3 attention time.

CLAIMED cost mechanisms: FA3 materializes completed attention before the separate norm/gate launch, whereas ZH fuses that epilogue; removing ZH also removes its full-context gather and any selected FP16-partial/merge traffic. FA3's own split scheduling and partial storage differ. These changes can offset one another, so neither a signed net delta nor a fixed slowdown percentage is defensible. Direct exp-SiLU may cost more instructions, but its net MoE runtime cost is likewise UNKNOWN.

For scale only, the following numbers were extracted by script into `cost_context_pf.json`. The historical forward duration is **MEASURED in that old profiler**, can include waits, and excludes separate gather/combine. It is not a clean attention latency, an estimate of px, or an additive layer-time component. In particular profile 1's forward (348.4 us) and combine (348.6 us) overlap; summing them would double-count waiting.

| B / q_len / ctx / layer | Historical hard2b forward GPU duration (us) | CALCULATED ideal time for added BF16 attention write+read (us) | CLAIMED pf-minus-px runtime |
|---|---:|---:|---|
| 1 / 753 / 80000 / sliding | 20.4 | 0.643 | UNKNOWN |
| 1 / 753 / 80000 / full | 348.4 | 0.643 | UNKNOWN |
| 4 / 753 / 80000 / sliding | 62.7 | 2.570 | UNKNOWN |
| 4 / 753 / 80000 / full | 1358.0 | 2.570 | UNKNOWN |
| 1 / 16384 / 0 / full | 833.9 | 13.981 | UNKNOWN |
| 1 / 16384 / 32768 / sliding | 304.3 | 13.981 | UNKNOWN |
| 1 / 16384 / 32768 / full | 3805.2 | 13.981 | UNKNOWN |
| 1 / 16384 / 65536 / full | 6713.8 | 13.981 | UNKNOWN |

Historical source: `problems/prefill_layer/rebase/profiles/cand_vj_hard2b.7ea4a2e9681a419c.txt`, forward rows at lines 26, 43, 67, 78, 100, 119, 133, 152; corresponding JSON `profiles[].report` is the extraction input. The byte estimate is `T * 1024 * 2 bytes * 2 transfers / (4.8 TB/s)`. It assumes all those transfers reach ideal HBM bandwidth, is not a measured latency or a net lower bound on the derivative's slowdown, excludes launch overhead, and ignores gather/split/algorithm savings and L2 effects. No new timing run was conducted.
