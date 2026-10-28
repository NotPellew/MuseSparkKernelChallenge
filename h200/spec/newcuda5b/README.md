# NEWCUDA_5b — measuring NEWCUDA_5's top runtime-feature claims on our real submitted files

Source of the claims: `dev/research/NEWCUDA_5_runtime_features_gemini_2026-10-28.md` (Gemini, 2026-10-28).
Targets: `problems/decode_layer/rebase/cand_vj_np2b.py` (submitted decode) and
`problems/attention_decode/rebase/cand_vj_hard3.py` (submitted attention). **Work on copies only** — neither
candidate is modified; `make_copies.py` writes `patched/dec5b.py` and `patched/attn5b.py`.

Everything here is labelled **MEASURED** (our own job / probe / file, with the artefact named) or **CLAIMED**
(the model doc's own statement, not yet reproduced by us). Nothing has run on the H200 yet: the MEASURED items
below are from the local sm_120 probe (`h200/spec/newcuda5b/graph_edge_audit.py --selftest` code path) or from
reading the real files; the H200 numbers come from the queued jobs.

## Files

| file | what it is |
|---|---|
| `graph_edge_audit.py` | **job 1.** Captures np2b's `kernel_fn` the way the harness does, dumps the graph with `cudaGraphDebugDotPrint` (via `CUDAGraph.debug_dump`, `keep_graph=True`), and classifies every consecutive kernel pair as FULL or PROGRAMMATIC from `cudaGraphGetEdges` (the `.dot` is the human record). Also runs two self-tests: a 2-kernel PDL probe, and a cluster-2 kernel launched with no / Spread / LoadBalancing scheduling attribute. |
| `make_copies.py` | generates the patched copies (asserts each anchor appears once, prints the diff). |
| `patched/dec5b.py`, `patched/attn5b.py` | the copies job 2/3 measure. Env-gated: `NP5B_SPREAD` (0 off, 1 Spread, 2 LoadBalancing), `NP5B_CARV` (-1 off, else carveout %), `NP5B_TAG` (extension-name suffix so each arm gets its own build). With `0` / `-1` the copy *is* the A/A control. |
| `ab5b.py` | **jobs 2/3.** Team A/B protocol: one process = one block, A and B prepared in it, per-shape CUDA-graph replay with a 256 MB cold-L2 read before every replay, A/B order swapped per rep, empty-graph cost subtracted. Emits `blocks → shape → {A, B}` JSON for `dev/tools/abstat.py`, plus a `load <name>` view whose geomean *is* the judge's per-load metric (46×sliding + 16×full). |
| `smoke_build.py` | compile-only smoke: builds the copy's extensions for sm_90a (capability faked to (9,0)) with the patched branches enabled. |

## Job 1 — graph edge audit (cheapest, first)

Question: does the judge's capture really produce only coarse (full-dependency) edges, as NEWCUDA_5 claims, so
that programmatic edges would be an unexploited +0.5…+1.2 % (**CLAIMED**)?

**MEASURED locally (RTX 5070 Ti, sm_120, torch 2.14.1+cu130, CUDA runtime 13.0, `graph_edge_audit.py` selftest):**

| capture | edge recorded by `cudaGraphGetEdges` |
|---|---|
| 2-kernel chain, no PDL attribute | `type=0, from_port=0` → **FULL** |
| same + `cudaStreamUpdateCaptureDependencies(..., type=Programmatic, from_port=Programmatic)` | `type=0, from_port=0` → **still FULL** (the call returns `cudaSuccess` and does nothing) |
| same, both kernels launched with `cudaLaunchAttributeProgrammaticStreamSerialization=1` | `type=1, from_port=1` → **PROGRAMMATIC, with no capture-dependency call at all** |

So the doc has the mechanism backwards for our toolchain: capture **does** emit programmatic edges by itself, and
only for launches that already opt into PDL; `cudaStreamUpdateCaptureDependencies` alone does not create one.
`cand_vj_np2b.py` already launches several stages with `programmaticStreamSerializationAllowed=1` (`_pdl(T)` in the
glue kernels, the ATT7 `pdl` flag, `g_okc_pdl` for `moe_fused`), so the interesting number is **how much of the
graph is already programmatic** — that is what the job measures per consecutive pair, for 3 loads × 2 layers.
If most edges are already programmatic, candidate 2 is already taken and its claimed +0.5…+1.2 % is not available.

## Job 2 — cluster scheduling policy = Spread on every cluster launch

Sites patched (all `cudaLaunchAttributeClusterDimension` launches):
`dec5b.py` S1 the submitted decode attention (ATT7, live), S2 `sk2` (skinny split-K dense GEMM, live), S3 `gq`
(wide TMA GEMM, live), S4 `qbig` (prepare-only tuner on an H200); `attn5b.py` S1 the attention launcher (live).
Attribute: `cudaLaunchAttributeClusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread` (1).

**MEASURED locally (`graph_edge_audit.py` csp selftest, sm_120):** a cluster-2 kernel's captured graph records
`cluster scheduling policy preference = 1` (Spread) **with no attribute at all**, `1` with an explicit Spread, and
`2` when asked for LoadBalancing (so the field really tracks the attribute). Read: on this driver the effective
default already *is* Spread, and NEWCUDA_5's premise ("default policy = LoadBalancing", **CLAIMED**) does not hold.
The A/B on the H200 settles it for the judge's driver; the `spread-lb` arm (LoadBalancing) is the sensitivity check
that proves the attribute is live in the timed graph. Expected outcome: NOISE.

## Job 3 — preferred shared-memory carveout on the "small helper kernels"

**MEASURED (reading the real files):** the kernels NEWCUDA_5 names — `_routing_kernel`, `_row_norm_kernel`,
`bnd::attn_bnd` — **do not exist in `cand_vj_np2b.py`**. They are from the older
`h200/calib/decode/cand_final_v2.*.py` candidate (and the `h200/dev1028/o3*` profiling vocabulary), so that part of
the doc was written against a file that is not the submitted one. What the submitted decode file actually launches is
Triton glue (`_qk_prep`, `_attn_split`/`_attn_combine`, `_gemm_o`/`bnd*`, `_route*`) plus the CUDA extensions.

Carveout is therefore applied where it is reachable and relevant: `cudaFuncAttributePreferredSharedMemoryCarveout`
(the doc's own "function attribute in prepare()" form) on every kernel whose one-time attribute block we already
touch — ATT7's four attention instances, `moe_fused<false/true>`, and the bf16-projection TU's `gemm90`, `gemm_sn`,
`wide`, `sk2`, `gq`, plus `qbig`. Triton kernels cannot be reached by a launch attribute from Python without
patching Triton's launcher, and the doc's named "helpers" do not exist — both are recorded as gaps, not silently
skipped. Arm measured: `NP5B_CARV=0` (100 % L1) everywhere; the driver still overrides it upward for kernels that
need more smem, so this is the "give the streaming side the whole SRAM" extreme.

## Local smoke results (MEASURED, 2026-10-28, this box, sm_120 / CUDA 13.4 nvcc / torch 2.14.1+cu130)

| check | result |
|---|---|
| `py_compile` on all four scripts + both copies | OK |
| audit tool on a synthetic 3-kernel graph | 3 nodes, 2 edges, both FULL, `.dot` == runtime edge count, parser OK |
| audit `--selftest` (2-kernel PDL probe) | table above: no-PDL → FULL, capture-update-only → FULL, PDL → PROGRAMMATIC |
| audit csp selftest (cluster-2) | no attribute → 1 (Spread), Spread → 1, LoadBalancing → 2 |
| `smoke_build.py patched/attn5b.py` (sm_90a, SPREAD=1 CARV=0) | attention TU built, 25 s |
| `smoke_build.py patched/dec5b.py` (sm_90a, SPREAD=1 CARV=0) | att7 25 s, bfp/gemm/wide/sk2/gq 14 s, moe 27 s, qbig 2 s — **SMOKE BUILD OK** |
| `ab5b.py` plumbing (timer/paired/JSON/abstat) | abstat accepts the block JSON and returns a verdict |

Not smoke-tested locally, by design: the two files' real `prepare()`/`kernel_fn` on this box — the candidates are
compiled for sm_90a (wgmma, clusters), which this sm_120 GPU cannot run; jobs 1-5 exercise them on the H200.

## Reproducing

```bash
# job 1 (exclusive lane, ~6 min)
python3 h200/spec/newcuda5b/graph_edge_audit.py --out h200/results/spec/newcuda5b/edges
# jobs 2/3 (exclusive lane; AB5B_* env tunes blocks/budget)
python3 h200/spec/newcuda5b/make_copies.py
python3 h200/spec/newcuda5b/ab5b.py run --arm spread   --problem dec
python3 h200/spec/newcuda5b/ab5b.py run --arm spread   --problem attn
python3 h200/spec/newcuda5b/ab5b.py run --arm carveout --problem dec
# verdict: dev/tools/abstat.py on h200/results/spec/newcuda5b/ab_*.json (+ the .loads.json judge-metric view)
```

Local smoke (no GPU lock needed for the compile part):

```bash
python3 -m py_compile h200/spec/newcuda5b/*.py h200/spec/newcuda5b/patched/*.py
OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python h200/spec/newcuda5b/smoke_build.py h200/spec/newcuda5b/patched/attn5b.py
OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python h200/spec/newcuda5b/smoke_build.py h200/spec/newcuda5b/patched/dec5b.py
```
