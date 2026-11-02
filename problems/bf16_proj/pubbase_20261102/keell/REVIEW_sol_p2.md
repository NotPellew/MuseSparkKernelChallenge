# G3 delta re-review — Sol

**Verdict: BLOCKED. B1 and B2 themselves are closed; one additional fallback-precision blocker remains (B3 below).**

Reviewed 2026-11-02 11:39:48 UTC. Target: `cand_keell_p2.py`, problem `muse_bf16_proj`.
**MEASURED:** md5 `2b77b9f3e6aa7a54971d25bbc1beac4d` matched before review and after the CPU probes. Base `cand_keell_p.py` remains md5 `f1d6e029069fe3278576d3658e0f8147`.
Candidate references below are to p2. This gates a check only.

## Blocker

### B3 — Raw cuBLASLt heuristic results bypass the COMPUTE_TYPE reduction guard

**Location:** `cand_keell_p2.py:2722-2731`, `:2858-2868`, `:2899-2918`, `:2951-2963`, `:4888-4896`.

The claim that the remaining cuBLASLt fallback only splits K with COMPUTE_TYPE reduction is not established by this source. The guard at `:2766` belongs to **`lt_add` only**. `ltplan()` also inserts results of `cublasLtMatmulAlgoGetHeuristic` directly into `p.algos`. It sets the workspace preference, but neither restricts the reduction-scheme preference nor filters returned algorithms by split count / reduction scheme.

Those heuristic codes are then launched during prepare and can be retained:

- Small-m `_tune` calls `ok(i)` and times every raw heuristic (`:2860-2866`). `ok` checks launch status and relative-L2 only; it does not inspect precision metadata.
- Large-m `_ltsearch` calls `tryc(lay * 100000 + i)` on raw heuristic codes (`:2915-2918`). Although it reads `lt_cfg`, it only puts the tuple in `seen`. It never tests the reduction fields. Only the separate `addc()` branch passes through the guard in `lt_add`.
- A winning raw code becomes `st["lt"][(layer, m)]`, and `_v12` later calls `lt_mm` with that code and a **BF16 output** (`:4891-4895`). `lt_mm` adds no precision guard.

**Why this matters:** the installed authoritative API header documents INPLACE as using the output buffer/type, OUTPUT_TYPE as storing intermediates in the output type, and COMPUTE_TYPE as storing intermediates in the compute type (`/usr/local/cuda/include/cublasLt.h:2058-2076`). It separately documents the heuristic reduction-scheme preference as allowing **all schemes by default** (`:2240-2247`). Thus `CUBLAS_COMPUTE_32F` on the matmul descriptor is not a restriction to FP32 split-K intermediate storage. For BF16 output, the two output-type schemes permit precisely the early partial rounding rejected in B1/B2.

**Concrete trigger:** a heuristic for a retained BF16 cell returns `SPLITK_NUM > 1` with INPLACE or OUTPUT_TYPE reduction, passes the loose numerical check, and wins timing. This path does not need any RQ or uk candidate. It executes in prepare even if a later gv choice supersedes it. With RQ disabled, the scored qkv_gate / pooler / unpooler m=128 cells directly use this LT-or-torch fallback: `_gvprep` only prepares the 1/8/16/32 buckets (`:2262-2263`, `:2592-2605`), and the remaining GX inventory has no non-router m=128 candidate.

**MEASURED CPU control-flow proof:** I AST-extracted the unchanged `_ltsearch` and its pure metadata helpers, supplied a synthetic heuristic code with config `[66, 17, 2, 4, 0, 0, 35, 0, 2]` (split count 2, OUTPUT_TYPE reduction 4), made its status/numerical predicate pass, and made it faster than the torch sentinel. The actual function returned that unfiltered code for each of qkv_gate / pooler / unpooler m=128. Manually added configs were rejected by the fake extension, so the retained code came solely from the raw-heuristic branch.

**Evidence limit:** this proves the admission/selection bypass, **not** that this particular synthetic config is supported by the H200 library or that a real prepare has selected an unsafe heuristic. Actual H200 heuristic metadata and selections remain UNKNOWN. Under the requested conservative, every-route precision audit, I cannot approve an unrestricted runtime selection that explicitly admits the prohibited reduction schemes. This is an inherited gap uncovered by the required fallback review, not an extra p→p2 edit or a measured GPU correctness failure.

**Concrete fix:** before the heuristic call, restrict `CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK` to COMPUTE_TYPE. Defensively inspect every returned algorithm and admit only unsplit configs or split configs with `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE`, applying the same FP32-accumulator/input checks as `lt_add`. Do this **before any `lt_mm` validation/timing launch in prepare**, not just before saving the winner. Alternatively, remove the raw heuristic candidates and retain the guarded `lt_add` search plus the existing baseline-style torch fallback. Keep the current `lt_add` guard. Update the audit's universal fallback claim accordingly.

## Original blocker closure

### B1 — Closed for the generated gv inventory and its prepare/runtime consumers

The filter at `:2439` runs after all GXP additions and before `GVI` construction. Python precedence makes the predicate equivalent to `layer == "router" or (((V >> 26) & 15) == 0)`.

**MEASURED, source-extracted CPU inventory:**

| Inventory | p | p2 |
|---|---:|---:|
| GXP rows | 9 | 6 |
| Distinct GVI instances | 100 | 97 |
| Non-router GVI instances with V bits 26–29 set | 3 | 0 |

The only removed GXP rows are `uk-s4z`, `uk-s4x`, and `uk-s4w4x`; the only removed GVI instances are their three BF16-output templates. The other GVI inputs are also safe from this mechanism: `_gvinst()` has no non-router high reduction bits, and `GLAD` is empty. There are no later GXP/GVI additions. `FORCE_GX` is empty and `PROVEN_GX` contains only router keys (`:2257-2258`). The GVI indexing consumers recompute indices with `GVI.index`; the removals do not leave persisted numerical indices pointing at different instances.

`_gxbake` enumerates the filtered GXP (`:3841`); it cannot launch or retain a removed uk path. The BF16 `redemit` branch at `:1168` / `:1622` therefore has no remaining generated instance. Retained router high-bit instances have FP32 output and FP32 atomics. Remaining gv cross-CTA paths exchange and sum `float4` partials through FP32 DSMEM or FP32 workspace before `emit` (`:1169-1228` and the corresponding predxor body). The r6 skinny workspace is also FP32 (`:3011`, `:290-325`).

This exclusion applies to prepare validation/timing, scored dispatch, tests, and nearby default dispatch: none can manufacture an absent template. Nearby unpooler m=2..7 can inherit a retained m=8 gv plan, but cannot inherit uk-s4x anymore.

### B2 — Closed for both RS128 and RS32, including v6

AST inspection found one assignment to chenwainuo `RQ`, with value `False` (`:6292`), and no reassignment. Both compile starts (`:2986-2987`) and both bakes (`:3034`, `:3050`) are gated by RQ. `RQS=True` does not bypass that outer gate. `st["rq"]` is initialized empty (`:3033`) and the disabled bakes are its only plan producers.

Consequently neither RS family is compiled/launched from normal prepare, no RS plan reaches chenwainuo's public `kernel_fn`, and `_v6_cands` has no rq plan to forward (`:11440-11443`). This also closes the previous m=9..127 inherited-plan issue. The offending RQ CUDA strings remain unchanged as dormant source. Private `rqcall` is exported, but no state/route produced by this candidate's prepare references it.

## Route availability and diff

No missing route or new state-key crash was found from these removals. This is source/control-flow evidence; GPU correctness remains unmeasured.

| Affected cells | Remaining source path |
|---|---|
| unpooler m=8, nearby m=2..7 | `_r6` → retained gv at bucket 8 when selected; otherwise `_v12` → LT or ordinary matmul on `W[:1024]` |
| qkv_gate m=32; o / pooler m=16 | `_r6` → retained gv if selected; otherwise `_v12` → LT or ordinary matmul on the full BF16 weight |
| qkv_gate / pooler / unpooler m=128 | `_v12` → LT or ordinary matmul; raw LT precision admission is B3 |
| Nearby m>8, including tests m=33/130/512/1000 | Default chenwainuo always remains; optional v6 pin / ag / transposed-torch routes are retained; no rq route can be generated |
| Scored ag m=256 if a pin is rejected | Top-level `kernel_fn` explicitly falls back to chenwainuo (`:11641-11643`) |

**MEASURED CPU checks:** source-extracted public dispatch was exercised for every layer and m=1..1000 with backend sentinels; every request had a backend. All scored table cells were separately checked with ag pins present and absent. V6 candidate generation was exercised with empty rq state and ag `extra_plan` succeeding/failing; default was always present and no rq candidate appeared. The first uncompressed gv fallback exists in GVI and satisfies K/grid-row divisibility for each affected small-m cell. These tests do not execute or emulate the backend GPU math.

**MEASURED diff:** exactly three textual hunks, containing only the four stated changes: empty FORCE_GX, removal of the two unpooler PROVEN_GX entries, the GXP filter, and `RQ=False`. All 48 extracted literal device/host-source and generated-source fragments compared equal between p and p2. Replaying the four literal replacements from `gen_p2.py` **in memory** reproduced p2 byte-for-byte. No generator was executed and no candidate was rewritten. The original→p diff was also read to preserve the prior router/attribution review context.

## Preflight claim — confirmed, with coverage limit

The saved `cand_keell_p2.preflight.json:17-24` and `preflight_p2.log:9-17` contain only the entry-lookup failure, for both p2 and p. The JSON has no flags or build errors; its one collected TU reports success and 11 kernels. I independently AST-extracted and ran **only** `static_checks` against the current two files: each returned size PASS and exactly `FAIL entry no TASK.md above the candidate`.

The reason is the preflight helper's explicit stop at the directory named `problems` (`dev/tools/preflight.py:515-524`), before it reaches the existing repository-root TASK.md. Both top-level entrypoint functions do exist. This preflight FAIL is not evidence of a candidate entrypoint or compile defect.

I did not rerun compilation. The saved preflight covers the static nb TU only; it does not compile the runtime-generated chenwainuo gv/LT, vjeux, or RQ modules. It therefore cannot establish fallback precision or whole-candidate compilation. The full preflight verdict remains FAIL as recorded; this review is not a global override of other release gates.

## Residual risks

- GPU runtime, actual prepare selections, random/outlier correctness, and judge speed are UNKNOWN. The CPU probes use metadata/backend sentinels, not GPU execution.
- Prepare ≤300 s and whole-run ≤10 min are unmeasured for this md5. Disabling RQ reduces work, but that is not a measured deadline guarantee.
- Replay safety of inherited async/mbarrier/counter protocols is unqualified. The required replay soak remains a pre-submit gate, not a missing pre-check requirement.
- The previously recorded FP32 router selftest-disable handling is unchanged; the early router choice still ignores its disabled set.

## Scope and reproducible blocker probe

Read the G3 brief, TASK.md, AGENTS.md, reference.py, baseline.py, checks.py, previous Sol review, builder audit/fixes/generator, both deltas, relevant generated inventories and prepare/runtime consumers, preflight reports/helper, and installed cuBLASLt API declarations. Only this report was written. No candidate import, GPU call, compile, okc, Git, box operation, install, or child agent was used.

The following CPU-only program reproduces B3's control-flow result without importing the candidate. Its extension metadata and timings are synthetic; none of its numbers are GPU measurements.

```python
import ast, time
from pathlib import Path

p = Path("problems/bf16_proj/pubbase_20261102/keell/cand_keell_p2.py")
t = ast.parse(p.read_text())
cw = next(n for n in t.body if isinstance(n, ast.FunctionDef)
          and n.name == "_make_chenwainuo")
ns = {"time": time, "_PRUNE": True, "_DEFAULT": "chenwainuo"}
ns["_TABLE"] = next(ast.literal_eval(n.value) for n in t.body
    if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name)
    and x.id == "_TABLE" for x in n.targets))
nodes = [n for n in cw.body if isinstance(n, ast.FunctionDef)
         and n.name in {"_NC", "_ltsearch"}]
for n in cw.body:
    if isinstance(n, ast.Assign) and any(
        isinstance(x, ast.Name) and x.id in {"LTW", "LTBUDGET", "_LTSEED"}
        or isinstance(x, ast.Tuple) and any(isinstance(v, ast.Name)
            and v.id == "_LTDONE" for v in x.elts) for x in n.targets):
        nodes.append(n)
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(p), "exec"), ns)

class Ext:
    def lt_algos(self, m, n, k, f32, lay): return int(lay == 0)
    def lt_cfg(self, *args): return [66, 17, 2, 4, 0, 0, 35, 0, 2]
    def lt_add(self, *args): return -1
    def lt_caps(self, *args): return []

ns["_tm"] = lambda fn, flush, reps: 2.0 if fn() == "torch" else 1.0
for layer, n, k in [("qkv_gate", 2304, 8192), ("pooler", 4096, 8192),
                    ("unpooler", 8192, 4096)]:
    visited = []
    def ok(code):
        visited.append(code)
        return True
    code = ns["_ltsearch"](Ext(), layer, 128, n, k, 0, ok,
        lambda code: 0, lambda: "torch", None, time.time())
    assert code == 0 and visited == [0]
    print(layer, "m128 retained OUTPUT_TYPE split-K heuristic")
```
