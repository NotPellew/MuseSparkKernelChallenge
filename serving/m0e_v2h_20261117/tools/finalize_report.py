#!/usr/bin/env python3
"""Archive the completed run and generate a report from raw receipts; no Git writes."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

packet = Path(__file__).resolve().parent.parent
artifacts = Path(sys.argv[1])
scratch = Path(sys.argv[2])
summary = (artifacts / "stage1/SUMMARY.txt").read_text()
rows = [ln for ln in summary.splitlines() if "pass_line=" in ln]
assert len(rows) == 33, "wait until every suite has returned"
passed = sum(ln.endswith(" PASS") for ln in rows)
assert summary.rstrip().endswith("STAGE1_SUITES FAIL") if passed < 33 else summary.rstrip().endswith("STAGE1_SUITES PASS (33 of 33)")
patch_md5 = hashlib.md5((packet / "patch.diff").read_bytes()).hexdigest()
assert patch_md5 == "82774ca3a1e9c31c7f0463a95825a1fb"
now = subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip()
for name in ["stage1", "stage1_adapter_failure", "stage1_before_format"]:
    shutil.copytree(artifacts / name, packet / "evidence" / name, dirs_exist_ok=True)
shutil.copy2(scratch / "stage1_final/repo/serving/m0e_v2h_20261117/MD5SUMS", packet / "evidence/run_inputs.md5")
for name in ["compile_sass_receipt.json", "lint_install.log"]:
    shutil.copy2(artifacts / name, packet / "evidence" / name)
first = json.loads((packet / "evidence/stage1/l3_projection_image/l3_projection_image.json").read_text())
diag = json.loads((packet / "evidence/l3_fp32/l3_fp32_diagnostic.json").read_text())
first_bad = [r for r in first["cases"] if not r["pass"]]
diag_bad = [r for r in diag["cases"] if not r["pass"]]
verdict = "NO-GO" if passed < 33 else "GO"
report = f"""# v2h: {verdict} for advancing the candidate

Completed {now}. **Architectural feasibility: GO. Stage 1: {'FAIL' if passed < 33 else 'PASS'}.**
The exact guard-only candidate does not pass the new local numerical test. This is a measured SM120 test failure,
not a finding of incorrect H200/eight-rank behavior and not closure of L3 as an optimization direction.

| artifact | value |
|---|---|
| patch | `patch.diff` |
| MD5 | `{patch_md5}` |
| size | {(packet / 'patch.diff').stat().st_size:,} bytes |
| base | SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90` plus v2g-r1 `b74ab50871dffaa5ac1d7f9aef3d05f4` |
| incremental scope | two `== (10, 3)` to `in ((9, 0), (10, 3))` guard changes, with the model comparison wrapped by ruff |
| managed session | `20261117T000841-m0e-v2h-feasibility-5ccbcba5ad90` |

## What the feasibility phase established

See [FEASIBILITY.md](FEASIBILITY.md) for the source and latency model. The relevant upstream path already consists
of a column-parallel BF16 GEMM and custom multicast all-gather. It is Hopper-buildable, with no tcgen05, TMA multicast
or cluster launch. Four real host+device JIT modules (N=4096/8192, TP4/8, PDL on) compile for SM90a in the exact judge
image using nvcc 13.0.88. The generated SASS has no trap stubs. This compilation involved four nvcc compilation
invocations, with `MAX_JOBS=1`, no GPU exposed, and MemAvailable checked above 10 GiB before launch.

The mathematical partition leaves the full K reduction on one rank and BF16 rounding before the next norm.
However, changing N changes cuBLAS's algorithm selection. Source-level mathematical equivalence is insufficient
to establish the same reduction precision or numerical outcomes. Also, the multicast gather converts +0 to -0.

At T=8 only the pooler is newly sharded: the unpooler was already allowed on SM90. Claims of two newly removed
replicated reads per layer at this width overstate L3. The latency model is CLAIMED, not GPU timing evidence.

## Measured local result and failure

`tests/l3_projection_image.py` calls the actual upstream `gemm_local` and `gemm_ag` with full projection dimensions,
synthetic BF16 inputs/weights, and all eight output-column slices. Only peer transport is substituted with an on-GPU
concatenation. The test compares the replicated dispatch, column dispatch and an FP64 product, preserving v2g T3's
bounds: at most 1% differing elements, no >1 BF16 ULP difference outside its existing near-zero exclusion, and column
error no greater than 1.25 times replicated error.

- MEASURED on the exact final patch MD5: **{len(first_bad)}/{len(first['cases'])} cases fail**, on {first['device']}.
  Primary raw evidence: `evidence/stage1/l3_projection_image/l3_projection_image.json:1` (all case records);
  `evidence/stage1/SUMMARY.txt:33` records the failing exit. The earlier unformatted guard-only draft also failed.
- Pooler M=8: {next(r for r in first['cases'] if r['name']=='pooler' and r['m']==8)['differ']:,} of
  {next(r for r in first['cases'] if r['name']=='pooler' and r['m']==8)['elements']:,} elements differ;
  FP64 error ratio {next(r for r in first['cases'] if r['name']=='pooler' and r['m']==8)['ratio']:.6f}.
- Diagnostic forcing FP32 reductions only around local GEMMs: **{len(diag_bad)}/{len(diag['cases'])} still fail**
  the same test. Many differences shrink; the proposed policy fix alone does not satisfy the gate. It was not added
  to the patch. Diagnostic source and both raw results are retained in `evidence/`.
- Single-GPU graph replay with concatenated transport passes in both diagnostics: eight (projection, M) cases,
  six changing-input replays each. This is not a multicast CUDA-graph or race test.

The inherited local bound is stronger than the organizer's full-model agreement test; this failure is not a claim
that the organizer would reject the candidate. The test was not weakened, nor was an expected result changed to
manufacture a pass. A numerical acceptance decision needs H200 algorithm/precision evidence or a separately reviewed
strategy; these bytes remain unqualified.

## Stage 1 regression result

**{passed}/33 suites pass; {33-passed}/33 fail or did not run.** Full commands, exit codes and required pass markers:
`evidence/stage1/SUMMARY.txt`. The runner includes the original v2g 31-suite set plus two L3 suites.
Six memory-heavy GPU suites hit OOM in the preceding run because an unrelated model holds about 11.9 GiB on this
GPU. They are explicitly not rerun on the formatted patch (`V2H_SKIP_GPU_SUITES`, exit 125); each counts as FAIL,
not PASS. Their original OOM logs are retained in `evidence/stage1_before_format/`. No external process was stopped.
The failed suite(s) are:

""" + "\n".join("- `" + ln + "`" for ln in rows if ln.endswith(" FAIL")) + f"""

Source handling uses the freshly downloaded, SHA256-pinned upstream tarball instead of making a Git checkout.
`tools/adapt_source.py` changes only the private-copy source acquisition in four inherited `make_tree.sh` files,
after input-manifest checks. Their exact file lists, strict whitespace apply checks and expected tree hashes remain.
The L3 identity test reverses exactly the one intentional model guard before running v2g's I2 comparison; the
separate L3 scope test verifies that all other v2g bytes and the entire upstream gather except its guard are intact.
All patched files, including the newly touched gather Python file, are included in lint.

Rules were fetched live (HTTP 200) and retained in `evidence/rules/`. Prefixes, suffixes, size and line limits match.
The exact-equality comparator detects live API forbidden words shrinking from nine to five. The retained checker
is a strict superset, so it is conservative; it was not edited. The raw mismatch and subset result are disclosed.
This is not an exact-rule-equality PASS. No rule was relaxed for the candidate.

Reproduction (from this repository, with an empty work/log directory and installed pinned lint tools):

```bash
SGL_REPO=<source path, compatibility variable> SGL_ARCHIVE=<verified 297e54fd tar.gz> LINT_BIN=<pinned lint bin> \\
MAX_JOBS=1 CMAKE_BUILD_PARALLEL_LEVEL=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \\
V2H_SKIP_GPU_SUITES="node_image_gpu m4_replay_v2e m4_replay_v2c gemm_shard_image gemm_capture_image capture_image" \\
taskset -c 6,7,14,15 nice -n 19 ionice -c 3 \\
bash serving/m0e_v2h_20261117/tools/run_tests_v2h.sh <empty work> <empty logs>
```

Run that command within a managed `dev-job` session. GPU tests use `dev/gpurun`; image containers are pinned to
CPUs 6,7,14,15 with cpu-shares=2. The source acquisition adapter makes no Git metadata/index/commit writes.
It uses `git apply` only on disposable source files.

## Procedure deviation and cleanup

The first adapted runner was stopped after its copy setup failed because an empty `tests/out` directory was absent;
the fix creates it and corrects the renamed runner receipt path. Its partial logs are retained, not counted as passes.
The next attempt exposed missing inherited box/companion fixture assets and a ruff line wrap. Both were repaired,
and stage 1 restarted on the new md5. The previous runner was edited while its shell was still active, which caused
an extra command-not-found at its tail; that attempt is not accepted as an aggregate verdict. The final runner was
left unchanged until it exited, and only its fresh summary is used above.
`dev/gpurun` had moved its CPU fixture into its own `okc.slice` scope, outside dev-job cancellation. It briefly overlapped
the final CPU fixture (about four minutes). The owned old PID 1265285 was terminated; readback confirmed PID absent and
`run-p1265285-i1290880.scope` inactive/dead before remaining verification. This breached the requested single-heavy-job
procedure during that interval. No performance measurement is claimed from these tests. The final suite was awaited.

## Decisions I made

- Retain upstream's smooth 1..512-token range and TP4/TP8 support rather than fit guards to judge-only widths.
- Reuse the existing custom multicast path; add no NCCL implementation, layout, switch or norm fusion.
- Keep v2g-r1 and every MoE compiled input unchanged; preserve its full two-field precision-policy restoration.
- Keep the minimal candidate after the FP32 diagnostic failed; record a failed local gate rather than broaden the
  patch speculatively or change the test's expected outcome.
- Preserve GPU availability failures; skip their repeat attempts explicitly as failed/unrun checks while the unrelated
  model remains resident. The full suite is therefore incomplete and stage 1 cannot pass.

## Unverified and next evidence

No H200 execution, eight-rank multicast progress/counter reuse, eight-rank CUDA-graph capture/replay soak, real weights,
end-to-end agreement, 220-token serving, KV memory, TTFT, throughput or score has been verified. Stages 2, 3 and 4 did
not run. No okc command, box access, Git index/commit/push action or external posting occurred.

**REVISIT:** establish H200 full-N versus column-N accumulation policy and numerics on the same weights/inputs;
if safe, measure actual graph-captured gather latency before estimating a serving gain. No authority to perform
that run is implied by this report.
"""
(packet / "REPORT.md").write_text(report)
status = "PASS" if passed == 33 else "FAIL"
(packet / "STAGES.log").write_text(f"STAGE 1 {status} md5={patch_md5} {now} evidence/stage1/SUMMARY.txt ({passed}/33 suites passed; local SM120 projection numerical test failed; no H200/eight-rank qualification)\n")
feas = (packet / "FEASIBILITY.md").read_text().split("\n## Post-build outcome (")[0]
feas = feas.replace("# v2h / L3 feasibility — GO to build and local stage 1", "# v2h / L3: architectural GO; candidate NO-GO after local stage 1")
feas = feas.replace("muse_spark_all_gather.py:69", "muse_spark_all_gather.py:75")
feas = feas.replace("muse_spark_gemm_ag.py:49-75", "muse_spark_gemm_ag.py:48-71")
feas = feas.replace("all_gather.cuh:49-189", "all_gather.cuh:46-167")
feas = feas.replace("gemm_ag_supported:65", "gemm_ag_supported:71")
feas = feas.replace("muse_spark_all_gather_norm_residual.py:30-32,84-85", "muse_spark_all_gather_norm_residual.py:30-32,81-82")
feas = feas.replace("The upstream guard is a measured-device\nrestriction, not an instruction-set requirement.", "The SM103 guard may encode performance, numerical or qualification assumptions;\nno instruction-set reason to exclude Hopper was found. Its original rationale was not established.")
feas += f"\n## Post-build outcome ({now})\n\n**NO-GO for advancing this exact candidate:** local stage 1 failed ({passed}/33 suites passed).\nThe architectural GO above justified building it; it does not override the measured numerical failure.\nSee [REPORT.md](REPORT.md) and the retained guard-only and FP32-policy diagnostic receipts.\nThis does not establish an H200 defect or close L3.\n"
(packet / "FEASIBILITY.md").write_text(feas)
files = sorted(p for p in packet.rglob("*") if p.is_file() and p.name != "MD5SUMS" and "__pycache__" not in p.parts)
(packet / "MD5SUMS").write_text("".join(hashlib.md5(p.read_bytes()).hexdigest() + "  " + str(p.relative_to(packet)) + "\n" for p in files))
print(f"{verdict}: md5={patch_md5}, bytes={(packet / 'patch.diff').stat().st_size}, stage1={passed}/33; report and manifests written")
