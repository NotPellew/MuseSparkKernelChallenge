# Sol narrow re-check — v2g-r1

**STAGE 1 CLEAN. SUBMIT-READY (patch-byte review).**

**Blocking findings: none. F1 [SCORE] is CLOSED, high confidence.** No new VERDICT / SCORE / RULES / HANG finding in the reviewed delta. No Fable escalation is needed.

Reviewed 2026-11-16, evidence checked through **20:01:01 UTC**. MEASURED identity: patch **`b74ab50871dffaa5ac1d7f9aef3d05f4`**, **191,520 B**; packet MD5SUMS **`02f96608c1648952b35a3d87b7f014c8`**. All **630** manifest entries verify. [Independent identity, scope and manifest checks](/home/yannic/.local/state/dev-job/jobs/20261116T200008-v2g-r1-sol-packet-check-3a886e111b6e/artifacts/output.log:4).

The complete stage-1 rerun is **CLAIMED by the builder, supported by the recorded r1 evidence inspected here**; I did not rerun the full runner. My exact-helper host-policy probe, checker self-test/CLEAN result, packet verification and delta checks are **MEASURED independently**. This verdict supersedes this reviewer's FIX FIRST on `047ddc3b` for the F1 defect only. SUBMIT-READY is the requested byte-review verdict, not a stage-4 pass or authorization for a scored submission.

**F1 closure — independent execution in the pinned judge image.**

MEASURED — ran the original, unmodified [probe.py](/home/yannic/.local/state/dev-job/jobs/20261116T185547-sol-v2g-real-helper-restore-2fa42fb1dd60/artifacts/probe.py:1) against r1's **actual imported** `sglang.srt.models.muse_spark._row_shard_gemm`, not an extracted/reimplemented helper. Only GEMM dispatch was replaced by the return/raise stub. The original `(False, False)` regression now passes after both return and exception. [Current execution receipt](/home/yannic/.local/state/dev-job/jobs/20261116T195749-v2g-r1-sol-recheck-04e331decacd/artifacts/output.log:1999).

The container used `lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`, torch `2.14.1+cu130`, torch git `5c4886908584029761b579af026dcfb627c84070`. The image was already present; no pull or network access. Its source tree was overlaid in container tmpfs with the exact patch, checking every hunk's original context and counts; all **18** resulting file hashes matched `evidence/tree_v2g.md5` before import. The repository and original probe were mounted read-only. CUDA was hidden; no GPU operation was run.

MEASURED — an additional probe enumerated all Boolean policy pairs through the real PyTorch setter, then checked both fields *inside dispatch* and after the call. It also checked that the return object and planted exception object propagate unchanged, and dispatch occurs exactly once:

| Accepted caller policy | Policy inside dispatch | After return | After exception |
|---|---|---|---|
| `(False, False)` | `(False, False)` | `(False, False)` | `(False, False)` |
| `(False, True)` | `(False, True)` | `(False, True)` | `(False, True)` |
| `(True, True)` | `(False, True)` | `(True, True)` | `(True, True)` |

All **6/6** accepted-policy return/exception cases pass. PyTorch rejects `(True, False)` with `allow_splitk=False is not supported when reduced precision reductions are enabled`; the rejected assignment leaves the prior policy unchanged. The builder's refusal assertion is therefore the correct treatment of that unavailable state. [Full policy results](/home/yannic/.local/state/dev-job/jobs/20261116T195749-v2g-r1-sol-recheck-04e331decacd/artifacts/output.log:2005).

DERIVED from these host-state measurements and the actual [helper](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2g_20261116/patch.diff:3660): the GEMM dispatch receives reduced-precision reduction disabled, while split-K remains exactly as restricted by the caller. `finally` restores the complete tuple on both tested exits. For the default caller policy, the temporary policy is the same as in `047ddc3b`; the fix introduces no default-policy numerical change. This CPU probe proves policy selection/restoration, not Hopper GEMM arithmetic, algorithm selection or performance.

**Delta containment.**

MEASURED — the prior patch retrieved read-only with `git show f38d567ea:serving/m0e_v2g_20261116/patch.diff` hashes to **`047ddc3bebe3e41e4b6b57b5e1781580`**. Direct comparison with the working r1 patch shows changes only in `_row_shard_gemm` and its docstring, plus the generated model index hash and hunk coordinates. An independent assertion removes that single helper and patch metadata and requires every remaining byte to match; it passes. [Scope assertion](/home/yannic/.local/state/dev-job/jobs/20261116T200008-v2g-r1-sol-packet-check-3a886e111b6e/artifacts/output.log:5).

MEASURED — also inspected every non-evidence packet change in the r1 commit: the builder script reproduces the same helper; T2 adds full-policy coverage; T3/T3c/T7 compare both policy fields; I9 pins the new tuple body and accounts for the extra field reference; NG12/NG13 exercise incomplete restoration and split-K loosening; runner pins/pass counts and tree/packet hashes follow the new bytes. Numerical thresholds, input shapes and existing correctness expectations are unchanged. PR_DESCRIPTION/doc changes qualify cuBLAS versus CuTe-DSL coverage and NCCL sum order. None changes the runtime outside the helper. All **257** files of the previous stage-1 evidence match their historical bytes under `evidence/stage1_047ddc3b/`; they were retained rather than overwritten. [Archive verification](/home/yannic/.local/state/dev-job/jobs/20261116T200008-v2g-r1-sol-packet-check-3a886e111b6e/artifacts/output.log:8).

DERIVED — no new collectives, rank gates, CUDA code, activation/weight precision boundary, asynchronous work, caching, streams or launch ordering is introduced by r1. The only runtime change repairs the process-wide policy side effect. No additional score, stage-verdict, rules or hang defect was found in this narrow delta.

**Stage-1 evidence and limits.**

CLAIMED by the builder, with raw receipts independently inspected: r1's private-copy runner completed **31/31** suites and its negative-control script caught **47/47** controls. I checked every summary row and the raw result arrays for the affected T2/T3/T3c/T7 and identity suites, rather than relying only on the final PASS lines. The [patch identity receipt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2g_20261116/evidence/stage1/suites/patch_md5.log:1) names the exact r1 seal. [Suite summary](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2g_20261116/evidence/stage1/suites/SUMMARY.txt:1), [control summary](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2g_20261116/evidence/stage1/negative/NEGATIVE_SUMMARY.txt:1), [independent evidence audit and checker executions](/home/yannic/.local/state/dev-job/jobs/20261116T200037-v2g-r1-sol-evidence-audit-4c39a8b91607/artifacts/output.log:4).

The recorded strict application/tree check succeeds; compiled-input/device-code records remain IDENTICAL. T2 records **11/11**, T3 **5/5**, T3c **7/7**, T7 **5/5**, and identity **8/8**. T3 records zero differing elements for both projections at all tested buckets/shards, on the local sm_120 GPU. These remain builder-run local synthetic results, not H200/TP8/NCCL or real-checkpoint measurements. The recorded fail-first test is **10/11 with exit 1** on `047ddc3b`, **11/11 with exit 0** on r1; NG12 and NG13 each specifically fail the new two-field assertion. [Fail-first receipts](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2g_20261116/evidence/r1_failfirst/VERDICT_047ddc3b:1), [r1 receipt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2g_20261116/evidence/r1_failfirst/VERDICT_r1:1).

MEASURED independently — `python3 -I serving/tools/check_patch.py --selftest` exits 0 with PASS, and checking the exact r1 patch exits 0 with CLEAN. The prior review's live-rule assessment is inherited for this narrow helper-only change; live rules were not fetched again here. T6 was not rerun by the builder or this reviewer; the helper is unreachable at TP1, and its earlier TP1 result is inherited. No new full-suite, GPU, live-server, H200, real-weight or judge result is claimed by this review. The existing stage/GO record is not rewritten or extended to the new seal here.

Read-only on git and candidate/test bytes. Only this review file was intentionally written in the repository; dev-job retained its own logs, and the container overlay was ephemeral. No okc, box, VM, compiler, secret access or delegate was used. CPU work used the requested affinity/priority, with the Docker container additionally CPU-pinned and shares=2. Review dev-jobs finished; retained evidence remains available.
