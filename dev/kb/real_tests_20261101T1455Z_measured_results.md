MEASURED results from the single reviewed H200 window; no retry of these releases.

Canonical report: `h200/results/real_tests_20261101T1455Z_control/REPORT.json` and `REPORT.md`. Raw window: `h200/results/real_tests_20261101T1455Z_jobs/`.

I4 INVALID: one full prepare 162.610104 s; new CUDA TU C++17 rejected by Torch requiring C++20. BF16B INVALID: 72 warm numerical rows PASS, resource/census PASS, but missing warm/run.log stops cold/fixture. Descriptor32 INVALID: one build/one CUDA TU, five retained checked cells PASS, duplicate cell_descriptor_eager.json publication. RINT INVALID: ambiguous actual nvcc in first warmup; no timing/nsys. Prefill NOT_ATTEMPTED: unchanged worker/driver cwd/private-output incompatibility.

DO-NOT-RETRY: exact consumed releases/claims and queue0853-0856. Future changes require distinct reviewed versions, not fixes inside this consumed window. No speed/serving/scored promotion. VM API STOPPED/HOLD; fixed14400 fuse inactive, no extension. BF16B original verdict sidecar and RINT pre-inspection compiler artifacts remain missing; no new paid recovery.
