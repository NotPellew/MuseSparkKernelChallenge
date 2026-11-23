# BF16 compile-authority reconciliation

2026-11-01T11:04:45.378458+00:00 UTC.

Yannic's 2026-11-01 direct grant authorizes as many full local compiler runs as needed. It supersedes every old three-nvcc/count cap and zero-remaining compiler hold prospectively. Historical attempts, deviations and receipts stay immutable. This changes no local GPU execution permission, root-only H200 admission, remote one-attempt packet, scored/serving gate or KernelLab contact hold.

For a needed compile, use actual dev/gpurun with8GiB, MAX_JOBS=1 and jobs=1 where supported, CPU-only OKC_NOLOCK=1, OKC_SKIP_STALE_LOCK_CLEANUP=1, and private ignored disk-backed TMPDIR/TORCH_EXTENSIONS_DIR/CUDA_CACHE_PATH. Admit at most ONE local compiler job globally; establish exclusive global ownership before launch. Read MemAvailable ONCE immediately before launch and require at least10GiB. Failed admission means source/stdlib-only without polling, retry or bypass. Do not change HOME or clean unrelated caches/temp files. No GPU/native execution of compiled outputs.

Compile-screen exact sealed sources if useful, including before independent review. Preserve the source identity, all actual preflight/raw compiler commands, cumulative nvcc calls, exits, failures, OOM and timeout receipts. Compilation is separate from clean exact independent review, owner acceptance and runtime release. No compile is required just to acknowledge this policy.

There are no active BF16 children at reconciliation. Future child briefs must cite this addendum and the root receipt. Completed/sealed old briefs remain unchanged. Current descriptor future-window ROOT runtime and all old H200 outcomes/attempt limits are unaffected.

Authority: dev/research/root_review_requests_20261101/GLOBAL_LOCAL_COMPILE_AUTHORITY_20261101.json. Historical BF16 gate/ledger snapshot: LOCAL_COMPILE_AUTHORITY_RECONCILIATION_20261101.json.

No compiler or GPU job was launched for this reconciliation; the existing original actual local nvcc count1 and remote I4 total2 remain unchanged.
