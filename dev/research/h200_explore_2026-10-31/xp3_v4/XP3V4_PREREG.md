# XP3 v4: final signal settlement and exact reduction specialization

Root control-plane repair, 2026-10-31 after live16:26:27UTC clock read. This is a new immutable release candidate, not self-approval. No XP3v2/v3/v4 timing has run; historical0767 was only allocation/roundtrip. All v3 bytes and its full closure are pinned unchanged. A NEW exact release review is required before first CUDA.

The experiment, estimator, gross timing bands, controls,1200s total budget,30s cleanup reserve, schema, clock1830/3201 gate, STOP classification, API helper/reader and interpretation limits remain those of pinned v3/v2 preregs. Root queue cap remains at least1320s. No retry, threshold relaxation or post-data trace widening. No compiler, CUDA or box operation occurs in this repair.

Two changes only, plus version-specific output names:

1. Final settlement rejects intended VERDICT and STOP after SIGTERM/SIGINT/SIGHUP latched during final closure or receipt writing. The receipt records the signal. Settlement is checked after writes and intended successful evidence is rewritten INVALID after a signal or deadline crossing. This does not claim userspace can intercept SIGKILL or remove the instruction-sized race after the last check and terminal publication.
2. The accepted float-sum reduction must have template integers exactly(512,1,4,4), with either cast or bare integer spellings. Prior v3 matched the surrounding type/functor/launch geometry but did not enforce the captured integers. The same derived grid(1,528,1), block(512,1,1), four-byte semaphore and all prior trace identity/coverage rules remain. This source-derived geometry still awaits first CUDA execution; a mismatch invalidates the attempt prospectively.

CPU regressions execute unchanged old v3 first and v4 second: real catchable signals during actual main final closure/receipt writes, injected time crossing the deadline during publication, and actual reporter CLIs on complete2160-replay trace fixtures. Valid unsignalled VERDICT/STOP and correct specialization controls accompany negatives. Device-producing run() alone is substituted for main-boundary tests; no candidate/GPU is imported. Fixtures are explicitly fabricated, not hardware evidence.

Run only after independent review under normal root exclusive queue/price/readback/fresh-output controls:
`python3 -B -I dev/research/h200_explore_2026-10-31/xp3_v4/xp3v4_job.py --seal <reviewed literal MD5SUMS digest> --out <fresh root-owned result directory>`.

EQUIVALENT bounds gross event intervals, not the isolated device-kernel effect. NO_ENGAGEMENT is no detectable gross zero-data advantage, not proof the driver never compressed. GRANTED is allocation capability, not engagement or speed. No allocator serving legality, compression ratio, serving qualification or measured speedup is claimed.
