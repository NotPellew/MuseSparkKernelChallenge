# bf16 I4 M256 source completion — sealed after terminal author failure

Delegated completion, 2026-11-01T19:43:20Z (final seal UTC). Package
`dev/research/problem_owners_2026-10-31/bf16/i4_pooler_m256_completion_v1/`; final seal manifest
`83196fba7317e6bf6848377fe99331f8856e6077a7ce6030085121eb07b92fad`, 60 files, verify PASS.
Three interim seal JSONs (`2f5f15fb…` 42 files, `42ccd718…` 44 files, `c4ccfcc9…` 56 files) are
preserved outside the package; a transient 58-file seal (`3f325799…`) was superseded by the final
60-file seal in the same pre-handback sequence, and the seal-create receipts remain in
`COMMANDS/`. Old terminal
package `../i4_pooler_m256_source_v1/` stays READONLY and its 65 files rehash unchanged. This
is a completion/seal, not a new optimization.

The Sonnet author hit a provider rate limit after the generated source and the 15-test CPU
adapter suite had passed; report and seal were missing. This package copies the runtime/source
bytes byte-identically and adds only the report, narrow identity check, seal and the bounded
`SOURCE_FIT_DSMEM` note. No kernel was rewritten and no old generator/test script was rerun.

Identity: candidate `84736934239a776cd70fa19ee79ab197fa7abc35ea3c3892a73dbae33087af2e`
(693427 B; complete 638762 B BOARD prefix `bdeaa739…` plus 54665 B appended); core
`44af370155687a345438e2c55bc6a7a593a12be199ebbd4e917ed7e5c823772a`; binding
`7cf22a494b0c39fc6d5f35c7ee1d01b0d4b36706fa45765e3b9d22190076c336`; adapter
`5448829b64da031faa4418b1f460244e1ee7ca37f09c9db6f72f248b17ca6a77`; extension
`i4_m128_m256_cxx20_4d4341b93ce7cfe4`. Same lossless weight plane shared by M128/M256; every
call copies the current X on the current stream; complete unforced original prepare runs in both
switch states; original fallback/priorities/caps kept; both feed and full 64512-register-word and
positive-residency guards exist for each variant. Scratch 11,665,408 B (M128) / 23,199,744 B
(M256); plane 50,593,792 B; per-call source requests 139,722,752 B / 228,851,712 B. All logical
bytes, not HBM and not time.

MEASURED CPU source/stdlib: completion check 16/16 PASS (sealed receipt 2026-11-01T19:42:20Z;
earlier PASS attempts at 19:37:14Z and 19:41:42Z preceded wording-only edits), Python 3.14.4,
scope `MEASURED_CPU_SOURCE_STDLIB_ONLY_NO_COMPILER_NO_GPU_NO_TORCH_NO_NUMPY`; final seal verify
PASS at 2026-11-01T19:43:20Z.
The check rehashed the 65 old pins, copy identity, BOARD prefix, embedded core/binding,
namespaces/ABI, guard counts, no atomics/DSM/cluster, identical ordered finish, adapter contracts,
cost arithmetic and codec AST identity. First check attempt failed 3 checker-side assertions
(namespace ordering, `SIGN_POS` AST lookup, missing addendum); receipts `COMMANDS/completion_check_1.*`
stay. Old receipts (not rerun): source check `check_m256_2/3` rc0; adapter 15 tests / 0 errors /
0 failures with bounded fakes, no torch/native/GPU; actual earlier `generate_1`, `check_m256_1`,
`test_adapter_1` failures retained in the old pinned `COMMANDS/`. Old compiler/native/GPU attempts: 0.

Addendum facts (source map, no code copy): SGLang PR 47683, open, head
`02e63d04bfac33a775eb45cf0404875b773d3c7e`, Apache-2.0 LICENSE
`1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747`; `mma.cuh` epilogue
268–293, `simt.cuh` 70–114. Against r13 root-gather (2847, 2853–2862, 2869–2871, 2875,
2877–2884) and synchronous distributed (2049–2096, compared 2048–2078), holding decoder/math/
cluster/split/geometry/escape correction fixed: all schemes move the same
`X = 4*S*E` producer-partial bytes and the same `out_bytes*E` store; ownership, direction and
signaling differ. Tail proof exact: `kSlice=ceil(E/S)`, `slice_r=max(0,min(kSlice,E-r*kSlice))`,
`expect_tx=4*S*slice_r`; the upstream code uses actual `slice_r`, so the short last owner and
the degenerate `S>E` zero-byte owners complete exactly; `num_tokens==0` returns before launch;
padded rows still exchange full bytes. Exposure is the limit: `LSKC_TABLE` has small-M pooler
1/8/16/32 with `lskc` S=2, but scored pooler 128/256 use cuBLASLt (`LT_FROZEN`/`R12_LT`) and the
small-M shapes are also in `HYBRID_ADOPT`; whether `lskc` executes is UNKNOWN. The I4 TMA
consumer has no DSMEM/cluster and is not a drop-in for its independent S4 global partial +
finish. Upstream `common.cuh:19,56` hard-codes BF16 x, so it is not a legal FP32-router
substitute; the router stays FP32. External H200 author aggregate is not isolated evidence.

Do-not-retry / limits: do not run the old generator/test scripts (they may write old files);
do not compile or claim a compiler/native/numerics/timing PASS here; do not claim READY or
current lskc execution; do not treat the DSMEM epilogue as a drop-in for the I4 consumer; do not
generalize the MoE one-BF16-layout rule to the whole problem (an extra layout needs a 60-layer
budget); do not use the external aggregate as a BOARD/gross prediction. H200/VM/okc/root tests
were not contacted.

NEXT: separate new independent exact review and separate compile-screening after source seal;
root test admission and any H200 timing remain separate. No serving claim; FLUX/Comet parked.
