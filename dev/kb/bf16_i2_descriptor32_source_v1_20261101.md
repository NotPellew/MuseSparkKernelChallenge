# BF16 I2 descriptor32 source successor

Task date 2026-11-01. NEW bounded implementation only in
`dev/research/problem_owners_2026-10-31/bf16/i2_descriptor32_source_v1/` and this
unique KB. All old sources/seals/raws/claims/caches and other workers preserved.

TRIED — concrete deterministic generated CUDA/native binding plus compile-free
sidecar/adapter source for `descriptor32-begin18-count6-v1`. Lane0 reads one
descriptor, one full-mask broadcast extracts begin18/count6; reserved/count/span
guards precede the original payload-word access, with uint64 end arithmetic.
The matched fixed32 control, original weight codec/payload/patches/MMA/reduction/
BF16 rounding/storage/geometry and real FMT0 fallback remain. Reverse proof
reconstructs both the complete pinned old generated source and the entire
retained original template byte for byte. New native ABI/fingerprint/exports
prevent accidental old-binary reuse; no old binary was loaded. Geometry source
o8 N8192/K1024 grid512/block256/shared4096B; nearby native shapes reject.

MEASURED SOURCE/STDLIB ONLY — 35 focused new tests PASS in
`CPU_RESULTS_final.json`, with exact tested-source hashes and actual cgroup
readback1GiB/swap0. Independent actual-byte encode/decode and all32-lane fixed
equivalence cover counts0/1/31/32, all-empty/full, signed words, malformed reserved/
count/span/partition/order/sentinel/patches and exact ends. Real Python prepare,
dispatch, primary/fallback, context/device/stride/storage/alignment/identity
guards run on metadata-only doubles; they do not prove torch or CUDA. Actual
original codec/native execution remains UNRUN. Initial count33 fixture used an
out-of-range sequence; corrected to 33 valid patch words (failed receipt retained).

GeneralE controls use the exact per-begin representability rule: G8192/all32
E262144 valid; G8193/[32]*8191+[31,32] E262175 valid, lastbegin262143/count32.
G8193/[32]*8192+[0] rejects/falls back BEFORE encoding/masking lastbegin262144.
End can exceed 18bits. Host validation rejects a locally in-range partition gap;
do not claim this always GPU-traps. General host-format support establishes no
nearby kernel coverage. Exact o8 G4096/E<=131072 is a separate geometry bound.

CLAIMED source arithmetic at old actual E1004: new metadata requests/storage
20400B; fixed524288B; old prefix requests36784B/stored20404B (`sidecar.sizes`).
Payload12582912B and original precision/escapes stay unchanged. New masks/shifts,
load/broadcast, dependent address, wide bounds and predication still cost work.
Physical HBM, compiled schedule/registers/spills/occupancy and causal stalls are
UNKNOWN. This combined request/dependency treatment is not a unique shuffle-cause
test or an optimization budget. Prepare's original tensors, fixed metadata, CPU
lists/upload values and source/AST bytes are disclosed; peaks are UNRUN.

DO-NOT-RETRY — old prefix actual parser-v4 remains accepted REGRESSION, a closed
fixture loss: MEASURED accepted A/B .969949773280747 CI[.9564549153258677,
.9836350335100088],24checks/arm, operation6.495041870117188->6.821550964355469us,
same60regs/local0. Pinned analysis manifest6ba94bae3f9ce0107940a979e75306c0f84f2027e02dbd15b5f55857ab443208
and its REPORT.md/RESULTS.json are the evidence; no old rerun/analyzer rescue.

REVISIT — only a newly reviewed/build-identified future descriptor32 first contact,
under a separate prospective release. This package is independently UNREVIEWED,
native UNCOMPILED; runtime/numerical/timing/official/general-shape/serving UNRUN,
not READY and no speed/BOARD claim. `BUILD_RECIPE.md` is unexecuted source-level
plumbing guidance, no hardware harness/release. I0-I4 backlog retained. I1 cache
idea stays backlog; no cache packet/run commissioned. Local1/cap3 and remoteI4
actual2 unchanged; I1/I3 compilerexec UNKNOWN.

Execution used actual dev/gpurun, OKC_MEM=1G/OKC_NOLOCK=1/MAX_JOBS=1/
OKC_SKIP_STALE_LOCK_CLEANUP=1/PYTHONDONTWRITEBYTECODE=1 and private ignored
disk-backed owned .cache directories, HOME unchanged. No torch/numpy/native/
compiler/GPU/large tensor/remote/ops/git/child/root-message/model-polling actions.
Exact artifacts/pins/proof/results/closure and this KB are manifest sealed.
