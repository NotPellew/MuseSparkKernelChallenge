# I2 compact escape sidecar — actual generated source, UNCOMPILED/H200 HOLD

Fresh source-only owner work; no builder file/cache was imported or edited. The
generator reads the immutable r13 file as AST/literal/compressed DATA, asserts
its SHA256, embedded-v18 SHA256 and V18S-template SHA256, and preserves the MIT
notice. Public module initialization, all-family prepare and model code never
execute. `pinned.py` extracts only the ten original lossless packer functions.

`generated/i2_o8.cu` contains actual complete CUDA consumers at one fixed o8
geometry: N8192 K1024, FMT1, MT1 RT1 ST2 RED0, WR1 WK8 KU2 S1 OPT0, grid512,
block256, dynamic shared4096B. The fixed and compact template instantiations
share every original decoder, inline register patch, MMA, reduction and BF16
output byte. The delta adds only the sidecar accessor, allocation-word bound,
template selector and three narrow exports. Reverse substitution reconstructs
the exact original retained source, checked by SHA256. This is a new matched
diagnostic pair, not a claim to reproduce the board's exact selected instance.

A stores Gx32 original uint32 descriptors with sentinel suffix. B stores G+1
uint32 offsets followed by the SAME descriptors/order. G is4096 for this shape.
Lane0 reads two offsets and broadcasts them; each active lane loads one original
descriptor, other lanes use the original sentinel. Full warp masks are used at
both broadcasts. Allocation count and <=32 span are checked before descriptor
access; malformed device metadata traps rather than silently omitting work.
Host parser additionally enforces monotonic exact endpoints, original sequence,
register and XOR range, descriptor ordering/unique patch coordinates and no
sentinel holes. GPU trap/guard behavior is UNRUN, not sanitizer qualification.

`adapter.py` is an actual future compile-free prepare/launch adapter. It executes
only the selected pinned original packer functions with an explicitly supplied
torch object. It prepares one sidecar, completes preparation/query initialization
before capture, stores private output/context/pointers, and uses the real native
ABI. More than32 escapes in a warp or an unsuccessful exact codec selects the
real FMT0 BF16 native fallback; it never truncates and `require_primary` rejects
the fallback as the I2 performance arm. Both force-raw states remain possible.
Native errors are fatal, without a fallback retry. No timed allocation/JIT/I/O.
Calls on a state must be serialized and state/input retained through completion.

The fixed-to-compact conversion is untimed weight metadata work. It temporarily
materializes the original fixed sidecar and a CPU list for B; these real prepare
costs and peak storage are not hidden. Main packed payload/tables are unchanged.
There is no dedicated correction-warp removal: existing inline patches remain.
Only this o8 case is supported. I3/I4 and wider I2 coverage remain backlog.

Actual evidence:30 new source/stdlib checks PASS, no old codec suite rerun. New
host boundaries0/1/31/32/33, signed uint32 descriptors, corrupted offsets/sequence/
register/XOR/sentinel/order/duplicate patches, actual adapter ABI/storage/context/
primary guards, emitted accessor addresses versus independent fixed rows, and
exact reverse-body proof are covered. These small adversarial count/group combinations
are not GPU arithmetic tests. No torch import/native compiler/GPU/large tensor
occurred; Python AST parsing/code generation is not an nvcc attempt. Packer,
native code/query, prepare and CUDA arithmetic remain UNRUN. The native launch
plumbing is inherited source and still needs exact independent review/build.

Stored B metadata costs4*(G+1+E) bytes; its requested metadata loads are8*G+4*E
bytes before compiler/cache effects. A stores/requests128*G bytes. At E0/G4096,
these are16388 stored B bytes versus32768 requested B bytes, versus524288 A
bytes. Capacity is not HBM traffic. Two extra broadcasts, dependent offset
loads, bounds checks, registers and potential spills can erase the byte saving.
No time, HBM transactions or speedup is measured; no tensor-core peak is used
for a SIMT bound. The main1536-byte-unit payload costs12,582,912B for full o.

Generate only into a NEW owned directory (`emit.py --emit PATH`); it does not
compile. Reproduce source tests with `test_source.py --output-dir YOUR_REVIEW_DIR`,
PYTHONDONTWRITEBYTECODE=1. Do not run default writers in this sealed directory.
All source/generated code/receipts/closure are manifest-covered; manifest and
detached seal alone are excluded. Second-vendor/final reviews, build/device
accuracy, actual loaded identity, complete real worker/budget and root release
remain unbound. This is not a submission, check, queue entry or READY packet.
