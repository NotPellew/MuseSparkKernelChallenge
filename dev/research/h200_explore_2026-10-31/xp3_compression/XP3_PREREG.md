# XP3 pre-registration: granted-compressible VMM memory for exact BF16 weights (Astra #9)

Written 2026-10-31 (UTC) before any H200 data. Sealed by the md5 of this file in `MD5SUMS`; the job refuses to start on any md5 mismatch.
**DIAGNOSTIC.** Not candidate qualification, not a serving claim, no ALLOWED_BASES change. Independent of XP1's verdict; it only REUSES the pinned XP1 reader bytes.

## Questions
- **Q1 (availability, seconds).** On this H200 + driver, is `CU_MEM_ALLOCATION_COMP_GENERIC` supported AND actually granted to a VMM allocation?
  Machine-checked assertions, all required: device attribute `VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` = 1 and `GENERIC_COMPRESSION_SUPPORTED` = 1; `cuMemCreate`
  + map + access succeed; the compressionType READ BACK from the handle (`cuMemGetAllocationPropertiesFromHandle`) = 1; a 64 MiB write/read round trip on the
  compressible mapping is byte-identical. **Any failure of the first four = `XP3 STOP <reason>` (informative, exit 0): no compressor was tested, nothing is claimed,
  and it is NOT an invalid run.** A round-trip mismatch or an ordinary-allocation failure is infrastructure (INVALID, exit 3).
- **Q2 (only if Q1 is GRANTED).** For byte-identical data, does reading it through a compressible mapping change the cold-L2 CUDA-graph time of the pinned
  XP1 stream reader (N=0, MIX 0, U4 and U8) versus an ordinary VMM mapping?

## Design (all fixed in code; hashes in `MD5SUMS`)
- One change: allocation `compressionType` 0 vs 1 (same granularity rule, same VA/map/access path, same driver copy-in, same reader kernel, same launch config, same bytes read).
  `xp3_vmm.cu` is driver-API only (dlopen libcuda); the reader is the PINNED `xp1_kernels.cu` (unedited), launched on a raw device pointer.
- Arms per (dataset, size, U): **O1** ordinary, **O2** a second independent ordinary allocation (the A/A twin: own allocation, own graph), **C** compressible.
- Datasets (64 MiB each, prefixes 16.8 / 37.7 / 67.1 MB read): **zeros** (positive control: the best case any compressor can have), **random bytes** (negative control: incompressible,
  exposes any mapping/TLB effect that is not compression), **judge_bf16** = the judge's own `generate_weights` pooler weight (reference.py, seed from the file, 4096x8192 BF16
  = 67,108,864 B; md5-pinned) = the real question.
- **Equal bytes:** every buffer is read back through the driver and compared to the source (`torch.equal`); every (dataset, size, reader, allocation) graph is also checked
  by checksum against a torch reference of the source bytes. Any mismatch = INVALID.
- Order: warm-up process (throwaway: all gates + short timing), then B1, B2 in fresh processes, arm order flips every rep, 100 reps per arm after 3 discarded warm rounds.
  Clean timing = cold L2 (256 MB flush before each replay), single graph replay, event-timed, net of the empty-graph cost. A **WARM** series (no flush, 40 reps) is also recorded and
  labelled: a warm-only difference is an L2/cache effect and is never a physical-DRAM claim. Separate nsys pass (U4, pooler size, zeros + judge, O1 vs C interleaved, sequence-checked);
  P4 clock log per block (`p4_validity.py`).
- Floor: ordinary arms may never be faster than `bytes / 4.8 TB/s` (INVALID). Compressible arms are exempt on purpose (fewer physical bytes can legitimately beat it), and when below it the report
  says so, labelled INFERRED.

## Predictions (CLAIMED, none measured)
- Generic compression is expected to be supported on H100/H200-class parts (public docs), engaged for zeros. Whether the SM read path benefits is the unknown.
- randn/sqrt(K) BF16 weights have ~full-entropy mantissas: a generic block compressor is expected to find little or nothing, so `COMP_NEUTRAL` is the expected outcome for judge_bf16.
  This is a prediction about the data, not about the hardware; the zeros control separates the two.

## Verdicts (fixed now; thresholds not changed after data)
Per (dataset, size, U) and block: ratio C/O1 per rep (median, 1000-resample bootstrap 95% CI, fixed seed). Class: FASTER if CI upper < 0.97; SLOWER if CI lower > 1.03;
NEUTRAL if CI within [0.97, 1.03]; else MIXED. A cell counts only if both blocks agree. INVALID if A/A (O2/O1) median is outside 1 +- 0.015 anywhere, any gate fails, P4 is not VALID, or an ordinary arm is below the floor.
Precedence: `NO_ENGAGEMENT` (zeros at 37.7 and 67.1 MB, U4/U8, not all FASTER: granted, but the effect is unobservable through this path, so a judge_bf16 null is uninformative) >
`CONFOUNDED` (random bytes not all NEUTRAL: a mapping effect, not compression) > `COMP_NEUTRAL` / `COMP_FASTER` / `COMP_SLOWER` (all 6 judge_bf16 cells) / `COMP_MIXED`.
No compression ratio is ever reported or inferred: only granted type and time ratios.

## What this cannot prove
- Granted != compressed: the property only says the allocation is *eligible*. Engagement is inferred from the zeros control's time, not observed (no counter is read).
- Not a serving result: it needs a per-weight `cuMemCreate` allocator in `prepare()` (unproven in the harness/SGLang integration, legality of driver-API allocation inside a submission unreviewed), a real-model weight sample (the judge generator is a stand-in distribution), TP/EP layouts and L2 behaviour with concurrent kernels. A byte-plane repack follow-up (Astra #9, second step) is a different experiment and is NOT started here.
- Single GPU specimen, flat 1830 MHz clock; the pooler weights are a prefix proxy for the qkv/o sizes.

## Cost / scope
Probe < 2 min. Full path expected 8-10 min, **cap 25 min** (inner timeouts: build 360 s, probe 120 s, warm 420 s, B1/B2 420 s each, nsys 300+120+60 s). No keepalive, no okc, no network. An unsupported or ungranted result ends the job at the probe.
