# M0e offline v4: sensitive known answers and restored subnormal products

This new packet copies the v3 seal. All older packets and every `serving/m0e_20261105_v*`
directory remain read-only. Historical reports, reviews, scripts and receipts retain their original names
or version suffixes. `DECISIONS_v3.log` is the historical copy of T3's unsealed v3 receipt; it grants no
current launch authority. T3 owns the current `DECISIONS.log`, deliberately outside both inventories.
The builder does not create it. Current hashes are in SEAL.json and the final handoff.

**No GPU, compiler, Docker, VM operation, vmctl invocation, OKC, external network, weight fetch, Git
mutation or messaging to other threads was performed.** CPU commands used one managed dev-job session:
`20261108T131503-m0e-offline-v4-fix-086cf32cc30f`. Source and fixtures are final-byte qualified before seal.
This is REPORT-ONLY, not one of the serving stages and not performance evidence.

The provider-stream interruption cancelled the first final-suite driver during the separate nonzero-reference
fixture. Its complete sensitivity-matrix receipt remained on disk. Before resuming, the managed unit was
confirmed inactive with no surviving test process; current source and receipts were re-read. The same session
reran the entire final-suite driver, including fail-first controls, the fresh device proof and all unit/sweep
fixtures. The separate reference fixture, aggregate receipt and final audits were completed before sealing.
No result is inferred from the interrupted process.

## Accepted findings and construction

Both blocking findings are accepted. V3's all-nonzero rule did not establish magnitude sensitivity:
SC6 normalized every answer to a saturated sign constant, and moving the hot scale bytes removed the
LUT subnormal decode range. No comparator, bound, original mutant dose or budget cap is changed.

V4 restores the synthetic generator's original scale bytes, retains positive gates and signed up/down
codes, and puts forced endpoints only in unread block 255. Each token receives its own exact power-of-two
input. The fixed search range is 2^-12..2^19. It chooses the largest power for which that token has a
finite, nonzero answer changing under every required fault. If no such power exists it raises; there is
no partial-coverage fallback. The final scorer still requires exactly T nonzero output elements,
zero output-vs-independent-reference differing elements, and zero module-vs-independent-reference
differences, with the same bit comparators.

**Acceptance is now every token reacts to every standard decode mutant.** `ka_math.py` expresses the
one-product chain with the pinned independent reference's own decode/rounding helpers. Runtime records
each fault's sensitive-token count, exponents, tensor-read-back endpoints, subnormal bytes read with a
sensitive product, and chain-vs-pinned-reference differences. Summary independently checks exact inventory,
types, domains, all eleven counts equal T, chain differences zero and LUT subnormal union 1..7.

The eleven fixed faults are the reviewer's eight core faults (x2 down global scale, up-global-column
substitution, gate/up/down scale-byte neighbours, gate/up/down FP4 magnitude steps), plus next expert's
scales, gate/up/down scale reads from the next block, and an up sign flip. The layout fault is concretely
the next-block substitution on all three roles, not a claim to cover every possible transpose/permutation.
For byte 1 the neighbour is 2; otherwise it is byte-1. FP4 magnitudes increment except 7 decrements,
preserving sign. Wrong-expert scales come from (expert+1)%32, including global scales. All doses are fixed.

## Fail-first evidence (MEASURED CPU)

Expectations come from PREREG's every-token sensitivity, exact-T nonzero, full subnormal range, and actual
tensor endpoint rules. Old packets were not modified. `tests/sensitivity.py` extracts the actual producer's
construction/input statements via AST; only device arguments become CPU. The norm stub exposes the exact
effective BF16 gain asserted by the real norm constructor. Every old and final clean scalar answer is
bit-identical on every element to the complete pinned FP64 stock-first reference. The older failure
screen evaluates all eleven faults in this exact scalar chain; separate full-reference fail-first tests
directly confirm a rejecting fault without taking expected answers from that chain.

| rule check | untouched baseline | v4 |
|---|---|---|
| Every token reacts, all eleven faults (exact scalar screen, all clean answers independently bit-checked) | v2 0/6 cases pass, 44/288 zero tokens; v3 2/6 pass, SC6 x2 reacts on 0/96 | 6/6 cases pass; 0/288 zero tokens; every fault reacts on every token, confirmed by all 66 full-reference mutant calls |
| Direct full-reference x2, SC6 T32 | v3 0/32 reacting, assertion fails, rc 1 | 32/32; full_failure_prmt_sc6_v4_final.json |
| Direct full-reference x2, LUT T32 | v2 29/32 reacting, assertion fails, rc 1 | 32/32; full_failure_lut_v4_final.json |
| LUT subnormal bytes read with sensitive products | v3 empty set, coverage assertion fails, rc 1 | full 0x01..0x07 at both widths |
| Actual tensor endpoint read-back | v3 echoes (1,63) for tensor min/max (17,29), assertion fails | (17,29), fixture passes |

Receipts live in `tests/out/`; `tests/opus_round4/` retains the reviewer's measured starting construction
and sweep provenance. The v3 baseline also exposes one PRMT down-byte-insensitive token per width. The
stronger rule catches and fixes it without changing a threshold.

## Full pinned-reference sensitivity matrix (MEASURED CPU)

| fault | LUT T32/T64 | PRMT T32/T64 | SC6 T32/T64 |
|---|---|---|---|
| y_x2 | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| up_global_col | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| gate_byte | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| up_byte | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| down_byte | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| gate_fp4 | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| up_fp4 | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| down_fp4 | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| next_expert_scales | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| layout_next_block | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |
| up_sign_flip | 32/32 / 64/64 | 32/32 / 64/64 | 32/32 / 64/64 |

Each cell is reacting tokens at T32 / T64. All six clean full-reference cases have exactly one nonzero
answer per token. `sensitivity_v4_final.json` records the complete matrix and source hash. With
`--full-mutants`, `tests/sensitivity.py` reruns the complete pinned `m0_box.ref_reference` for every fault,
checks reacting tokens directly against the clean full reference, and checks every output bit against
the scalar result. This is six clean plus sixty-six mutant full-reference evaluations, not kernel runs.

Most faults change layer tensor data only. The up-only wrong-global-column fault requires temporarily
injecting the reference's global-scale reader so gate/up rows can receive distinct columns. Its reference
body and rounding helpers remain pinned and the reader is restored in `finally`; this deliberate fault
injection is not presented as an unmodified clean oracle. The clean call uses the unchanged pinned reader.

## Subnormal coverage and input range (MEASURED CPU; source contract as cited)

| LUT product role | T32 sensitive native bytes | T64 sensitive native bytes |
|---|---|---|
| gate | 0x1, 0x2, 0x3, 0x4, 0x5, 0x7 | 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7 |
| up | 0x6 | 0x4, 0x5, 0x6 |
| down | 0x1, 0x3, 0x7 | 0x1, 0x3, 0x6, 0x7 |

Both widths cover the full 0x01..0x07 union. V3 covered none; v2 covered 1,2,4,5,6,7.

| family | T32 input min/max | T64 input min/max |
|---|---:|---:|
| lut | 512.0 / 262144.0 | 512.0 / 524288.0 |
| prmt | 256.0 / 262144.0 | 256.0 / 524288.0 |
| prmt_sc6 | 0.25 / 64.0 | 0.25 / 128.0 |

All inputs round-trip BF16 exactly. The largest chosen input is 524288 (2^19); BF16 finite maximum
is 3.3895313892515355e+38 and FP32 maximum 3.4028234663852886e+38. All reference
intermediates remain finite on FP32 conversion. The largest observed clean pre-norm square is 0.0023380314851237927.

Coverage requires a read of that native byte, a nonzero FP4 code and answer, and a changed final answer
when that role's byte is perturbed. It counts products, not unread endpoint storage. `coverage_fixture.py`
asserts all seven bytes; its v3 fail-first receipt rejects the empty set. Endpoints now come from actual
uint8 tensor min/max, not producer constants. The endpoint fixture reads tensors with min 17/max 29;
old v3 echoes 1/63 and fails, v4 reads 17/29 and passes.

`INPUT_RANGE.md` cites the unchanged public BF16 input contract (`patch.diff:4323-4326`), BF16 pointer
(`:1252`), BF16 operands/FP32 accumulators (`:1374-1447`, `:3140-3145`) and stock-first accumulator scaling
(`:2110-2119`, `:2386-2410`). There is no FP16 conversion or input-amplitude clamp in this runner contract.
The CPU fixture checks exact BF16 conversion and finite FP32 intermediates; torch.finfo supplies the finite
dtype maxima. A conservative sparse bound, including the required faults, puts the pre-norm square below
2^102 and every earlier BF16/FP32 intermediate below its finite limit. These are synthetic numerical stress
inputs, not a claim about real activation amplitudes, Tensor Core FTZ behaviour or H200 bit equivalence.

## Final suites and seal (MEASURED CPU)

| suite | passing | receipt in tests/out/ |
|---|---:|---|
| fixtures | 25/25 | fixtures_v4_final.log |
| runner_fixtures | 5/5 | runner_fixtures_v4_final.log |
| idle_fixtures | 3/3 | idle_fixtures_v4_final.log |
| operator_fixtures | 6/6 | operator_fixtures_v4_final.log |
| summary_io | 7/7 | summary_io_v4_final.log |
| deadline_fixtures | 9/9 | deadline_fixtures_v4_final.log |
| fix_round | 12/12 | fix_round_v4_final.log |
| round3_fixtures | 6/6 | round3_fixtures_v4_final.log |
| transient_results | 4/4 | transient_results_v4_final.log |
| round4_fixtures | 10/10 | round4_fixtures_v4_final.log |
| coverage | 3/3 | coverage_v4_final.log |
| total unittest cases | **90/90** | suite_counts_v4_final.json |
| schema-sweep decisions | **1362/1362** | sweep_v4_final.json |
| independent-reference clean construction | **6/6 cases, 288/288 nonzero tokens** | ka_reference_after.json |
| full pinned-reference mutant cases | **66/66**, every token reacts | sensitivity_v4_final.json |
| direct full-reference x2 regressions | **2/2** final cases | full_failure_*_v4_final.json |
| source/index nonzero-code controls | **2/2** widths | ka_index_v4_final.json |
| device/build-input proof | **IDENTICAL** | device_code_proof.json |

The summary sweep repeats vacuity, contradictory-evidence and count-domain attacks, including all eleven
new fault counts, missing evidence, malformed exponents, replica differences and non-LUT subnormal claims.
Expected PASS/FAIL/INCOMPLETE values come from rule text, not the code under test. Old numerical
FAIL/INCOMPLETE expectations are retained. Fabricated valid controls gain the mandatory new evidence fields.

The device-input proof uses a fresh managed scratch source tree built from this packet's unchanged
`patch.diff`: CUDA/C++ text and all six build-state defines/library names/load-inline inputs match the pinned
baseline. CUDA SHA256 remains `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527`.
This proves source/build-input identity, not SASS or GPU behaviour. The final audit verifies prior seals,
current source hashes, the exact weight-plan subset and operator preparation on a CPU clone. Drifted copied
fuse/deadline helpers are refused; start flags stay false by default. A final `audit_packet.py --read-only`
rechecks operator preparation against the sealed bytes without writing to the packet. All current source files are sealed.

## Local notes and unchanged operational conditions

**Endpoint echo fixed.** Actual tensor reads replace constants, with fail-first evidence above.
**xargs -r explained.** The final durable-file inventory can be empty. GNU xargs -r avoids invoking
sha256sum with no file arguments, which would hash stdin and record a bogus `-` entry. The existing flag
is retained; only an explanatory source comment is added. Empty inventory handling is not GPU coverage.

The following remain stated notes, not fixed:

- Negative gates remain absent from decode-ka in every family; Gaussian checks exercise negative SiLU.
  Signed up/down codes remain. V4 proves only the fixed sparse products and eleven concrete faults.
- The session's own stop path still depends on writes to its ops directory (Opus N-e). The independent fuse
  has best-effort diagnostic writes and does not share that dependency. Real disk-full/permission/provider
  faults were not tested. Idle guard, bounded.py and stop_plan.py are byte-identical to v3.
- Cosmetic session wording about an armed fuse/restored HOLD_START can be imprecise after early failures
  (Opus N-d). Actual restore/read-back and disarm rules remain as implemented.
- Retained N2: bounded.py calls communicate() without timeout after killpg; an escaped descendant retaining
  stdout can extend the wait. The cap is not a physical cloud-stop guarantee.
- Retained N3: idle guard lacks OWNER read-back/non-regular-file refusal; an adversarial FIFO can block.
  Group TERM rolls back, KILL-only exit can strand state. No sibling guard changes are imported.
- Retained N4: literal 1e999 can become infinity and prevent summary writing under allow_nan=False. The
  pinned producer cannot emit it; missing summary is not PASS.
- Retained N6: malformed evidence can make the whole same check INCOMPLETE, hiding another row's FAIL.
  Across separate checks FAIL still takes precedence. This does not create PASS.

GO is **DECIDED for v4 under Yannic's standing carry-over rule**, with the unchanged patch and conditions:
different-vendor re-check finds nothing to fix; own separate start at least one hour after the main start;
spot strictly below $3/GPU-h; same 30 GPU-min cap; same numerics-only exemption. T3 records the carry-over
beside the seal. No timing or speed claim, A/B arms or serving-stage claim. This job cannot share an
unchanged v5 start, whose session owns its stop. Weight source/fetch/cleanup and no-reuse assumption remain
as in PREREG; no token or weights enter results/git.

**CLAIMED expected GPU-min**, unchanged extrapolation basis in PREREG: widths 3, handoffs 1, decode-ka 7,
global-scale 2, mutants 2, shared setup/warm/fetch/stop 5; total 20. Added vector-only selection/sensitivity
calculations are unmeasured and charged to decode-ka within its unchanged cap. Hard end remains 30 GPU-min.
Work/fetch/fuse/end cutoffs are unchanged. No lower-priority coverage is appended if time remains.

Still unverified: H200 outputs, CPU/GPU reference last bits and FTZ, actual six builds, judge image/runtime,
GPU memory peaks and occupancy/cost; real weights/global-scale items and fault-matrix GPU results; network
fetch/cache, SSH/rsync, systemd timer firing, cloud stop latency and physical billing end. All omitted campaigns
remain exactly as in PREREG. A different-vendor re-check of these sealed v4 bytes remains a pre-run condition.
