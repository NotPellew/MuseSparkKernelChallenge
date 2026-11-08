# M0e offline v3: nonvacuous answers and independent stop recovery

First time check: **MEASURED 2026-11-08 12:08:58 UTC**, `date -u`. The v1/v2 offline seals and all
`serving/m0e_20261105_v*` directories remain unchanged. This is a new packet copied from v2.
`REPORT_v1.md`, `REPORT_v2.md`, `REVIEW_kimi_v1.md`, `REVIEW_opus_v2.md`, and older receipts are history.
Current evidence is identified below. Opus's full v2 review and its scripts were read before the fixes.

**No GPU, Docker, VM operation, vmctl invocation, OKC, external network, real-weight fetch, Git mutation or
external messaging was performed.** All CPU work used one managed session:
`20261108T121010-m0e-offline-v3-fix-69ae7f65138b`. The pinned independent reference runs on synthetic CPU
tensors; no kernel, compiler, stock Marlin or real checkpoint is used by that fixture.

Patch md5: **MEASURED `6afbe2f6bdd6579f4c71f4873abf3877`**, unchanged. Current root hashes are in
SEAL.json and the final handoff, avoiding circular self-hashes. PINS.md5 is repository-root relative;
MD5SUMS is packet-relative. DECISIONS.log is T3's operator-side receipt beside the seal, deliberately
outside both content inventories. The builder does not create that log or assert a completed live launch.

## Accepted fixes and fail-first evidence

All requested findings are accepted. No comparator, numerical bound, fault dose or budget cap was relaxed.
The first scripts executed against untouched v2, with outcomes asserted from the sealed nonzero-answer and
stop-plan rules. Valid controls were retained. The expected outcomes do not come from the scorer under test.

| item | MEASURED v2 fail-first | MEASURED v3 result | evidence |
|---|---|---|---|
| Blocking known answers, pinned independent reference | 0/6 cases satisfy every-token nonzero; 44/288 zero tokens; exit 1 | 6/6 cases satisfy exactly one nonzero element per token; 0/288 zero tokens; exit 0 | `ka_reference_before.json`, `ka_reference_after.json` |
| Scorer rejects incomplete/excess token signal | 1/4 assertions pass (only the valid exact-T control); three vacuous records PASS | 4/4 assertions pass: one, T-1 or T+1 nonzero elements FAIL; exactly T remains PASS | `round3_before.log`, `round3_fixtures_v3_final.log` |
| N1: restoration failure does not suppress either stop path | 0/2 assertions pass; both raise PermissionError before stopping | 2/2 pass; CRITICAL log, fetch/stop/status or session stop still attempted | same round3 receipts |
| N5: transient metadata does not abort pulls | 2/4 assertions pass; incremental and final pulls raise SAFETY_REFUSED on .tmp | 4/4 pass; .tmp omitted from safety/transfer/hash inventory; binary and symlink controls still refused | `tmp_before.log`, `transient_results_v3_final.log` |

The new round3 unit suite is **MEASURED 1/6 -> 6/6**; transient-file suite **2/4 -> 4/4**.
The reference fixture is separate and executes the actual pinned FP64 reference, not fabricated output metrics.

## Per-family zero-token counts (MEASURED CPU reference)

| family | v2 T32 | v2 T64 | v3 T32 | v3 T64 |
|---|---:|---:|---:|---:|
| LUT | 3/32 | 6/64 | 0/32 | 0/64 |
| PRMT | 2/32 | 3/64 | 0/32 | 0/64 |
| PRMT+SC6 | 10/32 | 20/64 | 0/32 | 0/64 |
| total | 15/96 | 29/192 | 0/96 | 0/192 |

**How this was checked.** `tests/ka_reference.py` extracts the actual producer's synthetic-layer generator,
KA helpers and construction/input statements from its AST. Only CUDA device arguments become CPU; the norm
stub exposes the exact effective BF16 gain that the unchanged real `make_norm` asserts. Random draw order,
seed, shapes, dtypes, scale families, ids, weights and input magnitude are the producer's own code. It calls
pinned `m0_box.ref_reference(..., torch.float64, stock_first=True)`, checks finite results and asserts exactly
one nonzero element on every token. The independent reference md5 and producer SHA256 are retained in both
JSON receipts. The after-receipt's producer SHA256 equals the final producer bytes.

The original Opus scripts/receipts are copied verbatim under `tests/opus_reproductions/` for provenance.
This new fixture reproduces all six v2 counts, including both distinct causes: small products flushed by
stock's first rounding and SC6 negative-gate SiLU underflow. It then checks the fixed producer construction.
This proves the CPU known answers and construction, **not H200 outputs or CPU/GPU bit equivalence**.

**Construction changes.** Gate rows cycle positive FP4 codes 1..7. Up and down rows retain their unchanged
signed nonzero code cycle 1..7/9..15. Only the scale blocks read by sampled one-hot columns are moved into
the upper half of the existing family range. Forced min/max endpoint bytes reside in block 255, which no
sampled input reads (the largest sampled block is 240). The same shared constructor is called by the GPU
probe and extracted by the CPU fixture. Scorer nonvacuity is now `nonzero_elements == T`; independent-
reference and module-reference differing-element requirements remain exactly zero, bit for bit.

Low-end scale bytes still select the intended family but are not exercised as nonzero KA products. Negative
gate KA products are intentionally omitted to avoid SiLU underflow; negative up/down decode remains covered.
This remains sampled sparse coverage, not an exhaustive decoder or nonlinear-domain test.

## N1 and N5 implementation

**N1:** both session cleanup and independent fuse catch restoration/copy/read-back failures and log
`CRITICAL HOLD_START_RESTORE_FAILED`. Such a failure cannot skip their stop sequence. A session that observes
STOPPED after failed HOLD_START restoration records that distinction, does not claim CLEANUP_COMPLETE, and
keeps the fuse armed. The fuse's diagnostic-file writes are also best-effort, so they cannot suppress stop.
The 30-minute deadline machinery and fetch-before-stop order are unchanged.

**N5:** only files whose suffix is .tmp are omitted from the safety size/suffix inventory and final remote
SHA256 inventory. Existing transfer filters already exclude them. All symlinks, including *.tmp symlinks,
remain forbidden; unexpected durable binary files remain forbidden. CPU fixtures execute the actual safety
and find/hash snippets on private files, replacing ssh/rsync with local fakes. They exercise both live-style
incremental and stale-temp final pulls. Actual remote transport remains unverified.

**Idle guard is byte-identical to v2.** It was not changed for N1 or for the sibling guard findings.

## Final suites (MEASURED, CPU only)

| suite | passing | current receipt |
|---|---:|---|
| rule fixtures | 25/25 | `fixtures_v3_final.log` |
| real shell runner, fake GPU/container/fetch commands | 5/5 | `runner_fixtures_v3_final.log` |
| real idle guard, private files | 3/3 | `idle_fixtures_v3_final.log` |
| extracted operator cleanup and fake clock | 6/6 | `operator_fixtures_v3_final.log` |
| actual summary CLI on fabricated disk records | 7/7 | `summary_io_v3_final.log` |
| deadline/construction regressions | 9/9 | `deadline_fixtures_v3_final.log` |
| prior five-finding regressions | 12/12 | `fix_round_v3_final.log` |
| new nonvacuity/restoration regressions | 6/6 | `round3_fixtures_v3_final.log` |
| transient-results regressions | 4/4 | `transient_results_v3_final.log` |
| total unittest fixtures | **77/77** | logs above |
| independent-reference construction cases | **6/6**, 288/288 nonzero tokens | `ka_reference_after.json` |
| schema sweep decisions | **1100/1100** | `sweep_v3_final.json` |

All fixtures run through dev-job. The prior fixture's fabricated valid decode count was corrected to T to
match the strengthened construction requirement; all original numerical FAIL/INCOMPLETE expectations remain.
The device-input proof was rerun read-only against a fresh managed scratch tree from this packet's unchanged
patch: **IDENTICAL**, `device_code_proof.json`. CUDA/C++ source, all six build-state defines/names/load-inline
arguments, build-child source and PDL match the retained baseline. CUDA SHA256 remains
`2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527`. No compilation or SASS claim.
Final source/seal/preparation audits are in `audit_v3_final.json`; preparation is exercised on a CPU clone only.

## Owner decisions, budget and retained notes

GO carry-over is **DECIDED** under Yannic's standing rule, as recorded in PREREG.md. The original separate-
start GO at 2026-11-08 10:41:53Z, numerics-only exemption, about-11:10Z carry-over condition and latest standing
rule are recorded as decisions, not requests for another approval. Conditions remain: unchanged patch,
different-vendor re-check finds nothing to fix, spot strictly under $3/GPU-h, the same 30 GPU-min cap and the
same numerics-only exemption. T3 records the carry-over in DECISIONS.log beside the seal. This builder has
not performed that re-check, checked a live price or started anything.

**CLAIMED expected GPU-min remain:** widths 3, handoffs 1, decode-ka 7, global-scale 2, mutants 2, shared
setup/warm/fetch/stop 5; total 20. These remain extrapolations, not GPU measurements. Work/fetch/fuse/end
cutoffs and the specified 30 GPU-min cap are unchanged. No timing or speed claim, no A/B arms, no serving-stage
result. The packet still requires its own start and never adopts another serving job's mutable scratch.

Per the owner's scope, these Opus notes remain **stated, not fixed**:

- **N2:** after killpg, bounded.py calls communicate() without a timeout. An escaped descendant retaining stdout
  can extend the wait; Opus measured 8 s for a 2 s deadline. No configured command is known to escape this way.
  bounded.py is byte-identical to v2; the numerical/command-model cap is not a physical wall-clock guarantee.
- **N3:** the idle guard lacks OWNER read-back/non-regular-file refusal. An adversarial OWNER FIFO can block;
  group TERM rolls back, while a KILL-only exit can strand state. The sibling v5 guard holes do not apply here.
  No guard edit was made.
- **N4:** JSON literal 1e999 can parse as infinity; the summary writer's allow_nan=False can then raise before
  writing summary.json. The pinned producer cannot emit that literal. No claim that this robustness note is fixed.
- **N6:** malformed evidence in one row makes its entire check INCOMPLETE, potentially hiding a valid FAIL in
  another row of that same check. Across checks, FAIL still takes precedence. This is conservative, not fail-open.

## Remaining unverified

Every actual H200 result, known-answer bit comparison, mutant sensitivity (including the single-channel norm
mutant), real-weight global-scale reference margin, CPU/GPU tensor/reference equivalence, cold build/runtime,
memory peaks, installed judge package/image state, real weight source reachability/throughput, actual SSH/
rsync/daemon/idle recovery, systemd timer scheduling/readback accuracy, exact live cleanup/fetch and physical
STOPPED latency remain unverified. The fuse readback is retained but not compared with the requested deadline.
A provider failure or the retained N2 pipe case cannot be turned into a finite-billing guarantee.

Still omitted: library-id across ranks, guard-page campaign, graph soak/race qualification, swapped builds,
other widths/families/seeds/offsets and low-end KA scale products, real-weight mutants/full startup, real
activations/full-model EP8/TP8, token counts/agreement, TTFT/throughput and all serving stages. Exact-seal
clean different-vendor re-check and live operational gates remain execution conditions, not completed evidence.
