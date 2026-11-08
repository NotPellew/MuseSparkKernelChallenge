# M0e offline v2: five accepted blockers fixed, desk/CPU evidence only

First time check: **MEASURED 2026-11-08 11:09:26 UTC**, `date -u`. The original offline packet,
`serving/m0e_20261105_v5/`, and `_v6/` were not edited. This directory was copied from the first packet;
`REPORT_v1.md`, `REVIEW_kimi_v1.md`, older receipt names and the copied reviewer reproductions are historical.
This report and receipts ending `_v2_final` describe v2. The parent review was read in full, with its exact
`adversarial.py` and `stop_boundary.py` reproductions, before code changes.

**No disputed blocking finding. All five are accepted.** No GPU, Docker, VM operation, vmctl invocation,
OKC, network/weight fetch, Git mutation or external messaging occurred. Scripts containing future VM commands
were inspected or exercised with fakes only. The only real timeout exercise launches an ordinary CPU Python
subprocess. All test jobs used one managed session:
`20261108T110947-m0e-offline-v2-fix-d0e4afa06c8b`.

Patch md5 is **MEASURED `6afbe2f6bdd6579f4c71f4873abf3877`**, unchanged. Current root seal values are in
`SEAL.json` and the final handoff; the report avoids a circular self-hash. PINS.md5 is rooted at the repository,
MD5SUMS at this packet. The final sealing command verifies both.

## Fail-first table (MEASURED, on the original sealed code)

Expected outcomes come from PREREG's nonempty arithmetic, explicit-null/witness schema, physical output
inventories and deadline requirements; DESIGN's mixed construction/nonfinite rules; and STAGES' no-vacuous-
evidence principle. They are not obtained from the scorer under test. `tests/fix_round.py --packet <parent>`
runs the rule assertions against the unchanged parent; exact reviewer scripts are retained in
`tests/review_reproductions/` and were executed on that parent first.

| finding | old behavior, reproduced | required/fixed behavior | fail-first assertions, before -> final |
|---|---|---|---|
| B1 all-empty widths/handoffs | both individual checks and the real full CLI PASS; CLI exit 0 | route-row count must equal T-((T+3)//4); only T1 all-empty; vacuous/inconsistent evidence INCOMPLETE | 0/3 -> 3/3 |
| B2 numeric plus rejection witness | finite mixed=0 plus `exact-zero violation` PASS | exactly one representation: numeric + null witness OR null numeric + allow-listed witness; contradiction INCOMPLETE | 3/4 -> 4/4, including unchanged valid controls |
| B3 impossible counts | T32 nonzero count 131073 and 33 distinct local scales PASS | reject impossible counts as INCOMPLETE; preserve possible zero-signal results as numerical FAIL | 0/2 -> 2/2 |
| B4 zero-product known answers | code-zero tokens [0,16] at T32; [0,16,32,48] at T64; down row codes also include zero | every selected gate/up/down row has a nonzero-magnitude FP4 code; no comparison or numerical bound relaxed | 0/2 -> 2/2 |
| B5 final commands at boundary | both final timer commands run at S+1800 with default 30 s caps | no command starts at/after end; clip earlier commands; keep HOLD_START and armed fuse on UNKNOWN | 0/1 -> 1/1; expanded boundary suite below |
| total targeted suite | 3/12 pass, 9 failures, exit 1 | 12/12 pass, exit 0 | `fix_before.log`, `fix_v2_final.log` |

Exact review reproduction receipts: `kimi_before.json`, `stop_boundary_before.json`. Source/index receipts:
`ka_index_before.json`, `ka_index_after.json`. The latter source analysis additionally accounts for FP4 code 8
being **negative zero**. Thus the original magnitude-zero token lists are [0,8,16,24] at T32 and
[0,8,16,24,32,40,48,56] at T64. V2 has neither code-zero nor magnitude-zero tokens in either sampled width.
This is an index/construction measurement, not a GPU numerical measurement.

## Fixes and sweep

- **B1:** independently recompute fixed mixed-route row counts, enforce the sole all-empty width, and reject a
  nonzero all-empty statistic. Corrected the fabricated valid fixture's formerly inaccurate `T-1` route count.
  The exact-zero test remains required; it cannot replace arithmetic coverage at any other planned width.
- **B2:** mutually exclusive numeric/witness schema for every mixed mutant; validate the complete schema before
  evaluating catch status. Explicit null with a valid witness remains accepted, numeric below threshold remains
  an escaped mutant FAIL, and equality to the original strict bound remains caught.
- **B3/sweep:** bound every decision-bearing count to its physical inventory, including both decode difference
  counts, nonzero elements, zero-route element counts and global-scale differences. Check fixed global output
  inventory, expert-offset domains, scale-byte domains and integer launch counts. Reject boolean/float counts.
  A possible actual count of zero remains a valid negative-control FAIL, consistent with the original zero-
  output/zero-distinct-scale fixtures; an impossible count is INCOMPLETE. No count can yield false PASS.
- **B4:** cycle FP4 codes 1..7 and 9..15, excluding both zero encodings. The down multiplier is coprime to this
  cycle, so both constructions include every nonzero signed code. `deadline_fixtures.py` checks the full native
  row-index ranges as well as the source-expression sampled-column reproduction in `fix_round.py`. No CUDA,
  build defines, activation rounding, fault dose, comparison bound or known-answer difference expectation changed.
- **B5:** final timer reads and fuse disarming check remaining time on each call, skip below one second, and use
  the unchanged absolute S+1800 deadline. Shared `bounded.py` also bounds every post-start external operator
  command, including logging's `date -u`, and kills the command process group on timeout. Exhausted logging
  records an explicit no-new-timestamp marker rather than spawning another date command.
- **Same deadline class:** replace the generated fixed-timeout shell fuse with sealed `emergency_stop.py`, which
  restores HOLD_START, fetches before stop, and clips date/fetch/stop/status commands to the same absolute end,
  even when the fuse fires late. No trailing date command. Preparation copies and hash-checks both new helpers.
  The guest idle lease's additional expiry grace is forced to zero in this runner, so fallback release is at
  the fetch deadline S+1500 rather than leaving a planned background expiry past the session boundary.
- **Review notes/sweep:** preserve a valid numerical FAIL when its own exit file is missing, recording exit
  evidence separately as INCOMPLETE. Reject duplicate JSON keys and cross-kind/unknown fields rather than silently
  accepting contradictory evidence. Warm and cleanup JSON use the same strict parser. Stale offline comments
  were corrected; the fuse schedule readback is still retained for inspection, not a measured scheduling claim.

**MEASURED sweep:** `tests/out/sweep_v2_final.json`, **1100/1100 cases pass**, no unresolved cases.
The same rule-derived sweep on the old scorer was **1035/1100**, exposing 65 validation failures
(`sweep_before.json`). The sweep includes valid controls, all-empty/contradictory count evidence, each physical
count's type/range boundaries, boolean/float launch sizes, empty block arrays, mixed representation combinations,
nonfinite and one-sided excess inputs, required dictionary-field deletion, duplicate JSON fields, empty warm
inventory, contradictory cleanup flags, and numerical FAIL with missing own exit evidence. This is a finite
CPU schema sweep; it is not a proof against maliciously fabricated metrics or GPU defects.

## Final CPU suites (MEASURED)

| suite | pass count | receipt |
|---|---:|---|
| inherited rule fixtures, corrected valid row counts | 25/25 | `fixtures_v2_final.log` |
| actual shell runner, fake GPU/container/fetch commands | 5/5 | `runner_fixtures_v2_final.log` |
| actual idle guard on private files | 3/3 | `idle_fixtures_v2_final.log` |
| extracted operator cleanup and fake stop clock | 6/6 | `operator_fixtures_v2_final.log` |
| actual summary CLI on fabricated disk records | 7/7 | `summary_io_v2_final.log` |
| new absolute-deadline/KA row-code suite | 9/9 | `deadline_fixtures_v2_final.log` |
| five-finding regression suite | 12/12 | `fix_v2_final.log` |
| total unittest fixtures | **67/67** | logs above |
| additional schema decisions | **1100/1100** | `sweep_v2_final.json` |

The new deadline suite exercises actual cleanup at fake relative times 1795, 1799, 1799.5, 1800 and 1801,
in UNKNOWN and STOPPED states; late fuse execution; process-group timeout behavior; no date probe after end;
and one real, CPU-only subprocess timeout. These are **command-model/CPU results**, not cloud shutdown evidence.

**Device-input proof rerun:** `device_code_proof.json`, **IDENTICAL**, using the unchanged v4 proof read-only
and a new managed scratch tree built from this packet's patch. CUDA and C++ source, CUDA SHA256, all six build
states/names/load-inline arguments, build-child source and PDL match M0d. CUDA SHA256 remains
`2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527`.
No compiler, SASS comparison, GPU or weight data was used. MEASURED `audit_v2_final.json`: 26 Python AST checks and 6 shell syntax checks pass; the actual preparation helper and generated pin/sync checks pass on a private CPU clone, both new helper drift injections are refused, default start flags remain false, the parent seal is unchanged, and the 14-range weight plan remains an exact v4 subset. No real operator session is exercised.

## Unchanged scope, budget and unverified work

**CLAIMED expected budget remains 20 GPU-min; hard command envelope remains 30 GPU-min.** Work ends at S+1380,
fetch/release at S+1500, the independent fuse starts at S+1680, and command/observation end is S+1800.
No cap was increased. Expected per-check GPU-min remain widths 3, handoffs 1, decode-ka 7, global-scale 2,
mutants 2, shared overhead 5. These are inherited estimates, not v2 H200 measurements. The packet is still
report-only, numerics-only, has no A/B arms or timing/speed claim, and requires its own reviewed start plus the
owner's confirmation of its numerics-only basis. It does not modify or co-run with the v5/v6 job.

Remaining unverified: every actual H200 output, known-answer bit result, mutant sensitivity (including the
single-channel norm mutant), real-weight reference margin, cold-build/runtime/memory peaks, installed image
and native package state, public-range accessibility/throughput, live SSH/daemon/idle recovery, systemd fuse
scheduling/readback accuracy, exact remote fetch/cleanup, and physical STOPPED latency. Software can bound
its command attempts; it cannot guarantee provider shutdown or finite billing during a cloud failure.
STOP_NOT_CONFIRMED, HOLD_START restoration and the armed-fuse contingency remain explicit.

Still omitted: library-id across ranks, guard-page campaign, graph soak/race qualification, swapped build
configurations, other widths/families/seeds/offsets, real-weight mutants/full startup, every serving stage,
real activations/full-model EP8/TP8, token counts/agreement, TTFT and throughput. Opus's exact-seal review is
outstanding. Nothing here grants a start, a waiver, a serving pass, GPU correctness or a speed claim.
