# Attention owner review — 2026-10-31

Written after live date check **16:48:44 UTC / 17:48:44 CET**. This is a new,
owner-specific note; shared problem KB and earlier seals remain unchanged.

Report and executable CPU proofs:
`dev/research/problem_owners_2026-10-31/attention/review_20261031_v1/REVIEW.md`,
`probe.py`, `partition_probe.cc`, `results.json`, `analyze.py`, `analysis.json`.
Source: frozen attention hard4 MD5 `fb98ce3132e2452e26600492be48f010`.
Copied Python AST/list-map snippets derive from vjeux/okc-2026 commit
`3fa2f6b8c529a1107581dda54cfbb0b818223437`, Apache-2.0; attribution is in the
probe files. No kernel/package edits, children, GPU/VM/SSH/queue/okc/git actions.

## TRIED / source proofs

- **F1 / RULE-BREAK boundary, standalone lineage:** hard3/hard4's `pr8` is an
  identity before output rmsnorm (`hard4.py:969-975,4262-4269`), unlike stock's
  explicit BF16 input to norm_gate (`baseline.py:129`). MEASURED CPU witness
  changes final BF16 output at one coordinate. Current decode rnx4w has the
  correct BF16 round-trip at `:1058-1063`; this is not a new rnx4w finding.
  Future standalone candidates must retain that boundary.
- **F2 / counterexample to broad admitted support:** MEASURED CPU execution of
  actual C++ segment-list and virtual SEGK map. At B128/q1 with 64 long131072
  then 64 short16 requests, cap64 omits the last request's 17 keys. At B256/q8
  with 128 long then128 short, it omits 936 keys of requests217–255. Cap-only
  CPU controls restore complete coverage; scored-like/mixed B32 controls pass.
  Actual Python guards admit both cases; selected q1 FPART list equivalence is
  checked. No GPU failure or serving-max32 failure is claimed.
- **F3 / integration prerequisite:** actual CPU `_scratch_base` grows caches
  and relocates storage. Repeated identical pairs are stable. Fresh short V
  paired with grown K bypasses validation (invalid pair, not a valid-input
  counterexample). No stale-pointer CUDA replay was attempted. Do not port
  caller-pool resizing into serving; establish reserved scratch or native masks.
- **F4 / desk inventory, not timing:** actual Python dispatcher at sliding q8
  B15/16/23/24/31/32/33 launches255/128/115/264/248/128/264 CTAs. B32 override
  bypass changes128 to256 with all other plan defaults fixed. Existing B32
  choice has historical timing rationale. Do not assert a speed cliff from a
  geometry cliff or delete a table entry merely for smoothness.
- **F5 / conditional contract:** actual `_workspace` returns identical backing
  tensors for repeated same-device calls. Sequential reuse is intentional;
  independent-stream safety needs its own contract/evidence.

## REVISIT

Prefer a new lawful single-tile sliding schedule test over a generic full-q8
scheduler rewrite. Request-local readiness can expose completed requests early,
but the dependency model still requires the late producer for the last request;
the historical no-finalize delta is not all recoverable work. This direction
remains UNTESTED on hardware, not REFUTED by a CPU cost model.

CALCULATED conditional sensitivity from historical hard4 judge draws:
0.25us on all six sliding shapes corresponds to about1.14% attention score;
1.35us on full-q8 B16/B32 corresponds to about0.27%. These are neither measured
nor predicted gains, and the historical hard4 baseline needs the BF16 repair.
Do not add attention percentages directly to decode score.

XP2 warm-v3 and full timing remain separately HOLD under their exact reviews.
Root retains shared-package repairs and operations. No old negative mapping was
rerun or reopened, no thresholds changed and no performance claim established.
