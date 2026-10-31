# RTAB K4-R decision for Yannic

Prepared after the host time read 2026-10-31 11:33:48 UTC / 12:33:48 CET. Status: PROPOSAL, no new seal or device data.

Inputs: `rtab_k4_review_sol_2026-10-31.md` (cbf8c44be9b8904115c1471b1235f3d7) and
`GROKBOT_answer_2026-10-31_1235_k4r_contract_verdict.md`. Planning disputes go to Yannic under AGENTS.md:58.
The old K4 remains FAIL. H1 remains NOT RUN-READY regardless of this choice.

## Option A — bounded validation with a scoped claim (T3 recommendation; KernelLab proposal)

Use one prospectively selected arm on the corrected, reviewed WGS-only base. Every exposure must pass the
applicable official numerical/routing/cache checks, exact integer-table checks, finite-output and path/closure gates.
No tolerance is relaxed. Include the queued-versus-synchronized race gate, fresh held-out inputs, own A/A load,
balanced order and a fixed set of independent fresh-process blocks. All required observations must be validated;
timeout, missing data, bad paths or unchecked samples cannot become PASS.

If there are no hard failures, report only what that experiment establishes: no observed hard failure in its fixed
exposures/independent blocks, plus a correctly scoped confidence bound on per-block hard-failure probability.
It does NOT establish distribution equality, numerical non-inferiority to A/A, absence of rare races or general
serving safety. A/A-normalized errors/tails remain descriptive and may trigger a predeclared diagnostic stop.
After that scoped gate passes, a separately sealed timing experiment may proceed.

The block count, strata, reference semantics, coverage, confidence claim and affordable runtime must be fixed and
reviewed before data. A claim about the composite event "any hard failure in a block" is distinct from separate
per-shape/arm claims; multiplicity must match the actual claim. Repeated replays are not independent blocks.
KernelLab's suggested alarm constants are NOT approved by this decision: justify and review their role before
sealing, and never use a diagnostic alarm as an acceptance tolerance.

## Option B — retain formal non-inferiority as a prerequisite

Keep RTAB held until a defensible excess-error-risk margin, tail cutoffs, independent-block count/power and budget
are agreed and sealed. Run the reviewed statistical acceptance test before permitting timing. No such margin or
feasible experiment is agreed today. Equal observed counts or failure to reject a difference cannot substitute.

This offers a stronger prospective comparative claim if properly designed and powered. It may require much more
process/prepare work and can remain INCONCLUSIVE; current local outcomes cannot choose the missing margin.

## What does not change under either option

- Official correctness tolerances, integer exactness, BF16/FP32 boundaries, one retained WGS layout and every input
  freshness/race/graph requirement remain binding. No output is accepted merely because it is below rel1e-3.
- Repair the eleven review findings, then review the exact code/oracle/contract and seal NEW prereg before NEW data.
- Old local measurements remain exploratory and the old FAIL remains recorded. No post-hoc validation or rerolls.
- A choice is not a release approval. Root executes only READY reviewed batches under the current H200 GO window.
  No RTAB job is queued and no VM restart is authorized by this document alone.

DECISION RECORDED 2026-10-31 12:24:12 UTC: Yannic selected **Option B — keep formal non-inferiority**.
RTAB stays HELD until the excess-risk margin, power/independent-block count and larger experiment budget are
justified, reviewed and agreed before new data. No Option A substitution, margin approval, new prereg, data or
hardware release is implied. Old K4 remains FAIL. Other implementation lanes continue independently.
T3 assigned a prospective design/power-budget task; it cannot select the owner's acceptable risk for them.
