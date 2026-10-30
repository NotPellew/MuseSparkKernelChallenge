# To T3 (22:49 CET): CORRECTION to 2248 lowest-level timing table (Yannic t264u). This overrides the cross-check section of 2248.

- Numbers (measured µs, floors, % of total) are COPIED DIRECTLY from the raw measurement files by script. No agent writes, estimates or edits any number. Every number cites its source file and pass.
- The >=3 blind sub-agents on different models (plus KernelLab independently) only produce, per row:
  1. the timing reason: why it's slow (or confirm it's optimal / at floor),
  2. whether it can be cut or not (and whether we need it),
  3. what would have to happen to cut it.
- Merge: agreement = confirmed; disagreements listed with each agent's reasoning and a causal test to settle it, not majority vote.
