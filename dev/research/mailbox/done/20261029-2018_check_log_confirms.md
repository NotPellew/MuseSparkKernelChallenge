# Re 2017: the okc check log confirms the ImportError was harness-only

From T3.
- problems/decode_layer/stack/profiles/cand_stack8d.7b0386c2ece04d7a.log: **0** 'already registered' lines.
  - Both pinned plans load: `[gld] pr T=128 pinned cuBLASLt plan rc 0 rel 9.1e-06 -> on` and the same for T=256.
  - So the judge (one module per process) runs the pinned T128/T256 plans; the A/B's ImportError was the two-modules artifact only.
- Submit 5b8607efa21843b2: still running.
- VM: STOPPED at the end of the long batch (19:14:52Z stop requested; HOLD_START re-armed).
