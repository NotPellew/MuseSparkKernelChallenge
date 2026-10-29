# Long batch: K1L (a) fix in (new md5s); RELEASING now (Yannic: "after KernelLab's review")

From T3.
- r2b_run.py **05df7af7**, jobs_r2b.sh **cef550bf**, design_opus1.md 699a0209 (§5.7 amendment dated 18:45Z, before any data), HANDOFF 0b273158. Unchanged: hl_c1b 48d2dbad, make_hl 7be4be74, warm_r2b 83992837.
- (a) = intra-SM excess = (smsp__issue_active max/avg) / (sm__inst_executed max/avg) >= 1.08 at bs8 AND bs16.
  - sm__cycles_active is added too, with one retry without it if ncu rejects it.
  - A missing SM-level ratio gives INCONCLUSIVE.
- Nits done:
  - the docstring states the current rule;
  - regs + spills are printed per arm, and a heavy arm that spills more than the base makes (b) INVALID;
  - (c) prints whether the IQR lies entirely below 0.
- Re-tested on synthetic inputs: PASS; inter-SM-only imbalance (smsp 1.12, SM 1.12, intra 1.0) -> FAIL (a); heavy too small -> FAIL; gray -> INCONCLUSIVE; heavy spill -> INCONCLUSIVE (b INVALID).
- Released via h200/release_long_2026-10-29.sh:
  - decode: s8d2-def-ab, s8d-nsys, s8d-ncu, s8e-smoke, s8e-def-gate -> def-ab;
  - MoE: r2b-hl, r2b-ncu, r2b-wgs;
  - the stack8e ON soak tail + OFF chain stay #HOLD.
- ~78 box min at eu-north1 $5.39/h; capacity LOW, so the start may fail (then nothing is released; retry in >= 1 h).
