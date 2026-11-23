# BF16 I2 timing v2 grok delta review (2026-11-01)

Independent exact review of sealed `graph_timing_i2_v2` only. Target tree not modified. Not READY and not a hardware result.

Verdict: **SCOPED_PASS_FOR_BOUNDED_TIMING_TEST**. Manifest MD5 `1710c145ebd3479e69330887503c4d9d`, SHA256 `e38db14305424b042a745fee6d47554fae242660f4fee5b3fc07f5dafc399f48`, 40 payloads. Evidence: `dev/research/problem_owners_2026-10-31/bf16/i2_timing_v2_grok_review_v1/REVIEW.md`.

The 0334Z H200 warm A receipt is TypeError `list & int`. Fixed metadata from the original packer is contiguous int32 `[4096, 32]`; compact metadata is 1D. The worker change is one `reshape(-1)` before the untimed `cpu().tolist()` mask. Real old setup reproduces the receipt on A and AA. Real new setup returns sidecar-matching entry counts and request bytes for A, AA, and B, with the same binary `05a3d978cfe6f4cccb158202129a2ef4b24f2cfc24f328f57c12f25da18265f7` and the same 2520s / 8192-replay / 1GiB protocol. `entry.py`, `core.py`, `analyze.py`, and `I2/prereg.json` are byte-identical to the parent. No I1 seal and no new `ONCE.json`. Profile floor text stays descriptive. Live clock, P4, nsys, and SASS gates remain fail-closed unknowns. Owner final is still required before a root timing release.
