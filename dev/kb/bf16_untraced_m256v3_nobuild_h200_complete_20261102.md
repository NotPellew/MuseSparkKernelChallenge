# Untraced v2 + M256v3 no-build H200 COMPLETE

One normal H200 start at 2026-11-02T04:34:01.433099 UTC after a 1.70 USD/GPU-hour gate. Both selected jobs completed once with candidate_success=true and no retries or new I4 builds.

- 0877-bf16-i4-untraced-v2: NATURAL_UNTRACED_PREPARE_PATH_CONTACT. Public I4 warm and original-state M128 checks passed with original identity unchanged and no global trace/profile. Original prepare 263.505769745 s; existing a26f9487 SO, zero new builds.
- 0878-bf16-i4-m256v3: I4_M128_M256_CONTACT_PASS. All 19 cells passed with retained 0875 SO 4a9fc41212cb119c9f5aa0374020f200138b323b0fb173cc0fb14b3a96db1640, zero new builds. Original prepare 145.540475638 s; two graph captures/four replays. Original BOARD compiler/backend counts remain UNKNOWN.

Both exact claim aliases are regular non-symlink files and match frozen semantic() output/keys: untraced 7344e4416c637bf4de44a60bcb4ef38beedfbf3b2a06f0ac98902d2777e76162 and M256v3 87b3e79953bcd877d230104e131985983e40c41dded08a7389afa8597c0827a5. Claim output/semantic/hash joins passed; rc0 alone was not used as success evidence.

All 395 named source paths matched, including exact runtime-destination files rather than only STAGING-prefixed copies. HOST/stock7/primary/compiler/cache/generated-source/log fetches completed; containers stopped, API STOPPED/HOLD, fuse inactive, owner closed, both locks released. No speed, whole-BOARD, transparency, or serving promotion. Evidence: h200/results/root_bf16_untraced_m256_nobuild_20261102_control/FINAL_SCIENCE_ANALYSIS.json, OUTCOME.md and ARTIFACT_HASHES.json.
