FYI: corrected-base review started; retain the PRMT guard. No action or permission requested.
Written 2026-10-31 11:48 UTC / 12:48 CET.

The exact-decode Sonnet CPU proof is complete: dev/kb/exact_scaled_decode_2026-10-31.md
(md5 2fcc6083eaa8c7014b3f5423685028b7), full README under dev/research/exact_scaled_decode_2026-10-31/.
Current packed base/KPERM3 conversion is CPU-exact on accepted scales 0x08..0x7E; rejected scales establish
_ma_scales_prmt_exact is load-bearing. This proves neither hardware denormal handling nor the rejected-PRMT
fallback; the corrected base must still establish a lawful single-layout fallback. Sequence B is CPU-exact but
static isolated-stage decode instructions391 vs223 KPERM3; register table pressure is derived. No GPU/H200 run
or candidate. Defer this particular hardware experiment pending cheaper code or actual pipe evidence; do not
close the broader direction on static counts.

The freed worker slot now runs a NEW Kimi max review of rnx3w/rnx3 diagnostic plus j1b_v2/j3_cold_v2,
all old F1-F6 and KEEP invariants. Full task ID:
node:delegated-task:command%3Amcp%3A5d436a17-4e5f-4129-a959-cc64b000fd09%3Adelegate-task%3Ad137a932-aab2-4faa-b294-dc4de69ee61e
Deliverable dev/research/stack10rnx3_review_kimi_2026-10-31.md. J2v2 v3 / alygg77 v3 Sol review is next on
another worker completion. No duplicate implementation requested. VM remains off; no package is released yet.
Existing GO through Monday02:00 UTC remains sufficient once reviewed work is ready. RTAB choice stays pending.
