# Root v2.3 correction receipt

Created 2026-10-31T19:52:52.657252+00:00. No hardware run. Frozen predecessor seal1df6388fc73c02525f726415300c5ca5.

- F1: explicit scalar integer launch metadata; elapsed cycles mandatory at query/decode.
- F2: repeated canonical names => shape-specific PC attribution UNAVAILABLE, raw source retained.
- Driver byte-identical; old timing/clock-spread diagnostic-only policy retained.
- MEASURED actual analyzer CLI: 36 synthetic controls/negatives all PASS. Includes old blank/NaN/fraction geometry accepts, new rejections, missing columns, bad cycles, old T16/T32 PC swap and new unavailable invariance, legal zero ALU/FMA.
- MEASURED real supervisor/new analyzer with fake tools: control RAW_COLLECTED/rc0 and late end-stamp INVALID/rc3 terminal agreement. No compiler/torch/GPU in these root v2.3 tests.
- v2.2 Sol reportdf0d54b4f88dfa93b399ed6480b2e756 and Grokc7c4bee217e0d9b6f1af9e9e8472a121 read after both sealed. Concrete Sol counterexamples govern; no planning threshold disagreement or majority vote.

No independent v2.3 review yet. No executable queue mutation, VM start or candidate promotion. New release review must assess only the actual deltas plus preserved operational contract, not add timing A/A/nsys/J2 to counter-only contact.
