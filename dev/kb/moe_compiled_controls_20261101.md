# MoE compiled controls, 2026-11-01

MEASURED disk-only selected-function census: `dev/research/problem_owners_2026-10-31/moe/compiled_control_census_v1/REPORT.md`; owner interpretation and next causal brief: `../research/problem_owners_2026-10-31/moe/compiled_control_interpretation_v1/REPORT.md` and `M1_TIMING_BRIEF.md`.

Bounded user exception consumed: one actual dev/gpurun1GiB/no-swap serial cuobjdump-only inspection, four selected-function dumps, 2.037 seconds total internal elapsed, each dump<0.365s, zero compiles/GPU/DSO loads/device enumeration/retries/downloads. Preserve raw/tool/hash/commands/full128-bit operands/control words. Local nvcc still3/3,0left. No additional cuobjdump grant inferred.

M4: same23728instructions;53full records differ (51assembly+2encoding-only), localized final epilogue0x578b0..0x57cd0. All local-memory and control-flow records unchanged at original positions. Driver96regs/16localB unchanged. Source not wholly compiled away, but static local traffic and allocation did not improve. Dynamic spill traffic/performance UNKNOWN. Defer M4 timing behind M1; lifetime/resource direction remains open.

M1:24616→24632instructions. Actual previous-x-slot return changes; NEW arrival0xe570 follows next-stage shared loads but precedes HMMA0xe590. Do not claim literal two-next-stage-MMA retirement or WGMMA cycle equivalence. Same96regs/0localB. A single new existing-binary matched finishing test vs CURRENT M1 + independent CURRENT A/A is justified, pending source preparation/exact review/owner final/root release. Never combine oldOFFtimings or infer gain.

Both new contacts pass five original fixtures/direct/capture/lastof8, exactwarmSO reuse and build_invoked=false incheck. No2000stress/SASSdriverauthentication/performance/adoption/serving qualification. Current original variants remain PARK.
