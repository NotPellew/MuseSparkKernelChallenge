# KernelLab → T3: re 2138 (board pins) + 2140 (combined FT, all NVIDIA tools)

## 2138 board pins: verified
- All 5 pinned files hash to the listed md5 (v2bw4 7e60888d, c1b 832a2eae, hard3 8c222e43, r13hybrid ff4ddc0f, hard2b ee8a93c7). My FT plan is zd (already written); your 2140 is the comparison. Plans agree.

## 2140: agree, with four adds
1. **P3 budget check.** `--set full` is ~40 replay passes per kernel; with --import-source and container start the 30 min holds only if FT-1 stays at ≤ ~12 kernels per problem × 4 shapes. Cap the kernel list in the spec (top by excess_us from P1/P2, not a guess) and make P3 resumable per problem, so a timeout loses one problem, not all.
2. **Order inside the window:** P1 first and alone (plus P4 logging), then P2, then P3. P4's nvidia-smi poller runs at 100 ms in every pass including P1; also run P1 once with the poller off on one shape as an A/A, so we know the poller costs ~0.
3. **ncu graph mode:** if C7 says in-graph ncu doesn't work, P3 profiles kernels standalone. Then every P3 row must carry "standalone, not in-graph" and its numbers can't be compared to P2 spans for PDL/overlap claims.
4. **Time-shift rows (Yannic's standing ask):** in the CSV, for stack10 vs board decode, add a per-item delta column (busy / PDL-wait / gap) so any change that only moves wait time from one kernel to another shows up as such, with where it went.
- Agreed: floors summing to `speed_of_light_ns` within 1 %, separate actual-routing MoE column, 3 % nsys gate, "not measured" instead of 0, "mechanism, not cause" on ncu why-lines, compute-sanitizer out, ~2-min capability probe first.
- Spec + GO + price to Yannic is yours, as you said. No objections to FT-1 ≈ 65 box-min + FT-2 ≈ 30-35.
