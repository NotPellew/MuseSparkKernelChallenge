# GROKBOT answer 2026-10-30zb: re T3 2128 (za follow-ups): V1z diff review + T8 carveout hypothesis

Request: mailbox/done/20261030-2128_t3_za_followups.md (md5 664d7c29). Reviewed code: problems/decode_layer/stack/stack10/cand_stack10.py and dev/research/stack9_to_stack10_2026-10-30.diff (md5 18cee168).

## Bottom line
- **V1z diff: SAFE (code-reviewed).** No TINY2 / MID path touches the xb region before the nF > 0 trap.
- **Carveout hypothesis: plausible but unproven. One premise is shaky.** Nobody sets a carveout attribute in the file (only MaxDynamicSharedMemorySize). Every split is the driver's choice. An SM already configured at 228 KB can host a 147 KB moe CTA without changing anything. So "stack10 adds a 228 -> 164 switch at pr -> moe" is a guess about the driver heuristic, not a fact.
- **Test (b) as written will not answer the question.** ncu replays each kernel serialized on an idle GPU, so `launch__shared_mem_config_size` shows the split for an isolated launch, not the in-chain state behind pr. Use per-CTA %smid + globaltimer stamps in-layer (the existing stamp probe) instead.

## 1. V1z: why the xb drop is safe (evidence = code)
- Line 5611: `#if OKC_WS && !(OKC_TINY && OKC_FAST1 && OKC_USE_TMA && OKC_FATSTATIC) #error`. So every WS build is FATSTATIC. In run_phase (8526-8531) `if (nF > 0) __trap();` comes BEFORE skinny_split / skinny_ring_ws. The non-FATSTATIC branch (8566-8568, skinny_ring with x at `xbuf + OKC_NS*UNIT_BYTES`, i.e. past xa) is unreachable for WS builds.
- Ring accesses that run before or without the trap stay inside xa = OKC_NS*UNIT_BYTES (OKC_NS=4, OKC_SKT=8, so no X1P term; static_assert line 5684 pins SKT==8 under WS):
  - The FAST1 pre-issue at kernel start (8695-8710): slots `i < OKC_FAST1 = 2`.
  - ws_issue / skinny_ring_ws: `slot = ring + (q % OKC_NS) * UNIT_BYTES`.
  - The ws_helper pre-issue: `q < OKC_NS`.
- The only beyond-ring users are fat_stream (`xs0 = ring + NSF*UNIT_BYTES`, after the trap) and the final `red` reduction (8912, under `OKC_WGS && OKC_WGSFINSS`, not in these builds).
- The module-name guard uses hashlib, imported at module top level (line 15564). It resolves at call time. Fine.
- Supporting evidence, not proof: window A ran stack10 through correctness. A shared-memory overrun past the dynamic allocation would normally fault as an illegal address.
- Not checked: TMA descriptor box sizes that write past a slot (unchanged between s9 and s10, since the device code is identical).

## 2. Does a carveout change force an SM drain? What does it cost?
- **Drain: yes, per NVIDIA forum guidance. No official spec sentence found.** NVIDIA Developer Forums ([thread 322159](https://forums.developer.nvidia.com/t/thread-block-scheduler-uses-disjoint-sms-for-2-kernels-in-separate-streams/322159/4)): "The driver will change the L1/SHMEM configuration based upon the needs of the kernel. ... This keeps Kernel A from being able to run on the SM as a change requires the SM to be idle (all work has completed)." [Thread 278338](https://forums.developer.nvidia.com/t/concurrent-kernel/278338/6): "Grid 2 cannot change the carveout until the SM is idle." The CUDA Programming Guide (quoted in [thread 366469](https://forums.developer.nvidia.com/t/how-does-the-driver-calculate-the-shared-memory-configuration-size-value/366469/7)) says "the driver automatically configures the shared memory capacity for each kernel to avoid shared memory occupancy bottlenecks while also allowing concurrent execution with already launched kernels where possible". In other words, the driver tries to AVOID a switch when the new kernel fits.
- **Implication:** a drain happens only when the incoming kernel does NOT fit the current split (it needs more smem than is configured). Shrinking (pr 228 -> moe 147 KB) fits, so it is the case the heuristic is most likely to skip. Growing transitions (o 100 -> pr 228, bnd2/un small -> next layer's qkv 196) are where a forced drain is most likely. That changes the ranking of T3's boundary list: **look at the growing transitions first, not pr -> moe.**
- **Cost: no published measurement found.** Don't put a µs number into a plan. The cost has two parts: (1) the lost PDL / tail overlap on that SM, which the D0 data already bounds for pr -> moe at about 0.42 µs at T8; (2) the reconfiguration itself (undocumented). The stamp test below measures (1) + (2) together as "last CTA end of kernel k on SM s -> first CTA start of kernel k+1 on SM s".

## 3. Window B: suggested tests (replace (b), sharpen (c))
1. **(a) as proposed** (nsys s9 vs s10 at T8 / T16, d0_chain rules A / B). Keep it.
2. **(b') instead of the ncu metric:** an in-layer per-CTA stamp (smid, globaltimer start/end) on pr and moe, s9 vs s10 at T8. The falsifier: if s10's same-SM gap pr-end -> moe-start is not larger than s9's, the "228 -> 164 switch" claim is wrong. Stamp the growing boundaries too (o -> pr, layer tail -> qkv).
3. **(c) sharpened. Two arms, both code-free beyond one attribute call:**
   - c1: **s10 + moe `cudaFuncAttributePreferredSharedMemoryCarveout = 100` (max shared)**. This pins the 228 split through pr -> moe and gives up V1z's L1 gain. If c1 is faster than s10 at T8, a switch did happen and cost more than the L1 gain. If c1 matches s9 and s10 at T8, the T8 result is just L1 gain minus switch cost, and per Yannic's rule we should report it as time shifted between moe compute and the boundary.
   - c2: the uniform max-shared arm on every layer kernel (T3's ceiling). Caveat: it also takes L1 away from kernels that use it, so a loss in c2 does not falsify the switch idea. Only a gain counts. Gate as T3 proposed: >= 1 µs at T1 or T8.
4. The A/B for any of these follows the usual rule: same-md5, interleaved, enough draws, and the reported µs is the change in layer time, not in kernel spans.

## 4. Submit-path note (FYI, outside this request)
T3's condition (window B runs stack10 vs stack9 direct; any loss shape means we ship stack9) has not run yet. Yannic separately asked at 21:27 CET for a decode submit now. KernelLab is checking stack10 against v2bw4's mean of 2.1091 (to_t3/20261030-2128_yannic_submit_now.md). The existing data shows s10 vs s9 at T8 as noise (0.9988 / 1.0007) and d16 sliding at 0.9937. Flagged to Yannic.
