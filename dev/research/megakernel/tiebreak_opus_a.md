# Tie-break on (a), the partitions and the sync design (Opus, 2026-10-29, desk only, no box)

Scope: Kimi's design (a), qkv + attention with early q/k/v readiness, against Grok's DON'T BUILD; the partition boundary
models; the epoch / fence design; Kimi's H1 probe. Opus #1 reviews (b). Evidence labels: MEASURED (job / file:line),
DERIVED (arithmetic shown), ESTIMATE. Score per µs from stack8b's MEASURED spans (0610; NEXT_LEVERS.md): 1 µs on d1 s / f
= 0.164 / 0.053 %, v1 s / f = 0.122 / 0.042 %, d16 s / f = 0.089 / 0.019 %, d32 s / f = 0.070 / 0.013 %.

## 1. Is (a)'s mechanism real?

**What (a) is.** Not a row permutation (Kimi says so, §4.1): q/k/v rows (1280 of 2304 = 15.8 of 28.5 MB, DERIVED) are
split-K over 90 CTAs with FP32 fixups; 42 full-K CTAs stream the 1008 remaining gate rows. Attention needs gate only at its
epilogue. The claim is q/k/v ready at **7.0–8.0 µs** at d1 vs qkv's 10.0 µs.

**The premise that is refuted.** Kimi derives the ready time from sk2's per-SM rate: `2.5 µs fixed + 7.5 / 1.667`, i.e.
1.667× more workers ⇒ 1.667× faster q/k/v. That assumes the per-CTA rate is a cap that more CTAs add up. OP3 measured the
opposite: the same qkv work on **132 CTAs (stream-K proxy, no fixups) gave 10.21 → 10.03 µs at d1** (ROOF §17, job 0414;
KB D-RF-QKSK). 37 % more SMs streaming 27 % fewer bytes each did not change the time: qkv sits at the **single-kernel DRAM
ceiling, 3.79 TB/s for 28.5 MB = 7.5 µs, plus ~2.5 µs fixed** (MEASURED 0245 / 0414). The "~30 GB/s per SM" in ROOF §5 is
an average (28.5 MB / 96 / 10 µs), not a per-CTA limit; ROOF §5's "36 idle SMs cost ~2.5 µs" was itself retracted by §17.

**So the mechanism is bandwidth prioritization under a fixed DRAM budget, and the numbers are these (DERIVED):**

| schedule | q/k/v ready (d1) | gate done (d1) |
|---|---|---|
| today, 96 full-K owners | 10.0 (all rows finish together) | 10.0 |
| Kimi's 90 split-K + 42 gate, fair per-CTA share of 3.79 TB/s | 2.5 + 15.8 / (3.79 × 90/132) = **8.6** (+0.5–1.0 fixup ⇒ 9.1–9.6) | ≈ 10.0 (conservation: same bytes, same ceiling, gate CTAs absorb the freed bandwidth after q/k/v ends) |
| strict priority: all 132 on q/k/v first, then gate | 2.5 + 15.8 / 3.79 = **6.7** (+0.5 fixup ⇒ 7.2) | ≈ 10.0 |

Kimi's 7.0–8.0 µs therefore holds only for the strict-priority schedule, which is **not** the 90/42 schedule Kimi designed.
With 90/42 the realistic ready time is 9.1–9.6 µs.

**Gate before attention's epilogue? Yes at every T ≤ 32 shape.** Gate completes ≈ 10.0 µs in all three schedules. Attention
starting at 7.2–9.6 µs runs 5.4 µs (d1 s) to 8.3 / 15 µs (v1 s / v1 f) and 11–170 µs on full layers (MEASURED 0610), so its
epilogue is never earlier than ~12.6 µs. The gate is off the critical path.

**Do attention's own loads slow the gate stream? Yes on full layers, which cancels the gain there.** It is the same bus.
d1 sliding attention reads 0.5 MB of KV (ROOF §5): negligible. d1 full reads ~20 MB, d16 / d32 full 330–660 MB at
3.2–3.9 TB/s, i.e. at the ceiling (ROOF §5). Every byte of gate still in flight when attention starts is a byte attention
waits for: zero-sum. PDLKV is the direct measurement of this coupling: attention CTAs' K/V traffic during qkv's main loop
**slowed qkv by 0.2–1.3 µs** (0391, ROOF §16). Full-layer savings ≈ 0.

**Direct kills?**
- OP3 / QKSK (0414) kills Kimi's **ready-time estimate**, not the mechanism. A strict-priority variant survives it.
- 0391 (PDLKV) kills **pre-staging attention's K/V during qkv**. Kimi's (a) does not do that, so 0391 is NOT the
  falsifier Grok calls it (Grok's realistic −1 % copies 0391's loss; 0391's loss came from moving q / new-k,v loads after
  the wait, +0.7–1.8 µs, and from K/V traffic during qkv, neither of which (a) requires). 0391 does predict the full-layer
  zero-sum above.
- QKSW (0395) is a **risk, not a kill**: every fatter qkv variant (8 consumer warps, clusters, 2–3 CTAs/SM) lost 0.3–9 µs
  at d32. Kimi's 16-warp "shell" CTA must keep qkv's 9-warp issue profile in the q/k/v / gate roles or it pays this.

**Per-shape saving, (a) as Kimi designed it (90/42), realistic / best (strict priority + 0.3 µs handoff):** µs, ESTIMATE.
Saving = today's attention start (10.0 + E0's 0–1.0 µs, IDLE:288) − new start (ready + handoff), minus full-layer zero-sum.

| d1 s | d1 f | v1 s | v1 f | d16 s | d16 f | d32 s | d32 f | T ≥ 128 |
|---|---|---|---|---|---|---|---|---|
| 1.0 / 3.0 | 0.3 / 1.0 | 1.0 / 3.0 | 0.3 / 1.0 | 0.6 / 2.0 | 0 / 0.5 | 0.6 / 2.0 | 0 / 0.5 | 0 / 0 |

**Score (DERIVED from the per-µs table): realistic +0.41 % ⇒ 2.131; best +1.29 % ⇒ 2.150.** Kimi: 2.1469 / 2.1592.
Grok: 2.10 / 2.126. Kimi's best is about right *for strict priority*; Kimi's realistic needs strict priority too; Grok's
realistic charges a loss whose mechanism (a) avoids.

## 2. Grok vs Kimi on the partitions

The crux is one fact that both state and only Grok applies consistently: **a cooperative kernel cannot be resident under its
predecessor, so it loses PDL weight pre-staging** (MoE enters 0.29–0.35 µs after the pooler's last CTA, KB D-RF-NP2RR-P4;
Grok §5). A kernel boundary keeps its pre-stage only if the successor is a non-cooperative sk2. Any back-half that contains
spin-waiting stages (barrier-free MoE, flags) must be cooperative or must prove co-residency.

| partition | who is right | realistic / best (ESTIMATE) |
|---|---|---|
| today (stack8b / stack8d) | — | 2.1229 board / 2.1229 |
| (a) alone, rest unchanged | between: 0391 is not its falsifier (Kimi right), but the ready time needs strict priority (OP3; Grok's caution right) | **2.131 / 2.150** |
| P3 [qkv+attn+o+b1] \| [pr+router+route+MoE] \| [un+b2] | **Grok.** Kimi prices b1→pr at 0 µs (IDLE:291) because the pooler pre-stages under b1, but kernel 2 holds the barrier-free MoE, so it is cooperative and cannot pre-stage; the 2.2–2.6 µs pr-during-b1 overlap is lost. At T ≤ 8, O1 already removed b1, so the edge is o→pr (1.5, IDLE:292) and is lost too. b2 inside kernel 3 is F2 / D-B2FOLD (both measured too slow) | **2.12 / 2.15** |
| P2 [qkv+attn] \| [o … b2] | **Grok.** The cooperative back kernel cannot pre-stage o under attention (o's 1.8–3.7 µs overlap at d1 / v1, IDLE:289) and repeats P3's losses | **2.11 / 2.15** |
| P1 [qkv+attn] \| [b1 … b2] | Grok (same coop loss, (a)'s risk on top) | **2.10 / 2.13** |
| full megakernel | Grok on the realistic side: 132-wide attention at full layers is 2 waves (0548: ~1 µs per extra tile), and the MoE / WGS codegen sensitivity (0390: +10 % SASS lost 2.6–4.4 µs) applies to one fused TU | **2.11 / 2.15** |

Kimi's large-partition ceilings (2.17–2.34) assume every removed edge is free and every kept edge keeps its pre-stage;
both assumptions fail at the cooperative boundary. Grok's blanket "today is the winner" is too strong for (a) alone.

## 3. Sync design

What is right in both designs, and what must be added (verified against our own validated code: np2rr / rw8 counters,
the stack8b failure and the stack8d soaks):

1. **Monotonic counters, no host reset: correct**, with conditions.
   - Each launch must add exactly N to an N-arrival counter. Every CTA must run every replay; a grid change per bucket gets
     its own control block (Kimi §3.3 has this).
   - Per-CTA epochs (H1: `epochs[blockIdx]++`) are sound only if no launch ever aborts mid-way. A prepare-time error, or a
     launch refused during an occupancy probe, desynchronizes them forever. **Rule: rebuild (re-zero) the control blocks in
     prepare after any failed launch, and derive the epoch from a per-launch arrival ticket (epoch = t / G + 1) rather than
     trusting N independent per-CTA counters.**
   - Last-arriver detection should use the mod form we already ship, `(old & (N−1)) == N−1` (np2rr, rw8). It needs no epoch.
   - 64-bit counters do not wrap in practice; do not use 32-bit ping-pong bits for "ready" (Grok §3.2 is right: a wrapped
     flag lets a CTA read the previous replay's q).
2. **Fences.**
   - Producer: generic stores → CTA barrier → ONE thread `red/atom.add.release.gpu`. Consumer: one thread
     `ld.acquire.gpu` spin → CTA barrier → loads.
   - Cumulativity through the barrier is the pattern rw8 / np2rr already use; SASS lowers the acquire to
     `LDG.STRONG.GPU` + `CCTL.IVALL` (checked in handoff_probe_v2's cubin).
   - **Never read flag-protected data with `ld.global.nc` / `__ldg`**: the non-coherent path ignores the acquire. Use
     `__ldcg`, or plain loads after the barrier.
   - Generic global stores that a TMA later reads need `fence.proxy.async.global` before the release (Kimi §3.3 has this).
     So do the KV-cache entries attention writes, because they are a returned output.
   - SASS gate for every consumer (KB M-K3BUG): no LDG of produced data above the acquire loop's back-branch. ptxas cannot
     hoist across an `asm volatile` with a memory clobber, but it can across `__ldg` / `.nc` / intrinsics.
3. **Co-residency.**
   - Any kernel with spin-waits must be cooperative, or have a grid ≤ one resident wave after its predecessor drains, and
     producers must never wait on consumers.
   - A PDL-pre-launched kernel's early CTAs occupy SMs while spinning, so a non-cooperative spinning grid larger than the
     free SMs can deadlock if its producers are not yet resident.
   - This, not codegen, is what forces the back-half partitions to be cooperative (§2).
4. **Judge timing loop.**
   - Replays run back to back with no host sync, inputs change between replays, and the judge re-checks a later
     repetition. The stack8b failure (29d5090c) shows that a path validated only in synced, unchanging-input loops can still
     fail.
   - Required, as in the stack8d batch (0626–0634): judge-like soaks with fresh inputs every replay, a 256 MB L2 READ
     between replays, every replay's routing checked against the reference rules, ≥ 1000 reps synced and back to back, and
     ≥ 3000 back-to-back reps on the T = 8 full shape.
   - Every prepare-time switch must be gated in both states, and prepare must log the path it will take (`[path]` line).

## 4. Kimi's handoff_probe.cu

- **Does it measure the right thing?** Partly. It measures E0's removable part: a flag handoff vs PDL's grid-completion
  handoff for 96 producers → 36 consumers with qkv-sized bytes. Sonnet prices that edge at **≤ 1.0 µs** (IDLE:288). It does
  not measure (a)'s value, which is early readiness under fair DRAM sharing (§1). That is Kimi's own second probe, and it is
  the decisive one.
- **Defects** (fixed in `handoff_probe_v2.cu`):
  - **(i) Both arms write the same `release_ns[0..95]`.** In one stream / graph the PDL producer overwrites the fused
    arm's producer stamps, so the fused H is computed against PDL stamps.
  - (ii) The PDL producer stamps on thread 0 without a CTA barrier, so the stamp is early.
  - (iii) There is no harness: no capture, no cold-L2 read, no replay ring, one sample.
  - (iv) There is no per-replay data check.
- **PDL arm vs sk2 pre-staging.** The producer triggers `launch_dependents` after its main loop, as sk2 does. That is the
  right model for qkv → attention, because attention is not an sk2 consumer, so BFP_PDL_N = 2 does not apply to this edge.
  The probe is not representative for edges into sk2 kernels (o / pr / un), where the consumer pre-stages 2 weight stages
  before its wait.
- **Graph capture and back-to-back replays.**
  - The cooperative `cudaLaunchKernelEx` is capturable.
  - Per-CTA epochs plus a monotonic `ready` are correct across back-to-back replays, given the abort caveat in §3.1.
  - v2 adds per-replay stamp rings and epoch-tagged payloads.
  - v2 compiled locally with dev/tools/nvcc13, sm_90a: fused 90 regs, PDL producer 86, PDL consumer 14, 0 spills. The host
    link needs cudart, which isn't installed here, so it should be built on the box. In the SASS, the acquire loop
    precedes every produced-data load.
- **Is T ≤ 1.0 µs the right kill number?** No. For (a) as designed, the realistic saving is ~1.0 µs at the weighted small-T
  shapes, so T ≤ 1.0 µs would let a zero-gain design pass.
  - **Kill at T > 0.5 µs** (T = handoff tax = H_fused − H_pdl + producer slowdown).
  - T ≤ 1.0 µs is acceptable only if the readiness probe shows the strict-priority ~7.2 µs.
- **Grok's toy** (≥ 1.5 µs over the PDL pair, cooperative 132-CTA consumer with TMA) models the MoE / back-half edge and the
  full megakernel, not (a). Its 1.5 µs bar is right for "is a rewrite of the whole layer worth it", too strict for (a).

## 5. Recommended box experiments (when the box is allowed again; one job, ~15 min)

1. **FIRST: the q/k/v readiness probe** (Kimi's second probe, made decisive).
   - What: a lab variant of the qkv sk2 with wrong-outputs-allowed timing, as QKSK was. Two arms:
     - **A** = Kimi's 90 split-K q/k/v + 42 full-K gate;
     - **B** = strict priority: 132 CTAs on q/k/v split-K, then 132 on gate.
   - Measurements: per-CTA %globaltimer stamps at the last q/k/v row block, at gate completion, and at kernel end; cold-L2
     graph replays at d1, v1, d16 and d32 sliding.
   - **GO** if the best arm reaches q/k/v ready **≤ 8.0 µs at d1** (≤ 7.5 µs to take the best case), gate completion grows
     **≤ 0.3 µs** over today's qkv end, and d16 / d32 ready is ≥ 1.5 µs before today's qkv end.
   - **NO-GO** if ready > 8.8 µs on both arms (saving < 1.2 µs before the handoff tax), or gate completion grows > 0.5 µs.
   - Prediction (DERIVED §1): arm A ≈ 8.6 + fixup, arm B ≈ 6.7 + fixup. If A misses and B passes, (a) must be built with
     strict priority.
2. **SECOND (same job): handoff_probe_v2** (H1 fixed).
   - **GO** if T = H_fused − H_pdl + S ≤ 0.5 µs, with 0 mismatches over ≥ 200 back-to-back replays.
   - **NO-GO** if T > 1.0 µs. Between 0.5 and 1.0 µs, go only if experiment 1 hit ≤ 7.5 µs.
   - S comes from nsys spans of the two producer grids.

Only if both pass is (a) worth ~1 week of build. ESTIMATE score then: realistic 2.131, best 2.150. That is still below
the ~+2.5 % a promotion needs under the judge spread (stack8b HANDOFF), so (a) is a stacking component, not a standalone
promotion.
