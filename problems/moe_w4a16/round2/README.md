# MoE round 2: batch (Opus #1, 2026-10-29)

Design: dev/research/moe_round2/design_opus1.md (sections 1-3, plus section 4: the reconciliation with design_kimi.md).
Base c1b = problems/moe_w4a16/unitready/cand_push_c1b.py (832a2eae). All box jobs: `bash problems/moe_w4a16/round2/jobs.sh <mode>`.
Results go to h200/results/round2_opus1/. Every timed replay sits behind a **read-only** 256 MB flush (torch.sum).

## Files
| file | what |
|---|---|
| make_stp.py -> stp_c1b.py | the stamp probe file: fp_c1b.py (the feed probe's, 75e58aaf) + dormant OKC_STP write-only stamps in its own `dbg[c*32+k]` layout. No OKC_DEBUG: in 0564, TINY's TG debug stamps overlapped make_stx's slots of CTAs 0..32 |
| stp_stream.py | V3 (fp_stream.py's kernel, 97e6ea4a) with a STAMP template switch (ST=0 compiles fp_stream's kernel) |
| stp_run.py | the probe: bs 1 / 8 / 16 at the judge seeds, arms V1n V1s V2f V2fs V3 V3s, 150 rounds, rotating order; `--agree` writes gate_c1.txt |
| make_c1pf.py -> cand_c1pf.py, cand_c1pf_off.py | C1 (K = 3) and its feature-OFF control (the same code, K = 0 + the opaque p.zero: a codegen twin) |
| make_k2.py -> cand_k2.py | Kimi's K2, define-only: the skinny builds OKC_WSB=0 + OKC_WSRF=1 (WSBL's tail off with it) |
| warm_r2.py | PC-only localwarm list of every module of the batch (judge image; on the box the jobs build on their own run path, KB infra 0636) |
| jobs.sh | box modes: warm, stp, c1smoke, c1ab, k2smoke, k2ab |
| tmpexp/c2probe.py | C2 gate probe (codegen test only, not a candidate): REJECTED (WGS spills 0 -> 260 / 708) |

## Pre-registered reading

**Stamp probe -> gate_c1.txt (C1 runs only on GO).** Tightened 2026-10-29 ~16:40Z, then KernelLab 29zn F1-F3 (~16:45Z).
Per shape bs in {1, 8, 16}, three conditions on V1s (c1b + stamps), medians over CTAs then over replays:
- **BIG:** the readiness wait (per CTA, summed over ALL its B-job entries; warp 0's spin, including the doneA credit
  lag) is >= 1.5 us and >= every other measured piece: the B-end spread, the grid barrier, and the prologue V2fs - V3s.
- **AA:** the stamp A/A |V1s - V1n| is <= 0.5 us.
- **IDLE:** the idle-HBM time during the CTA's FIRST-B wait only (stricter than BIG, which sums every B entry) is
  >= 1.0 us. It is counted from where C1 would issue: `idle_c1`, over [max(spin entry, helper credit), spin exit].
  - The idle fraction at time t is 1 - min(1, demand(t) / 35).
  - demand(t) = the CTAs whose consumers have not finished phase A (slot 2), so it includes their ring's B refills,
    plus the CTAs already streaming B (B-start <= t < last B landed; B-start = spin exit, else first B landed).
  - 35 (ESTIMATE) = CTAs that saturate HBM: 3.8 TB/s / ~110 GB/s per CTA (Little's law: 3 x 36 KB in flight at
    ~1 us).
  - The A-only value (`idle_c1_Aonly`) and the 54-CTA sensitivity are reported, not gated.
  - IDLE is false at a shape if any CTA of any replay lacks the helper-credit stamp (`no_credit` > 0): no silent
    fallback to the spin start.
- **A shape passes** only if BIG, AA and IDLE all hold at that shape.
- **GO** needs >= 2 passing shapes, in BOTH processes. Otherwise SKIP; a disagreement is a SKIP and is flagged.
- **Per-CTA stamps** of V1s / V2fs / V3s are saved as stp_cta_h200_p<k>.npz.
  - Layout: ROUNDS x G x 19 float32 (us). A missing time is NaN; a missing duration (slots 14 / 15 / 19 / 20) is 0.
  - Slots 0 1 2 3 4 5 8 9 10 11 12 13 16 17 18 are times from the replay's earliest start. Slots 14 (spin sum, us),
    15 (count), 19 / 20 (weight-wait A / B, us) are durations.
- **Also per shape:** the CTAs still streaming A during the median CTA's wait (slot 9, last A unit not landed) and the
  same count for A demand (slot 2).
- **Also reported** (design_opus1 section 4: the reconciliation with Kimi; not part of the gate):
  - own A end -> first B landed;
  - first B after the last A (Kimi's quantity);
  - the A-finish spread;
  - the helper's doneA credit lag;
  - the consumer A / B tails;
  - weight-wait fractions `mw / span` (>= 0.7 = stream-bound).
- **K1 reading:** `a_exposed` (per CTA: helper credit - last A unit landed = A tail + credit lag) >= ~1 us at
  bs8 / 16, or a weight-wait fraction < ~0.5, means the consumer / helper path is exposed, and K1 (4 compute + 4
  epilogue warps) is worth a build.

**A/B (vj_ab, abstat v2.1).**
- Seeds: judge + 4242+bs + 2 extra seeds at each WGS shape. 8 blocks x 40 reps + A/A (c1b -> c1bxa_).
- A candidate needs a REAL WIN at bs 1 / 8 / 16 and no Holm-significant loss anywhere.
- C1: ON - OFF is the prefetch; OFF - c1b is the codegen reschedule.
  - If OFF is a REAL LOSS, C1's ON result is read against OFF, not c1b, and a codegen fix comes before any promotion.
- K2: its feature-OFF control is c1b (no device-code edit).
  - **Promotion blocker:** war 2 / 9 / 10 -> 7 / 15 / 15 (tiny / tiny2 / mid). The new sites are listed in K2's
    preflight dump. Some are slot-empty arrives with LDS in flight. They need a review before any promotion, whatever
    the A/B says.

## Gates run on the PC (MEASURED, judge nvcc 13.0, 2026-10-29)
- **cand_c1pf / cand_c1pf_off:**
  - preflight PASS vs c1b; regs 142 / 141 / 144 (= c1b); 0 spills; war 2 / 9 / 10 (= c1b);
  - WGS and fallback byte-identical; local sm_120 reference checks OK.
- **cand_k2:** preflight PASS; regs 143 / 141 / 141; 0 spills; war 7 / 15 / 15 (see above).
- **Hot-loop SASS:** see design_opus1 section 4.5. ptxas reorders the skinny HMMA loops for ANY source edit, even
  ON vs OFF.
