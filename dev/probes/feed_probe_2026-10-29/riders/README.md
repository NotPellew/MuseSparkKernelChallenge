# Riders on the feed-probe box job (T3 / Opus, 2026-10-29) — PREPARED, NOT RUN

Design (a) of the megakernel race (dev/research/megakernel/tiebreak_opus_a.md §5). Two standalone CUDA probes that ride in
the SAME box window as KernelLab's feed probe; no separate start. Nothing here touches the fp_* files or fp_jobs.sh.

| file | what |
|---|---|
| `run_all.sh` | the rider runner, ONLY R1 + R2 (its own queue line after Opus #1's opus-fp29-warm / opus-fp29-run, which run the feed probe and its warm-up): build on the box, run R1 and R2. Exit 1 on any failed step, Traceback, CUDA ERROR, FAIL line, rider spill, or rider md5 mismatch. Outputs `h200/results/feed_probe_2026-10-29/riders/` (summary.txt + one log per step) |
| `qkv_ready_probe.cu` | **R1** q/k/v readiness under a fixed DRAM budget (below) |
| `handoff_probe_v2.cu` | **R2** Kimi's H1 handoff probe with the stamp bug fixed + a real harness (below) |

## R1: q/k/v readiness (design (a)'s premise)

A TMA-ring streaming proxy of the decode qkv projection: 28.3 MB = 96 row blocks x 12 units of 24 576 B, stage-major as
sk2 streams it; one producer lane, cp.async.bulk into a 6-stage ring, 4 consumer warps read every slot (XOR sink),
`fence.proxy.async.shared::cta` before each slot hand-back. Split-K fixups are modelled without draining the ring: at a row
block boundary the consumers write a partial, one `atom.add.acq_rel.gpu` on that block's monotonic counter (never reset;
launch e owns arrivals ((e-1)n, en]), and the last arriver reads the partials (`__ldcg`) and stamps "ready".
Arms (own graph each; a 256 MB L2 READ before every replay; 3 processes x 5 rounds x 20 interleaved replays):
- **TODAY** 96 CTAs, one full-K row block each (calibration: END0);
- **KIMI** 90 CTAs stream-K over the 648 q/k/v units + 42 gate owners;
- **STRICT** 132 CTAs stream-K over q/k/v first, then over gate (no ring drain);
- **TODAY_nostamp** for the stamp / no-stamp A/A (CUDA events, us per replay).
Reported medians, relative to each replay's earliest CTA start: END0, QKV_READY (last q/k/v block), GATE_DONE.
The proxy is a pure stream, so its absolute times sit below sk2's 10.0 us; the rules use deltas vs END0.

**Pre-registered (before any H200 number):**
- **GO** if an arm reaches QKV_READY <= END0 − 2.0 us (= the brief's "<= 8.0 us at d1" with qkv's MEASURED 10.0 us) AND its
  GATE_DONE <= END0 + 0.3 us.
- **NO-GO** if both arms have QKV_READY > END0 − 1.2 us (= "> 8.8 us"), or the best-QKV arm's GATE_DONE > END0 + 0.5 us.
- Otherwise GRAY. The probe prints `R1_DECISION`.
- Prediction (tiebreak §1, DERIVED): KIMI ≈ END0 − 1.4 + fixup (GRAY / NO-GO), STRICT ≈ END0 − 3.3 + fixup (GO).
- If the stamp A/A delta exceeds 0.3 us, read the deltas with that margin.
- d1 only. The weight stream does not depend on T (v1 = T 8 streams the same 28.3 MB), so a v1 arm would repeat d1.

## R2: handoff_probe_v2 (Kimi's H1, fixed)

Fused cooperative 132-CTA kernel (96 producers stream 28.3 MB, then `red.release.gpu` on a monotonic 64-bit counter; 36
consumers spin on `ld.acquire.gpu` until epoch x 96) vs the PDL pair (96-CTA producer with `griddepcontrol.launch_dependents`
after its main loop, as sk2; a 36-CTA consumer with `griddepcontrol.wait`). Fixes vs v1:
- separate stamp arrays and control blocks per arm (v1: the PDL producer overwrote the fused arm's release stamps);
- producer stamps after a CTA barrier;
- one graph per arm with a 1-thread input kernel and a 256 MB L2 read before every replay;
- per-replay stamp rings;
- epoch- and input-tagged payloads checked by every consumer (changing-input epoch soak);
- per-CTA start stamps for the producer slowdown S.

Metrics: H = min consumer acquire − max producer end; S = median producer span (fused) − (PDL);
**T = H_fused − H_pdl + max(0, S)** (also printed: Kimi's absolute form H_fused + max(0, S)).
3 processes x 60 replays per arm, then a 2000-replay soak per arm.

**Pre-registered:**
- **GO** if T <= 0.5 us in every process and 0 mismatches (time runs and the soak).
- **NO-GO** if T > 1.0 us.
- Between 0.5 and 1.0 us: go only if R1 reached QKV_READY <= END0 − 2.5 us.

## Local checks (PC, no GPU run)
- `dev/tools/nvcc13` sm_90a, `-Xptxas -v`. R1: 4 probe instances 41–50 regs, flush 14. R2: fused 53, PDL producer 50,
  PDL consumer 13, input 8, flush 14. 0 spill stores / loads everywhere.
- SASS (cuobjdump):
  - R1 split arms: `MEMBAR.ALL.GPU; ATOMG.E.ADD.64.STRONG.GPU; CCTL.IVALL` precede every partial load (`LDG.E.STRONG.GPU`).
  - R2 fused consumer: the acquire spin (`LDG.E.64.STRONG.GPU` + `CCTL.IVALL`, back-branch) precedes every produced-data load.
- Host link is done on the box: the PC's nvcc13 toolchain has no cudart.

Box time ESTIMATE for the riders: builds ~1 min + R1 3 x ~10 s + R2 3 x ~10 s + soak ~20 s => ~2–3 min (runs after the
feed probe's own warm-up and run lines, so the GPU is warm).
