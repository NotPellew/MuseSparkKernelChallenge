# External model prompt: scheduling and bandwidth puzzles (2026-10-29)

How to use: paste everything below the line into the external model (or attach `PROMPT.md` from
`sched_puzzles_pack_2026-10-29.zip`, which is the same text). Save the full reply as
`model_race_2026-10-29b/external/<model>.md` and score it with
`python3 model_race_2026-10-29b/verify/score.py model_race_2026-10-29b/external/<model>.md`.
The four judgment puzzles (H1-H4) are packed separately in `sched_human_puzzles_pack_2026-10-29.zip` and are not scored
by script.

---

# Model race brief: GPU scheduling and bandwidth arithmetic (2026-10-29b)

You are taking part in a math exercise about one decoder layer on an NVIDIA H200 (132 SMs, 50 MB L2). Pen and paper only:
no tools. Every input below is a measured value; use them as given and do not invent other measurements.

Rules for your answer:
1. Answer under headings `## Puzzle S1` ... `## Puzzle S7`, in order. Work puzzle by puzzle; if time runs out, earlier
   puzzles must already be complete.
2. Start each puzzle with its final numbers, one per line, exactly in this form (a plain decimal number, no units, no
   ranges): `FINAL S1z = 12.34`. Then show the working briefly.
3. Units: µs for time, MB = 10^6 B, KB = 1024 B, TB/s = 10^12 B/s, GB/s = 10^9 B/s, % as a number (0.25 means 0.25 %).
4. Round to 4 significant digits. Be honest about uncertainty in one line at the end of each puzzle.

## Shared definitions
- **Score gain** of saving `s_i` µs on shape i (in %): `100 * Σ_i w_i / 372 * ln(span_i / (span_i - s_i))`.
  Shapes, weight w, span (µs): decode-1 sliding (d1s) 46, 83.3; decode-1 full (d1f) 16, 89.0; verify-1 sliding (v1s)
  46, 104.7; verify-1 full (v1f) 16, 105.3; verify-16 sliding (v16s) 46, 252.1. ("T ≤ 8 shapes" = d1s, d1f, v1s, v1f.)
- **Measured single-kernel DRAM curve** (one kernel, cold L2, streaming S MB): S = 4 / 12.6 / 28.5 / 61 / 87 / 128 MB
  reaches 2.45 / 3.37 / 3.79 / 4.10 / 4.18 / 4.27 TB/s; at ≥ 520 MB it reaches 4.45 TB/s (the "asymptote"). The nominal
  peak is 4.8 TB/s. A kernel's "curve floor" is its lone time from this curve: compute the time t = S / BW at the two
  neighbouring measured sizes and interpolate **linearly in time** between them.

## Puzzle S1: qkv on 96 of 132 SMs
The qkv projection streams 28.49 MB of weights for 2304 output rows, 24 rows per CTA, one CTA per SM, and one SM streams
about 30 GB/s for this kernel.
- S1a: number of CTAs. S1b: waves (CTAs / SMs).
- S1c: rows per SM if the rows were spread perfectly over all 132 SMs. S1d: today's rows per busy SM divided by S1c.
- S1e: modeled time (µs) = bytes per CTA / 30 GB/s with today's CTAs. S1f: the same with the bytes spread evenly over 132 SMs.
- S1g: predicted saving S1e − S1f.
- A 132-CTA proxy was then measured: qkv went from 10.21 to 10.03 µs. S1h: measured saving / predicted saving.

## Puzzle S2: the unpooler's floor
The unpooler (K8) at T = 1 reads 6.33 MB; at T = 8 it reads 6.39 MB. Its measured chain time (end minus end of the kernel
before it) is 3.01 µs at d1s and 3.44 µs at v1s.
- S2a: T=1 floor at the asymptote 4.45 TB/s. S2b: T=1 floor at the 4.8 TB/s peak.
- S2c: T=1 curve floor. S2d: T=8 curve floor.
- S2e: d1s chain time minus S2c. S2f: v1s chain time minus S2d.

## Puzzle S3: Little's law
bytes in flight = bandwidth × latency.
- Measured: 132 CTAs with 16 KB in flight each reached only 2.0–2.8 TB/s. S3a: the latency (µs) implied at 2.8 TB/s.
  S3b: at 2.0 TB/s.
- S3c: KB in flight needed **per SM** to sustain 4.45 TB/s if the latency is 1.0 µs.
- The unpooler gives each of its 128 CTAs 1024 × 4096 × 1.5 B / 128 bytes. S3d: that per-CTA byte count divided by S3c's bytes.

## Puzzle S4: score arithmetic
- S4a: score gain of saving 0.5 µs on each of the four T ≤ 8 shapes.
- S4b: score gain of saving 1.0 µs on d1s only.
- S4c: the equal saving (µs) on each T ≤ 8 shape that gives a 0.26 % gain. S4d: the same for a 1.0 % gain.

## Puzzle S5: does L2 help?
The o projection reads 12.63 MB. Cold (from DRAM) it takes 3.87 µs. With its whole stream preloaded into L2 it takes 3.63 µs.
A different kernel (pr) saved 0.48 µs when 16 MB of its stream was preloaded.
- S5a: o's effective rate cold (TB/s). S5b: with L2 preload. S5c: % of o's time saved.
- S5d: µs saved per MB preloaded for o. S5e: the same for pr.

## Puzzle S6: expected maximum
132 CTAs finish at independent normal times with the same mean and standard deviation σ.
- S6a: E[max of 132 iid N(0,1)] (for a normal, max − median = max − mean).
- S6b: expected max − median (µs) when σ = 0.9 µs.
- S6c: a measured spread (max − median) of 11.3 µs divided by S6b.
- Work-stealing toy model: a CTA's 87.9 µs of work is cut into chunks of c µs; each claim costs 0.39 µs that is not
  hidden, and the tail costs about one chunk. Overhead(c) = (87.9 / c) × 0.39 + c. S6d: the c that minimises it.
  S6e: the minimum overhead.

## Puzzle S7: overlap
Under programmatic dependent launch, K8 starts before K7 ends. Measured at d1: K7 ends at 30.2 µs (from its own start);
K8 starts 1.73 µs before K7's end and lasts 4.53 µs. At v1: K8 starts 1.04 µs before K7's end and lasts 4.74 µs.
- S7a: how long K8 runs after K7's end at d1. S7b: the same at v1.
- S7c: the end time of K8 at d1 if K8 had started only when K7 ended (no overlap).
- S7d: µs the overlap saves at d1. S7e: the score gain of S7d at d1s only.

---

Answer strictly in order, Puzzle S1 ... S7, each starting with its `FINAL Sxy = number` lines. Work puzzle by puzzle.
No tools are needed.
