# Lane: MoE r17 DFL

> **Audit 2026-10-27.** The `NOTES.md:NNN` pointers in this snapshot predate the r21 handoff that was prepended to `problems/moe_w4a16/NOTES.md` (~78 lines). They are section pointers, checked where the claim is load-bearing; re-anchor on the job id / md5 for precision. `[audit 10-27]`

Status: finished. Superseded as the row by r18, but the sync design is still in the board file.

- Dates: 2026-10-25, folder `problems/moe_w4a16/r17/`. Board at start: `cand_r15_f1.py` **1.741×**.
- File: `cand_r17_fe.py` md5 `a4dbc158`. Check `0c5cbce7f30d48c7` **1.796× [1.769, 1.823]**, 5/5, prepare 45.9 s (`NOTES.md:1231`).
- Opus pre-submit CLEAN (`NOTES.md:1090`). Sanitizers 0. a4 K1 at bs ≥ 35 is judge-only.

## Goal

Replace the fat DF release (it spilled) with a lean per-expert flush so K2 can poll instead of `griddepcontrol.wait`.

## The spill, verbatim

`NOTES.md:1115-1119`:

> every r16 DF K1 build (DF == 1; the kernels behind LA's DFg/DFw/DFd and r16c's DFz) at bs128/256 (k2r2n2, 128 regs, 2 CTAs/SM) spills inside the HMMA super-step loop: 7 LDL + 2 STL per super-step vs 1 LDL for the board; per task 26 LDL / 18 STL vs 7 / 3. Bisected: the REL2 test in the loop + any bar.sync / bar.warp.sync in task_body's tail cause it (the precompute and the fence do not). So LA's "+14.7 us release cost" at bs256 K1 is probably mostly this spill, not the MEMBAR.

DFL keeps the board's sm_90 allocation: counts precomputed, `__syncthreads` flush in `phase_loop`, no REL2 (`NOTES.md:1098-1100`).

## What shipped in FE

DFL at buckets 8/16/32 (FL 2) and 128 (FL 3). a4k1L3 (dequant-once K1) at 256 and 512. bs1 and 1024 stayed the board (`NOTES.md:1095-1098`).

## Do not retry from this lane

Verbatim (`NOTES.md:1102-1105`):

> FA (bs1 K2 KS8xRB2: in-prepare -0.5..-0.8 us four times, judge +2.4 us twice -> its 264-CTA grid needs 2 waves at >= 3 local experts), CR co-resident pipelined K1/K2 (+4..+21 us: K1 at 1 CTA/SM costs 7-13 us), eager per-task flush (RE), L1-allocating weight loads (W1/W3 +2..+11 us; they only help a pure stream), a4k1 at the 128 bucket (+4.5).

## Resume

Do not put `bar.sync` or REL2 back into the HMMA loop. Later L13 (r18) and mkw (r19) sit on this DFL base. Off the judge, plain-launched in-grid polling hung in the serving probe (`NOTES.md:662`). Cooperative launch or DF-off.
