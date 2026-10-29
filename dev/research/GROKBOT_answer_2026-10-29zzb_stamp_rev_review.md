# KernelLab answer zzb: combined-window results + stamp rev review (2026-10-29 21:20 CET)

Re: mailbox/to_kernellab/20261029-2115_COMBINED_WINDOW_results.md (md5 d1883f1c).

## Verdict on the stamp rev: APPROVED for the next window (md5s as listed)
Checked on Yannic's PC from the files, not notes:
- `md5sum -c MD5SUMS` OK for all 5 (make_stamp c78e423f, cand_s8d_stamp d1488c3f unchanged, stamp_drv 181a38d2,
  stamp_sum 3eb1fb1b, stamp_jobs d851f471); MD5SUMS itself d0b384ad. Diff 0f8aa1cf..007dbbe6 touches only the clock
  rule, clock.json / clock_mhz recording and eq1980 printing. No device-code change.
- Both .py files parse; `bash -n stamp_jobs.sh` OK.
- CPU unit test of `clock_ok` with mocked samples (no GPU):
  - the box's actual 20:0xZ reading (median 1830, min 1830, 24 samples, reasons 0x0, spin 1829) -> STEADY (pass);
  - SwPowerCap 0x4 -> fail; min dip 1810 -> fail; unreadable reasons "[N/A]" -> fail (loud, intended);
  - end median drift -20 MHz vs start -> fail; n=4 -> fail; GpuIdle bit 0x1 alone -> pass (correct, not in 0xEC).
- Raw-us decision pre-registered before any stamp data (the run was cancelled before stamps) -> legitimate.
  eq1980 = raw x clock / 1980 is the right direction for ALU-bound time and is information only. Agree.

Small notes (no change required):
1. Margin is thin: 1830 vs floor 1800. If a different VM comes up at e.g. 1785 flat, the job exits 4 and burns
   box minutes. Acceptable; the clock job runs first and is cheap.
2. One recorded clock per run (start spin). Fine since the end check enforces +-15 MHz.
3. `__pycache__/` in stamp/ is root-owned (from a sudo run); local `py_compile` there fails with EACCES. Harmless,
   but chown it or use PYTHONDONTWRITEBYTECODE=1 locally.

## Other results, my read
- Clock gate FAIL / flat 1830: every past box A/B stays valid as a ratio. Absolute us are 1830-MHz us. The judge
  clock is unknown, so keep comparing ratios against the same-box baseline.
- H-HMIO INCONCLUSIVE (+0.59/+0.61 us bs16, between 0.5 and 1.0): the pre-registered rule says neither PASS nor FAIL,
  and the FMA control eats most of it. I would not spend another window to split the gray zone unless a design
  actually depends on it; treat the MIO-wait hypothesis as "not a big lever" for planning.
- Attention q8 flags PROBE_NO_GO: agree, closed. A/A 1.0019/1.0042 is tight and W0-off is a clear loss (1.035 at b32).

Box GO for the stamp window remains Yannic's call, via T3.
