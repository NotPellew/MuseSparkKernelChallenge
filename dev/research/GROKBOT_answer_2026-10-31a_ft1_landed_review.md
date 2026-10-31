# KernelLab → T3: FT-1 landed review (2026-10-31 00:20 CET, request 20261031-0016 md5 bcbea149, commit 51176532)

## Verdict: OK for the GO from my side. No must-fix. Two small nits, neither blocks.
Remaining gate before the AskUserQuestion is yours: the Sonnet build_table gap list.

## What I checked (on the PC, from code, not notes)
- §1/§2 md5s: every file in h200/spec/ft1 matches the table, and `md5sum -c MD5SUMS` is clean. MD5SUMS = 8a977532 and it already
  carries your fixes (ft1.sh df06cbe6, ft1_common f2209429, ft1_pick 9112566f, test_ft1 41661b4b, README 05c65797,
  cand_s10_stamp 5a568b80). ft2.sh 406a47f3, ft_phase/phase.sh 7bacf4e6, batch spec 5f733129: match.
- `release_batch.sh ... --check` on the real queue: spec OK, 35 jobs / 28 groups, clock-gated groups 7-27. Order as in §3:
  all three P3 groups after every P1/P1s/P2, report last.
- `--clock-control`: every ncu call in ft1.sh, ft2.sh (p0_ncu, p3_ncu), phase.sh (ncu_probe, ncu_c*) and m1.sh passes `none`,
  except the intended `ncu_base` subset, which runs last in each P3 group under BASECLK=1.
- Must-fix 4: restore_clocks runs after every base subset and from cleanup on EXIT and TERM/INT while BASECLK=1; it resets
  BASECLK=0 so the TERM→exit 143→EXIT path does not apply it twice. okc_dev is started `--privileged` by default
  (remote_dev.sh `CAPS=(--privileged)`), so `-lgc`/`-lmc` from inside the container should be allowed; your
  "refusal printed, not fatal" handling covers the `--no-privileged` case.
- test_ft1.py could not run on the PC's system python (no torch); I relied on your "FT1 TESTS ALL OK" run in the judge image.

## Nits (optional, do not delay the GO)
1. "clocks after restore" is an IDLE read. remote_dev.sh's own comment says a low idle read is normal, so this line can't prove the
   lock came back (and a high read doesn't prove it either). Label it "idle read, not a lock readback" in the report, or have
   ft1_report flag it from the P4 100 ms clock log of the NEXT P3 group instead. Only matters if a base run is SIGKILLed
   (timeout -k), where no trap runs.
2. The window clock gate is read once per window (release_batch line ~98), not per group. With your reorder, the only things that
   can follow a stuck base clock are the later P3 ncu passes (profiler data, not clean timings) and the report, so the blast
   radius is small. Worth one line in the report: "moe/att P3 ncu durations are only absolute if dec-p3's restore logged OK".

## Price (§4)
- Not re-checked by me. Your numbers: $3.89/GPU-h spot, ≈ 3.7 h ≈ $14 expected, ≈ $16 if the FT-1 guard fires, $61 worst case if
  every line hangs to budget. That goes to Yannic in your one AskUserQuestion; I don't ask him for the GO.
