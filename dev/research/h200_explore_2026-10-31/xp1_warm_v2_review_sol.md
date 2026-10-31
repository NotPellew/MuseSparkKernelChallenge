# XP1 warm v2 — focused release review (Sol)

**RUN-READY for ONE 900 s warm-only attempt of the unchanged XP1 v1 build + warm payload, using manifest seal `712d30f883bcb43049c86bb9ddd6db55` and the root's 960 s queue timeout.** No identified blocker remains from prior F1 for this scope under normal SIGTERM termination. This does not release `xp1_job.sh`, the standalone 35-minute job, clean timing, profiling, analysis, or any `ALU9_*` interpretation. Prior F2–F8 are not reopened or discharged.

Reviewed 2026-10-31; closure read-back **14:08:02 UTC**, reconfirmed after this report. Read TASK.md, AGENTS.md, prior `xp1_review_sol.md`, and the actual launcher/build/warm/helper boundaries. Only this report and isolated CPU scratch were written. No GPU, compiler, H200/SSH/VM/queue/okc/git operation, package edit, or delegation occurred; other workers' files were preserved. GPU build/capture compatibility remains the empirical question of the attempt; an INVALID outcome is acceptable, without automatic rerun.

Paths below: `V = dev/research/h200_explore_2026-10-31/xp1_warm_v2/`, `X = ../xp1_alu_headroom/`, `C = ../common/` relative to V.

## F1 closure and effective bounds

- **SOURCE:** `V/xp1_warm_launcher.py:48–52,60–136,156–189,258–259,284–295`: checked Linux child-subreaper setup precedes child launch; each direct child has its own session. Ownership follows `/proc` PPID ancestry, including orphans adopted by the subreaper, rather than process-group membership. `setsid()`/double-fork cannot by themselves escape this ancestry. Cleanup sends CONT+TERM, then KILL, repeats discovery, and reaps adopted children. It runs after normal step exit as well as timeout/signals/exceptions/finalization. A normally exited step leaving a live descendant is INVALID even after successful cleanup.
- **SOURCE:** `V/xp1_warm_launcher.py:34–36,139–181,268–275`: effective child caps are `min(step cap, deadline − monotonic_now − 45 s)`. Default caps are hardware receipts 40/20 s, build **300 s**, warm **480 s**; nominal work-cap sum **840 s** (source arithmetic, not measured runtime). The build helper's internal nvcc timeout of 900 s (`C/xp_common.py:66`) cannot extend the launcher's outer 300 s step cap. Cleanup has at most six grace rounds, **4 + 5×4 = 24 s** per containment call, within the 45 s reserve for the final sweep. The root's 960 s timeout is later than the launcher's 900 s budget, allowing normal cleanup before an external timeout intervenes. These are userspace bounds, not a guarantee against an uninterruptible kernel/I/O stall.
- **SOURCE:** signals are latched rather than raising through cleanup (`V/xp1_warm_launcher.py:153–154,175–177,258–259,288–291`). A child exit can win the `poll()` race, and an already-latched signal can precede a subsequent spawn; that step still observes the signal, and finalization independently forbids OK. Repeated TERM does not interrupt escalation/reaping. This is bounded cleanup, not a promise of zero instructions after a stop request.

## MEASURED CPU evidence

All **six supplied tests A–F passed**: **8.925 s**, zero failures/errors. They reproduced the old timeout/group leak, rejected and killed a normal-exit double-fork/session escape, enforced the reduced test deadline, cleaned external TERM, preserved a clean step, and rejected bad seals/missing receipts. The review wrapper adopted/reaped the negative-control leftovers; final descendant inventory was empty.

The suite tests `Attempt.step()` with shortened grace/reserve constants, so I also exercised the **actual launcher CLI**, unmodified, using isolated stdlib CPU executables in place of Python/GPU tooling:

- Clean mock build/warm: exit 0, exactly four steps (`hw_receipt_q`, `hw_receipt_csv`, `build`, `warm`), recorded caps **40/20/300/480**, no descendants.
- Build exit 7: launcher exit 3, **no warm invocation**. Wrong seal: exit 3, **no child invocation**.
- Missing one numerical size row (539/540), changed SO bytes, failed SASS, missing pattern, false numerical `ok`, 31/32 emulation steps, and 131/132 SM receipt: all rejected at the actual boundary/validator.
- Normal warm exit with a double-forked, session-escaped, TERM-resistant child: exit 3, killed child, no descendants (**4.925 s**).
- External SIGTERM with that escaped child, followed by a second TERM during cleanup: exit 3, killed parent and escaped child, no descendants (**4.898 s**).
- Whole-budget exhaustion with the escaped child: actual CLI `--deadline 48`, unchanged **45 s reserve / 4 s TERM grace**, warm cap reduced to **2.4 s**; exit 3 after **7.1 s** in the receipt, no descendants. This tests the same absolute-budget arithmetic without waiting 900 s.

These are launcher/control-flow measurements with synthetic receipts, **not successful CUDA builds, genuine warm receipts, GPU timings, or proof of GPU correctness**. Evidence: `/tmp/xp1-warm-v2-review-sol.lkfSeO/` (`six_cpu_tests.txt/json`, `boundary_proofs.py/txt`, `boundary_results.json`, `extra_boundary_proofs.py/txt`, `extra_boundary_results.json`). All proof descendants were killed/reaped; final inventories were empty.

## Receipt coverage, SO identity, and scope

**SOURCE:** `V/xp1_warm_launcher.py:197–240,263–279` asserts the manifest seal and all entries before executing the payload, then requires successful build/warm, terminal warm-success text, clean SASS pass with 90 rows, 540 true size rows, five true 90-arm pattern rows, 90-arm/132-SM metadata and 32-step successful emulation, and equality of current `xp1.so` bytes with `build_pins.json`; closure is rechecked before success.

The receipt validator counts rows rather than independently checking every distinct arm/size/pattern identity. For this **unchanged pinned producer**, actual coverage follows from `X/xp1_kernels.cu:144–166` (3 × (2 + 4×7) = 90 registered arms), `X/xp1_run.py:34–36,162–191,208–257,369–377` (six sizes × all arms, five named ragged patterns × all arms, all 32 single-step checks, exceptions/nonzero on failure). This is sufficient for the scoped warm attempt; it is not a general validator of arbitrary or fabricated receipts.

SO chain: `X/xp1_build.py:12–15` hashes the compiled output; `X/xp1_run.py:116,361–364` loads the supplied SO through `C/xp_common.py:80–81` and disassembles that same pathname; the launcher compares its final hash to the build receipt. The fresh output directory, sequential build/warm, descendant sweep and unchanged source provide a single owned output path with no payload writer replacing it during warm. **There is no independent hash of the mapped library at load time**, and no protection against an unrelated process transiently replacing/restoring that file. Do not describe this as having repaired prior F7 for full timing.

The launcher never invokes the old shell job, measure/nsys modes or analyzer (`V/xp1_warm_launcher.py:268–279`). The unchanged warm branch does run its fixed 8-rep throwaway timing loop (`X/xp1_run.py:374–375`); the launcher never reads/interprets it. **No value in `warm_timing.json` may be quoted as a timing result.** Root's exclusive execution and supported-clock/read-back prerequisites remain root-owned; this CPU review did not perform them.

## Nonblocking limits / separate documentation fix

- **P2 limitation, not a SIGTERM release blocker — hard SIGKILL is not whole-tree containment.** `V/xp1_warm_launcher.py:55–57,167–168`: PDEATHSIG applies to the direct child, not recursively to forked descendants. **MEASURED:** SIGKILL of the actual launcher killed its initialized direct warm child, but an already double-forked/session-escaped grandchild survived. The independent proof wrapper then killed/reaped it. The launcher cannot execute cleanup after SIGKILL. Also, `prctl(PDEATHSIG)` is unchecked and has no parent-PID race check, so even direct-child protection is not an unconditional fork-to-install guarantee. The released path relies on the launcher's earlier deadline and catchable TERM cleanup, not on claiming that an external group KILL contains escaped grandchildren. An unconditional hard-kill guarantee would require external whole-tree containment; it is not established here.
- **P3 documentation only — future authoring timestamp.** `V/XP1_WARM_V2_README.md:3` says ~14:30 UTC, later than this review's live UTC clock. Correct it to the actual authoring time (or omit the approximate time) in a later documented/resealed revision. It has no runtime effect and does not block this exact seal; this reviewer left the package unchanged.

## Seals before / after

**MEASURED:** before review and again after CPU proofs, manifest MD5 **`712d30f883bcb43049c86bb9ddd6db55`**; `md5sum -c MD5SUMS`: **all 16 entries OK**. This includes the unchanged v1 source closure and P4 helper. Launcher **`b99d7eb73536804e2844ad6baf9c07ca`**, CPU suite **`bb18c28b2abc9c2bd9fd276e969a272a`**, v1 prereg **`d12a303e246dfc4a8a263d1cef107d39`**. Reconfirmed after writing this report. This release verdict applies only to these exact bytes and the stated warm-only scope.
