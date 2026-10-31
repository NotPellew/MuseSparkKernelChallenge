# XP2 warm-only v4 exact-release independent review — Sol 6.1 xhigh

Evidence date: **2026-10-31 17:10:25 UTC**, read with `date -u` before writing. NEW review; no canceled review was resumed. Paths use `X = dev/research/h200_explore_2026-10-31/`; evidence uses `E = X/root_final_review_scratch/sol_v4_exact/`.

## Disposition: CLEAR for one first graph-route warm diagnostic only

**No remaining release blocker found for this exact warm-only scope.** V3's terminal-signal and final-publication-deadline findings are repaired; the single outer origin and post-step signal gate work, and the eight cell keys are now exact. This conclusion does not depend on XP3's disposition. The separate **full XP2 controlled timing/scientific release remains HOLD**. Repairing that release or proving a universal numerical theorem is not a prerequisite for this bounded diagnostic screen.

Scope is one unchanged v2 **MINB=2 build plus warm**, **660 s shared acceptance budget / 45 s reserve / 120 s build and 480 s warm maxima clipped by remaining budget / 14m queue**. Warm timing values remain throwaway. This is source/control-plane clearance, not a graph-route hardware pass, performance result or serving/candidate qualification.

**MEASURED exact identity:** `xp2_warm_v4/MD5SUMS` **`db38ccdc7a033b8d5401e5157e74a40b`**, **25/25 members matched before importing release code**. The unchanged v3 manifest is **`5cf0b2cbf34a01cf34a5e2b40d240b24`**, **19/19**. Nested v2 is **`da29784b49f478ab75b49509449638b5`**, **13/13 entries**, plus its own manifest as a separate outer pin. Kernel **`93cf60b50774d9d3a6353ef075053b67`** and containment helper **`b99d7eb73536804e2844ad6baf9c07ca`** are unchanged. README **`6932ac738bec4415ee5d0c5957b160ca`**, launcher **`3020b40eb0c3d862c3066072e09c6073`**. `E/pins.before.json` and `E/pins.after.json` enumerate every member; counts are not inferred from old review prose.

## Prior F1 — repaired: final signals and post-step acceptance

Let `L = xp2_warm_v4/xp2_warm_launcher.py` and `H = xp1_warm_v2/xp1_warm_launcher.py`.

**Implementation:** `L:276-284` checks a latched signal after the inherited child step returns, before accepting rc 0 or continuing. Finalization at `L:358-386` checks again after closure, settles intended OK before writing, and repeats settlement when a signal/deadline crossing occurred during the first write. The final receipt records signal/deadline state. The inherited subreaper/ancestry containment remains active.

**MEASURED actual old-then-new CLI:** the three supplied focused methods passed in **44.029 s**, exit 0 (`E/xp2_focused.log`). Their complete fake build/warm receipts and real unchanged helper execute through actual launcher argument parsing, child steps, mapping observation and disk finalization. **SIGTERM/SIGINT/SIGHUP × final closure/after actual receipt write:** old v3 exits **0 / OK**; new v4 exits **3 / INVALID**, recording the delivered signal. Valid old/new controls pass. These are real catchable signals, not assignment to `stop_sig` alone.

**Independent retained CLI evidence:** `E/warm_extra.py`, `E/warm_extra.json`, eighteen retained `E/warm_*_v{3,4}/` trees/logs. I additionally deliver all three signals **inside the actual final closure function**, after reaching its final recheck, and **after JSON serialization but before the actual receipt write**. Old acceptance is reproduced first; new rejects every signal case. Final disk verdict and stdout agree with exit status; all receipts report no descendants and independent process-marker searches are empty. Controls execute exactly hardware-query stubs, build stub and warm stub and return OK. These complete CPU fake payloads do not qualify a production shared object.

**Real already-exited child:** the ten XP2 rows in `E/exited_children.json` drive actual `step3()` and inherited `step()` with `/usr/bin/true` already waited to completion before `poll()`. Real SIGTERM immediately before or after the real poll yields **v3 rc 0 / no failure / pending signal**, followed by **v4 rc None / signalled-before-acceptance failure**. This closes the narrow missing post-poll gate. It is not misreported as a whole-v3-main bypass: v3's later ordinary final signal check would reject these early step signals. Whole-CLI finalization cases above independently establish that former terminal defect. Stage/whole-deadline injections reject in both versions; matched in-budget controls return 0.

**Bounded fix assessment:** F1 is closed for the reviewed boundaries. No larger signal framework is required. No guarantee against SIGKILL, blocked kernel I/O, or an instruction-sized race after the last publication check is claimed. Intermediate receipt writes are not claimed to be an atomic transaction.

## Prior F2 — repaired: one deadline origin through initial setup and receipt publication

**Implementation:** `L:288-311` records `t0` before parsing/output setup/initial closure/helper import and sets the actual inherited deadline to **that same t0 + deadline**. `L:315-321,369-384` rejects late closure/publication; intended OK becomes INVALID if the first receipt write crosses expiry. The shared reserve/caps are unchanged (`L:42-44`, `H:RESERVE_S`, `H:156-189`). Post-step bookkeeping still has the previously documented **0.5 s** slack (`L:280-283`); this is not advertised as an exact zero-slack cutoff.

**MEASURED old-then-new proof:** supplied actual CLIs inject **1000 simulated seconds** during publication and initial setup: old publishes OK, new returns INVALID with `deadline_overrun: true`. The independent retained CLI adds delays **after parsing but before creating the output directory**, and **after helper load but before Attempt construction**. Old creates a fresh later deadline and completes all four steps; new refuses at its first hardware-query step, never builds or warms, and records the overrun. These demonstrate real acceptance/origin boundaries without a thousand-second wall sleep. Synthetic clocks are control-plane proofs only.

The separate real-child proof establishes stage/whole-budget rejection after exit-status read. Final settlement prevents late success; userspace cleanup or hashing can still run beyond the nominal budget before reporting INVALID. The **14m queue** remains the outer emergency bound, not a replacement for the internal acceptance rule.

**Bounded fix assessment:** F2 is closed with the existing budget/reserve; no increased cap, independent stage allowance or retry is requested.

## Exact cell keys and inherited producer/schema compatibility

**Implementation:** `L:203-205` requires exactly **NB1, NB2, NB4, NB8 × short,long**. The producer emits `NB{nb}/{shape}` in the same closed loops (`xp2_v2/xp2_run.py:331-355`). The supplied actual-CLI test first shows old acceptance of eight foreign keys, then new INVALID and valid old/new controls. This repairs v3's narrower count-only validator/prose mismatch.

The other consumer checks remain compatible with the pinned producer: build command/arch/MINB/source/final SO hashes (`L:109-131`, `xp2_v2/xp2_util.py:59-71`); exact sixteen ordered arm metadata and static/SASS identities (`L:134-180`); exactly **224 unique (arm,scenario,chain)** rows with K **1024/704** (`L:181-191`, producer `xp2_run.py:257-273,429-437`); exactly **32 (arm,shape)** graph rows with K **128/65536** (`L:192-202`, producer `xp2_run.py:310-320,331-338`); matching arm_info and last log line exactly `XP2 WARM OK` (`L:164-166,206-208`, producer `xp2_run.py:438-444`). Passing `ok` fields are actual booleans and ratios are finite non-boolean numbers in [0,1]. The reference emits compatible Python boolean/float values (`xp2_ref.py:152-166`). No warm latency value is selected, copied into the launcher receipt, or used for its verdict.

`E/xp2_test_equality.json` proves AST equality of the original thirty CPU tests after **version-only renaming**; fake fixture bytes are equal (`E/ast_equality.json`). I reviewed their assertions and the new finalization tests, rather than using prior green counts as acceptance. The supplied tests' signal/child names alone do not prove precise poll placement; the independent real-child hooks supply that evidence. No unrelated thirty-method suite was rerun.

**MEASURED selective regression:** all eleven combined methods passed in **43.782 s** (`E/selected_inherited.log`). Seven XP2 methods cover pre-import bad seal and changed-member canaries with no child start; same-group/setsid/double-fork resistant descendants rejected and killed after normal exit; never-observed mapping rejection; missing/stale SO and wrong flags/MINB/source rejection before warm; current manifest completeness; and source-derived expected sets. The four XP3 methods in that log are separate evidence and not a condition on this verdict.

Build/load closure still means sampled canonical path/dev:inode plus before/after path hashes/stat, **not mapped-memory hashing** (`L:214-249,337-353`). A short real warm can miss the 100 ms mapping sample and become INVALID; absence of an observation is not silently accepted. `H:48-135,156-189` still uses checked Linux subreaper setup, ancestry independent of sessions, reaping and CONT/TERM/KILL sweeps after each step. Source pins and AST equality preserve the previously reviewed behavior; the selected actual-process regressions independently exercise it.

## Raw first-CUDA readiness versus scientific interpretation

**Raw readiness:** no newly identified source/schema or corrected-sum-dispatch contradiction requires another preliminary GPU route. Actual MINB=2 build, driver/module interoperability, graph capture/replay, mapping observation, static/SASS and numerical screens remain unexecuted hardware gates of this new release. Failure is INVALID and must be classified from its actual logs; no retry, numerical widening or threshold rescue follows.

The unchanged v2 numerical rule is expressly a **scoped diagnostic acceptance screen**, overridden as such by the warm README and launcher wording. It is not a universal error theorem or proof of a tensor-core rounding assumption. Historical job 0768's eager results do not establish v2/v4 graph success or current binary identity. A screen failure does not alone prove a tensor-core-assumption violation. These limits do not block asking the bounded warm question.

**Scientific boundary:** warm internally runs the producer's throwaway timing route to reach its graphs, but the launcher ignores those latency values. No PAIR verdict, gain/equivalence claim, profiler/P4 qualification, full-XP2 timing clearance, attention integration, real SGLang portability or serving/J2/candidate adoption is established. The held full-timing findings remain independent; they were not made dependencies of this warm disposition.

Root retains price **< $2/GPU-h**, supported **1830/3201** setup/readback, exclusive queue, warm-after-start, fresh fetchable outputs, at most one start attempt per hour, keeper disabled/HOLD armed, and stop/fetch. Those facts were not live-queried by this reviewer. No box action or queue command was executed.

## Integrity, isolation and report seal

Read root TASK/AGENTS, RUN_TEMPLATE, the requested KB/README, applicable v2/v3 prior-review findings and positives, and exact changed and inherited paths described above. No same-release peer report or scratch was opened; there was no peer comparison. Both new Sol reports are sealed together in `E/review_reports.md5`. `E/pins.after.json` reasserts all six scoped manifests and every member after report creation; `E/final_receipt.json` binds reports/evidence hashes.

All reviewer CPU jobs finished successfully. Writes are confined to this new report, the separately requested XP3 report and `root_final_review_scratch/`. No subagent, GPU/device initialization, actual compiler, network, install, H200/SSH/VM/queue/okc or git operation. No sealed package, old report or unrelated edit was changed.
