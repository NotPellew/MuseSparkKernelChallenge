# I4 v5 completion-event contact: source-only packet + focused delta proof

Package: `dev/research/problem_owners_2026-10-31/bf16/i4_completion_event_delta_v1/`
(README, COMMANDS, `prove.py` `f13d8edb…4dd88`, `proof/RESULTS.json` 52/52, `raw/`).
Generated artifacts: `.../bf16/i4_candidate_contact_v5/` (packet, manifest
`f22f89a4…7f6e`) and `.../bf16/i4_candidate_contact_release_v5/` (release,
`ROOT_COMMAND.sh` 0755, `STAGING_FILES.json` 175 named files / 4 534 677 B, manifest
`7ff78c56…39ce7`).
Not READY: one new independent exact combined delta review, the owner final and the ROOT
release are still pending. No H200 run, no timing, no numerics, no claim, no submit.

**The delta.** One proposed diff only, `027d32fc…5060b`, two hunks, zero fuzz, applied to
the pinned v4 worker: it applies to the v4 bytes and yields `1bb91ee5…74d60`, reverses
byte-exactly, equals the preexisting frozen `a_worker.py`/`b_worker.py`, and the AST
differs only in `Observe.bind_slot` and `Observe.profile`. The rule moves from
`binding.launch` on `c_call` of the shared class-level `__func__` to
`event == 'c_return' and arg is self.launch_callable and (self.slot.native is
self.launch_native)`; `stage.copy_`, the composite path predicate, every recipe/precision/
checker gate and the caps 300/480/600/120 s are untouched. `contract.py` is the
predecessor plus the two declared namespace substitutions (and one `semantic()` key
`completion_event='exact_c_return_once_after_stage_copy'`), `entry.py` plus the declared
default-output substitution; candidate `8263338d…34a1`, native source `bfc574fa…4ed3` and
existing SO `a26f9487…e183d` are unchanged, with zero new I4 builds.

**Why the rule is completion-based (measured, not argued).** The pinned ACTUAL0866 record
has 9 raw rows, no `c_call` for the launch, and exactly one `c_return` whose payload
`object_id` equals `retained_launch_callable_id`; `events == ['stage.copy_']` while
`eligible`, `output_is_slot` and the numerics were all true. Old rule therefore missed a
launch that had completed. Replaying those 9 rows through a real `_i4_execute` frame
measures **old 0 / new 1** credits; adding a hypothetical launch `c_call` gives 1/1 (never
two). Locally, CPython 3.14.4 `types.MethodType(builtin, obj)` delivers `c_call` **and**
`c_return` with the same callable payload, i.e. the recorded completion shape plus an
entry event — the H200 record simply had no entry row.

**Old weaknesses removed, measured.** `raised` (genuine `c_exception`): old 1 / new 0 —
old credited before knowing the call completed. `other_instance_replay` (saved pybind-
shaped `c_return` payload with `slot.native` swapped): old 1 / new 0 — old could not tell
the instance apart because the unwrapped pybind function is class-level. `c_return_only`
(launch `c_call` synthetically withheld): old 0 / new 1. Every arm, the event list and the
`slot_is_expected` facts are in `proof/RESULTS.json`; the fixture's only declared
substitution is the retained callable's own name (`sys.getsizeof` stands in for the pybind
`launch` record on exactly the one recorded launch row).

**Checks that matter for reuse.** `pack` is deterministic and re-runnable (same manifest,
same 175-file staging closure, `ROOT_COMMAND.sh` is the only direct executable and every
transitive read is listed repo-relative with a sha256). `prove` refuses an existing output
dir, pins the frozen CPU completion handoff `f0f551ca…8f81` / `SEAL.txt` `3fbcda26…734d`
and the 45 old partial pins by hash only (0 reruns, 0 imports, 0 compilers), and drives the
real `entry.py` twice: default INSPECT_ONLY rc 0 and wrong manifest rc 3, with the claim
ledger and output tree measured unchanged. `seal` refuses unless `proof/RESULTS.json` has
`all_ok: true` and zero failures.

Limit and do-not: no execution of the candidate, no CPU control suite rerun, no rebuild
(not even "just to rename the namespace"), no reuse of the consumed v4 claim or its output
namespace, and no READY/owner-final language before the combined review. `actual0866`
stays INVALID/UNREACHED; bytes are not bit-deterministic across hosts, so reruns must be
compared as outcome rates against an A/A, never as hashes of outputs.
