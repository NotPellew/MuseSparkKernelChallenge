# M0e v11: one fix within decision E, a strict btime parser (written 2026-11-08, `date -u` 19:02 UTC; NOT RUN on the box; SEALED 19:02:14 UTC)

**State.**
- **Sol's re-check of v10 said FIX FIRST** (`serving/m0e_20261105_v10/REVIEW_v10_sol.md`), with one blocker within
  decision E.
  - v10's `boot_time()` kept only lines starting with the literal `btime ` (with a space).
  - A second btime record written with a tab, leading whitespace or no value was silently excluded, so "exactly one"
    passed on the wrong row.
  - With Sol's bytes `b"btime 1794166548\nbtime\t1793964981\n"`, `start()` returned 0, chose the wrong boot time and
    deleted a flag of the current boot (his `ART/independent_d.py:48-50`).
- **The GO carries over to v11** under Yannic's standing carry-over rule, with decision C's conditions: v11 sealed;
  Sol's narrow re-check finds nothing to fix; stage 1 recorded by T3; spot under $3/GPU-h; 90 GPU-min for ONE start;
  the numerics-only exemption granted. **Decided, not pending.** Decision E stands as recorded in v10 (PREREG header).
- **Everything else is v10's bytes apart from the packet path.** Only `box/idle_guard.py`, `tests/test_idle_guard.py`
  and the docs differ. `tools/seal_v11.py` refuses otherwise; it also keeps v10's checks against v9 and the older ones.
- **Scope:**
  - dev-job session `20261108T184917-m0e-v11-build-1ad0ea8b4412`, CPU only, `-B` on every Python run;
  - no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
  - v1-v10 not modified.

## 1. The fix (`box/idle_guard.py`, 426 lines)

**`boot_time()`:**
- It reads `/proc/stat` as bytes and decodes UTF-8.
- Every line whose first whitespace-delimited token is exactly `btime` (`ln.split()[:1] == ["btime"]`) is a candidate,
  including one with no value.
- It requires exactly one candidate, with exactly two fields, and a value that is ASCII digits only
  (`re.fullmatch(r"[0-9]+", v)`) and greater than 0.
- Anything else, and any error (reading, decoding, converting), returns None, and the caller refuses.

**`stale_flag()`:**
- It builds the log record, including both time strings, before the unlink.
- One `except Exception` around the whole step turns any unexpected error into a refusal message. Before the unlink the
  flag is untouched; after it, the message says the stale flag was already deleted.

Why this matters on v10:
- `main()`'s `except ValueError` (meant for argument parsing) caught a `ValueError` from inside decision D. It then
  printed a usage message and exited 2.
- Any other exception type escaped as a traceback.

**Timing wording (Sol's non-blocking note), now in PREREG section 7 and SESSION_DIFF:**
- **The arithmetic ceiling** of the session's last local command is S+5,170 s = 86.167 min, below 90 by 3.833.
- **86.153 min is one measured scenario,** not the bound: S+5,169.2 s in Kimi's fake-clock audit with hanging commands.
- **Neither number shows that the cloud stopped billing.** That rests on the stop sequence, `STOP_NOT_CONFIRMED` and the
  manual stop.

## 2. Fail-first for the new cases (MEASURED; v11's tests on v10's sealed guard, `tests/out/fail_first/F11_test_idle_guard_on_v10.log`)

Expected outcomes come from Sol's fix direction and T3's spec: each case must refuse and leave the flag. In the D6b
cases, the canonical row says the boot was 1 h ago, so a 2-h-old flag would look stale; the hidden row holds the real
boot, 1 day ago.

| case (`/proc/stat` btime records) | v10 | v11 |
|---|---|---|
| D6b Sol: `btime <1 h ago>` + `btime\t<1 day ago>` (tab-separated duplicate) | **fails**: exit 0, the flag deleted, a new one created | refuses, flag left |
| D6b Sol: + `  btime <1 day ago>` (leading-whitespace duplicate) | **fails**: exit 0, deleted | refuses, flag left |
| D6b Sol: + `btime` (a duplicate with no value) | **fails**: exit 0, deleted | refuses, flag left |
| D6b `btime` in Arabic-Indic digits (`str.isdigit()` and `int()` accept them) | **fails**: exit 0, deleted | refuses, flag left |
| D6b `btime ²` (superscript two: `isdigit()` True, `int()` raises) | **fails**: exit 2 with a usage message (`main()` swallowed the ValueError); flag left, but not the guard's refusal | refuses with its own message, flag left |
| D6b + `btime <1 day ago> 0` (a duplicate with extra fields) | holds (v10 saw two `btime ` rows) | holds |
| D6b a byte that is not UTF-8 in `/proc/stat` | **fails**: exit 2, usage message (UnicodeDecodeError swallowed); flag left, not the guard's refusal | refuses with its own message, flag left |
| D11 an error injected into D's time formatting (in process) | **fails**: the ValueError escapes and the flag is already deleted (v10 formats the log after the unlink) | refusal returned, flag untouched, no log |
| D11 an error injected into `boot_time`'s int conversion (in process) | **fails**: the TypeError escapes (flag left) | refusal returned, flag untouched |

Totals: on v10, 79/87, exit 1 (6 D6b and 2 D11 fail); on v11, 87/87. No earlier expected result was changed.

## 3. v10 -> v11 changed files

| file | change |
|---|---|
| `box/idle_guard.py` | `boot_time()`: strict candidate collection, exactly one row of two fields, an ASCII-digit value > 0, bytes decoded as UTF-8, no error escapes. `stale_flag()`: the log record is built before the unlink; one `except Exception` turns any unexpected error into a refusal. `import re`; docstring label (411 -> 426 lines) |
| `tests/test_idle_guard.py` | D6b (7 cases) and D11 (2 cases); `M0E_GUARD_IMPL=v10`; the version switches include v11; the docstring |
| `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md`, `REPORT.md` | the fix, the GO carry-over, the precise timing wording (S+5,170 s = 86.167 min ceiling; 86.153 one measured scenario) |
| `tools/seal_v11.py` (replaces `seal_v10.py`) | v10's seal; every other file must equal v10's apart from the packet path, with no comment exception; v10's checks against v9 and the older checks kept |
| 20 other files, `box/run_m0e.sh` included | the packet path v10 -> v11 only. Strict path-only equality, so `run_m0e.sh`'s comment header still says "v10" |
| `PINS_m0e.md5`, `MD5SUMS_m0e` | the new seal |

## 4. Suites on the final bytes (MEASURED, `tests/out/RUN_STATUS.md`)

Full run 18:53:16-19:01:29 UTC (`tests/out/run_suites_v11.sh`). No code byte changed during it; no rerun.

| suite | result |
|---|---|
| stage 1 | PASS / CLEAN / applies |
| fixtures_cpu | 89/89 |
| prove_device_code | IDENTICAL |
| dryrun_probe_cpu | OK, 10/10 |
| schema_vs_dryrun | 8/8 |
| finalizer | 21/21 |
| scorer | 111/111 |
| stage 2b | 112/112 |
| mutation | 0 PASS outside the whitelist, 0 crashes (stage 3 87,298; stage 2b 7,112) |
| stage 2b arm | 14/14 |
| flow | 28/28 |
| stop plan | 27/27 |
| idle guard | 87/87 |
| operator paths | 22/22 |
| Kimi's scripts | 17 cases, 0 failures; post-watch 86.153 min (one scenario; ceiling 86.167); price gate 12/12 |
| fail-first on v10 | 79/87, as expected |
| S6 negative control | 2/2 |
| rehearsal 3 rescore | v11 = v10 exactly, 0 schema violations |
| syntax, ruff | clean |

## 5. Seals

`tools/seal_v11.py`, 19:02:14 UTC (`tests/out/seal.log`):
- PREREG `1d85552177c7a79211ac85bd63c52689`;
- PINS `f9c11c5eb90a850e20bcd5c768f09c4f` (40 lines; `md5sum -c` from the repo root: 40/40 OK);
- MD5SUMS `3cc914742e1a3ccb1c53719468cf976c` (53 files; `md5sum -c` in the packet: 53/53 OK).

Also checked:
- v1-v10 still match their own PINS and MD5SUMS (0 mismatches);
- the patch is 6afbe2f6, 245,128 B, in v2-v11 alike;
- no `__pycache__` or `.pyc` exists in the packet.

## 6. Remaining unverified

Everything v10 left unverified is unchanged:
- the box's flag type and mtime, clock and btime (R8);
- decision E's premise;
- the stage 3 envelope schemas on real records;
- the SGLang overlap flags;
- every H200 behaviour and duration;
- the live idle-script version;
- SSH and cloud stop timing.

Also unverified: the box's real `/proc/stat` format. It is CLAIMED canonical (`btime <digits>`), so the strict parser
should accept it, but that is not inspected.

Pending people: Sol's narrow re-check of v11, and T3's stage 1 record for v11.
