# M0e v12: an exact btime byte grammar (written 2026-11-08, `date -u` 19:30 UTC; NOT RUN on the box; SEALED 19:29:38 UTC)

**State.**
- **Sol's re-check of v11 said FIX FIRST** (`serving/m0e_20261105_v11/REVIEW_v11_sol.md`), with one blocker. He also
  confirmed the v10 issue closed.
  - v11's `boot_time()` used `str.splitlines()`, which also breaks lines at `\v`, `\f`, `\x1c`-`\x1e`, U+0085, U+2028
    and U+2029.
  - An extra field after such a character became a separate "line", so a three-field btime record looked like two
    fields.
  - His eight synthetic cases each deleted a flag of the current boot.
- **The GO carries over to v12** under Yannic's standing carry-over rule, with decision C's conditions: v12 sealed;
  Sol's narrow re-check finds nothing to fix; stage 1 recorded by T3; spot under $3/GPU-h; 90 GPU-min for ONE start;
  the numerics-only exemption granted. **Decided, not pending.** Decision E stands as recorded in v10.
- **Everything else is v11's bytes apart from the packet path.** Only `box/idle_guard.py`, `tests/test_idle_guard.py`
  and the docs differ. `tools/seal_v12.py` refuses otherwise; it also keeps v11's check against v10, v10's against v9,
  and the older ones.
- **Scope:**
  - dev-job session `20261108T191801-m0e-v12-build-f4d6e69c6388`, CPU only, `-B` on every Python run;
  - no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
  - v1-v11 not modified.

## 1. The fix: one grammar, not more filters (`box/idle_guard.py` `boot_time`, 429 lines)

1. Read `/proc/stat` as bytes, and split ONLY on `b"\n"`.
2. A line is a btime candidate if its first ASCII-whitespace token (`bytes.split()`) is `b"btime"`.
3. Exactly one candidate in the whole file.
4. It must fullmatch `rb"btime [0-9]{1,20}"`: exactly one ASCII space, ASCII digits only, nothing else (no CR, tab, VT,
   FF, NUL or trailing space). 20 digits hold any 64-bit value.
5. `int()` of the digits must be > 0.
6. Any other condition, or any exception, returns None. The start then refuses with the flag untouched.

The kernel writes the record as `btime <digits>\n` (MEASURED on this PC with `od -c`: `btime 1793964981\n`).
`stale_flag()` is v11's: the log record is built before the unlink, and any unexpected error refuses.

**One v11 expectation changes, because the grammar reads only the btime record:**
- v11's D6b case "a byte that is not UTF-8" put `\xff` on another line, and v11 refused because it decoded the whole
  file.
- v12 does not decode, so a byte outside the btime record no longer matters.
- The D6b case now puts the byte inside the btime record (it refuses), and D12 checks that a non-UTF-8 byte on another
  line parses.
- This follows T3's grammar ("read as bytes, split only on `b"\n"`"); it is not a relaxation made to pass a check.

## 2. Fail-first for the new cases (MEASURED; v12's tests on v11's sealed guard, `tests/out/fail_first/F12_test_idle_guard_on_v11.log`)

Expected outcomes come from T3's grammar: each case must refuse and leave the flag. In every D6c case:
- the btime value says the boot was 1 h ago, so a 2-h-old flag would look stale;
- the third field holds the real boot, 1 day ago.

| case (one LF-terminated btime record unless said) | v11 | v12 |
|---|---|---|
| D6c Sol 1: `\x0b` (VT) + a third field | **fails**: exit 0, flag deleted | refuses, flag left |
| D6c Sol 2: `\x0c` (FF) + a third field | **fails**: exit 0, deleted | refuses, flag left |
| D6c Sol 3: `\x1c` + a third field | **fails**: exit 0, deleted | refuses, flag left |
| D6c Sol 4: `\x1d` + a third field | **fails**: exit 0, deleted | refuses, flag left |
| D6c Sol 5: `\x1e` + a third field | **fails**: exit 0, deleted | refuses, flag left |
| D6c Sol 6: U+0085 (UTF-8 NEL) + a third field | **fails**: exit 0, deleted | refuses, flag left |
| D6c Sol 7: U+2028 + a third field | **fails**: exit 0, deleted | refuses, flag left |
| D6c Sol 8: U+2029 + a third field | **fails**: exit 0, deleted | refuses, flag left |
| D6c `\r` + a third field | **fails**: exit 0, deleted | refuses, flag left |
| D6c a CRLF record (trailing `\r`) | **fails**: exit 0, deleted | refuses, flag left |
| D6c NUL + a third field | holds (one non-digit token) | refuses, flag left |
| D6c a trailing space | **fails**: exit 0, deleted | refuses, flag left |
| D6c an all-zero value `btime 0000000000` | holds (value 0) | refuses, flag left |
| D6c 21 digits (the value zero-padded) | **fails**: exit 0, deleted | refuses, flag left |
| D6c two candidates, one valid (the other with a double space) | holds (two candidates) | refuses, flag left |
| D12a positive control: T3's bytes `cpu ...\nbtime 1794000000\nprocesses 9\n` | parses 1794000000 | parses 1794000000 |
| D12b positive control: this PC's own `/proc/stat` | parses 1793964981 | parses 1793964981 |
| D12c a non-UTF-8 byte on another line (the changed v11 expectation, section 1) | None (refuses) | parses 1794000000 |
| D6b `\xff` inside the btime record (moved there from another line) | refuses | refuses |

Totals:
- v11: **92/105**, exit 1 (12 D6c cases and D12c fail);
- v12: 105/105.

All eight of Sol's cases are among the v11 failures. Every earlier expected result is unchanged except D6b's non-UTF-8
case (section 1).

## 3. v11 -> v12 changed files

| file | change |
|---|---|
| `box/idle_guard.py` | `boot_time()`: the exact byte grammar (bytes, split only on `b"\n"`, exactly one candidate, fullmatch `rb"btime [0-9]{1,20}"`, value > 0, any error is None); the module constant `BTIME_LINE`; docstring label (426 -> 429 lines). `stale_flag()` unchanged |
| `tests/test_idle_guard.py` | D6c (15 cases), D12 (3 positive controls); D6b's non-UTF-8 byte moved into the btime record; `M0E_GUARD_IMPL=v11`; the version switches include v12; the docstring |
| `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md`, `REPORT.md` | the grammar, the changed v11 expectation, the GO carry-over |
| `tools/seal_v12.py` (replaces `seal_v11.py`) | v11's seal; every other file must equal v11's apart from the packet path; v11's check against v10, v10's against v9 and the older checks kept |
| 20 other files, `box/run_m0e.sh` included | the packet path v11 -> v12 only (strict, so `run_m0e.sh`'s comment header still says "v10") |
| `PINS_m0e.md5`, `MD5SUMS_m0e` | the new seal |

## 4. Suites on the final bytes (MEASURED, `tests/out/RUN_STATUS.md`)

Full run 19:21:23-19:29:03 UTC (`tests/out/run_suites_v12.sh`). No code byte changed during it; no rerun.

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
| idle guard | 105/105 |
| operator paths | 22/22 |
| Kimi's scripts | 17 cases, 0 failures; post-watch 86.153 min (one scenario; ceiling 86.167); price gate 12/12 |
| fail-first on v11 | 92/105, as expected |
| S6 negative control | 2/2 |
| rehearsal 3 rescore | v12 = v11 exactly, 0 schema violations |
| syntax, ruff | clean |

## 5. Seals

`tools/seal_v12.py`, 19:29:38 UTC (`tests/out/seal.log`):
- PREREG `6593a4c930902270be498d62f5db587e`;
- PINS `8d9fafc0fcd9dc6523965f0c2f2b548e` (40 lines; `md5sum -c` from the repo root: 40/40 OK);
- MD5SUMS `b16fcc981e4df958404c17f068a15ab8` (53 files; `md5sum -c` in the packet: 53/53 OK).

Also checked:
- v1-v11 still match their own PINS and MD5SUMS (0 mismatches);
- the patch is 6afbe2f6, 245,128 B, in v2-v12 alike;
- no `__pycache__` or `.pyc` exists in the packet.

## 6. Remaining unverified

Everything v11 left unverified is unchanged:
- the box's flag, clock and btime (R8). The box's `/proc/stat` is CLAIMED to have the kernel's canonical record, as this
  PC's does;
- decision E's premise;
- the stage 3 envelope schemas on real records;
- the SGLang overlap flags;
- every H200 behaviour and duration;
- the live idle-script version;
- SSH and cloud stop timing.

Pending people: Sol's narrow re-check of v12, and T3's stage 1 record for v12.
