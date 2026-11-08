# v6 sweeps of both scorers (final v6 bytes; line numbers of those bytes)

## A. Truthiness sweep (v6): a truthiness test standing in for a type or equality check on a decision field

Method: `ast` lists every `x or default`, `not x`, `if x`, `x and ...` and comprehension `if x` whose operand is a name,
subscript, attribute or `.get()`. For each: can a malformed value of another type (falsy non-None, or truthy of the
wrong type) be ACCEPTED? Changed in v6 where yes. 'crashes (no PASS)' = the scorer raises; its non-zero exit stops the
flow, so no PASS results, but no finding names it either.

**Changed in v6 (each has a fail-first fixture):** `m0e_score.py` natives_freed must be a list (V11a), update_refusal a
str (V11b), the warm-up's built a list (V11c); `stage2b_score.py` the overlay's ok `is True` (K21), so_image/so_overlay
dicts (K22), pythonpath_given explicit (Kimi: patched = a str equal by realpath to the overlay path, stock = None; K16-K19)
and a process's PYTHONPATH a str or None (K20).

### `box/m0e_score.py`: 32 sites on 25 lines

| line | test | handling |
|---|---|---|
| 92 | `clean` | `clean or {}`: falsy -> the inventory is missing, INCOMPLETE; a truthy non-dict crashes the scorer (no PASS) |
| 105 | `out` | internal: a value the scorer computed itself, not a record field |
| 124 | `h.get("forwards")` | `forwards or []`: falsy -> widths != 1/8/33/400, FAIL; truthy non-list entries are not dicts, crash (no PASS) |
| 143 | `defects` | `defects or []`: falsy -> every required record missing, INCOMPLETE; a truthy non-list crashes (no PASS) |
| 174 | `d.get("dose")` | `dose or {}`: falsy -> dose invalid, INVALID; a truthy non-dict crashes (no PASS) |
| 211 | `st.get("throwaway")` | `throwaway or {}`, then admission outcome == 'fast' (exact): any other value INCOMPLETE |
| 212 | `t.get("admission")` | as 211 |
| 213 | `t.get('admission')` | message |
| 237 | `st.get("items_failed")` | `items_failed or []` only after the v5 check that it is a list |
| 250 | `extra` | internal: a value the scorer computed itself, not a record field |
| 266 | `(rec.get("clean") or {}).get("small")`; `rec.get("clean")` | Part A noise input only; the inventory itself is judged by clean_problems |
| 280 | `not inc`; `not inv` | internal: a value the scorer computed itself, not a record field |
| 286 | `vals` | internal: a value the scorer computed itself, not a record field |
| 291 | `separable`; `ok` | internal: a value the scorer computed itself, not a record field |
| 294 | `inc`; `inv`; `separable` | internal: a value the scorer computed itself, not a record field |
| 295 | `write` | internal: a value the scorer computed itself, not a record field |
| 315 | `rec.get("admission")` | `admission or {}`, then outcome == 'fast' (exact): else FAIL (false fallback) |
| 318 | `rec.get('admission')` | message |
| 325 | `rec.get("mixed")` | `mixed or {}`: the clean statistic must be finite (else INCOMPLETE); a truthy non-dict crashes (no PASS) |
| 365 | `fs` | fetch status compared exactly |
| 367 | `fs` | message |
| 383 | `rec` | message |
| 402 | `part_b_ran` | internal: a value the scorer computed itself, not a record field |
| 434 | `inc`; `inv` | internal: a value the scorer computed itself, not a record field |
| 435 | `inc`; `inv` | internal: a value the scorer computed itself, not a record field |

### `box/stage2b_score.py`: 48 sites on 46 lines

| line | test | handling |
|---|---|---|
| 131 | `ov.get("overlay_pkg")` | `overlay_pkg or ''`: falsy -> not an absolute root, setup finding; a truthy non-str crashes (no PASS) |
| 135 | `si` | **v6 CHANGED**: `isinstance(si, dict) and si and si == so` (was `not si or si != so`, which let equal lists through) |
| 138 | `ov.get("import_line")` | `str(import_line or '')`, then exact prefix and suffix checks |
| 139 | `opkg` | overlay root present (empty is already a setup finding) |
| 147 | `text` | internal: a value the scorer computed itself, not a record field |
| 149 | `m` | internal: a value the scorer computed itself, not a record field |
| 161 | `out_text` | internal: a value the scorer computed itself, not a record field |
| 162 | `not lines` | internal: a value the scorer computed itself, not a record field |
| 167 | `not m` | internal: a value the scorer computed itself, not a record field |
| 180 | `bad_len` | internal: a value the scorer computed itself, not a record field |
| 205 | `fm` | internal: a value the scorer computed itself, not a record field |
| 209 | `fast` | internal: a value the scorer computed itself, not a record field |
| 211 | `fast` | internal: a value the scorer computed itself, not a record field |
| 219 | `other` | internal: a value the scorer computed itself, not a record field |
| 229 | `f.get("image_pkg")`; `f.get("overlay_pkg")` | the scorer's own setup facts |
| 230 | `pr.get("mapped_package_files")` | `mapped_package_files or []`: falsy -> nothing of the expected package, finding; truthy non-list crashes (no PASS) |
| 231 | `root` | setup roots (scorer facts) |
| 237 | `r` | setup roots |
| 238 | `stray` | internal: a value the scorer computed itself, not a record field |
| 241 | `r` | setup roots |
| 242 | `root` | internal: a value the scorer computed itself, not a record field |
| 245 | `pr.get("processes")` | `processes or []`: falsy -> 'no server process recorded'; non-dict entries are findings |
| 246 | `not procs` | as 245 |
| 250 | `r` | setup and recorded roots |
| 258 | `not cmd` | after isinstance(str): an empty command line is 'unreadable', finding |
| 264 | `q.get("mapped")` | raw-map union, after the maps type check |
| 273 | `cmd` | internal: a value the scorer computed itself, not a record field |
| 287 | `q.get("cmdline")` | `str(cmdline or '')` for selection; no python process is a finding |
| 295 | `q.get("cmdline")` | `str(cmdline or '')` for selection; not exactly one scheduler is a finding |
| 299 | `sched[0].get("mapped")` | the scheduler's maps, after the maps type check; empty holds no TreeCore .so, finding |
| 300 | `f.get("so_image")` | setup facts (a dict after the v6 setup check) |
| 301 | `want` | setup facts |
| 304 | `other` | setup facts |
| 306 | `pr.get("tree_m0e_files")` | `tree_m0e_files or {}`: falsy -> inventory finding; a truthy non-dict crashes (no PASS) |
| 311 | `t.get(sub)` | `t.get(sub) or {}`: falsy -> field findings; a truthy non-dict crashes (no PASS) |
| 339 | `f.get("overlay_pkg")` | setup facts |
| 348 | `rec.get("before")` | `before or {}`, then `port_open is not False` and finite GPU memory |
| 351 | `rec.get("caps")` | `caps or {}`, then finite cap |
| 357 | `rec.get("clients")` | `clients or {}`, then each load must be a dict |
| 372 | `rec.get("stop")`; `rec.get("after")` | `stop`/`after or {}`, then `is not True` / `is not False` / `!= []` / finite |
| 457 | `not after` | an empty model listing fails |
| 462 | `not p` | internal: a value the scorer computed itself, not a record field |
| 477 | `not p` | internal: a value the scorer computed itself, not a record field |
| 489 | `not a.arm` | CLI argument |
| 498 | `not p` | internal: a value the scorer computed itself, not a record field |
| 499 | `not p` | internal: a value the scorer computed itself, not a record field |

## B. Absent-versus-null `.get()` sweep (v5), remapped onto v6's line numbers

v5's notes (`serving/m0e_20261105_v5/tests/out/SWEEP.md`) carried over by a line diff of v5 -> v6; lines v6 changed
carry new notes.

### `box/m0e_score.py`: 98 calls; 70 decision calls on 58 lines

| line | call(s) | an absent field |
|---|---|---|
| 74 | `path.get("defines")` | `defines` compared with the families; absent = None, no family: INVALID (fails closed) |
| 78 | `path.get("names")` | `names` != expected: INVALID (fails closed) |
| 80 | `path.get("sequence")` | `sequence` != production order: INVALID (fails closed) |
| 82 | `path.get("cuda_sha256")` | `cuda_sha256` != M0d's: INVALID (fails closed) |
| 92 | `(clean or {}).get(b)` | a build's inventory absent: not a dict, INCOMPLETE (fails closed) |
| 93 | `blk.get("bias", [])`; `blk.get("excess", [])` | `bias`/`excess` absent: length 0 != 32, INCOMPLETE (fails closed) |
| 102 | `bounds.get(b)` | the scorer's own bounds table, not a record |
| 114 | `h.get("fast")` | `fast` is not True: FAIL (fails closed) |
| 116 | `h.get("natives_freed")` | **v6 CHANGED**: natives_freed must be a list (absent: not a list, FAIL) |
| 119 | `h.get("buffers")` | `buffers` != the five: FAIL (fails closed) |
| 121 | `h.get("update_refusal")` | **v6 CHANGED**: update_refusal must be a str holding the refusal (absent: FAIL) |
| 124 | `h.get("forwards")` | `forwards` absent: [] != the widths, FAIL (fails closed) |
| 125 | `f.get("T")`; `f.get("finite")`; `f.get("equal_to_runner")` | `T` != widths, `finite`/`equal_to_runner` is not True: FAIL (fails closed) |
| 131 | `rec.get("memory")`; `rec.get("phases")` | `memory`/`phases` absent: INCOMPLETE (fails closed) |
| 133 | `m.get(k)` | each memory key must be an int >= 0: INCOMPLETE (fails closed) |
| 135 | `ph.get(k)` | each phase key must be a finite list: INCOMPLETE (fails closed) |
| 144 | `d.get("defect")`; `d.get("build")` | `defect`/`build` absent: None is unplanned, INVALID (fails closed) |
| 154 | `seen.get((name, b))` | the scorer's own index of seen records; a missing one is INCOMPLETE |
| 158 | `d.get("stat")` | `stat` != the assigned statistic: INVALID (fails closed) |
| 162 | `d.get(stat)` | the assigned statistic absent: not finite, INVALID (fails closed) |
| 165 | `d.get(other)` | the unselected statistic absent: not finite, INVALID (v4) (fails closed) |
| 167 | `d.get("excess")` | sign check, only after the finite checks above |
| 169 | `d.get(stat)` | value carried to detection; an absent one is already INVALID above |
| 174 | `d.get("dose")` | `dose` absent: {}, dose invalid, INVALID (fails closed) |
| 175 | `d.get("defect")` | dispatch on the defect name, already required present and planned (line 142) |
| 176 | `dose.get("steps")` | `steps` absent: not finite, INVALID (fails closed) |
| 177 | `d.get("defect")`; `d.get("same_build")` | dispatch as 173; `same_build` is not True: INVALID (fails closed) |
| 179 | `dose.get("rel")` | `rel` absent: not finite, INVALID (fails closed) |
| 194 | `st.get("verdict")` | `verdict` != DONE: INCOMPLETE (fails closed) |
| 205 | `st.get("built")` | **v6 CHANGED**: built must be a list of two builds (absent: INCOMPLETE) |
| 208 | `st.get("bounds_before")`; `st.get("bounds_after")`; `st.get("bounds_restored")` | bounds before/after != sealed, `bounds_restored` is not True: INVALID (fails closed) |
| 211 | `st.get("throwaway")` | `throwaway` absent: admission outcome None != fast, INCOMPLETE (fails closed) |
| 212 | `(t.get("admission") or {}).get("outcome")`; `t.get("admission")` | admission outcome != fast: INCOMPLETE (fails closed) |
| 215 | `t.get("path")` | `path` absent: 'no path record', INVALID (fails closed) |
| 216 | `t.get("clean")` | `clean` absent: INCOMPLETE (fails closed) |
| 220 | `t.get("hook")` | `hook` absent: 'no hook record', FAIL (fails closed) |
| 230 | `st.get("items_done", [])` | `items_done` absent: [] so every planned item is missing, INCOMPLETE (fails closed) |
| 235 | `st.get("items_failed")` | **v5 CHANGED**: `items_failed` absent read as 'no failures'; now INCOMPLETE (the probe always writes it, m0e_probe.py:431) |
| 237 | `st.get("items_failed")` | iteration, after the presence check of line 233 |
| 244 | `rec.get("item")` | `item` absent: None != tag, INCOMPLETE (fails closed) |
| 261 | `rec.get("path")` | as 213: INVALID (fails closed) |
| 262 | `rec.get("clean")` | as 214: INCOMPLETE (fails closed) |
| 266 | `(rec.get("clean") or {}).get("small")`; `rec.get("clean")` | Part A noise input only; an absent small inventory is already INCOMPLETE through clean_problems (line 260) |
| 267 | `small.get("bias", [math.nan])`; `small.get("excess", [math.nan])` | as 264 |
| 270 | `rec.get("defects")` | `defects` absent: every required record missing, INCOMPLETE (fails closed) |
| 309 | `st.get("small_bounds")` | `small_bounds` != the artifact's: INVALID (fails closed) |
| 311 | `st.get("bounds_sha256")` | `bounds_sha256` != the frozen hash: INVALID (fails closed) |
| 315 | `(rec.get("admission") or {}).get("outcome")`; `rec.get("admission")` | admission outcome != fast: a false fallback, FAIL (fails closed) |
| 320 | `rec.get("path")` | as 213: INVALID (fails closed) |
| 321 | `rec.get("clean")` | as 214: INCOMPLETE (fails closed) |
| 325 | `rec.get("mixed")` | `mixed` absent: its clean statistic is missing, INCOMPLETE (fails closed) |
| 326 | `mixed.get("clean")` | mixed clean absent: not finite, INCOMPLETE (fails closed) |
| 333 | `mixed.get(m)` | **v5 CHANGED** (Kimi 3): with a witness, the value must be present AND exactly None (`m in mixed`); without one, absent is not finite: INVALID |
| 334 | `mixed.get(m + "_witness")` | the witness; it must be one of the three exact messages, and absent means no rejection is claimed |
| 346 | `rec.get("defects")` | as 268: INCOMPLETE (fails closed) |
| 364 | `fs.get("status")` | fetch `status` absent: not 'complete', INCOMPLETE (fails closed) |
| 366 | `fs.get("status")` | as 362 |
| 382 | `rec.get("verified")` | cleanup `verified` is not True: INCOMPLETE (fails closed) |

### `box/stage2b_score.py`: 99 calls; 75 decision calls on 57 lines

| line | call(s) | an absent field |
|---|---|---|
| 109 | `tools.get(name)` | tool md5 != pinned: setup finding (fails closed) |
| 123 | `ov.get("ok")` | **v6 CHANGED**: overlay `ok is not True` (absent: finding) |
| 125 | `ov.get("patch_md5")` | `patch_md5` != the patch: finding (fails closed) |
| 127 | `ov.get("compare_error_count")` | `compare_error_count` != 0: finding (fails closed) |
| 129 | `ov.get("image_pkg")` | `image_pkg` != the probed package: finding (fails closed) |
| 131 | `ov.get("overlay_pkg")` | `overlay_pkg` absent: '' is not an absolute root, finding (fails closed) |
| 134 | `ov.get("so_image")`; `ov.get("so_overlay")` | **v6 CHANGED**: so_image / so_overlay must be equal non-empty dicts (absent: finding) |
| 138 | `ov.get("import_line")` | `import_line` absent: '' fails the import check, finding (fails closed) |
| 225 | `rec.get("proof")` | `proof` absent: 'no package proof', finding (fails closed) |
| 229 | `f.get("image_pkg")`; `f.get("overlay_pkg")` | the scorer's own setup facts (setup flags their absence) |
| 230 | `pr.get("mapped_package_files")` | `mapped_package_files` absent: [] maps nothing of the expected package, and != the raw maps: findings (fails closed) |
| 231 | `x.get("path", "")` | an entry's `path` absent: '' is under no root, finding (fails closed) |
| 237 | `x.get("path")`; `x.get("path", "")` | as 230: a stray, finding (fails closed) |
| 241 | `x.get("path", "")` | as 230 |
| 242 | `x.get("path", "")` | as 230 |
| 243 | `f.get("so_image", {}).get(rel)`; `f.get("so_image", {})`; `x.get("md5")` | an entry's `md5` absent: None != the image's md5, finding (v4 (f)) (fails closed) |
| 245 | `pr.get("processes")` | `processes` absent: [] 'no server process recorded', finding (fails closed) |
| 249 | `pr.get("roots")` | the producer's recorded roots only ADD roots to the raw-map selection; the setup roots are always used, so absence accepts nothing |
| 256 | `q.get("pid")`; `q.get("cmdline")`; `q.get("pythonpath")` | `pid`: an identifier in messages, never accepted as evidence; `cmdline` absent: 'command line unreadable' (v4 (a)); **v5 CHANGED** `pythonpath`: absent read as the recorded None, now 'no pythonpath field' (Kimi 2a); **v6 CHANGED** (sweep): a PYTHONPATH that is neither None nor a str is a finding |
| 262 | `q.get("maps")`; `q.get("mapped")` | `mapped` absent: not a list, 'maps unreadable' (fails closed) |
| 264 | `q.get("mapped")` | raw-map union (the same `mapped`) |
| 287 | `q.get("cmdline")` | `cmdline` absent: not a python process; none at all is a finding (fails closed) |
| 290 | `x.get("path", "")` | aggregate path absent: '' != the raw maps, finding (fails closed) |
| 295 | `q.get("cmdline")` | `cmdline` absent: not a scheduler; not exactly one is a finding (fails closed) |
| 299 | `sched[0].get("mapped")` | the scheduler's `mapped` absent: [] holds no TreeCore .so, finding (fails closed) |
| 300 | `f.get("so_image")` | **v5 CHANGED** (Kimi 2b): the scheduler must map a TreeCore .so (srt/mem_cache/rust_tree_core/) in `so_image`, not any bundled .so |
| 306 | `pr.get("tree_m0e_files")` | `tree_m0e_files` absent: inventory != 14, finding (fails closed) |
| 311 | `t.get(sub)` | a missing tree entry: inventory finding (302) and the key checks below |
| 312 | `got.get("overlay")` | `overlay` absent: None != tree md5, finding (fails closed) |
| 318 | `got.get("image")` | **v5 CHANGED** (sweep): `image` absent read as 'the image lacks the new file'; now 'no image md5 field' |
| 320 | `got.get("image")` | image md5 compared, after the presence check of line 314 |
| 333 | `rec.get("arm")` | `arm` != the arm: finding (fails closed) |
| 335 | `rec.get("launcher")`; `rec.get("launcher_md5")` | `launcher`/`launcher_md5` != pinned: finding (fails closed) |
| 337 | `rec.get("client_md5")`; `rec.get("port")` | `client_md5`/`port` != pinned: finding (fails closed) |
| 339 | `f.get("overlay_pkg")` | the scorer's own setup facts |
| 340 | `rec.get("pythonpath_given")` | **v5 CHANGED** (sweep): `pythonpath_given` absent read as stock's None; now 'no pythonpath_given field'; **v6 CHANGED** (Kimi): patched = a str equal by realpath to the overlay path, stock = exactly None |
| 348 | `rec.get("before")` | `before` absent: {}, port_open is not False, finding (fails closed) |
| 349 | `b.get("port_open")`; `b.get("gpu_used_mib")` | `port_open` is not False, gpu not finite: finding (fails closed) |
| 351 | `rec.get("caps")` | `caps` absent: health cap not finite, 'never healthy', finding (fails closed) |
| 352 | `rec.get("health_s")` | `health_s` absent: not finite, finding (fails closed) |
| 355 | `caps.get("health_s")` | as 344 |
| 357 | `rec.get("clients")` | `clients` absent: 'client not run', finding (fails closed) |
| 359 | `clients.get(load)` | a load absent: 'client not run' (fails closed) |
| 365 | `cr.get("cmd")` | `cmd` != STAGES.md's: finding (fails closed) |
| 367 | `cr.get("server_alive_after")` | `server_alive_after` is not True: finding (fails closed) |
| 369 | `cr.get("rc")` | `rc` absent: None != 0, 'client exit', finding (fails closed) |
| 372 | `rec.get("stop")`; `rec.get("after")` | `stop`/`after` absent: {}, the checks below fail (fails closed) |
| 373 | `st.get("term_sent")`; `st.get("left")` | `term_sent` is not True, `left` != []: finding (fails closed) |
| 375 | `af.get("port_open")`; `af.get("health_after_stop")` | `port_open`/`health_after_stop` is not False: finding (fails closed) |
| 377 | `af.get("gpu_used_mib")` | gpu after stop not finite: finding (fails closed) |
| 385 | `a.get(k)`; `b.get(k)` | output match counting: an absent turn counts as no match and can only lower a count; the ids files' completeness is checked separately |
| 433 | `h.get("container_present")` | `container_present` is not False: finding (fails closed) |
| 435 | `h.get("sglang_processes")` | `sglang_processes` != []: finding (fails closed) |
| 437 | `h.get("gpu_used_mib")`; `h.get("gpu_compute_apps")` | gpu not finite or `gpu_compute_apps` != []: finding (fails closed) |
| 439 | `h.get("mem_available_mib")` | `mem_available_mib` not finite: finding (fails closed) |
| 441 | `h.get("scratch_present")` | `scratch_present` is not False: finding (fails closed) |
| 457 | `f.get("tiny_md5_before")` | the scorer's own setup fact; an empty listing is a finding (fails closed) |

