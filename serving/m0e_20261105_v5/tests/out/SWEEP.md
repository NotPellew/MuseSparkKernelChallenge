# v5 absent-versus-null sweep: every `.get()` site in both scorers (final v5 bytes, line numbers of those bytes)

Method: `ast` lists every `.get()` call. A call whose value only fills a finding's message text (inside an f-string)
decides nothing and is listed by line. Every other call is a decision site, with how an ABSENT field is handled.
'fails closed' = an absent field is a finding or a non-PASS verdict, never an accepted value.

## `box/m0e_score.py`: 99 calls; 71 decision calls on 58 lines; 28 message-only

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
| 116 | `h.get("natives_freed")` | `natives_freed` absent: [] != the four tensors, FAIL (fails closed) |
| 118 | `h.get("buffers")` | `buffers` != the five: FAIL (fails closed) |
| 120 | `h.get("update_refusal")` | `update_refusal` absent: '' lacks the refusal, FAIL (fails closed) |
| 122 | `h.get("forwards")` | `forwards` absent: [] != the widths, FAIL (fails closed) |
| 123 | `f.get("T")`; `f.get("finite")`; `f.get("equal_to_runner")` | `T` != widths, `finite`/`equal_to_runner` is not True: FAIL (fails closed) |
| 129 | `rec.get("memory")`; `rec.get("phases")` | `memory`/`phases` absent: INCOMPLETE (fails closed) |
| 131 | `m.get(k)` | each memory key must be an int >= 0: INCOMPLETE (fails closed) |
| 133 | `ph.get(k)` | each phase key must be a finite list: INCOMPLETE (fails closed) |
| 142 | `d.get("defect")`; `d.get("build")` | `defect`/`build` absent: None is unplanned, INVALID (fails closed) |
| 152 | `seen.get((name, b))` | the scorer's own index of seen records; a missing one is INCOMPLETE |
| 156 | `d.get("stat")` | `stat` != the assigned statistic: INVALID (fails closed) |
| 160 | `d.get(stat)` | the assigned statistic absent: not finite, INVALID (fails closed) |
| 163 | `d.get(other)` | the unselected statistic absent: not finite, INVALID (v4) (fails closed) |
| 165 | `d.get("excess")` | sign check, only after the finite checks above |
| 167 | `d.get(stat)` | value carried to detection; an absent one is already INVALID above |
| 172 | `d.get("dose")` | `dose` absent: {}, dose invalid, INVALID (fails closed) |
| 173 | `d.get("defect")` | dispatch on the defect name, already required present and planned (line 142) |
| 174 | `dose.get("steps")` | `steps` absent: not finite, INVALID (fails closed) |
| 175 | `d.get("defect")`; `d.get("same_build")` | dispatch as 173; `same_build` is not True: INVALID (fails closed) |
| 177 | `dose.get("rel")` | `rel` absent: not finite, INVALID (fails closed) |
| 192 | `st.get("verdict")` | `verdict` != DONE: INCOMPLETE (fails closed) |
| 203 | `st.get("built")` | `built` absent: [] has not 2 builds, INCOMPLETE (fails closed) |
| 206 | `st.get("bounds_before")`; `st.get("bounds_after")`; `st.get("bounds_restored")` | bounds before/after != sealed, `bounds_restored` is not True: INVALID (fails closed) |
| 209 | `st.get("throwaway")` | `throwaway` absent: admission outcome None != fast, INCOMPLETE (fails closed) |
| 210 | `(t.get("admission") or {}).get("outcome")`; `t.get("admission")` | admission outcome != fast: INCOMPLETE (fails closed) |
| 213 | `t.get("path")` | `path` absent: 'no path record', INVALID (fails closed) |
| 214 | `t.get("clean")` | `clean` absent: INCOMPLETE (fails closed) |
| 218 | `t.get("hook")` | `hook` absent: 'no hook record', FAIL (fails closed) |
| 228 | `st.get("items_done", [])` | `items_done` absent: [] so every planned item is missing, INCOMPLETE (fails closed) |
| 233 | `st.get("items_failed")` | **v5 CHANGED**: `items_failed` absent read as 'no failures'; now INCOMPLETE (the probe always writes it, m0e_probe.py:431) |
| 235 | `st.get("items_failed")` | iteration, after the presence check of line 233 |
| 242 | `rec.get("item")` | `item` absent: None != tag, INCOMPLETE (fails closed) |
| 259 | `rec.get("path")` | as 213: INVALID (fails closed) |
| 260 | `rec.get("clean")` | as 214: INCOMPLETE (fails closed) |
| 264 | `(rec.get("clean") or {}).get("small")`; `rec.get("clean")` | Part A noise input only; an absent small inventory is already INCOMPLETE through clean_problems (line 260) |
| 265 | `small.get("bias", [math.nan])`; `small.get("excess", [math.nan])` | as 264 |
| 268 | `rec.get("defects")` | `defects` absent: every required record missing, INCOMPLETE (fails closed) |
| 307 | `st.get("small_bounds")` | `small_bounds` != the artifact's: INVALID (fails closed) |
| 309 | `st.get("bounds_sha256")` | `bounds_sha256` != the frozen hash: INVALID (fails closed) |
| 313 | `(rec.get("admission") or {}).get("outcome")`; `rec.get("admission")` | admission outcome != fast: a false fallback, FAIL (fails closed) |
| 318 | `rec.get("path")` | as 213: INVALID (fails closed) |
| 319 | `rec.get("clean")` | as 214: INCOMPLETE (fails closed) |
| 323 | `rec.get("mixed")` | `mixed` absent: its clean statistic is missing, INCOMPLETE (fails closed) |
| 324 | `mixed.get("clean")` | mixed clean absent: not finite, INCOMPLETE (fails closed) |
| 331 | `mixed.get(m)` | **v5 CHANGED** (Kimi 3): with a witness, the value must be present AND exactly None (`m in mixed`); without one, absent is not finite: INVALID |
| 332 | `mixed.get(m + "_witness")` | the witness; it must be one of the three exact messages, and absent means no rejection is claimed |
| 344 | `rec.get("defects")` | as 268: INCOMPLETE (fails closed) |
| 362 | `fs.get("status")` | fetch `status` absent: not 'complete', INCOMPLETE (fails closed) |
| 364 | `fs.get("status")` | as 362 |
| 380 | `rec.get("verified")` | cleanup `verified` is not True: INCOMPLETE (fails closed) |

Message-only lines: 77, 79, 81, 83, 117, 119, 157, 159, 164, 193, 204, 207, 211, 236, 243, 308, 310, 316, 363, 365, 414.

## `box/stage2b_score.py`: 99 calls; 75 decision calls on 57 lines; 24 message-only

| line | call(s) | an absent field |
|---|---|---|
| 109 | `tools.get(name)` | tool md5 != pinned: setup finding (fails closed) |
| 123 | `ov.get("ok")` | overlay `ok` absent: falsy, finding (fails closed) |
| 125 | `ov.get("patch_md5")` | `patch_md5` != the patch: finding (fails closed) |
| 127 | `ov.get("compare_error_count")` | `compare_error_count` != 0: finding (fails closed) |
| 129 | `ov.get("image_pkg")` | `image_pkg` != the probed package: finding (fails closed) |
| 131 | `ov.get("overlay_pkg")` | `overlay_pkg` absent: '' is not an absolute root, finding (fails closed) |
| 134 | `ov.get("so_image")`; `ov.get("so_overlay")` | `so_image`/`so_overlay` absent: empty, 'not exactly the image's', finding (fails closed) |
| 137 | `ov.get("import_line")` | `import_line` absent: '' fails the import check, finding (fails closed) |
| 224 | `rec.get("proof")` | `proof` absent: 'no package proof', finding (fails closed) |
| 228 | `f.get("image_pkg")`; `f.get("overlay_pkg")` | the scorer's own setup facts (setup flags their absence) |
| 229 | `pr.get("mapped_package_files")` | `mapped_package_files` absent: [] maps nothing of the expected package, and != the raw maps: findings (fails closed) |
| 230 | `x.get("path", "")` | an entry's `path` absent: '' is under no root, finding (fails closed) |
| 236 | `x.get("path")`; `x.get("path", "")` | as 230: a stray, finding (fails closed) |
| 240 | `x.get("path", "")` | as 230 |
| 241 | `x.get("path", "")` | as 230 |
| 242 | `f.get("so_image", {}).get(rel)`; `f.get("so_image", {})`; `x.get("md5")` | an entry's `md5` absent: None != the image's md5, finding (v4 (f)) (fails closed) |
| 244 | `pr.get("processes")` | `processes` absent: [] 'no server process recorded', finding (fails closed) |
| 248 | `pr.get("roots")` | the producer's recorded roots only ADD roots to the raw-map selection; the setup roots are always used, so absence accepts nothing |
| 255 | `q.get("pid")`; `q.get("cmdline")`; `q.get("pythonpath")` | `pid`: an identifier in messages, never accepted as evidence; `cmdline` absent: 'command line unreadable' (v4 (a)); **v5 CHANGED** `pythonpath`: absent read as the recorded None, now 'no pythonpath field' (Kimi 2a) |
| 261 | `q.get("maps")`; `q.get("mapped")` | `mapped` absent: not a list, 'maps unreadable' (fails closed) |
| 263 | `q.get("mapped")` | raw-map union (the same `mapped`) |
| 283 | `q.get("cmdline")` | `cmdline` absent: not a python process; none at all is a finding (fails closed) |
| 286 | `x.get("path", "")` | aggregate path absent: '' != the raw maps, finding (fails closed) |
| 291 | `q.get("cmdline")` | `cmdline` absent: not a scheduler; not exactly one is a finding (fails closed) |
| 295 | `sched[0].get("mapped")` | the scheduler's `mapped` absent: [] holds no TreeCore .so, finding (fails closed) |
| 296 | `f.get("so_image")` | **v5 CHANGED** (Kimi 2b): the scheduler must map a TreeCore .so (srt/mem_cache/rust_tree_core/) in `so_image`, not any bundled .so |
| 302 | `pr.get("tree_m0e_files")` | `tree_m0e_files` absent: inventory != 14, finding (fails closed) |
| 307 | `t.get(sub)` | a missing tree entry: inventory finding (302) and the key checks below |
| 308 | `got.get("overlay")` | `overlay` absent: None != tree md5, finding (fails closed) |
| 314 | `got.get("image")` | **v5 CHANGED** (sweep): `image` absent read as 'the image lacks the new file'; now 'no image md5 field' |
| 316 | `got.get("image")` | image md5 compared, after the presence check of line 314 |
| 329 | `rec.get("arm")` | `arm` != the arm: finding (fails closed) |
| 331 | `rec.get("launcher")`; `rec.get("launcher_md5")` | `launcher`/`launcher_md5` != pinned: finding (fails closed) |
| 333 | `rec.get("client_md5")`; `rec.get("port")` | `client_md5`/`port` != pinned: finding (fails closed) |
| 335 | `f.get("overlay_pkg")` | the scorer's own setup facts |
| 336 | `rec.get("pythonpath_given")` | **v5 CHANGED** (sweep): `pythonpath_given` absent read as stock's None; now 'no pythonpath_given field' |
| 341 | `rec.get("before")` | `before` absent: {}, port_open is not False, finding (fails closed) |
| 342 | `b.get("port_open")`; `b.get("gpu_used_mib")` | `port_open` is not False, gpu not finite: finding (fails closed) |
| 344 | `rec.get("caps")` | `caps` absent: health cap not finite, 'never healthy', finding (fails closed) |
| 345 | `rec.get("health_s")` | `health_s` absent: not finite, finding (fails closed) |
| 348 | `caps.get("health_s")` | as 344 |
| 350 | `rec.get("clients")` | `clients` absent: 'client not run', finding (fails closed) |
| 352 | `clients.get(load)` | a load absent: 'client not run' (fails closed) |
| 358 | `cr.get("cmd")` | `cmd` != STAGES.md's: finding (fails closed) |
| 360 | `cr.get("server_alive_after")` | `server_alive_after` is not True: finding (fails closed) |
| 362 | `cr.get("rc")` | `rc` absent: None != 0, 'client exit', finding (fails closed) |
| 365 | `rec.get("stop")`; `rec.get("after")` | `stop`/`after` absent: {}, the checks below fail (fails closed) |
| 366 | `st.get("term_sent")`; `st.get("left")` | `term_sent` is not True, `left` != []: finding (fails closed) |
| 368 | `af.get("port_open")`; `af.get("health_after_stop")` | `port_open`/`health_after_stop` is not False: finding (fails closed) |
| 370 | `af.get("gpu_used_mib")` | gpu after stop not finite: finding (fails closed) |
| 378 | `a.get(k)`; `b.get(k)` | output match counting: an absent turn counts as no match and can only lower a count; the ids files' completeness is checked separately |
| 426 | `h.get("container_present")` | `container_present` is not False: finding (fails closed) |
| 428 | `h.get("sglang_processes")` | `sglang_processes` != []: finding (fails closed) |
| 430 | `h.get("gpu_used_mib")`; `h.get("gpu_compute_apps")` | gpu not finite or `gpu_compute_apps` != []: finding (fails closed) |
| 432 | `h.get("mem_available_mib")` | `mem_available_mib` not finite: finding (fails closed) |
| 434 | `h.get("scratch_present")` | `scratch_present` is not False: finding (fails closed) |
| 450 | `f.get("tiny_md5_before")` | the scorer's own setup fact; an empty listing is a finding (fails closed) |

Message-only lines: 110, 124, 126, 128, 130, 243, 309, 315, 330, 332, 334, 340, 343, 349, 359, 371, 427, 429, 431, 433.

**Changed in v5: 6 lines.** Stage 3: the witness branch (Kimi 3) and `items_failed`. Stage 2b: `pythonpath` (Kimi 2a), the TreeCore requirement (Kimi 2b), the tree `image` key and `pythonpath_given`. Every other decision site already failed closed, or reads the scorer's own facts.
