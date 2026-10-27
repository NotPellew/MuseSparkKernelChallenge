# Lane: decode o9i / o9j prepare admission

Status: finished. The admission rule is still how every later decode file decides what to build.

- 2026-10-25. Folder `problems/decode_layer/o9/`.
- Best plain: `cand_o9i_frozen.py` md5 `4e054ab0`. Check `0ce7724fd4824463` **1.7146× [1.689, 1.740]**, prepare **184.4 s** on a slow node (`NOTES.md:564-566`, `:608`).
- Compressed twin: `cand_o9i_cz_frozen.py` md5 `22562c08`. Check `99d9b43f5b6a4bb0` **1.7132× [1.687, 1.739]**, prepare 169.2 s on a fast node (`NOTES.md:569`, `:606`).

## The blocker

Kimi o9i review NEEDS FIX. Verbatim (`problems/decode_layer/NOTES.md:603`) [audit 10-27: was 604]:

> BLOCKER: fallback prepare time. `_build_ok` only checks elapsed time before an optional build; late combined-build failure at 1.12-1.15x slow-node times reaches 301-309 s before a9/warm-up.

o9h's prepare on the check before the fix was **294.2 s** (`NOTES.md:608`). o9j admits every build on remaining time, mandatory first, and drops optional routes on a late failure (`o9/make_o9j.py`).

## cz, so nobody re-litigates the single sample

O9-12 vs O9-11 (`NOTES.md:606`): cz shapes ×1.0118, unchanged shapes ×0.9873 (a draw), all ×0.9995. The note's own conclusion: about **+0.6%** overall, and "the cz twin is not clearly better on the board" from the two geomeans 1.7146 vs 1.7132. Later files kept cz because the paired sign on the cz shapes was stable (also ×1.0139 on the o9g pair), not because 1.7132 beat 1.7146.

## Resume

A lab file that still compiles rejected configs is not the frozen score. o11a's lab printed 1.84757× for that reason. New optional kernels go through `_admit`. Failsafe on the current row is 290.
