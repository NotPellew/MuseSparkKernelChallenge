# Lane: decode o11a (board row)

Status: finished and submitted. This is the live `muse_decode_layer` row.

- Model: Grok 4.7, 2026-10-27 14:20–19:54 UTC. Folder `problems/decode_layer/o14/`.
- Thread: [Grok 4.7: decode port o11a (r19 MoE + r11 WV9)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Agrok47-decode-port-o11a-2026-10-27-r1) (completed). The same thread later integrated o12.
- File: `cand_o11a_cz_frozen.py` md5 `464c8be1375ed23ce2ec7e7c95d58aae`. Plain twin `b12880964d982cf806fdb9e8faf1ed5a`.
- Lab (the A/B, not the score): `c22652a75c024a24`, lab file **1.84757×**, prepare 210.1 s.
- Exact check `9112c3e65e874d36` **1.83292× [1.805, 1.860]**, 13/13, prepare cz **213.8 s** (`problems/decode_layer/NOTES.md:41`).
- Scored `3ae6567800da43a0` **1.825× [1.798, 1.853]** (`NOTES.md:619`). Live leaderboard 2026-10-27 22:05 UTC: **1.8253×**, rank **174 / 813** (the KB's 21:20 reading was 172 / 812; same job). `[audit 10-27]`
- Reviews: Kimi CLEAN and DeepSeek CLEAN (`NOTES.md:609`, `:617`).

`problems/decode_layer/NOTES.md:95` still says "Not submitted". That line was written at 15:26 UTC, before the 17:06 submit. The leaderboard job is the row.

`h200/BOARD.json` still pins o10k / `50a62b8b`. That is stale.

## Goal

Port two routes into o10k and nothing else: MoE r19 mkw at bucket 256, and attention r11_b WV9 consumer cuts only where the paired bar clears.

## Adopt rule and result

Bar was cand/base ≤ 0.97 (`NOTES.md:28`). Verbatim table (`NOTES.md:30-37`):

> mkw256 sliding 0.8839 (470.7 → 416.3 µs), full 0.9321 (667.4 → 620.5) — adopt, both layers
> mkw128 1.0633 / 1.0417 — reject
> wv9t128f 15136 — 0.9717 (409.8 → 399.0) — reject, missed 0.97
> wv9t256f 15136 — 0.9498 (614.4 → 580.4) — adopt
> wv9t8f 14848 — 0.9904 — reject
> wv9t256s 14848 — 0.9986 — reject

Regenerate (`NOTES.md:10`):

`python3 problems/decode_layer/o14/make_o11a.py problems/decode_layer/cand_o10k_cz_frozen.py problems/decode_layer/cand_o11a_cz_frozen.py --freeze --adopt mkw256,wv9t256f`

## Explicit non-changes

D8 was not generated. `fz` was not flipped. Deadline stays 250, failsafe 290 (`NOTES.md:6`). The review's reason for skipping D8 (`NOTES.md:18`): "the review's +1.1% is about 0.99 per shape, which cannot clear 0.97, and a cz rebuild on top of mkw plus the extra WV9 instantiations would crowd the 300 s cap."

Absolute µs vs the o10k profile, the two shapes that moved (`NOTES.md:57-58`): T256 sliding 453.87 → 423.53 (−30.3), T256 full 646.49 → 585.72 (−60.8).

## Sanitizers

- H200 0082 memcheck of mkw|wv9: PASS. rdy 0. Two host-side Triton `cuFuncSetAttribute` errors (`NOTES.md:107`).
- H200 0080 and 0081 racecheck: died in the tool with `Internal Sanitizer Error` and a sticky illegal address at `empty_cache`. No device kernel on the stack. **UNRESOLVED** (`NOTES.md:105`).
- Lean-fallback memcheck 0062: no device errors. The earlier illegal address was the racecheck tool (`NOTES.md:109`, `NOTES.md:604`).

## Resume

Do not add the rejected routes. Do not raise the failsafe. Do not hand-edit the WV9 CUDA string. The next performance question is o12b's paired A/B, not another o11a check.
