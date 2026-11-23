# decode15660v2 BASE invalid and partial packet (2026-11-02)

## Tried / measured

The exact v2 release ran once as queue `0880-decode15660v2`. Its new runtime binding worked: actual Python 3.12 realpath/hash, CUDA_HOME realpath `/usr/local/cuda-13.0`, nvcc realpath `/usr/local/cuda-13.0/bin/nvcc`, unchanged binary SHA around `--version`, and a single CUDA 13.0/V13.0.88 banner were joined to the fresh context and pinned image/CID. Optional `version.json` was absent; no file was created. Thus the v1 metadata blocker was genuinely cleared before queue submission.

The scientific packet nevertheless became INVALID independently. BASE spent 371.463 s in prepare, hit the MoE/prepare deadline, skipped v18, left v18 incomplete, and reported O1 OFF / RR OFF without the required stack10 path line. B1, AA, B2, B3 and B4 passed warm qualification, but the sealed driver requires BASE PASS before every block. All arms therefore have zero raw blocks, no aggregate/CI/AA band, and no speed reading. This is not a measured loss or a NOISE result.

The five non-baseline profile summaries are PASS; BASE is `SKIPPED_INVALID_OR_FAIL`. P4 has 761 flat 1830/3201 samples but no clean timing sample and is INVALID. These process outcomes cannot substitute for clean blocks.

## Transport limitation

HOST fetch and stock seven completed. Packet fetch timed out; the same existing recursive recovery was attempted once without scientific resubmission or VM start and failed rc 255 because SSH to the stopped host timed out. The local packet has 2,335 files / 2,236,254,074 bytes but no warm JSON receipts and no `.nsys-rep` files. Complete backend counts and remote hash/profile joins remain UNKNOWN, not fabricated from summaries.

Evidence: `h200/results/decode15660_host_v2_attempt2_prestart_host/EVIDENCE_SUMMARY.json`, `.../FINAL_SCIENCE_ANALYSIS.json`, `.../TIMING_REPORT.json`, and `h200/results/decode15660_host_v2_attempt2/decode15660v2_packet/analysis.json`.

## Do not retry

Do not treat v2 toolkit PASS or other-arm warm/profile PASS as a valid goal result. Do not count zero blocks as NOISE, infer speed from prepare, or claim complete nsys evidence. No second VM start, renamed draw, cap rescue, scientific retry, OKC, Git, scored or serving action occurred.

## REVISIT

Any further collection from the preserved remote disk needs separate ROOT direction; this operational window is closed and cannot restart. Any new scientific attempt needs a newly reviewed release/window and must address the original BASE prepare deadline and RR/O1/path qualifications without weakening them.

API is STOPPED/HOLD, fuse inactive, owner inactive, both locks released; one normal start and zero retries.
