# PR 4a H200 packet fix, round 2

2026-11-20T11:56:17Z (UTC)

## Changes

| File | Lines | Change |
|---|---|---|
| [h200/score.py](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/score.py:38) | 38–41 | The shared graph-count function returns ten for T1, two for T8 and one for every other case. The benchmark and scorer use this function for routing, timing and trace receipts. |
| [h200/PREREG.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/PREREG.md:46) | 46–51, 55–56 | Record two T8 calls over sixteen distinct experts and 100 graph replays per timing window. The four-times-L2 threshold still applies to every case. |
| [box/local_score_check.py](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/local_score_check.py:142) | 142–147 | Check the working-set threshold across the eight main-grid rows and require the T8 scorer receipt to report two calls per graph. |
| [PR_BODY_draft.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/PR_BODY_draft.md:30) | 30–36, 55–57 | Describe the scale-byte inputs, the layout inverse and the aggregate FP64 bound. Document the T8 expert rotation. |
| [h200/MD5SUMS](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/MD5SUMS) | 1, 6 | Regenerated two of six member digests. |
| [box/SEALED.md5](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/SEALED.md5) | 7, 19, 20, 25 | Regenerated four of 36 member digests. |
| [box/queue.txt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/queue.txt:1) | 1 | Rendered the queue template with the new box seal. |
| [box/local_checks.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/local_checks.log:1) | 1–215 | Regenerated the documented local check log and recorded the suite exit code. |

## Seals

| Manifest | Reviewed MD5 at `317a80537` | New MD5 |
|---|---|---|
| H200 | `7c9aae34177f52102dda11273d07294b` | `545b3846096a5018ebdcd0ff81af7736` |
| Box | `e1988918e738c3776d6800ba957a5ccf` | `440c494a941a07833909954754ad75f0` |

MEASURED by comparing the old and new manifests. The H200 member changes are `PREREG.md` and `score.py`. The box member changes are `h200/MD5SUMS`, `h200/PREREG.md`, `h200/score.py` and `box/local_score_check.py`. Both manifests passed `md5sum -c`, and the rendered queue row matched the template byte for byte.

Direct byte comparison against `317a80537` confirmed that `box/release.py`, `box/host_entry.sh`, `box/external_stop.sh`, `box/queue_guard.sh`, `box/config.sh`, `box/request.spec` and `box/seal_check.sh` are identical to the reviewed `e1988918` release. The capsule, wheels and all other sealed members match their old digests. SGLang HEAD and the WGS pin both resolve to `17b7bda39ca8b23a50b085ae87af537c7a48a03e`.

## Local verification

MEASURED on CPU. First, the new offline scorer check ran with the original H200 packet still matching its reviewed manifest. It exited **1** at the new working-set assertion with `AssertionError: ('8', 226492416)`. The same fixture with the fixed scorer exited **0**, including the T8 graph-count assertion. A CPU replay of the benchmark's deterministic routing expression confirmed that the old T8 row covers 8 distinct experts and 226,492,416 B (3.60 × 60 MiB). The fixed row covers 16 distinct experts and 452,984,832 B (7.20 × 60 MiB). T8 was the only failing main-grid row in the old packet. All eight pass in the fixed packet. [box/local_score_check.py](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/local_score_check.py:142) · [h200/bench.py](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/bench.py:68)

| Check | Exit |
|---|---|
| `bash -n` on box shell scripts, `request.spec`, `h200/run.sh` and `h200/pins.sh` | 0 each |
| `host_entry.sh <new seal> --check` on the source checkout | 0 |
| Capsule unpack, packet `run.sh --check` and source-archive byte comparison | 0 |
| `release.py --check <new seal>` and its `release_batch.sh --check` with the private queue copy | 0 |
| Release admission negative control in the private copy | 1 as expected, before HOLD removal |
| Synthetic host and guard cases | Valid 0/0. Setup failure, interruption and body timeout each 3/3. All duplicate host entries returned 3 as expected. |
| Synthetic scorer negative controls | All-flagged shape set, wrong profile path and short replay receipt each returned 1 as expected. |
| Complete `box/local_checks.py` and baseline `git diff --check` | 0 each |

[box/local_checks.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/local_checks.log:1)

The independent narrow diff check and H200 execution remain pending. The release check used a private queue copy.
