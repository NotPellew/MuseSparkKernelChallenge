# Running r13 on the H200

The probe only means something on the judge GPU (sm_90a). Locally it compiles and runs on sm_120a, but 50 MB
exceeds the 5070 Ti's 48 MB L2 and its peak is ~0.9 TB/s, so every variant ties at ~0.85 TB/s there.

## Before queueing

The new directory has to be on the VM (the full-repo `up` does this too):

```bash
bash h200/remote_dev.sh sync okc-h200 dev/r13_tma_probe
```

`dev/r12/cand_r12_a.py` and `reference.py` must exist on the VM as well (they do after any normal `up`).

## The command

```bash
bash h200/remote_dev.sh queue okc-h200 --timeout 20m --label bf16-tma -- python3 dev/r13_tma_probe/probe.py
```

Job id comes back as `NNNN-bf16-tma`; then:

```bash
bash h200/remote_dev.sh wait okc-h200 NNNN-bf16-tma --timeout 20m
bash h200/remote_dev.sh log  okc-h200 NNNN-bf16-tma --tail 0
```

It takes the exclusive GPU lane (timing work) and runs single-GPU, so nothing else times concurrently.

## Expected runtime

**~3-5 min** wall clock inside `okc_dev`:

| step | time |
|---|---|
| CUDA extension build (`load_inline`, sm_90a, cached by source hash in `TORCH_EXTENSIONS_DIR` on `/okc_cache`) | 30-60 s cold, ~0 s if the tag is already there |
| `cand._lzk_build()` (r12's lzk JIT, cold) | 30-90 s |
| 512 MB calibration + empty-graph baseline | ~2 s |
| 8 cases: encode 67/38 MB of weights, 2 correctness runs of the board row, 12 graph captures, 12 x 56 replays | ~20-40 s |
| **total** | **~3-5 min** |

The `--timeout 20m` is slack for a cold cache and a busy queue.

## What to read

1. `[cal]` first: 512 MB `Lc/Li/T36c/T64c`. r21b measured ~4.4 TB/s here. If this node cannot reach that, the
   per-case numbers are node-limited and the comparison is not trustworthy — rerun before drawing conclusions.
2. `[probe] empty graph` should be ~4 us, the same overhead the judge subtracts; every row already has it removed
   (`net=`).
3. Per case: `a` prints `ref=PASS ... pack=bit-exact`. If `a` says FAIL, the numbers are meaningless (the packed
   bytes would not be the bytes the board kernel reads).
4. `T*` vs `L*` vs `a` mid-table: the TB/s columns are on packed bytes, `% of 4.8` against the H200 floor.
5. The `[bf16tma]` tail is the deliverable: `b` best LDG, `c` best TMA feed, `d` best TMA+decode, each `us(us/a)`,
   plus `keep = c/d`.

## Interpreting the tail

* `c/a < 1` — a TMA bulk feed of the packed planes is faster than the lzk kernel for that shape: the gap is on the
  feed side, and a TMA-fed lzk2 is worth building.
* `c/a ~= 1` — TMA does not buy feed bandwidth here; the remaining gap is not a load-instruction problem.
* `b/c` — LDG best-effort vs TMA best-effort on identical bytes and identical timing. This is the clean statement
  of whether r21b's MoE result (TMA 3.7-4.05 vs LDG 3.17-3.55 TB/s) transfers to 12-bit planes.
* `keep = c/d`: ~1.0 means the decode rides free behind the feed (memory-bound, spare ALU) — a TMA ring with an
  in-CTA decoder is viable. Well below 1.0 means the consumer becomes the limit at 1 CTA/SM.
* `d/a < 1` with `keep ~= 1` is the case for a TMA-fed decode-only skeleton; add the MMA afterwards and you have a
  candidate kernel.

## After the run

```bash
bash h200/remote_dev.sh fetch okc-h200 dev/r13_tma_probe/logs
```

(the job log also lands in `~/okc_dev/jobs/NNNN-bf16-tma/log` on the VM).
