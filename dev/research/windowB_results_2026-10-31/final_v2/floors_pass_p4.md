# floors_b per-pass P4 (frozen p4_validity.verdict on the slice of smi.csv; window = step-log stamps of joblog_0735)

| pass | window | samples | busy | SM MHz | mem MHz | slowdown-bit samples | verdict |
|---|---|---|---|---|---|---|---|
| bw | 00:09:53, 00:09:55 | 13 | 0 | - | --- | 0 | INSUFFICIENT |
| graphfloor | 00:09:55, 00:09:59 | 40 | 17 | 1830-1830 | 3201.0-3201.0 | 0 | VALID |
| gemm | 00:09:59, end of log | 25 | 8 | 1440-1830 | --- | 3 | INSUFFICIENT |

Reading used by the final tables (KernelLab 31r ruling 2): graphfloor VALID -> `tt_noop` 0.476 us used; bw INSUFFICIENT -> `tt_stream` stays the job-0245 curve; gemm INSUFFICIENT (8 < 10 busy samples, frozen tool; KernelLab 31v wording); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples: see the table above), so it could not count even with more samples -> unused.

Sensitivity (descriptive): all stamps moved by +0.99 s (the stamps are truncated to the second): bw busy 6 INSUFFICIENT; graphfloor busy 15 VALID; gemm busy 4 INSUFFICIENT
