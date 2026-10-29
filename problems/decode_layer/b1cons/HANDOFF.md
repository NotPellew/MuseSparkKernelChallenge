# B1 CLOSED

CLOSED. The job 0559 removed-ideal gap is not a usable K4 ceiling. Skipping `_boundary1` with wrong outputs changed the downstream work and saved 10–44 µs. `_boundary1` itself is ~4.6 µs. B1 is superseded by Lead 1 (O1 two-accumulator, no redundant reads), which goes to the Opus large-T thread. Do not rebuild the consumer-side prologue and do not requeue 0559.

FYI: decode v2bw4 is on the board at 2.1229× (rank 126 → 84). That promotion is not this lane.

`data["stream"]` is fp32 `[T, 8192]`. `reference.generate_input` builds it with `torch.randn` (default dtype). `_boundary1` loads it in fp32. `gate1` and `g_preffn` are bf16. At T=1 and T=8, `o` is `bfp`, so `P` is bf16 with S=1, and `pr` is `bfpf` (sk2f).

`v_rm.py` skips `_boundary1` only when `gate is None`, S=1, `P` is bf16, T<=8, and the pooler pick is `bfpf`. CUDA text is unchanged (17 `fence.proxy.async.shared::cta`, base md5 `408fee1e6601cb22bc88bd3b5d62887c`). Outputs are wrong.

Job `0559-nw-grok-b1rm-spans`, rc 0, 2026-10-29T06:16:45Z–06:21:03Z. Whole-graph median µs, n=20. Column `base−rm` is the measured gap. It is not a K4 cost.

| T | layer | base µs | rm µs | base−rm µs |
| --- | --- | ---: | ---: | ---: |
| 1 | sliding | 89.953 | 69.680 | 20.273 |
| 8 | sliding | 116.944 | 72.801 | 44.143 |
| 1 | full | 87.968 | 77.921 | 10.047 |
| 8 | full | 118.529 | 81.840 | 36.689 |

Base matches the historical scored layer (~90 / ~117 µs). A prior K4 removal that kept outputs (job 0508, D-RF-B1PX) saved 3.2–4.2 µs. The 0559 gap is several times that because the skipped kernel's outputs were wrong, so later kernels did different work. kernel_map times `_boundary1` itself at ~4.6 µs (4.6 / 4.4 µs under PDL).

Prepare differed as well, and that note is secondary. Base was a cold process and hit the prepare deadline: fused pooler/router worst rel 1.68e-03 at t=25.2s, moe check stopped at T=2, `moe_bad []`, prepare 240.0s, v18 skipped (deadline 150s). The rm process was warm: same fused rel 1.68e-03 at t=7.1s, moe check finished every build (disabled []), prepare 8.7s, v18 enabled `['o','qkv','un']`. `NP2_V18_T` is (65, 256), so v18 does not run at T=1 or T=8. Both `moe_bad` lists are empty. The verdict does not rest on that confound and does not ask for a shared-prepare remeasure.

The real post-wait prologue was not built. Lead 1 replaces this design: delete `_boundary1` by deferring both norms into the fused pooler+router, two-accumulator form, no last-CTA wait.
