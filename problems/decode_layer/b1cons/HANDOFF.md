# B1 removed-ideal ceiling

`data["stream"]` is fp32 `[T, 8192]`. `reference.generate_input` builds it with `torch.randn` (default dtype). `_boundary1` loads it in fp32. `gate1` and `g_preffn` are bf16. At T=1 and T=8, `o` is `bfp`, so `P` is bf16 with S=1, and `pr` is `bfpf` (sk2f).

`v_rm.py` skips `_boundary1` only when `gate is None`, S=1, `P` is bf16, T<=8, and the pooler pick is `bfpf`. CUDA text is unchanged (17 `fence.proxy.async.shared::cta`, base md5 `408fee1e6601cb22bc88bd3b5d62887c`). Outputs are wrong.

Job `0559-nw-grok-b1rm-spans`, rc 0, 2026-10-29T06:16:45Z–06:21:03Z. Whole-graph median µs, n=20. Column `base−rm` is the measured gap, not a usable K4 ceiling.

| T | layer | base µs | rm µs | base−rm µs |
| --- | --- | ---: | ---: | ---: |
| 1 | sliding | 89.953 | 69.680 | 20.273 |
| 8 | sliding | 116.944 | 72.801 | 44.143 |
| 1 | full | 87.968 | 77.921 | 10.047 |
| 8 | full | 118.529 | 81.840 | 36.689 |

Base matches the historical scored layer (~90 / ~117 µs). A prior K4 removal (job 0508, D-RF-B1PX) saved 3.2–4.2 µs. This gap is several times that.

Prepare confound, from the job log. Base was a cold process and hit the prepare deadline: fused pooler/router worst rel 1.68e-03 at t=25.2s, moe check stopped at T=2, `moe_bad []`, prepare 240.0s, v18 skipped (deadline 150s). The rm process was warm: same fused rel 1.68e-03 at t=7.1s, moe check finished every build (disabled []), prepare 8.7s, v18 enabled `['o','qkv','un']`. `NP2_V18_T` is (65, 256), so v18 does not run at T=1 or T=8. Both `moe_bad` lists are empty, so the frozen picks (bfpf pooler, agent moe) should match. The extra microseconds are not explained by those flags. No per-kernel trace was taken.

The real post-wait prologue was not built and was not queued. Do not treat 10–44 µs as the ideal K4 cost. A fair remeasure needs one prepare shared by both arms (or both arms after a warm cache) and still only T=1 and T=8, sliding and full.
