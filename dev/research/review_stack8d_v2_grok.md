# stack8d v2 correctness review (grok)

Verdict: **CLEAN**

Reviewed read-only. No compile, no GPU, no other `review_stack8d_*.md`. md5 checked: `cand_stack8d.py` `1c73881733467fb67222300e3d266b92`, `make_stack8d.py` `56454abe02cf8c2ef8421a17e5bbd2f2`, base `cand_stack8b.py` `f26366b89f5a7f2e604d225025dbbff8`, board `cand_v2bw4.py` `7e60888d543edc5393147394516746db`. The unified diff of stack8b to stack8d is only the substitutions in `make_stack8d.py` (rw8 gate, O1 check metrics, `[path]` / `_np_o1_static` / `np_last_path`, extension name `rw8e_`).

## 1. rw8 only when O1 is on

Device flag, `cand_stack8d.py:10674`:

```c
const bool o1f = FUSE && MT == 1 && TOKR == 16 && o1sl != nullptr;
```

`FUSE`, `MT`, and `TOKR` are template arguments. Host launch, `cand_stack8d.py:11506`, is stricter: same template test, plus `g_o1f_sl != nullptr && g_rr_ids != nullptr && M <= 8`. The pointer is copied into the kernel argument `q4` / `o1sl` only inside that host `if` (`11542-11546`), then the globals are cleared. Device `o1f` is therefore true only when the host predicate was true. `Mx` on both sides is `o1f ? 8 + M : M`, so the TMA box and the device addressing agree.

Every device branch on that flag:

| Line | When `o1f` is true | When `o1f` is false |
|---|---|---|
| `10675` | x box is `8+M` rows | `Mx = M` |
| `10802-10876` | routing warps compute k1/k2 and write s1 | skipped |
| `10879-10927` | rw8 epilogue (bar 5, quarter atomics, route) | not entered |
| `10885` | k1/k2 logit mix | inner `else` at `10895` is the old plain sum; it sits inside `if (o1f)` and retests the same `const`, so it is dead |
| `10928-10931` | not entered | `bar.sync 2` then `np_rr_route_warp` |
| `11078-11080` | consumers `bar.arrive 5` and skip finalization | not entered |
| `11081-11132` | not entered | v2bw4 consumer finalization, then `bar.arrive 2` |
| `11310`, `11335` | pooler epilogue waits for k1/k2 and mixes the two x parts | ordinary pooler store |

Host arming, `15319-15369`: `_np_o1_use` (`15122-15128`) is the only caller of `sk2_set_o1` / `sk2_set_o1f`. It requires `_np_o1_static` (`15109-15119`: `NP_O1`, `T <= 8`, `o1_ok`, RR with `v2=False`, o-projection on `o8h_r88`) plus decode glue (`v2` false, `gate is None`, FP32 contiguous stream). `NP_GLUEV2` is false for every frozen T (`333`), and `NP_TUNE` is false (`320`), so the static predicate and `_np_o1_use` agree on scored calls. FA3 passes a gate and stays off. On success the fused launch is `bfp_fused_pooler_router(x2, ..., m=T, tokr=16)` (`15367`). `sk2_o1_take() != 2` raises (`15372`) after the take has already cleared the globals (`10498-10502`).

O1 off does not call `sk2_set_o1f`. `bfp__sk2_tokr` (`12646-12647`) is 8 for `m <= 8`, and `sk2f` dispatches `launch_sk2<1, 8, ...>` (`12704-12711`). On that instantiation `TOKR == 16` is false, so device `o1f` folds to false and the rw8 arm is dead. That is the verify-1 full kernel (T=8). T=9..16 uses `tokr=16` with a null `o1sl`, so `o1f` is a runtime false and the same else arm runs. Both sides of bar 2 use count `NC + NP_RRW*32`; bar 5 and bar 4 are not arrived and not waited. No divergent barrier: `o1f` is a kernel argument, uniform across the CTA and the grid.

The live O1-off sequence matches `cand_v2bw4.py:10596-10600` and `10732-10783`: `named_bar(1)`, `__stcg` of the quarter, release `atom.add` on `rcnt[rt]`, `(old & 3) == 3`, `fence.acq_rel.gpu`, quarter sum into `outr`, `named_bar`, acq_rel `atom.add` on `rcnt[32]` with `(old & 31) == 31`, `bar.arrive 2`, routing warps `bar.sync 2` then `np_rr_route_warp`. `np_redr` is hoisted to kernel scope at `10705` (v2bw4 declares the same `__shared__` inside the consumer block). With `FUSE` the size is `WSK * TOKS * 8` either way. `Mx` equals `M`, so the ldsm / escape bounds (`11054`, `10973`) match v2bw4's `M`. Verified by reading both files. HANDOFF's "MEMBAR 18 to 12" is claimed from preflight; this review did not compile, so the SASS count is not re-checked. The source predicate that would make ptxas delete the arm is verified.

`np_last_path` (`15402-15403`) records "O1 + rw8 epilogue" iff the host `o1` flag is true. That flag is what arms `sk2_set_o1f` and forces `tokr=16`. It is not consulted to pick the device path.

## 2. `_np_o1_check`

Called only from prepare (`14674`), and only if time remains. Not from `kernel_fn`.

Routing, `_np_o1_route_ok` `15131-15159` versus `reference.py:609-637`. Verified same predicates: id range, duplicate experts, mandatory local keep at 0.03 (the `KEEP_TOL[0]` value; the check only runs T≤8, and `KEEP_TOKENS` is 256), local-route slack `(0.08, 4)`, distinct-expert slack `(0.15, 2)` including the judge's `<` against `ref * (1 - slack) - abs`. The selected-score gap is 2e-3, tighter than `ROUTE_TOL` 5e-2. A miss turns `o1_ok` off. Biased scores are sigmoid plus `st["bias"]`, matching `route()` (`reference.py:419-424`).

Hidden, `15217`: `||new_h - ref_h|| / ||ref_h||` with a 2.0e-2 cut. Same quotient as `checks.py:20-22` `relative_l2`, without the `1e-12` clamp. The reference tensor is the v2bw4 path on the O1 ids and weights (`15200-15202`), not fp64 `ref_back`. That is the stack8b every-token comparison, kept on purpose. A zero denominator fails the comparison and turns O1 off.

Update, `15218-15219`: `carried = (a1 * a2 * stream.double()).float()`, `e2 = ||new_s2 - ref_s2|| / ||ref_s2 - carried||`, cut 2.5e-2. `a1` / `a2` are `residual_coefficients` (`reference.py:339-344`): gate/0.3, sigmoid, `sqrt(clamp(sigmoid(-w)*(1+beta), min=1e-3))`, in fp64 instead of fp32. `carried` matches `check_implementation` at `reference.py:651-653` (`alpha1 * alpha2 * stream`). The judge's compare is `||(s2 - carried) - (ref - carried)|| / ||ref - carried||`, which is this quotient. `ref_s2` is again the v2bw4 path, not fp64 `ref_back`. This replaces stack8b's `||s2||` denominator and the 0616 `a2*s1` denominator. Verified by reading.

Weights, `15220-15221`: max abs of kernel weights versus `sigmoid(h @ rw.T * 0.1767766952966369)` gathered at the chosen ids, divided by `sum + 1e-15`. `ROUTER_MULTIPLIER`, `ROUTE_EPS`, and `ROUTE_SCALE = 1` match `reference.py:51-53` and `ref_back` `462-463`. No bias in the weights, same as `ref_back`. `h` is the check's reconstruction (`15205-15207`): bf16-rounded `o` product, RMS eps 1e-8 then 1e-5, times `1 + pre_ffn_norm`, matching `POST_NORM_EPS` / `RMS_EPS` and `ref_front` `452-454`. `rw` is `st["pr"][4096:4352] + st["pr"][4352:4608]` (`15176`), the BF16 hi+lo pair built at `14550-14556` from `weights["router"]`, not the fp32 tensor itself. The original fp32 router is not kept on `st`. The arithmetic is the reference formula on that reconstruction. HANDOFF's "≤ 8.45e-05 versus fp64" is claimed from an emulation this review did not run. The cut is 2e-3. A wrong id still has to pass `_np_o1_route_ok` against the same scores.

State. `finally` at `15238-15241` sets `np_keep_route` false and pops `np_route_override` and `np_route_last` on every exit, including a metric miss (`15224-15228`) and an exception (`15234-15237`). Early returns before the `try` (`15168-15172`) never set those keys. `o1_ok` is the intentional result. `o1_last` is rewritten at the start of every later `_after_attention` (`15320`) and is not read elsewhere. `np_last_path` is the same. `np_rr_ok` is not written by this check. Each completed `_after_attention` calls `sk2_o1_take` / `sk2_rr_take`, which zero the C++ one-shot pointers (`10498-10508`), including the `take() != 2` raise (`15372` runs take before raising). Verified by reading.

## 3. Graph replay

`fused_cnt` (`12852-12859`) is 33 ints, allocated once, never zeroed again. Both the rw8 arm (`10902-10922`) and the consumer arm (`11094-11116`) do one release `atom.add` per CTA on `rcnt[rt]` and, only on the last quarter and only if `rr_ids != nullptr`, one acq_rel `atom.add` on `rcnt[32]`. `sk2f` always launches the `pooler` config (`12702`, R=32, N=4096), so the grid is 128 CTAs, `rt = cta >> 2` is 0..31, four quarters. Exactly four increments per tile counter and 32 on the done counter, on both arms. `(old & 3) == 3` and `(old & 31) == 31` stay aligned across replays with no host reset. A given graph is one shape: prepare freezes `o1_ok`, so capture and every replay take the same arm. T=32 is `mm_pick` `"bfp"`, not `"bfpf"` (`327`), so it does not touch these counters. `fused_part` is overwritten each launch before the release; the next replay is a later kernel in the same stream.

`sk2_set_o1f` / `sk2_set_rr` write process globals. `launch_sk2` copies them into kernel arguments and nulls them before returning (`11527-11552`). CUDA graph replay launches those arguments; it does not re-execute the host wrapper and does not re-read the globals. Nothing in the rw8 or O1 path spins on a host-cleared device flag. `np_o1k`, `np_rlast`, `np_rtop`, and `s_rlast` are `__shared__`, per launch. `np_last_path` is a host dict write, not device state.

No cross-replay race in the changed gate at T=1..16. O1 off, T≤8: `tokr=8`, `o1f` compile-time false, consumers and routing warps meet only on bar 2, same counts as v2bw4. O1 off, T=9..16: `o1sl` null, runtime false, same bar 2 pairing. O1 on, T≤8: `tokr=16`, `o1sl` set, consumers arrive bar 5 and bar 4, routing warps wait on those, nobody touches bar 2. The two arms are not mixed inside one launch.

## Not findings

- Inner plain-sum epilogue at `10895-10898` is the stack8b O1-off rw8 body. It cannot run: it is nested under `if (o1f)` and tests that same local again.
- Host `o1f` also requires `M <= 8` and `g_rr_ids`; device `o1f` does not. The launch passes a null `o1sl` when the host predicate is false, so the device cannot take rw8 alone.
- Weight scores use the hi+lo router, not a stored fp32 copy. Formula matches `ref_back`; the fp64 gap is HANDOFF's emulation, not re-measured here.
- If `_after_attention` raised after `sk2_set_rr` / `sk2_set_o1f` and before `launch_sk2` copied the pointers, those globals would outlive the tensors. The check's `finally` does not clear them. Every path that returns from `_after_attention` has already cleared them, and the new metric code runs only after both calls return. Not a replay hazard, and not hit by a metric miss.
- `[path]` (`14676-14679`) uses `_np_o1_static`, which ignores a non-contiguous stream. `_np_o1_use` still refuses that call, so the device stays on the consumer epilogue. The judge's stream is FP32 contiguous. The print is not control flow.
