# Review of candidate D (Opus 5.5)

**Verdict: CLEAR** for a judge check, and for a scored run once the stage gates below are met. No blocking findings.

- Bytes: `D/patch.diff`, md5 `10c0c08371b7ccd1962d38ffc9cd221b`, 237,327 B, base 297e54fd.
- Reviewer: Opus 5.5 (Anthropic). The builder is Astra (OpenAI), so this is a different vendor.
- Time: 2026-11-19T00:19Z.
- Scope: the six files D adds on top of B. The 20 files D shares with B are byte-identical to B's, and B was already reviewed (`B/REVIEW_*.md`).

## What I checked myself (MEASURED)

- **Layout.** B's 217,693 bytes are an exact prefix of D (`cmp -n`). D's per-file diffs for B's 20 files are identical to B's. D adds exactly six files: `utils/common.py`, `shm_broadcast.py`, `parallel_state.py`, `request_receiver.py`, `dflash_info_v2.py` and `dflash_utils.py`.
- **Stock source.** I copied the stock source out of the judge image (`lmsysorg/sglang@sha256:f832b5c3…`, `/sgl-workspace/sglang`). Its git blob hashes match all six `index` lines in D. I applied D's hunks with `git apply --whitespace=error-all`, and the resulting md5s match `D/evidence/stage_pins.json`, 6/6.
- **Patch checker.** `serving/tools/check_patch.py` on D: `result CLEAN`, exit 0. The longest added line is 367 of 400 allowed.
- **Sampling exactness.** I wrote my own A/B harness, `/tmp/v2iD_review/mytest/probs_ab.py`, on CPU in `.venv-judge`. It compares stock and D `build_speculative_verify_target_probs` with `torch.equal`. **864/864 cases matched bit for bit.** The cases covered:
  - bs 1/3/8, width 1/8, vocab 7/64/257, FP32 and BF16;
  - uniform k, mixed k, no host hint, k ≥ vocab, k = vocab, and a hint that disagrees with the uniform value;
  - top-p on and off, sparse and dense.
- **Composition.** I applied E's full patch and then D's six file diffs to the stock tree: both exit 0. The six files come out byte-identical to the full D tree.
- **Triton variants.** On the local RTX via `dev/gpurun`, with Triton 3.8, I ran stock's `assign_req_to_token_pool` for bs 1..32:
  - stock-style separate length tensors compile 6 kernel variants;
  - D's `[2, bs]` views compile 10;
  - with a fresh cache, each extra variant takes about 31 ms to compile the first time it is used (see note 1).

## Answers

**1. Exactness: identical to B.** Impact tags: stage verdict, score.
- **Scheduler poll.** Only the transport of the 64-bit length changes. The payload is still pickled the same way and still goes over Gloo. Request content and order are unchanged, including `local_reqs` aborts on the source rank (`request_receiver.py:204-226`). Arrival timing can shift which loop iteration picks up a request; any host speedup does that, and it is not a policy change.
- **KV preparation** (`dflash_info_v2.py:108-145`). It feeds the same lengths into the same allocator call. Skipping on zero growth is a proven no-op:
  - `nxt = max(cur, …)`, so a sum of 0 means every row has `nxt == cur`;
  - stock `alloc_for_spec_decode` with `num_needed_tokens == 0` issues no GPU work, and its `kv_allocated_len = max(alloc, nxt)` leaves the value unchanged;
  - the removed GPU length buffers have no reader anywhere in the tree (grepped).
- **Fresh buffers.** Stock creates a new `DFlashDraftInputV2` each step (`make_draft_input_v2`, `dflash_worker_v2.py:2326/2334`). B's per-object buffers are therefore not reused in normal serving, and D's fresh tensors hold the same values.
- **Sampling** (`dflash_utils.py:1052-1080`):
  - the temperature broadcast does the same per-element division;
  - the mask is skipped only where stock skipped it too, or never read it;
  - the dense path rebuilds its own `repeat_interleave`;
  - no RNG-consuming op was added or removed, so the coins and the Philox offset are unchanged.

**2. Multi-rank safety: no hang, missed request or divergence in the judge topology.** Impact tag: stage verdict.
- **Writer and reader agree.** The ring's writer is group rank 0, which is `tp_group.ranks[0]`, and `broadcast_pyobj` uses the same `src`. Every input to eligibility is the same on all ranks: arch, the writer's broadcast `handle.remote_subscribe_port`, the backend string, and a server argument. All ranks therefore pick the same transport.
- **Gloo order is preserved.** Gloo collectives on `cpu_group` stay in identical program order on every rank; only the size broadcast leaves Gloo.
- **No other ring users at runtime.** `mq_broadcaster` is otherwise used only by `broadcast_object` at init (engram, moriep), and `broadcast_tensor_dict` has no caller. No second thread touches the ring, so it stays FIFO-consistent.
- **Bounded run-ahead.** The writer can run ahead by at most the 6 ring slots. On the judge config it is re-synced every loop by the HiCache Gloo MIN.
- **Bursts.** Bursts and large payloads ride Gloo. The size slot holds 8 of its 4 MiB.
- **Timeouts.** A timeout is raised before `yield` (`shm_broadcast.py:375/436`), so no slot state is half-written. The rank then crashes, as on a stock Gloo timeout. The timeout value is the group's own 7,200 s.
- **Topologies that fall back to stock Gloo:** elastic EP, which can re-create the ring; mooncake; multi-node TP; non-x86 hosts; and DP attention, whose branch is untouched.

**3. Portability and PR quality: general, nothing keyed to this workload.**
- The poll fast path applies to any model, any non-DP TP > 1 setup and any speculation mode on a single-node x86 host, with a safe fallback everywhere else.
- The DFLASH changes reach DFLASH, DSpark, UNO and the sampling-mask capture. All are exact (see 1). EAGLE and non-speculative paths are untouched.
- No rule conflict:
  - the edits are under `python/sglang/` only;
  - they are lossless: the skipped work is provably empty, and no precision changes;
  - the drafter is unchanged.

  PR-quality notes are in the list below.

**4. Async GPU code / soak trigger: none.** Impact tag: rules compliance (team soak rule).
- D adds no kernel, cp.async, mbarrier or split-K.
- Two non-blocking H2D copies become one. Copies and stream waits are dropped only when there is no GPU work at all.
- Everything remaining keeps single-stream order. The plan stream is off by default, and when it is on, its waits are kept whenever work is issued.
- None of this is inside a captured graph: `prepare_for_decode` is eager scheduler code, and the probability helper runs eagerly under `borrow_graph_pool`, with fewer allocations than stock.
- The 2,000-replay soak is not triggered.

**5. Composition with E: clean.**
- **Files are disjoint.** E differs from B only in `models/muse_spark.py` and `environ.py`. D's six files are not in E.
- **Textual composition** was verified above.
- **No shared state at runtime:**
  - E's one startup vote is `tp_group.all_gather_object`, a Gloo collective at model init that does not touch the ring;
  - E's prefill collectives run on device groups;
  - E's DFLASH tap packing is a different code path from D's KV prep and sampling.
- A D+E file would be a new md5 and needs its own stage 1 and reviews.

## Blocking findings

None.

## Non-blocking notes

1. **Extra Triton JIT variants** (`dflash_info_v2.py:108/124`). Impact tag: score, negligible.
   - Row 1 of the `[2, bs]` tensor is 16-byte aligned only when `bs % 4 == 0`. Triton specializes on pointer alignment, so `assign_req_to_token_pool` compiles 10 variants instead of stock's 6 for bs 1..32.
   - MEASURED cost: about 31 ms per cold compile. That is about 4 × 30 ms once per process, far below D's per-step saving.
   - Fix if wanted: pad the row stride to a multiple of 4 and slice `[:, :bs]`.
2. **`--sleep-on-idle` regression** (`request_receiver.py:211`, `shm_broadcast.py:421-441`). PR quality only; the judge does not set this flag.
   - In stock, only rank 0 sleeps in its zmq poll, and readers block in the Gloo size broadcast without using CPU.
   - With D, the 7 readers spin in `acquire_read`, using `sched_yield` and the GIL, for the whole sleep. That defeats the flag's documented purpose ("each GPU would otherwise pin one thread at 100% CPU").
   - Upstream fix: gate the fast path off when `sleep_on_idle` is set, or back off or sleep inside `acquire_read`.
3. **Slower detection of a dead rank.** PR quality / robustness.
   - If a reader is SIGKILLed while the server is idle, the writer notices only after 6 slots, and then waits the full 7,200 s.
   - Stock Gloo errors on the next poll. On the judge config the per-loop HiCache Gloo MIN still fails fast, so the effect there is small.
   - D's report acknowledges this.
4. **Unrelated change in `utils/common.py:2707-2711`.** The `force_cpu_device` operand reorder is behaviour-equivalent; maintainers would likely ask to drop it.
5. **Naming.** `parallel_state.py:320` stores seconds in `gloo_timeout`, while the constructor parameter of the same name is a `timedelta`. A name like `gloo_timeout_s` would be clearer.
6. **No upstream unit test.** An upstream PR would need one under `test/srt`; D's probes live only in the team's `tests/` directory.
7. **The expected gain is inside judge noise.** The gain is CLAIMED at +0.08 to +0.31 % on the score, with MEASURED local savings of 122 µs per poll and 94 µs per prep at c32. A c16 check cannot separate that from noise. Reader-rank GIL or CPU contention on the 8-GPU host is unmeasured, and the check is the only arbiter.

## Precondition (process, not a code finding)

`D/STAGES.log` records stage 1 PASS only. Stages 2 and 3 are unrun, with no waiver recorded for this md5. Under AGENTS.md "Serving patches", a stage 4 check needs either a pass or Yannic's named waiver for 10c0c083 for stages 2 and 3, plus his GO; the precedent is B's and E's waivers. A scored run also needs a second review from a different vendor and Yannic's separate OK.

**Verdict: CLEAR — md5 10c0c08371b7ccd1962d38ffc9cd221b**
