# Harness review: PR 4a box seal e1988918 (Opus 5.5, fix round 1)

**Verdict: BLOCKED.** One blocking item under (a). Nothing blocks under (b), (c) or (d).

| # | Rule | File:line | Item |
|---|---|---|---|
| B1 | (a) false verdict | `serving/upstream_20261120/PR4a/h200/bench.py:184-186` (sized by `h200/score.py:38-39`, `h200/bench.py:68-85`) | T8 cannot meet the new `distinct_experts · EXPERT_BYTES ≥ 4 · L2` assertion on this box, so the run ends INVALID with near certainty and loses all timing. See §1. |

- Reviewer: Opus 5.5 (Anthropic), a different vendor from the builder (GPT). Written 2026-11-20T11:35Z (UTC). This is a
  read-only review. I ran no VM, ssh, okc or git-write command. The only scripts I ran were the documented check modes
  and the offline fixtures listed in §0. My output files are this one and `../REVIEW_opus_r2.md`.
- Rule applied: the owner's review gates of 2026-11-13. A finding blocks only for (a) a false verdict or wrong
  evidence, (b) the 120 GPU-minute cap or a failure to stop, (c) a VM left running, or (d) a secret.

## 0. Identity and checks (MEASURED this session)

| Item | Expected | Observed |
|---|---|---|
| `md5sum box/SEALED.md5` | e1988918e738c3776d6800ba957a5ccf | e1988918e738c3776d6800ba957a5ccf (working tree and commit 317a80537 agree) |
| `md5sum -c --quiet SEALED.md5` from the repo root, 36 members | all OK | all OK |
| `md5sum h200/MD5SUMS` / `md5sum -c` | 7c9aae34177f52102dda11273d07294b / 6 OK | 7c9aae34… / PREREG, bench, parity, pins, run, score OK. Also listed in SEALED.md5 with this md5. |
| Old seal | 36972632d193bc36cc1f4864e2670ac6 | `SEALED.md5` at 48735b959 hashes to 36972632… |
| Diff of old vs new manifest | — | **Unchanged:** `external_stop.sh`, `host_entry.sh`, `queue_guard.sh`, `release.py`, `requirements.txt`, `seal_check.sh`, `unpack.sh`, `stage/shallow`, all 9 wheels, G `patch.diff`, `p4_validity.py`. **Changed:** README, `config.sh` (r1 paths only), `container.sh` (P4 post-check removed), `local_checks.py`, new `local_score_check.py`, `make_seal.sh` (+1 member), `queue.template`/`queue.txt` (group `pr4a-moe-compare-r1`, +1 member), `request.spec` (r1 names), `stage.sh` (`--reuse-wheels`), `stage/sglang.pack`, and the 6 packet files. |
| `queue.txt` = `queue.template` with `@SEAL@` → e1988918… | equal | equal (script compare). The row is **not yet** in `h200/next_window/queue.txt` (0 occurrences), so I did not run `release.py --check`: it requires the appended row, and I may not edit the queue. |
| `host_entry.sh e1988918… --check` | rc 0 | rc 0: main f5cc4856, WGS 17b7bda3 tree cf039156, Humming 2d21e583, G e1b9dd25, Humming delta fe34d327, P4 d6ec8217 |
| Capsule: `unpack.sh stage /tmp/…` then `run.sh --check` against the unpacked capsule | rc 0 | rc 0. `git archive 17b7bda3 python test/…/ops/moe test/…/benchmark/moe` gives sha256 6747642864… from both the capsule and the live worktree. |
| `local_score_check.py` rerun | rc 0 | rc 0, the same 5 result lines as `local_checks.log:2-6` |
| Fresh paths | absent | `h200/results/pr4a_20261120_r1_*` absent, `HOLD_START` present, `WANT_BOX` absent |
| Box L2 size | — | **62,914,560 B (60 MiB)**, from `cuDeviceGetAttribute(38)`, in 384 earlier H200 worker records (e.g. `h200/results/i4_control_path_v3_20261101T0720Z_jobs/bf16-i4-graph-v3_packet/07-clean-2-B/worker.json`, produced by `dev/research/problem_owners_2026-10-31/bf16/i4_graph_timing_v1/worker.py:222-224`) |

## 1. Gate by gate

### (a) False verdict or wrong evidence: BLOCKED by B1

**B1, the T8 working-set guard.**
- **The assertion.** `bench.py:184-186` asserts
  `distinct_experts * EXPERT_BYTES >= 4 * torch.cuda.get_device_properties().L2_cache_size`. `EXPERT_BYTES` is
  28,311,552 B (`score.py:20`).
- **T8 falls short.** T8 uses one call per graph (`score.py:38-39`) with one local route per token, which gives 8
  distinct experts. 8 × 28,311,552 = 226,492,416 B < 4 × 62,914,560 = 251,658,240 B (3.6 × L2).
- **What happens.** `batches_for` runs in every mode. The first warm arm (`warm-wgs`, `run.sh:132-134`) raises at case
  "8". `run.sh` stops under `set -Eeuo pipefail`. `finished-utc.txt` is never written, so the host returns 3 and the
  guard prints INVALID.
- **What is lost.** The tests and G parity still finish and are checkpointed. All warm, timing and profile evidence is
  lost, and so is the start. The verdict is false: it reports INVALID for a harness sizing error, not a defect.
- **Fix.** Set `calls_per_graph("8")` to 2. Offsets 0 and 1 give 16 distinct experts: 453 MB, 7.2 × L2.
  `validate_warm` (`score.py:94-97`), the replay count (`bench.py:293`) and the Nsight launch counts (`score.py:407`)
  already follow `calls_per_graph`. Update `PREREG.md:45-47` to match.
- **Re-seal and re-check.** The fix needs a new packet seal and a new box seal, then this harness check again. It
  should be a short diff.

**Everything else under (a) holds.**
- **Per-shape clock verdict (T3 request 1): implemented.**
  - P4 samples are attributed to each case's UTC windows plus a 100 ms tail (`score.py:207-236`).
  - A slowdown bit, a changing SM or memory clock, or too few clean busy samples marks only that case
    FLAGGED/INSUFFICIENT (`:237-262`). `finish_results` turns it into EXCLUDED_CLOCKS. An A/A miss gives EXCLUDED_AA,
    and the other rows keep their WGS_FASTER/SLOWER/UNRESOLVED verdicts (`:273-297`).
  - The run fails only on `good == 0` (`:299`), on the tests (`run.sh:115-125`), on parity (`run.sh:128`,
    `score.py:476-493`), on the warm/input gates, or on the path counts. The path counts are still required on every
    row, excluded rows included (`score.py:415-424`).
  - No whole-phase P4 gate is left: `run.sh` no longer calls the P4 CLI, and the `container.sh` post-check is gone.
  - Profile undersampling only reports; only an observed flag excludes (`score.py:257-261, 278`), as PREREG:64-67 says.
  - `local_score_check.py` shows this behaviour: one flag plus one A/A miss leave 7 clean rows; a profile thermal
    sample excludes only its own shape; all-flagged, a wrong path and a short replay receipt all fail.
- **Clock-window overlap guard.** In time mode, consecutive windows are at least 0.15 s sleep + capture + 0.25 s warm
  apart. In profile mode, at least 0.15 s. Both exceed the 0.1 s tail, so `score.py:264-268` will not trip. `TZ=UTC`
  (`run.sh:73`) keeps the `nvidia-smi` timestamps in the same zone as `time.time_ns()`.
- **Finished phases on timeout (T3 request 2): implemented.**
  - `phases.tsv` (`run.sh:65-67`), per-case atomic arm records (`bench.py:232-235, 311`) and `timing-clean.json` are
    all written before Nsight (`run.sh:152`). All are top-level files.
  - The host copies them every 10 s and once more after `docker rm` (`host_entry.sh:41-59, 85-91`).
  - The new body-timeout fixture asserts that `tests.log`, `phases.tsv`, `timing-clean.json`, a time record and a
    partial profile log survive with rc 3 (`local_checks.py` body_timeout case; `local_checks.log:213`, "host=3, guard=3").
- **VALID still needs the whole chain:** host rc 0, `finished-utc.txt`, `timing.json` and `profile_phase_us.json`
  (`queue_guard.sh:31-33`). These are unchanged.
- **Parity soak:** per-replay accumulation with exact replay-count receipts (`parity.py:72-85`, `score.py:476-493`).

### (b) Cost cap and stop paths: no blocker
- **The envelope is unchanged.** `config.sh` keeps cap 7200, `setup_end` 1080, `work_end` 6720 and `fuse_end` 6960.
  `release.py`, `host_entry.sh`, `external_stop.sh` and `queue_guard.sh` are byte-identical to the old seal, and the
  `container.sh` timeouts are unchanged (`container.sh:37-54`). The body is capped at 93.7 min, and the fuse fires
  by T0 + 116 min.
- **The new work fits.** The extra clock windows (≥ 1.1 s per case per process, 9 cases × 16 processes) and the added
  case fit the builder's CLAIMED estimate of 46-74 min. I estimate the same. An overrun ends INVALID at the clip,
  within the cap.
- **B1 shortens the run.** It makes the run stop early, after the tests, parity and part of `warm-wgs`, so it uses
  less GPU time, not more.

### (c) VM left running: no blocker
The stop paths (watcher, release-error stop, `release_batch.sh` stops, independent fuse) are unchanged from seal
36972632, which I cleared earlier.

### (d) Secrets: no blocker
- `stage.sh --reuse-wheels` copies a local wheel directory. The 9 wheel md5s are identical to the old seal.
- The container still runs `--network none`, with no `-e` variables and a read-only repo mount
  (`host_entry.sh:93-102`).
- The leftover `.stage.r0/` (83 MB, git-ignored, the old capsule) is not in the queue row's path list.
  `remote_dev.sh sync` with paths copies only the listed paths (`h200/remote_dev.sh:1135-1141`).

## 2. Non-blocking notes
1. Run `release.py --release` detached (carried over from the round-0 review). Append the queue row first, then run
   `release.py --check` yourself; I could not run it without the row.
2. This is the first GPU execution of the new tests: the low-amplitude down-scale case, the 96-route split, and the
   parallel builds of three variants. The same holds for the per-replay parity accumulator, Humming on the full
   0x08..0x7E byte range with unequal gate/up columns (Humming takes column 0: delta
   `muse_spark_humming_moe.py:121-125`), and the ×10 Nsight counts at T1. Every mismatch fails closed.
3. Expect T8192/T16384 to be the shapes most often excluded for P4 power flags at the unlocked 1830 MHz. That is now a
   per-shape exclusion, not a run failure.
4. `container.sh` no longer writes `p4-{clean,profile}.json` after a failure. The raw `p4-*.csv` files are still
   checkpointed, and `p4-clean-by-shape.json` exists once `score.py --clean` has run. That is enough for the report.
5. Delete `.stage.r0/` with the owner's OK. It is harmless.
6. Carried over: the fuse path has never fired in production. A spot power-off can still prevent the final
   checkpoint, which the README says.

## 3. Prediction (CLAIMED, judgement)
- **As sealed (e1988918): INVALID, about 75-80 %.** B1 is deterministic if the box still reports a 60 MiB L2. Lost
  (provider power-off before the warm phase, as in both C batches): about 20 %. VALID: under 5 %, only if this VM
  reports an L2 below 56.6 MB.
- **With B1 fixed and re-sealed: VALID about 55-65 %, lost about 20 %, INVALID about 15-25 %.** The per-shape clock rule
  removes the old main INVALID risk, a P4 bit on the prefill shapes. The rest of the INVALID risk is a first-run
  failure in the new tests, parity, Humming or the Nsight counts, or an A/A miss on every shape.

VERDICT: BLOCKED (B1, rule a)
