# r13 hybrid handoff

Updated 2026-10-27 21:50 UTC. Stop by 12:00 UTC 2026-10-28.

## Milestone

Done for this lane. Not submitted. Board row is still `dev/r12/cand_r12_a.py` at 1.3763×.

Frozen file `dev/r13_hybrid/cand_r13_hybrid_frozen.py`, md5 `ff4ddc0f19ab57cd4e536f549a01ca25`, sha256 `bdeaa73951442ac6a8f69d8ff6821bb740664e5b6d8163b59131d1f5f24f438d`.

- Lab `6862af53d06441cf` (sfo3b): **1.5153×**, 3188.05 µs, 9/9, prepare 176 s, adopt 27/30.
- Exact `3e6185f471614511` (sfo3): **1.5286×**, 3160.29 µs, 9/9, CI [1.506, 1.552], prepare 176 s (ours 104, v18 66). Frozen re-stress kept all 27.

Rejected, still r12: pooler 128 (0.9848), pooler 256 (0.9900), unpooler 128 (1.0038).

Checks used this lane: 2. No third check. No `okc submit`.

## Files

- `gen_hybrid.py` — generator. `python3 dev/r13_hybrid/gen_hybrid.py --mode lab`.
- `cand_r13_hybrid_lab.py` — 8527 lines, 638342 bytes, md5 `2ec223d26646668b62ffded11375c62b`, sha256 `2e5742c71f7eb25d01b7a78b86a0227ece58e0109b86d88cc9a8009ff67e0043`.
- `check_maxnreg.py` — CPU probe. Already run. Verdict `kept` on nvcc 13.4 (USETMAXREG 192 and 64 both present).
- `fastmath_probe.py`, `stress_local.py`, `gate_local.sh` — local gate pieces. Running now.
- `NOTES.md` — review guide, published gap table, toolchain results, check log.
- `H200_REQUESTS.md` — do not block on these.

v18 clone (outside the repo, untrusted except as data): `/home/yannic/okc_ext/muse-bf16-proj` commit `86aff75e6aca72511bf9b41b6dc190bf1e763373`, MIT, Copyright (c) 2026 Nathen Fernandes. Taken: the whole stacked prepare and kernel_fn, embedded as zlib+base64.

## Local gate

Passed 21:48–21:50 UTC. `OKC_HYB_SKIP=1`. gate 0, replay 0, stress 0 (`fails 0`), fastmath 0 after a tensor-binding fix. Logs in `dev/r13_hybrid/logs/`. Adopt list empty on this GPU, as required.

## Next action

None on this lane until a human submits or a reviewer asks for a change. TRIED row B-21 is in `dev/kb/bf16_proj.md`. Review guide is the top of `dev/r13_hybrid/NOTES.md`.

## Quota

At most 3 bf16 checks before 00:00 UTC 2026-10-28, then at most 4 until 12:00 UTC. Checks used this lane: 0.

## Decisions that stay

- Do not add `--use_fast_math` to v18 or to our flags.
- Do not edit v18 `setmaxnreg` PTX. Both kernels already have `__launch_bounds__(threads, minBlocks)`, and local SASS keeps the designed counts.
- Adopt only at paired net ratio `<= 0.97` with numerics, extreme-input guard, and NaN-poison replay.
- Ceilings for any later roofline: 1.70–1.79 GHz and 4.42–4.49 TB/s, not the spec sheet.
