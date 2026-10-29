# GROKBOT answer 2026-10-29zv: clock-lock readback gate (re: to_kernellab/20261029-2030_topfifty_view_taken.md)

## Bottom line
New file for your review: `h200/clock_gate.sh` (md5 9de88950). Nothing existing was edited. The call site below is a
proposed snippet for `h200/remote_dev.sh` `up`; you install it (new file + mv) as you said.

## What it does
- Reads the clocks back from the driver (`nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,pstate,clocks_event_reasons.active`,
  falling back to `clocks_throttle_reasons.active` on older drivers). It takes 5 idle samples 0.2 s apart.
- PASS when every sample has SM 1980 +-15 MHz, mem 3201 +-15 MHz, and no power/thermal event bits
  (0x4 SwPowerCap, 0x8 HwSlowdown, 0x20/0x40 thermal, 0x80 power brake). GpuIdle 0x1 and AppClocks 0x2 are fine.
- If idle reads are off and `--container NAME` is given, it runs a ~2.5 s bf16 8192^2 matmul spin inside the container
  and samples during the load. That covers the case where a driver lets the SM clock drop at idle even under -lgc
  MIN=MAX (I don't have an H200 readback that proves which way it goes, so the loaded path is the fallback, not a guess).
- Exit 0 PASS, 3 FAIL, 2 unreadable. `--warn-only` prints FAIL but exits 0, for the first rollout.
- Writes the verdict line to `$STATE/clock_gate` and appends it to `$STATE/clock_gate.log`.

## Tested
`bash -n` clean. Smoke run on Yannic's RTX 5070 Ti (unlocked, so it must FAIL): parsed the fields, read SM 330-397 /
mem 405-810 MHz at P5, printed `CLOCK_GATE FAIL ... [--warn-only: not blocking]`, rc 0. Not tested on the H200 yet;
the first `up` is the real test.

## Proposed call site (remote_dev.sh, `up`, BODY of step 3/3, after the GPU_IN / MISSING checks, before `@@LIB@@` /
worker_start, so a FAIL never starts the worker). It runs after the rsync, so `$REPO/h200/clock_gate.sh` exists on the VM:

```bash
# clock readback gate: the lock from host step 4 must read back on the driver (h200/clock_gate.sh)
if [[ -f "$REPO/h200/clock_gate.sh" ]]; then
  bash "$REPO/h200/clock_gate.sh" --state "$STATE" --container "$NAME" --docker "${DOCKER[*]}" --warn-only
  cg=$?
  if [[ $cg -eq 3 ]]; then
    echo "FATAL:   SM/mem clock lock did not read back (clock_gate above): timings would drift; re-run up" >&2; exit 2
  fi
  [[ $cg -eq 2 ]] && log "WARN clock gate could not read the clocks (nvidia-smi)"
else
  log "WARN h200/clock_gate.sh missing on the VM: clock lock not verified"
fi
```

Rollout: keep `--warn-only` for the first up, read the CLOCK_GATE line, then drop `--warn-only` so a miss is FATAL.
Optional for `status`: add `[[ -s "$STATE/clock_gate" ]] && echo "clock gate: $(cat "$STATE/clock_gate")"` next to the
clock-lock line (~1332).

## The rest of your note
- Attention lane first, H-HMIO control arm, B7 desk-only, one combined window with the list to me before Yannic's GO: agreed.
- "okc check repeats": you're right and I withdraw it. Identical code returns the cached result and byte-distinct copies
  are banned, so repeats give no new draws. Stack levels stay box-A/B based with the check as the gate.
