# M0e v12 operator preparation only

MEASURED at 2026-11-08T19:34:51Z; date -u executed first. No VM start attempt, no session.py execution, no local GPU/okc/Git mutation/image pull or sealed-file changes. HOLD_START, .last_start_attempt and all six earlier ops dirs remain unchanged in contents and recorded metadata.

Ops: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T193352Z

Execute ONLY after T3's separate START:

    python3 -u /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T193352Z/session.py

## Verified preparation

- preparation_check_pins.stdout ends in ALL_PINS_VERIFIED (exit 0).
- preparation_sync_verify.stdout: all 5653 SHA256 entries pass (exit 0); independent os.walk expansion and final hash readback also pass.
- copy_verification.json: session.py, stop_plan.py, remote_preflight.sh and host_memory.sh equal sealed v12 sources byte-for-byte; check_pins.sh equals its sealed template with only the three required hash substitutions.
- paths.json earliest_utc = 2026-11-08T19:33:52Z; named result destination does not exist.
- Seals: PREREG 6593a4c930902270be498d62f5db587e; PINS 8d9fafc0fcd9dc6523965f0c2f2b548e; MD5SUMS b16fcc981e4df958404c17f068a15ab8; patch unchanged 6afbe2f6bdd6579f4c71f4873abf3877.
- preparation_vm_status.stdout: state STOPPED, started-today 0.00 h (cap 24 h).
- preparation_timers_active.stdout: four inactive states; preparation_timers_enabled.stdout: two disabled states. Nonzero systemctl exit codes are expected for these states.
- Local judge-image tag absent (preparation_local_judge_image.stderr); session.py requires no local image. No pull attempted; current remote image remains unverified.
- Preserved earlier ops: m0e_ops_20261108T104356Z, m0e_ops_20261108T113844Z, m0e_ops_20261108T140252Z, m0e_ops_20261108T151553Z, m0e_ops_20261108T182512Z, m0e_ops_20261108T190617Z.

## Preconditions versus v11

MEASURED session_v11_v12.diff: exactly two path substitutions at session.py:151 (idle_guard.py release) and :247 (detached launcher). No pre-start precondition changes. stop_plan.py, remote_preflight.sh and host_memory.sh equal v11 bytes. No new session step/call/deadline/cap/fuse/price condition. SESSION_DIFF.md section 12 places the exact btime byte grammar entirely in the box-side guard. This preparation ran no guard rehearsal or qualification tests.

Unchanged pre-start checks, v12 session.py: configuration (:8-10); three exclusive locks (:182-183); HOLD_START present/backed up (:184-185); pins and sync SHA256 pass twice (:187-188,203-204); VM STOPPED twice (:189,202); keeper/watchdog inactive and timers disabled twice (:190-193,205-208); earliest_utc valid/arrived and at least one hour since last attempt (:195-201); one finite nonnegative eu-north1 H200 USD/GPU-hour quote strictly below 3 (:210-216); emergency script syntax, independent fuse arming and active/deadline readbacks (:217-227); price-gate epoch at most 20 s old (:228). Only then HOLD_START moves and the single start is issued (:229-231). vmctl.sh:54-68 adds its daily-cap/state/HOLD/hourly checks.

The brief carries GO over under Yannic's standing rule. Sol's clean re-check, T3's recorded v12 stage 1 and the separate START remain external gates; session.py does not mechanically verify those records. They were running/pending in the brief. earliest_utc having arrived is not START.

## Durations and remaining coverage

The release remains capped at 20 s and clipped to S+4660, with no call when less than 1 s remains or no results dir is known (session.py:45,150-153; stop_plan.py:26,38,58-65). This is source/configuration evidence, not live timing.

PREREG future durations are CLAIMED: expected 21.60-24.27 GPU-min; every arm cold 31.70-34.37; first-stop cap envelope 78.25; stop-observation deadline 84.67; final local command by S+5170 = 86.167 min. These are command/observation bounds, not a cloud-stop guarantee. If STOPPED is not confirmed, STOP_NOT_CONFIRMED and console intervention apply; billing can continue. Fresh spot price is intentionally left to session.py immediately before its sole attempt.

No preparation blocker found. Current remote image/access, flag state, boot-time parse, guard, SSH timing and cloud stop latency remain unverified. Decision E remains the owner-authorized operational assumption; this preparation checks local keeper/watchdog state, not every possible remote writer. Do not edit sealed files, repair the box or retry a consumed start to recover failure. Await clean re-check, recorded stage 1 and START; leave all older preps unused.
