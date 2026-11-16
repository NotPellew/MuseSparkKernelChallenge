"""M0e operator stop plan: every deadline relative to the session's start_epoch S, and the bounded stop sequence.
Stdlib only, no I/O of its own. session.py imports it from its ops dir; tests/test_stop_plan.py drives it with a fake
clock and a slow / failing / never-stopping fake vmctl (no live VM).

Three separate quantities (PREREG_m0e.md section 7):
  expected latency      what the measured sessions took (vmctl stop 28.8-29.0 s, STOPPED on the first status read);
  bounded attempts      every command we issue has a timeout and a latest start time (the constants below);
  confirmed stop time   only the cloud decides; we can bound when we stop WATCHING (CONFIRM_END), not when it stops.

v3: the launcher runs stage 2b (tiny model) before v2's stage 3, so every deadline after the launch moves out by
STAGE2B_CAP, the sum of the launcher's stage 2b step caps (box/run_m0e.sh; tests/test_stop_plan.py checks the sum).
The offsets after the box hard end are v2's (poll +30, recovery +90, attempt 2 +220, session stop end +265, fuse +270,
watching end +510).

v4 (Sol B4): the idle-flag release call lies INSIDE the recovery deadline (retries end RELEASE_TIMEOUT early, the release is
clipped to S + RECOVERY_END), and the stop sequence keeps its absolute deadlines on entry too (no session stop command at or
after S + STOP_SESSION_END, no status read at or after S + CONFIRM_END), so the envelope rows below are enforced bounds.
v4 (Sol B3): the two known versions of the VM's idle check, which the session compares with the VM's live script.

v17: every deadline below is v16's (the same numbers). Only the name of the 3520 s changes: LAUNCH_WINDOW (v16:
STAGE2B_CAP) is the launcher's window for its section 2a (the image pull by digest and the base tree from the image) AND
stage 2b. Their step caps no longer sum to it (stage 2b alone 4420 s with Yannic's 900-s health cap of 2026-11-10 19:14
UTC, section 2a 1310 s): the launcher clips each step to the window and a step left without time fails closed
(box/run_m0e.sh; tests/test_stop_plan.py C3).

v26 (PREREG_m0e.md section 0): stage 3's window S3_WINDOW 1500 (was 960, folded into v2's 1050) for the v2e extension,
LAUNCH_WINDOW 1350 (was 1890): BOX_HARD_END = 90 + 1350 + 1500 = 2940 s is v24's, so every deadline below and the 59.0
GPU-min bound are v24's numbers. The launcher's image pull cap drops to 120 s (the image must be on the VM already).
v24 (PREREG_m0e.md section 0): LAUNCH_WINDOW 1890 (was 3520), so that the session's last local command, S + CONFIRM_END
+ 90 = S + 3540, is 59.0 GPU-min, inside Yannic's 60-GPU-min cap for the v2d start (2026-11-13). Every offset after the
box hard end is v2's, as before; only the window moves. v23 MEASURED 506 s from the launch to stage 3's start (image
present); the launcher's section 2a pull cap drops to 600 s with it (box/run_m0e.sh IMG_PULL; tests/test_stop_plan.py C3b).
"""
import hashlib

LAUNCH_CUTOFF = 300      # the single detached launch must start before S + 300 (unchanged)
LAUNCH_WINDOW = 1350     # v26: the launcher's window for the image, the base tree and stage 2b (v24-v25: 1890; v17-v23: 3520)
S3_WINDOW = 1500         # v26: stage 3's own window from its start (v2-v25: 960), for the v2e extension
BOX_HARD_END = 90 + LAUNCH_WINDOW + S3_WINDOW  # 2940: --hard-end-epoch for run_m0e.sh (launch about S+90; v2-v25: 1050 + LW)
POLL_END = BOX_HARD_END + 30        # 2970: the poll loop ends
RECOVERY_END = BOX_HARD_END + 90    # 3030: every retry / fetch / remote-cleanup command and its status read ends by then
STOP1_TIMEOUT = 120      # attempt 1 starts as soon as recovery ends, so no later than S + RECOVERY_END + 1
STOP2_AT = BOX_HARD_END + 220       # 3160: attempt 2, only if not STOPPED: STOP2_GAP after attempt 1 started, never later
STOP2_GAP = 130
STOP_SESSION_END = BOX_HARD_END + 265  # 3205: no session stop command runs at or after this, so none overlaps the fuse's
FUSE_AT = BOX_HARD_END + 270        # 3210: independent systemd-user fuse: vmctl stop, timeout 180, then status, 60
FUSE_STOP_TIMEOUT = 180
FUSE_STATUS_TIMEOUT = 60
CONFIRM_END = FUSE_AT + FUSE_STOP_TIMEOUT + FUSE_STATUS_TIMEOUT  # 3450: the session stops watching
STATUS_TIMEOUT = 20
STATUS_EVERY = 5
MEASURED_STOP_S = 29.0   # vmctl stop elapsed_s 28.809 / 28.896 / 28.978 (gate_ops_*1851, gate_ops_*1903, realprobe2_ops)
RELEASE_TIMEOUT = 20     # the session's one idle-flag release call (v7: box/idle_guard.py release), reserved before RECOVERY_END
PRE_LAUNCH = ("sync_exact_files", "remote_sync_verify", "remote_pins", "remote_preflight", "upload_host_sampler", "idle_check_script")
# /usr/local/sbin/okc-idle-check, md5 of idle_check_text(): h200/h100_cloud_init.yaml (20/15/90; applied live, NOTES.md:699)
# and the VM's creation-time user data (45/60, no flag age limit; h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/
# api_final_close.stdout). tests/test_operator_paths.py recomputes both from those sources.
IDLE_CHECKS = {"11132f75ceaba9adff552516ba9f222b": "yaml 20/15/90 (h200/h100_cloud_init.yaml)",
               "152143b3fb01967623a4f5d2288e185d": "creation-time 45/60, flag without age limit (VM API record)"}


def retry_end(start_epoch, mono, wall, label, reserve=0):
    """Monotonic end of a retry() series: 180 s per step, never past S + RECOVERY_END - reserve (the session reserves
    RELEASE_TIMEOUT for the idle-flag release); pre-launch steps by S + 290."""
    end = mono + 180
    if start_epoch:
        end = min(end, mono + max(0, start_epoch + RECOVERY_END - reserve - wall))
        if label in PRE_LAUNCH:
            end = min(end, mono + max(0, start_epoch + 290 - wall))
    return end


def release_timeout(start_epoch, wall):
    """The idle-flag release call's cap: RELEASE_TIMEOUT, clipped to end by S + RECOVERY_END; 0 = skip it (v4-v6: the box's
    own expiry releaser handed the flag back then; v7 has none: a flag left on the box is covered by the stop sequence and
    the fuse). Before any start: RELEASE_TIMEOUT."""
    if not start_epoch:
        return RELEASE_TIMEOUT
    left = start_epoch + RECOVERY_END - wall
    return 0 if left < 1 else min(RELEASE_TIMEOUT, left)


def idle_check_text(text):
    """The comparison form of an idle-check script: trailing blanks of every line and blank lines at both ends dropped."""
    return "\n".join(ln.rstrip() for ln in text.splitlines()).strip("\n") + "\n"


def idle_check_md5(text):
    return hashlib.md5(idle_check_text(text).encode()).hexdigest()


def idle_check_variant(text):
    """The known version this script is, or None (the session then stops before the launch)."""
    return IDLE_CHECKS.get(idle_check_md5(text))


def stop_sequence(start_epoch, clock, sleep, stop, status, event):
    """stop(n, timeout) -> rc and status(n, timeout) -> state run one bounded command each. At most two stop attempts;
    status reads until STOPPED or S + CONFIRM_END. Returns (final observed state, number of stop attempts). Never raises."""
    S, n_stop, n_stat = start_epoch, 0, 0

    def attempt(cap):
        nonlocal n_stop
        t = clock()
        left = S + STOP_SESSION_END - t
        if left < 1:  # at or after S + STOP_SESSION_END the fuse owns the stop: no session stop command (also on entry)
            event("STOP_ATTEMPT_SKIPPED", rel_start_s=round(t - S, 1), reason="at or after STOP_SESSION_END")
            return
        n_stop += 1
        timeout = min(cap, left)
        try:
            rc = stop(n_stop, timeout)
        except Exception as e:  # noqa: BLE001 - a stop failure must never end the sequence
            rc = f"exception {type(e).__name__}"
        event("STOP_ATTEMPT", n=n_stop, rel_start_s=round(t - S, 1), timeout_s=round(timeout, 1), rc=rc)

    def watch(until):  # no status read starts less than 1 s before `until`; each read is capped to end by `until`
        nonlocal n_stat
        st = "UNKNOWN"
        while until - clock() >= 1:
            n_stat += 1
            try:
                st = status(n_stat, min(STATUS_TIMEOUT, until - clock()))
            except Exception:  # noqa: BLE001
                st = "UNKNOWN"
            if st == "STOPPED":
                return st
            left = until - clock()
            if left <= 0:
                break
            sleep(min(STATUS_EVERY, left))
        return st

    t1 = clock()
    attempt(STOP1_TIMEOUT)
    second = min(t1 + STOP2_GAP, S + STOP2_AT)
    st = watch(second)
    if st == "STOPPED":
        return st, n_stop
    if clock() < S + STOP_SESSION_END - 15:
        attempt(STOP1_TIMEOUT)
    st = watch(S + CONFIRM_END)  # absolute, also on a late entry (v3 watched to max(CONFIRM_END, now + 20))
    if st != "STOPPED":
        event("STOP_NOT_CONFIRMED", rel_s=round(clock() - S, 1), last_state=st)
    return st, n_stop


def envelope():
    """Billed-minute rows counted from S (the price-gate epoch, before the start request), so each row is an upper bound
    for that scenario. Only the last row has no cloud assumption; it is a watching bound, not a stop guarantee."""
    m = 60.0
    return {
        "a: launcher hard end, recovery to its deadline, attempt 1 succeeds at the measured latency":
            (RECOVERY_END + 1 + MEASURED_STOP_S + STATUS_EVERY) / m,
        "b: attempt 1 runs to its timeout, attempt 2 succeeds at the measured latency":
            (STOP2_AT + MEASURED_STOP_S + STATUS_EVERY) / m,
        "c: both session attempts fail (or the session is dead), the fuse succeeds at the measured latency":
            (FUSE_AT + MEASURED_STOP_S) / m,
        "d: the fuse's stop command runs to its 180 s timeout (the cloud stops inside it)":
            (FUSE_AT + FUSE_STOP_TIMEOUT) / m,
        "e: last fuse status read; not STOPPED here = STOP_NOT_CONFIRMED, billing continues until a manual stop":
            CONFIRM_END / m,
    }
