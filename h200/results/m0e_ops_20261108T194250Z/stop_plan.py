"""Offline own-start command deadlines; no physical cloud-stop guarantee."""
import hashlib

LAUNCH_CUTOFF = 300
BOX_HARD_END = 1380  # work, including boot/sync/setup/compile, ends by 23 GPU-min
POLL_END = 1390
RECOVERY_END = 1500  # final fetch and idle release reserve end before stop
STOP1_TIMEOUT = 120
STOP2_AT = 1630
STOP2_GAP = 130
STOP_SESSION_END = 1675
FUSE_AT = 1680  # 28 min, independent fuse starts before the 30-min envelope
FUSE_FETCH_TIMEOUT = 15
FUSE_STOP_TIMEOUT = 75
FUSE_STATUS_TIMEOUT = 30
CONFIRM_END = 1800  # 30 min; STOPPED is observed, never assumed
STATUS_TIMEOUT = 20
STATUS_EVERY = 5
RELEASE_TIMEOUT = 20     # the session's one idle-flag release call (box/idle_guard.sh release), reserved before RECOVERY_END
PRE_LAUNCH = ("sync_exact_files", "remote_sync_verify", "remote_pins", "remote_preflight", "upload_host_sampler", "idle_check_script")
# /usr/local/sbin/okc-idle-check, md5 of idle_check_text(): h200/h100_cloud_init.yaml (20/15/90; applied live, NOTES.md:699)
# and the VM's creation-time user data (45/60, no flag age limit; h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/
# api_final_close.stdout). tests/test_operator_paths.py recomputes both from those sources.
IDLE_CHECKS = {"11132f75ceaba9adff552516ba9f222b": "yaml 20/15/90 (h200/h100_cloud_init.yaml)",
               "152143b3fb01967623a4f5d2288e185d": "creation-time 45/60, flag without age limit (VM API record)"}


def command_timeout(start_epoch, wall, cap):
    """No command when less than one second remains; otherwise clip to the unchanged S+1800 end."""
    if start_epoch is None:
        return cap
    left = start_epoch + CONFIRM_END - wall
    return 0 if left < 1 else min(cap, left)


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
    """The idle-flag release call's cap: RELEASE_TIMEOUT, clipped to end by S + RECOVERY_END; 0 = skip it (the box's own
    expiry releaser, box/idle_guard.sh, hands the flag back). Before any start: RELEASE_TIMEOUT."""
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
