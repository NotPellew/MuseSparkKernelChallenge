"""M0e operator stop plan: every deadline relative to the session's start_epoch S, and the bounded stop sequence.
Stdlib only, no I/O of its own. session.py imports it from its ops dir; tests/test_stop_plan.py drives it with a fake
clock and a slow / failing / never-stopping fake vmctl (no live VM).

Three separate quantities (PREREG_m0e.md section 5):
  expected latency      what the measured sessions took (vmctl stop 28.8-29.0 s, STOPPED on the first status read);
  bounded attempts      every command we issue has a timeout and a latest start time (the constants below);
  confirmed stop time   only the cloud decides; we can bound when we stop WATCHING (CONFIRM_END), not when it stops.
"""
LAUNCH_CUTOFF = 300      # the single detached launch must start before S + 300 (unchanged)
BOX_HARD_END = 1050      # passed to run_m0e.sh as --hard-end-epoch: the launcher and its own cleanup end by then
POLL_END = 1080          # the poll loop ends (unchanged)
RECOVERY_END = 1140      # every retry / fetch / remote-cleanup command and its status read ends by then (was 1200)
STOP1_TIMEOUT = 120      # attempt 1 starts as soon as recovery ends, so no later than S + RECOVERY_END + 1
STOP2_AT = 1270          # attempt 2, only if not STOPPED: STOP2_GAP after attempt 1 started, never later than this
STOP2_GAP = 130
STOP_SESSION_END = 1315  # no session stop command runs at or after this, so none overlaps the fuse's
FUSE_AT = 1320           # independent systemd-user fuse (unchanged time): vmctl stop, timeout 180, then status, 60
FUSE_STOP_TIMEOUT = 180
FUSE_STATUS_TIMEOUT = 60
CONFIRM_END = FUSE_AT + FUSE_STOP_TIMEOUT + FUSE_STATUS_TIMEOUT  # 1560: the session stops watching
STATUS_TIMEOUT = 20
STATUS_EVERY = 5
MEASURED_STOP_S = 29.0   # vmctl stop elapsed_s 28.809 / 28.896 / 28.978 (gate_ops_*1851, gate_ops_*1903, realprobe2_ops)


def retry_end(start_epoch, mono, wall, label):
    """Monotonic end of a retry() series: 180 s per step, never past S + RECOVERY_END; pre-launch steps by S + 290."""
    end = mono + 180
    if start_epoch:
        end = min(end, mono + max(0, start_epoch + RECOVERY_END - wall))
        if label in ("sync_exact_files", "remote_sync_verify", "remote_pins", "remote_preflight", "upload_host_sampler"):
            end = min(end, mono + max(0, start_epoch + 290 - wall))
    return end


def stop_sequence(start_epoch, clock, sleep, stop, status, event):
    """stop(n, timeout) -> rc and status(n, timeout) -> state run one bounded command each. At most two stop attempts;
    status reads until STOPPED or S + CONFIRM_END. Returns (final observed state, number of stop attempts). Never raises."""
    S, n_stop, n_stat = start_epoch, 0, 0

    def attempt(cap):
        nonlocal n_stop
        n_stop += 1
        t = clock()
        timeout = max(1, min(cap, S + STOP_SESSION_END - t)) if t < S + STOP_SESSION_END else STOP1_TIMEOUT
        try:
            rc = stop(n_stop, timeout)
        except Exception as e:  # noqa: BLE001 - a stop failure must never end the sequence
            rc = f"exception {type(e).__name__}"
        event("STOP_ATTEMPT", n=n_stop, rel_start_s=round(t - S, 1), timeout_s=round(timeout, 1), rc=rc)

    def watch(until):
        nonlocal n_stat
        st = "UNKNOWN"
        while clock() < until:
            n_stat += 1
            try:
                st = status(n_stat, max(1, min(STATUS_TIMEOUT, until - clock())))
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
    st = watch(max(S + CONFIRM_END, clock() + STATUS_TIMEOUT))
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
