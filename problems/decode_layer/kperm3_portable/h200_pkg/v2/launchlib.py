"""Launcher helpers shared by gate1.py / gate2.py / ab_adapter.py: launch manifests, bounded stages (process-group kill on timeout),
sealed stage-result verification.  A timeout, a signal, a missing/forged/stale result or test_only mismatch is INVALID."""
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import k3lib as K  # noqa: E402

TEST = os.environ.get("K3_TEST") == "1"


class Deadline:
    def __init__(self, total):
        self.t_end = time.time() + total
        self.total = total

    def left(self):
        return self.t_end - time.time()

    def cap(self, stage_cap, reserve=60):
        c = min(stage_cap, self.left() - reserve)
        if c <= 30:
            raise K.Invalid(f"outer budget exhausted ({self.total}s) before the next stage")
        return int(c)


def make_launch(out_dir, contract_md5, A, B, expect, extra=None):
    L = {"contract_md5": contract_md5, "A": A, "A_md5": K.md5_file(K.rp(A)), "B": B, "B_md5": K.md5_file(K.rp(B)),
         "expect": expect, "t": time.time(), **(extra or {})}
    L["digest"] = K.digest({k: v for k, v in L.items() if k != "digest"})
    p = os.path.join(out_dir, "launch.json")
    K.write_json(p, L)
    return p, L


def run_cmd(cmd, log_path, timeout, env=None):
    """Run in its own process group; on timeout kill the whole group.  Returns (rc, timed_out)."""
    with open(log_path, "xb") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            rc = p.wait(timeout=timeout)
            return rc, False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            return 124, True


def load_result(path, want, contract_md5, launch_digest):
    """Verify a runner result: exists, sealed, ok, identities, test_only policy."""
    if not os.path.exists(path):
        raise K.Invalid(f"missing stage result {path}")
    r = json.load(open(path))
    if not K.verify_receipt(r):
        raise K.Invalid(f"{path}: receipt digest invalid (forged / edited)")
    for k, v in want.items():
        if r.get(k) != v:
            raise K.Invalid(f"{path}: {k} = {r.get(k)!r}, want {v!r}")
    if r.get("contract_md5") != contract_md5 or r.get("launch_digest") != launch_digest:
        raise K.Invalid(f"{path}: contract / launch identity mismatch (stale or foreign result)")
    if bool(r.get("test_only")) != TEST:
        raise K.Invalid(f"{path}: test_only={r.get('test_only')} but K3_TEST={int(TEST)}")
    return r


def run_runner(py, runner, args, out, log, timeout, deadline, cap):
    t = deadline.cap(cap) if deadline else cap
    t = min(t, timeout) if timeout else t
    cmd = [py, runner] + args + ["--out", out, "--timeout", str(t)]
    rc, to = run_cmd(cmd, log, t + 30)
    return rc, to
