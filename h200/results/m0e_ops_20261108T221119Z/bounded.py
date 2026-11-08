"""Bound external commands to the remaining absolute session budget; kill their process group on timeout."""
import os
import signal
import subprocess
import time

def run(args, timeout, data=None, deadline=None):
    left = timeout if deadline is None else min(timeout, deadline-time.time())
    if left < 1:
        return 124, b'', b'ABSOLUTE_COMMAND_BUDGET_EXHAUSTED\n'
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        # Process creation also consumes the absolute budget.
        remaining = left if deadline is None else min(left, deadline-time.time())
        if remaining <= 0:
            raise subprocess.TimeoutExpired(args, remaining)
        out, err = p.communicate(data, timeout=remaining)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
        return 124, out, err+b'\nOPERATOR_COMMAND_TIMEOUT\n'
