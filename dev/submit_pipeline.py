"""Idempotent submit pipeline (run with --once from a scheduler; state in dev/submit_state.json).

Yannic, 2026-10-24 05:30 UTC: "Run checks on what you think is ready, submit if good results".
- pending checks: submit the exact file iff its check passed every test at >= threshold and content_hash matches;
- scored runs: withdraw iff the run failed or scored below the board value it was meant to beat ("not a good result").
usage: python3 dev/submit_pipeline.py [--once]
"""
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "dev", "submit_state.json")
OKC = os.path.expanduser("~/.okc/bin/okc")
FINAL = {"done", "failed", "rejected", "duplicate", "error", "timeout"}  # anything else = still pending

INITIAL = {
    "checks": [  # check job -> file to submit if good
        {"job": "3b1b92185e764d92", "file": "problems/decode_layer/cand_f1b_bf16nw.py", "threshold": 1.470, "board": 1.4263},
        {"job": "f389dcd49df14791", "file": "problems/prefill_layer/cand_f1_nw.py", "threshold": 1.179, "board": 0.0},
    ],
    "scored": [  # scored runs to watch: withdraw if failed or below the board value they were meant to beat
        {"job": "ae554c348e5b4443", "file": "problems/attention_decode/cand_r2a_frozen.py", "board": 1.4733},
        {"job": "4b919c39fb194d30", "file": "dev/r2/cand_r2g.py", "board": 1.1923},
    ],
    "log": [],
}


def okc(*args, timeout=120):
    out = subprocess.run([OKC, *args], capture_output=True, text=True, timeout=timeout)
    return out.stdout, out.stderr


def status(job):
    return json.loads(okc("status", job, "--json")[0] or "{}")


def chash(path):
    data = open(os.path.join(ROOT, path), "rb").read()
    problem = data.split(b"\n", 1)[0].decode().split("problem=", 1)[1].strip()
    return hashlib.sha256(problem.encode() + b"\0NotPellew\0" + data).hexdigest()


def note(state, msg):
    line = f"{time.strftime('%H:%M:%S', time.gmtime())} {msg}"
    state["log"].append(line)
    print(line, flush=True)


def step(state):
    for c in state["checks"]:
        if c.get("done"):
            continue
        st = status(c["job"])
        if st.get("status") not in FINAL:
            print(f"check {c['job']} {c['file']}: {st.get('status')}")
            continue
        r = st.get("result") or {}
        sp, passed = r.get("speedup") or 0, bool(r.get("passed"))
        same = st.get("content_hash") == chash(c["file"])
        c["done"], c["result"] = True, {"passed": passed, "speedup": sp, "ci": r.get("speedup_ci"), "hash_match": same}
        if passed and sp >= c["threshold"] and same:
            # submit the exact file, from its own directory (as okc expects)
            p = subprocess.run([OKC, "submit", os.path.basename(c["file"]), "--no-wait", "--json"], capture_output=True,
                               text=True, timeout=120, cwd=os.path.join(ROOT, os.path.dirname(c["file"])))
            try:
                job = json.loads(p.stdout).get("job_id")
            except Exception:  # noqa: BLE001
                job = None
            err = p.stderr + p.stdout
            note(state, f"check {c['job']} passed {sp:.4f} (>= {c['threshold']}), hash ok -> SUBMITTED {c['file']} as {job} {err[-200:] if not job else ''}")
            if job:
                state["scored"].append({"job": job, "file": c["file"], "board": c["board"], "new": True})
        else:
            note(state, f"check {c['job']} {c['file']}: passed={passed} speedup={sp} hash_match={same} -> NOT submitted")
    for s in state["scored"]:
        if s.get("done") or s.get("new"):
            s.pop("new", None)  # never judge a run in the same pass that submitted it
            continue
        st = status(s["job"])
        if st.get("status") not in FINAL:  # created/pending/queued/running or unknown: not finished
            print(f"scored {s['job']} {s['file']}: {st.get('status')}")
            continue
        r = st.get("result") or {}
        if not r and st.get("duplicate_of"):
            r = status(st["duplicate_of"]).get("result") or {}
        sp, passed = r.get("speedup") or 0, bool(r.get("passed"))
        s["done"], s["result"] = True, {"passed": passed, "speedup": sp, "ci": r.get("speedup_ci")}
        if not passed or sp < s["board"]:
            # AUTO-WITHDRAW DISABLED (Yannic, 2026-10-29 22:46 CET): withdrawing below-target draws acts as
            # "keep the best draw". Report only; any withdraw needs Yannic's explicit OK.
            note(state, f"scored {s['job']} {s['file']}: passed={passed} speedup={sp:.4f} < board {s['board']} -> BELOW TARGET, NOT withdrawn (auto-withdraw disabled)")
        else:
            note(state, f"scored {s['job']} {s['file']}: passed {sp:.4f} [{r.get('speedup_ci')}] >= board {s['board']} -> KEEP")
    return all(c.get("done") for c in state["checks"]) and all(s.get("done") for s in state["scored"])


def locked():
    """Exclusive lock on the state file (dev/submit_add.py takes the same lock), so entries added while a loop runs
    are never overwritten."""
    import fcntl
    f = open(STATE + ".lock", "w")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def main():
    once = "--once" in sys.argv
    while True:
        lk = locked()
        state = json.load(open(STATE)) if os.path.exists(STATE) else INITIAL  # re-read every pass
        finished = step(state)
        json.dump(state, open(STATE, "w"), indent=1)
        lk.close()
        if finished or once:
            print("ALL DONE" if finished else "pending", flush=True)
            return
        time.sleep(90)


if __name__ == "__main__":
    main()
