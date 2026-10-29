"""Watch scored runs; withdraw one iff it failed or its speedup is below its threshold (threshold 0 = report only).

Approved by Yannic 2026-10-23 20:20 UTC: MoE 516a7e8d32e5412a (>= 1.565x) and decode_layer ad39fa0aac9c4a5f (>= 1.399x).
usage: python3 dev/withdraw_if_below.py [--once] job:threshold [job:threshold ...]
--once: check each job one time (no waiting); unfinished jobs are listed as pending. Already-withdrawn runs are skipped.
"""
import json, os, subprocess, sys, time
sys.exit("AUTO-WITHDRAW DISABLED (Yannic, 2026-10-29 22:46 CET): this script no longer withdraws runs. Any withdraw needs Yannic's explicit OK.")

OKC = os.path.expanduser("~/.okc/bin/okc")
def status(job):
    return json.loads(subprocess.run([OKC, "status", job, "--json"], capture_output=True, text=True, timeout=90).stdout or "{}")

once = "--once" in sys.argv
todo = [(a.split(":")[0], float(a.split(":")[1])) for a in sys.argv[1:] if a != "--once"]
while todo:
    for job, thr in list(todo):
        st = status(job)
        if st.get("status") in (None, "queued", "running"):
            if once:
                print(f"{job}: {st.get('status')} (pending)", flush=True)
                todo.remove((job, thr))
            continue
        todo.remove((job, thr))
        r = st.get("result") or {}
        if not r and st.get("duplicate_of"):
            r = status(st["duplicate_of"]).get("result") or {}
        sp, passed = r.get("speedup"), r.get("passed")
        bad = thr > 0 and (not passed or (sp or 0) < thr)
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} {job}: status={st.get('status')} passed={passed} speedup={sp} "
              f"ci={r.get('speedup_ci')} threshold={thr} -> {'WITHDRAW' if bad else 'KEEP'}", flush=True)
        if bad and st.get("withdrawn"):
            print("  already withdrawn", flush=True)
        elif bad:
            out = subprocess.run([OKC, "withdraw", job, "--yes"], capture_output=True, text=True, timeout=120)
            print(f"  withdraw: {out.stdout.strip()[-300:]} {out.stderr.strip()[-300:]}", flush=True)
    if todo and not once:
        time.sleep(90)
