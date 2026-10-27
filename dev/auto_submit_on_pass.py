"""Submit a candidate only if its check passed every test at >= a threshold speedup and the file is byte-identical.

Approved by Yannic 2026-10-23 19:41 UTC for exactly: MoE cand_tune3_frozen_bf16nw.py (check 296cb7621caf47f3, >= 1.565x)
and decode_layer cand_final_v2.py (check 5e3dd5e422ae4a35, >= 1.399x). Anything else: do nothing, report.
usage: python3 dev/auto_submit_on_pass.py job:file:threshold [job:file:threshold ...]
"""
import hashlib, json, os, subprocess, sys, time

OKC = os.path.expanduser("~/.okc/bin/okc")
todo = [a.split(":") for a in sys.argv[1:]]
while todo:
    for item in list(todo):
        job, path, thr = item[0], item[1], float(item[2])
        st = json.loads(subprocess.run([OKC, "status", job, "--json"], capture_output=True, text=True, timeout=90).stdout or "{}")
        if st.get("status") in (None, "queued", "running"):
            continue
        todo.remove(item)
        r = st.get("result") or {}
        data = open(path, "rb").read()
        problem = data.split(b"\n", 1)[0].decode().split("problem=", 1)[1].strip()
        same = st.get("content_hash") == hashlib.sha256(problem.encode() + b"\0NotPellew\0" + data).hexdigest()
        ok = bool(r.get("passed")) and (r.get("speedup") or 0) >= thr and same
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} {job} {path}: status={st.get('status')} passed={r.get('passed')} "
              f"speedup={r.get('speedup')} ci={r.get('speedup_ci')} hash_match={same} threshold={thr} -> {'SUBMIT' if ok else 'NO SUBMIT'}", flush=True)
        if ok:
            out = subprocess.run([OKC, "submit", path, "--no-wait", "--json"], capture_output=True, text=True, timeout=120,
                                 cwd=os.path.dirname(os.path.abspath(path)))
            print(f"  submitted: {out.stdout.strip()} {out.stderr.strip()[-300:]}", flush=True)
    if todo:
        time.sleep(90)
