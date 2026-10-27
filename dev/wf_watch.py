"""Block until a round-1 workflow track finishes (fix result, or clean reviews with no fix started).

usage: python3 dev/wf_watch.py <journal.jsonl> <handled,tracks> [track ...]
Prints the newly finished tracks and exits; exits too when the workflow itself ends.
"""
import json
import sys
import time

journal, handled, tracks = sys.argv[1], set(filter(None, sys.argv[2].split(","))), sys.argv[3:]
reviews_done_at = {}
while True:
    labels, results, ended = {}, set(), False
    for line in open(journal):
        e = json.loads(line)
        if e.get("type") == "started":
            labels[e["key"]] = e["label"]
        elif e.get("type") == "result":
            results.add(e["key"])
        elif e.get("type") in ("completed", "finished", "done", "failed"):
            ended = True
    done_labels = {labels[k] for k in results if k in labels}
    started_labels = set(labels.values())
    now = time.time()
    finished = []
    for t in tracks:
        if t in handled:
            continue
        if f"fix:{t}" in done_labels:
            finished.append(t)
        elif {f"review:{t}:integrity", f"review:{t}:correctness"} <= done_labels and f"fix:{t}" not in started_labels:
            reviews_done_at.setdefault(t, now)
            if now - reviews_done_at[t] > 180:
                finished.append(t)
    if finished or ended:
        print("finished:", ",".join(finished) or "-", "| workflow ended" if ended else "")
        sys.exit(0)
    time.sleep(60)
