"""Block until a workflow journal has a new result for an agent whose label starts with a prefix.

usage: python3 dev/wf_watch2.py <journal.jsonl> <label-prefix> [seen,labels]
Prints the newly finished labels and exits (polls every 60 s).
"""
import json
import sys
import time

journal, prefix = sys.argv[1], sys.argv[2]
seen = set(filter(None, (sys.argv[3] if len(sys.argv) > 3 else "").split(",")))
while True:
    labels, done = {}, []
    for line in open(journal):
        e = json.loads(line)
        if e.get("type") == "started":
            labels[e["key"]] = e["label"]
        elif e.get("type") == "result" and labels.get(e["key"], "").startswith(prefix):
            if labels[e["key"]] not in seen:
                done.append(labels[e["key"]])
    if done:
        print("finished:", ",".join(done))
        sys.exit(0)
    time.sleep(60)
