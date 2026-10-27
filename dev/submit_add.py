"""Add a check entry to dev/submit_state.json under the pipeline's lock (safe while a submit_pipeline loop runs).

usage: python3 dev/submit_add.py <check_job> <file> <threshold> <board> "<why>"
The running loop submits it on its next pass (<= 90 s) if the check passed >= threshold and the content hash matches.
"""
import json
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
import submit_pipeline as sp  # noqa: E402

job, file, thr, board, why = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
lk = sp.locked()
state = json.load(open(sp.STATE))
assert not any(c["job"] == job for c in state["checks"]), "already added"
state["checks"].append({"job": job, "file": file, "threshold": thr, "board": board, "why": why})
json.dump(state, open(sp.STATE, "w"), indent=1)
lk.close()
print("added", job, file)
