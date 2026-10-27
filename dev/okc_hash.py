"""Prove a local file is byte-identical to what an okc job ran: content_hash = sha256(problem \\0 team \\0 bytes).

usage: python3 dev/okc_hash.py <job> <file>      (problem is read from the file's first line '# okc: problem=...')
Found by the decode_layer pre-submit reviewer on 2026-10-23; confirmed on 4 jobs.
"""
import hashlib
import json
import os
import subprocess
import sys

job, path = sys.argv[1], sys.argv[2]
data = open(path, "rb").read()
problem = data.split(b"\n", 1)[0].decode().split("problem=", 1)[1].strip()
local = hashlib.sha256(problem.encode() + b"\0" + b"NotPellew" + b"\0" + data).hexdigest()
okc = os.path.expanduser("~/.okc/bin/okc")
remote = json.loads(subprocess.run([okc, "status", job, "--json"], capture_output=True, text=True, timeout=60).stdout)
same = remote.get("content_hash") == local
print(f"{'MATCH' if same else 'MISMATCH'} job={job} file={path} problem={problem} status={remote.get('status')}")
sys.exit(0 if same else 1)
