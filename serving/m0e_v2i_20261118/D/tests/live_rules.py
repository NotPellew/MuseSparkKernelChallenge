"""Anonymous live-source check against the last rules read for the frozen parent."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

here = Path(__file__).resolve().parents[1]
expected = dict((a,b) for a,b,_ in (l.split() for l in (here.parent/"C/evidence/rules.txt").read_text().splitlines()[:4]))
host = "https://openkernelchallenge.dev"
assets = {"rules.html":"/rules","serving.json":"/api/v1/serving","llms.txt":"/llms.txt"}
for name in (*assets, "bundle.js"):
    if name == "bundle.js":
        path, = re.findall(r'src="(/assets/index-[^"]+\.js)"',html)
    else:
        path = assets[name]
    data = subprocess.check_output(["curl", "--disable", "--fail", "--silent", "--show-error", "--max-time", "20", host + path])
    digest = sha256(data).hexdigest()
    print(host + path, digest, flush=True)
    assert digest == expected[name], f"re-read changed live source {name}"
    if name == "rules.html":
        html = data.decode()
    elif name == "serving.json":
        doc = json.loads(data)
        print(doc["base"],doc["rules"]["max_patch_bytes"],flush=True)
    elif name == "llms.txt":
        assert b"patch has to be lossless" in data
print("LIVE_RULES_MATCH")
