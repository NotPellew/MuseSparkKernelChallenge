"""Verify the live API and the serving rules in both organizer publications."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

root = Path(__file__).resolve().parents[2]
host = "https://openkernelchallenge.dev"


def fetch(path):
    payload = subprocess.check_output(["curl", "--disable", "--fail", "--silent",
        "--show-error", "--max-time", "20", host + path])
    print(host + path, sha256(payload).hexdigest(), flush=True)
    return payload


def serving(text):
    return text.split("You modify SGLang at commit", 1)[1].split("## Validation", 1)[0].strip()


html = fetch("/rules").decode()
api = fetch("/api/v1/serving")
assert sha256(api).hexdigest() == "460119e4ad8455e311e35a4b96ccb6d20a1fd6d7663a2e4583e0341fc5d335f5"
doc = json.loads(api)
print(doc["base"], doc["rules"], flush=True)
public = fetch("/llms.txt").decode()
bundle_path, = re.findall(r'src="(/assets/index-[^"]+\.js)"', html)
bundle = fetch(bundle_path).decode().replace(r"\`", "`")
previous = (root / "evidence/live_llms.txt").read_bytes()
assert sha256(previous).hexdigest() == "b71734d5a33010bfbeb5e1629a5176c6300242af6bec255f6ba4e9173e94a047"
reference = serving(previous.decode())
assert serving(public) == reference and serving(bundle) == reference
print("Identical serving section:", sha256(reference.encode()).hexdigest())
print("LIVE_RULES_MATCH")
