#!/usr/bin/env python3
import importlib.util
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
spec = importlib.util.spec_from_file_location("abstat", os.path.join(ROOT, "dev/tools/abstat.py"))
abstat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abstat)

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "problems/moe_w4a16/chunked/results/chunked_ab.json")
doc = json.load(open(path))
scored = {k: v for k, v in doc.items() if k not in ("blocks", "aa")}
scored["blocks"] = [{k: v for k, v in block.items() if k != "bs385"} for block in doc["blocks"]]
scored["aa"] = {"blocks": [{k: v for k, v in block.items() if k != "bs385"} for block in doc["aa"]["blocks"]]}
result = {
    "all_seven": abstat.analyse(doc),
    "scored_six": abstat.analyse(scored),
}
for name, analysis in result.items():
    print(name.upper())
    print(abstat.report(analysis), flush=True)
out = os.path.splitext(path)[0] + "_analysis.json"
json.dump(result, open(out, "w"), indent=1)
print(f"AB_ANALYSIS_WROTE {out}", flush=True)
