#!/usr/bin/env python3
"""NEWCUDA_6: after the A/B jobs, run abstat on every h200/results/spec/newcuda6/ab/<problem>/<variant>.json and print
one compact summary block (per problem) for the report. usage: python3 summarize.py [problem ...]"""
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
AB = os.path.join(ROOT, "h200/results/spec/newcuda6/ab")
TOOL = os.path.join(ROOT, "dev/tools/abstat.py")


def one(path):
    p = subprocess.run([sys.executable, TOOL, path], capture_output=True, text=True)
    return p.stdout.strip()


def main():
    probs = sys.argv[1:] or ["moe", "attn", "decode"]
    for prob in probs:
        files = sorted(glob.glob(os.path.join(AB, prob, "*.json")))
        files = [f for f in files if "block" not in os.path.basename(f)]
        if not files:
            print(f"== {prob}: no variant JSON yet")
            continue
        print(f"== {prob} ({len(files)} variants)")
        for f in files:
            doc = json.load(open(f))
            n = len(doc.get("blocks") or [])
            naa = len((doc.get("aa") or {}).get("blocks") or [])
            print(f"-- {os.path.basename(f)[:-5]}  blocks={n} aa_blocks={naa}")
            print(one(f))
        # shapes table from the last variant
        print()


if __name__ == "__main__":
    main()
