#!/usr/bin/env python3
"""Full-depth stock vs candidate agreement client (R-K item 5; 8xH200 only, NOT part of the single-GPU batch; NOT RUN).

Started by full_depth_8gpu.sh against a running server with the judge's flags:
  run      deterministic multi-turn coding conversations at one concurrency; every request returns exactly 220 tokens
           (temperature 0, ignore_eos); streams to time TTFT; writes one JSONL row per (conversation, turn).
           --history-from FILE teacher-forces the earlier turns with another run's replies, so every run sees the same
           prompts and outputs compare per request (the reference run itself uses its own replies).
  compare  per concurrency: exact-output agreement with the reference, first divergence (token index), TTFT and
           throughput ratios; the stock A/A pair gives the baseline variability.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

TASKS = ["parse an ISO-8601 duration string", "merge overlapping intervals", "an LRU cache with a TTL",
         "a token-bucket rate limiter", "topological sort with cycle detection", "a trie with prefix counts",
         "Dijkstra on a sparse graph", "a streaming median", "run-length encode bytes", "a CSV reader with quoting",
         "diff two lists of lines (LCS)", "a thread-safe bounded queue", "matrix multiplication in blocks",
         "a JSON pointer resolver", "base64 without the standard library", "a ring buffer for floats"]
FOLLOWUPS = ["Now add type hints and three unit tests.", "Refactor it for speed and explain the complexity.",
             "Handle malformed input with clear errors, then show the final version."]


def conversation(i: int) -> list:
    return [f"Conversation {i}. Write a Python function for {TASKS[i % len(TASKS)]}. Keep it short."] + FOLLOWUPS


def request(base: str, messages: list, timeout: float) -> dict:
    body = json.dumps({"model": "default", "messages": messages, "max_tokens": 220, "temperature": 0, "ignore_eos": True,
                       "stream": True, "logprobs": True, "top_logprobs": 1}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, text, tokens = None, [], []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {}).get("content") or ""
                if delta and ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(delta)
                for lp in (choice.get("logprobs") or {}).get("content") or []:
                    tokens.append({"t": lp.get("token"), "lp": lp.get("logprob")})
    return {"text": "".join(text), "tokens": tokens, "ttft_s": ttft, "latency_s": time.perf_counter() - t0}


def run(args) -> int:
    history = {}
    if args.history_from:
        for line in open(args.history_from):
            r = json.loads(line)
            if r["concurrency"] == args.concurrency:
                history[(r["conv"], r["turn"])] = r["text"]
    convs = list(range(args.conversations))
    rows, lock = [], threading.Lock()
    t_start = time.perf_counter()

    def worker(ids):
        for i in ids:
            msgs = []
            for turn, user in enumerate(conversation(i)[:args.turns]):
                msgs.append({"role": "user", "content": user})
                r = request(args.base, msgs, args.timeout)
                r.update(conv=i, turn=turn, concurrency=args.concurrency, n_tokens=len(r["tokens"]))
                with lock:
                    rows.append(r)
                reply = history.get((i, turn), r["text"]) if args.history_from else r["text"]
                msgs.append({"role": "assistant", "content": reply})

    threads = [threading.Thread(target=worker, args=(convs[k::args.concurrency],)) for k in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t_start
    with open(args.out, "a") as fh:
        for r in sorted(rows, key=lambda r: (r["conv"], r["turn"])):
            fh.write(json.dumps({**r, "wall_s": wall}) + "\n")
    bad = [r for r in rows if r["n_tokens"] != 220]
    print(f"c={args.concurrency}: {len(rows)} requests in {wall:.1f}s, {sum(r['n_tokens'] for r in rows) / wall:.1f} tok/s, "
          f"TTFT median {statistics.median(r['ttft_s'] for r in rows):.3f}s, {len(bad)} not 220 tokens", flush=True)
    return 1 if bad else 0


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[(r["concurrency"], r["conv"], r["turn"])] = r
    return out


def first_divergence(a, b) -> int:
    ta, tb = [t["t"] for t in a["tokens"]], [t["t"] for t in b["tokens"]]
    return next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)) if len(ta) != len(tb) else -1)


def compare(args) -> int:
    ref = load(args.reference)
    print("| run | c | requests | exact match | first divergence (median token) | TTFT median ratio | tok/s ratio |")
    print("|---|---|---|---|---|---|---|")
    for path in args.runs:
        other = load(path)
        for c in sorted({k[0] for k in ref}):
            keys = [k for k in ref if k[0] == c and k in other]
            if not keys:
                continue
            same = [k for k in keys if ref[k]["text"] == other[k]["text"]]
            div = [first_divergence(ref[k], other[k]) for k in keys if ref[k]["text"] != other[k]["text"]]
            ttft = statistics.median(other[k]["ttft_s"] for k in keys) / statistics.median(ref[k]["ttft_s"] for k in keys)
            thr_ref = sum(ref[k]["n_tokens"] for k in keys) / ref[keys[0]]["wall_s"]
            thr = sum(other[k]["n_tokens"] for k in keys) / other[keys[0]]["wall_s"]
            print(f"| {path} | {c} | {len(keys)} | {len(same) / len(keys):.3f} | {statistics.median(div) if div else '-'} | "
                  f"{ttft:.3f} | {thr / thr_ref:.3f} |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", default="http://127.0.0.1:30000")
    r.add_argument("--concurrency", type=int, required=True)
    r.add_argument("--conversations", type=int, default=64)
    r.add_argument("--turns", type=int, default=3)
    r.add_argument("--timeout", type=float, default=900)
    r.add_argument("--history-from")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--reference", required=True)
    c.add_argument("runs", nargs="+")
    args = ap.parse_args()
    return run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
