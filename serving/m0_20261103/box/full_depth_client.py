#!/usr/bin/env python3
"""Full-depth stock vs candidate agreement client (R-K item 5; 8xH200 only, NOT part of the single-GPU batch; NOT RUN).

Started by full_depth_8gpu.sh against a running server with the judge's flags. Every subcommand exits nonzero on any
problem, so nothing here can pass by omission:
  run      deterministic agentic-coding conversations at one concurrency, in three classes: short; long2k (the first turn
           carries a module past the 2,048-token sliding window); long16k (past one 16,384-token prefill chunk). Exactly
           220 tokens per request (temperature 0, ignore_eos); streams to time TTFT and reads usage.prompt_tokens to verify
           each long class's length. One JSONL row per (concurrency, class, conversation, turn). --history-from
           teacher-forces earlier turns with the reference run's replies, so every arm sees the same prompts. Exit 1 on any
           worker error, missing row, reply without 220 tokens (usage and logprobs), or long prompt shorter than its class.
  compare  the REQUIRED inventory (every rung in --rungs x plan(c) x each class's turns) must be present exactly once
           in the reference and in every run, each request with 220 usage tokens and a 220-entry logprob array, a finite
           positive TTFT and (long classes, first turn) its minimum prompt length. Exit 1 on any gap (empty or
           identically incomplete evidence included), any text mismatch, or a TTFT p90 ratio above 2 at any rung:
           overall, per class (short / long2k / long16k) and per first-turn / later-turn group. A rung subset prints
           COMPARE PARTIAL, never PASS. Prints exact-match share, first divergence, TTFT p50 / p90 per group, throughput.
  layers   reads a server log: exit 1 unless every EP rank (expert offsets 0, 32, ..., 224) logged exactly --layers
           fast-path layers of --variant (m0b by default; full_depth_8gpu.sh passes its candidate) and no stock
           fallback, and the log has no Traceback; --expect none (stock arms): no fast-MoE line at all.
  pairs    (round 13, Kimi B-R12-2; REPORT ONLY in full_depth_8gpu.sh) stock A (--reference), stock B, candidate 1 and
           candidate 2, every run teacher-forced from stock A: per rung and for each pair (stock A / stock B, candidate 1 /
           candidate 2, each candidate / stock A) the exact-request agreement, the token-level agreement (identical
           tokens / all), the median first divergence; and the FLIPS: requests where exactly one of the two candidate
           runs matches stock A. Evidence problems (the compare inventory and 220-token checks) exit 1.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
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
# class -> (chars of synthetic module in the first turn, minimum verified prompt tokens of the first turn, turns)
CLASSES = {"short": (0, 0, 3), "long2k": (12_000, 2_100, 3), "long16k": (72_000, 16_500, 2)}
OFFSETS = tuple(range(0, 256, 32))
RUNGS = (1, 4, 16, 32)
TTFT_P90_MAX = 2.0   # the judge: TTFT at most 2x stock at each load


def synthetic_module(n_chars: int, seed: int) -> str:
    """Deterministic Python-looking text (not tuned to any judge data)."""
    rnd, parts, total, i = random.Random(seed), [], 0, 0
    while total < n_chars:
        a, b = rnd.randint(2, 999), rnd.randint(2, 999)
        block = (f"def handler_{seed}_{i}(items, limit={a}):\n"
                 f"    \"\"\"Keep the items above {b}, sorted, at most limit of them.\"\"\"\n"
                 f"    kept = [x for x in items if x > {b}]\n"
                 f"    return sorted(kept)[:limit]\n\n")
        parts.append(block)
        total += len(block)
        i += 1
    return "".join(parts)


def conversation(cls: str, i: int) -> list:
    chars, _, turns = CLASSES[cls]
    task = TASKS[i % len(TASKS)]
    if cls == "short":
        first = f"Conversation {i}. Write a Python function for {task}. Keep it short."
    else:
        first = (f"Conversation {i} ({cls}). Here is a module from our repository:\n```python\n"
                 f"{synthetic_module(chars, 1000 * i + len(cls))}```\n"
                 f"Find the handler with the largest threshold, explain it in two sentences, then write {task}.")
    return ([first] + FOLLOWUPS)[:turns]


def plan(concurrency: int) -> list:
    """(class, conversation index) pairs for one concurrency."""
    n = {"short": max(8, 2 * concurrency), "long2k": max(4, concurrency), "long16k": max(2, concurrency // 4)}
    return [(cls, i) for cls in CLASSES for i in range(n[cls])]


def request(base: str, messages: list, timeout: float) -> dict:
    body = json.dumps({"model": "default", "messages": messages, "max_tokens": 220, "temperature": 0, "ignore_eos": True,
                       "stream": True, "stream_options": {"include_usage": True}, "logprobs": True,
                       "top_logprobs": 1}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, text, tokens, usage = None, [], [], {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {}).get("content") or ""
                if delta and ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(delta)
                for lp in (choice.get("logprobs") or {}).get("content") or []:
                    tokens.append({"t": lp.get("token"), "lp": lp.get("logprob")})
    return {"text": "".join(text), "tokens": tokens, "ttft_s": ttft, "latency_s": time.perf_counter() - t0,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}


def run(args) -> int:
    history = {}
    if args.history_from:
        for line in open(args.history_from):
            r = json.loads(line)
            if r["concurrency"] == args.concurrency:
                history[(r["cls"], r["conv"], r["turn"])] = r["text"]
    items = plan(args.concurrency)
    rows, errors, lock = [], [], threading.Lock()
    t_start = time.perf_counter()

    def worker(mine):
        try:
            for cls, i in mine:
                msgs = []
                for turn, user in enumerate(conversation(cls, i)):
                    msgs.append({"role": "user", "content": user})
                    r = request(args.base, msgs, args.timeout)
                    r.update(cls=cls, conv=i, turn=turn, concurrency=args.concurrency)
                    with lock:
                        rows.append(r)
                    reply = history[(cls, i, turn)] if args.history_from else r["text"]  # KeyError: missing reference
                    msgs.append({"role": "assistant", "content": reply})
        except Exception as exc:  # noqa: BLE001 - every worker error fails the run below
            with lock:
                errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(items[k::args.concurrency],)) for k in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t_start
    with open(args.out, "a") as fh:
        for r in sorted(rows, key=lambda r: (r["cls"], r["conv"], r["turn"])):
            fh.write(json.dumps({**r, "wall_s": wall}) + "\n")
    expected = sum(CLASSES[cls][2] for cls, _ in items)
    problems = [f"worker error: {e}" for e in errors]
    if len(rows) != expected:
        problems.append(f"{len(rows)} rows, expected {expected}")
    for r in rows:
        tag = f"{r['cls']}/{r['conv']}/{r['turn']}"
        if r["completion_tokens"] != 220 or len(r["tokens"]) != 220:
            problems.append(f"{tag}: {r['completion_tokens']} completion tokens, {len(r['tokens'])} logprob tokens (want 220)")
        need = CLASSES[r["cls"]][1]
        if r["turn"] == 0 and need and not (r["prompt_tokens"] or 0) >= need:
            problems.append(f"{tag}: first-turn prompt {r['prompt_tokens']} tokens < {need}")
        if r["ttft_s"] is None:
            problems.append(f"{tag}: no streamed content (no TTFT)")
    ok_rows = [r for r in rows if r["ttft_s"] is not None]
    print(f"c={args.concurrency}: {len(rows)}/{expected} requests in {wall:.1f}s, "
          f"{sum(r['completion_tokens'] or 0 for r in rows) / wall:.1f} tok/s, TTFT median "
          f"{statistics.median(r['ttft_s'] for r in ok_rows) if ok_rows else float('nan'):.3f}s, {len(problems)} problems", flush=True)
    for p in problems[:20]:
        print(f"  RUN PROBLEM {p}", flush=True)
    return 1 if problems else 0


def load(path) -> dict:
    out = {}
    for line in open(path):
        r = json.loads(line)
        key = (r["concurrency"], r["cls"], r["conv"], r["turn"])
        if key in out:
            raise SystemExit(f"{path}: duplicate request {key}")
        out[key] = r
    return out


def required_keys(rungs) -> set:
    return {(c, cls, i, turn) for c in rungs for cls, i in plan(c) for turn in range(CLASSES[cls][2])}


def evidence_problems(name: str, rows: dict, required: set) -> list:
    """H-R3-1: exactly the required requests, each complete: 220 usage tokens, a 220-entry logprob array, a finite
    positive TTFT, and a long-class first prompt of at least its minimum length."""
    why = []
    missing, extra = required - set(rows), set(rows) - required
    if not rows:
        why.append(f"{name}: empty evidence")
    if missing:
        why.append(f"{name}: {len(missing)} of {len(required)} required requests missing, e.g. {sorted(missing)[:3]}")
    if extra:
        why.append(f"{name}: {len(extra)} requests outside the required inventory, e.g. {sorted(extra)[:3]}")
    for k in sorted(required & set(rows)):
        r = rows[k]
        t = r.get("ttft_s")
        if r.get("completion_tokens") != 220 or len(r.get("tokens") or []) != 220:
            why.append(f"{name} {k}: {r.get('completion_tokens')} usage tokens, {len(r.get('tokens') or [])} logprob tokens (want 220)")
        if not (isinstance(t, (int, float)) and math.isfinite(t) and t > 0):
            why.append(f"{name} {k}: invalid TTFT {t!r}")
        need = CLASSES[k[1]][1]
        if k[3] == 0 and need and not (r.get("prompt_tokens") or 0) >= need:
            why.append(f"{name} {k}: first-turn prompt {r.get('prompt_tokens')} tokens < {need}")
    return why


def p90(values) -> float:
    v = sorted(values)
    return v[max(0, math.ceil(0.9 * len(v)) - 1)] if v else math.nan


def ttft_groups(keys) -> dict:
    """The TTFT gate's groups at one rung: overall, per class, per first / later turn."""
    groups = {"overall": list(keys)}
    for cls in CLASSES:
        groups[f"class {cls}"] = [k for k in keys if k[1] == cls]
    groups["first turns"] = [k for k in keys if k[3] == 0]
    groups["later turns"] = [k for k in keys if k[3] > 0]
    return {g: ks for g, ks in groups.items() if ks}


def first_divergence(a, b) -> int:
    ta, tb = [t["t"] for t in a["tokens"]], [t["t"] for t in b["tokens"]]
    return next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))


def compare(args) -> int:
    rungs = tuple(int(x) for x in str(args.rungs).split(",")) if getattr(args, "rungs", None) else RUNGS
    required = required_keys(rungs)
    ref = load(args.reference)
    problems = evidence_problems("reference", ref, required)
    print("| run | c | requests | exact match | first divergence (median token) | worst TTFT p90 ratio (group) | tok/s ratio |")
    print("|---|---|---|---|---|---|---|")
    for path in args.runs:
        other = load(path)
        problems += evidence_problems(path, other, required)
        for c in rungs:
            keys = sorted(k for k in required if k[0] == c and k in ref and k in other)
            if not keys:
                problems.append(f"{path} c={c}: no comparable requests")
                continue
            diff = [k for k in keys if ref[k]["text"] != other[k]["text"]]
            div = [first_divergence(ref[k], other[k]) for k in diff]
            ratios = {}
            for g, ks in ttft_groups(keys).items():
                rv = [ref[k]["ttft_s"] for k in ks if isinstance(ref[k].get("ttft_s"), (int, float))]
                ov = [other[k]["ttft_s"] for k in ks if isinstance(other[k].get("ttft_s"), (int, float))]
                ratios[g] = p90(ov) / p90(rv) if rv and ov and p90(rv) > 0 else math.nan
                if not (math.isfinite(ratios[g]) and ratios[g] <= TTFT_P90_MAX):
                    problems.append(f"{path} c={c}: TTFT p90 ratio {ratios[g]:.3f} in group '{g}' (limit {TTFT_P90_MAX})")
            if diff:
                problems.append(f"{path} c={c}: {len(diff)} text mismatches of {len(keys)}")
            worst_g = max(ratios, key=lambda g: ratios[g] if math.isfinite(ratios[g]) else math.inf)
            thr_ref = sum(ref[k]["completion_tokens"] or 0 for k in keys) / ref[keys[0]]["wall_s"]
            thr = sum(other[k]["completion_tokens"] or 0 for k in keys) / other[keys[0]]["wall_s"]
            print(f"| {path} | {c} | {len(keys)} | {1 - len(diff) / len(keys):.3f} | {statistics.median(div) if div else '-'} | "
                  f"{ratios[worst_g]:.3f} ({worst_g}) | {thr / thr_ref:.3f} |")
    for p in problems[:40]:
        print(f"COMPARE PROBLEM {p}")
    full = tuple(sorted(rungs)) == RUNGS
    verdict = ("PASS" if full else "PARTIAL") if not problems else "FAIL"
    print(f"COMPARE {verdict}" + ("" if full else f" (rungs {rungs} only: never a full PASS)"))
    return 0 if not problems else 1


def agreement(a: dict, b: dict, keys: list) -> dict:
    """Round 13: exact-request agreement, token-level agreement and divergences of run b vs run a over keys."""
    same = [k for k in keys if a[k]["text"] == b[k]["text"]]
    tok_same = tok_all = 0
    div = []
    for k in keys:
        ta, tb = [t["t"] for t in a[k]["tokens"]], [t["t"] for t in b[k]["tokens"]]
        tok_all += max(len(ta), len(tb))
        tok_same += sum(1 for x, y in zip(ta, tb) if x == y)
        if a[k]["text"] != b[k]["text"]:
            div.append(first_divergence(a[k], b[k]))
    return {"requests": len(keys), "exact": len(same), "exact_share": len(same) / len(keys) if keys else math.nan,
            "token_share": tok_same / tok_all if tok_all else math.nan, "first_divergence_median": statistics.median(div) if div else None,
            "first_divergence_min": min(div) if div else None, "differing": sorted(set(keys) - set(same))}


def pairs(args) -> int:
    """Round 13 (report only): stock A/A next to candidate A/A per rung, plus the candidate runs' pass / fail flips."""
    rungs = tuple(int(x) for x in str(args.rungs).split(",")) if getattr(args, "rungs", None) else RUNGS
    required = required_keys(rungs)
    runs = {"stock_a": load(args.reference), "stock_b": load(args.stock_b), "cand1": load(args.cand1), "cand2": load(args.cand2)}
    problems = []
    for name, rows in runs.items():
        problems += evidence_problems(name, rows, required)
    pair_list = (("stock_a", "stock_b"), ("cand1", "cand2"), ("stock_a", "cand1"), ("stock_a", "cand2"))
    print("| c | pair | requests | exact match | token agreement | first divergence (median / min token) |")
    print("|---|---|---|---|---|---|")
    report = {"rungs": {}, "problems": problems}
    flips_total = 0
    for c in rungs:
        keys = sorted(k for k in required if k[0] == c and all(k in r for r in runs.values()))
        if not keys:
            problems.append(f"c={c}: no request present in all four runs")
            continue
        rec = {}
        for x, y in pair_list:
            g = agreement(runs[x], runs[y], keys)
            rec[f"{x}/{y}"] = {k: v for k, v in g.items() if k != "differing"}
            print(f"| {c} | {x} / {y} | {g['requests']} | {g['exact_share']:.3f} | {g['token_share']:.4f} | "
                  f"{g['first_divergence_median']} / {g['first_divergence_min']} |")
        flips = [k for k in keys if (runs["cand1"][k]["text"] == runs["stock_a"][k]["text"])
                 != (runs["cand2"][k]["text"] == runs["stock_a"][k]["text"])]
        flips_total += len(flips)
        rec["flips"] = {"count": len(flips), "examples": [list(k) for k in flips[:5]]}
        report["rungs"][str(c)] = rec
        print(f"| {c} | candidate pass / fail flips vs stock A | {len(keys)} | {len(flips)} requests | - | - |")
    print(f"PAIRS (report only) flips {flips_total}; candidate A/A exact per rung "
          + ", ".join(f"c={c}: {r['cand1/cand2']['exact_share']:.3f}" for c, r in report["rungs"].items())
          + "; stock A/A exact per rung " + ", ".join(f"c={c}: {r['stock_a/stock_b']['exact_share']:.3f}" for c, r in report["rungs"].items()))
    if getattr(args, "json", None):
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)
    for p in problems[:40]:
        print(f"PAIRS PROBLEM {p}")
    return 0 if not problems else 1


def layers(args) -> int:
    text = open(args.log, errors="replace").read()
    variant = re.escape(getattr(args, "variant", None) or "m0b")
    fast = re.findall(rf"\[fast-moe {variant}\] experts@(\d+): fast path", text)
    stock = re.findall(rf"\[fast-moe {variant}\] experts@([^:]+): stock Marlin", text)
    problems = []
    if "Traceback" in text:
        problems.append("server log has a Traceback")
    if args.expect == "none":
        if "[fast-moe" in text:
            problems.append("a stock arm logged fast-MoE lines")
    else:
        counts = collections.Counter(int(o) for o in fast)
        if stock:
            problems.append(f"{len(stock)} stock fallbacks (offsets {sorted(set(stock))[:8]})")
        for o in OFFSETS:
            if counts[o] != args.layers:
                problems.append(f"expert offset {o}: {counts[o]} fast-path layers, want {args.layers}")
        if set(counts) - set(OFFSETS):
            problems.append(f"unexpected offsets {sorted(set(counts) - set(OFFSETS))}")
    print(f"LAYERS expect={args.expect}: {len(fast)} fast-path lines, {len(stock)} stock fallbacks -> "
          f"{'PASS' if not problems else 'FAIL'}")
    for p in problems:
        print(f"  LAYERS PROBLEM {p}")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", default="http://127.0.0.1:30000")
    r.add_argument("--concurrency", type=int, required=True)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--history-from")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--reference", required=True)
    c.add_argument("--rungs", default=None, help="comma list; default 1,4,16,32 (a subset prints PARTIAL, never PASS)")
    c.add_argument("runs", nargs="+")
    lg = sub.add_parser("layers")
    lg.add_argument("--log", required=True)
    lg.add_argument("--expect", choices=("fast", "none"), required=True)
    lg.add_argument("--layers", type=int, default=60)
    lg.add_argument("--variant", default="m0b", help="the candidate's log tag, e.g. m0c")
    pr = sub.add_parser("pairs")
    pr.add_argument("--reference", required=True)
    pr.add_argument("--stock-b", required=True)
    pr.add_argument("--cand1", required=True)
    pr.add_argument("--cand2", required=True)
    pr.add_argument("--rungs", default=None)
    pr.add_argument("--json", default=None)
    args = ap.parse_args()
    return {"run": run, "compare": compare, "layers": layers, "pairs": pairs}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
