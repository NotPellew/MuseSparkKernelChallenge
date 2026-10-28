#!/usr/bin/env python3
"""Record (and compare) token-exact outputs from a running tiny-Muse server.

Two modes:

  record   drive the server with the judge-shaped load (multi-turn, 220 forced tokens, temperature 0)
           and save every turn's output ids + meta_info to JSON.
             python3 record_client.py --concurrency 1 --out /tmp/c1_passA.json
  compare  two recordings of the SAME prompts -> exact-match rate, first-divergence position,
           position-wise token agreement, and 220-token violations (E15's deliverable).
             python3 record_client.py --compare /tmp/c1_passA.json /tmp/c1_passB.json

Prompts are built exactly like `serving/tools/tiny_muse/client.py`, with ONE deviation that makes
run-to-run comparison valid: the per-turn growth is a fixed `max(8, max_new_tokens)` random block
instead of `max(8, completion_tokens)`, so turn 2..N prompts do not depend on what the model answered.
Every turn records a sha1 of its prompt, and `compare` refuses to compare recordings whose prompt
hashes differ.

The server is started with `--skip-tokenizer-init`, so a response carries `output_ids` (there is no
`text`); `meta_info` carries `completion_tokens`, `ttft`, `cached_tokens` and the speculative-decoding
counters when a drafter is on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request


def post(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def extract_tokens(out: dict):
    ids = out.get("output_ids")
    if ids is None:
        meta = out.get("meta_info") or {}
        ids = meta.get("output_token_ids") or meta.get("output_ids")
    if isinstance(ids, list):
        return [int(x) for x in ids]
    return None


META_KEYS = ("completion_tokens", "prompt_tokens", "ttft", "cached_tokens", "spec_verify_ct",
             "spec_num_correct_drafts", "spec_num_block_accept_tokens", "spec_num_cap_tokens",
             "finish_reason", "input_tokens")


def conversation(base: str, args, rng: random.Random, results: list, idx: int) -> None:
    prompt = [rng.randrange(args.vocab) for _ in range(args.prompt_tokens)]
    growth = max(8, args.max_new_tokens)  # fixed: prompts must be identical on every pass
    for turn in range(args.turns):
        sha = hashlib.sha1(",".join(map(str, prompt)).encode()).hexdigest()[:16]
        rec = {"req": idx, "turn": turn, "prompt_len": len(prompt), "prompt_sha1": sha}
        t0 = time.perf_counter()
        out = None
        for attempt in range(2):
            try:
                out = post(f"{base}/generate",
                           {"input_ids": prompt,
                            "sampling_params": {"max_new_tokens": args.max_new_tokens,
                                                "ignore_eos": True,
                                                "temperature": args.temperature,
                                                "top_p": 1.0},
                            "return_logprob": False},
                           args.timeout)
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")[:300]
                rec["error"] = f"HTTP {exc.code}: {body}"
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0)
        rec["wall_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        if out is not None:
            tokens = extract_tokens(out)
            meta = out.get("meta_info") or {}
            rec["tokens"] = tokens
            rec["n_tokens"] = len(tokens) if tokens is not None else meta.get("completion_tokens")
            rec["meta"] = {k: meta.get(k) for k in META_KEYS if k in meta}
            if tokens is None:  # a tokenizer-backed server: keep a text fingerprint instead
                rec["text_sha1"] = hashlib.sha1(str(out.get("text", "")).encode()).hexdigest()[:16]
            rec.pop("error", None)
        results.append(rec)
        prompt = (prompt + [rng.randrange(args.vocab) for _ in range(growth)]
                  + [rng.randrange(args.vocab) for _ in range(args.user_block)])


def do_record(args) -> int:
    base = args.url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/health_generate", timeout=30) as r:
            r.read()
    except Exception as exc:  # noqa: BLE001
        print(f"[record] server not reachable at {base}: {type(exc).__name__}: {exc}")
        return 2
    results: list = []
    t0 = time.perf_counter()
    threads = [threading.Thread(target=conversation,
                                args=(base, args, random.Random(args.seed + i), results, i))
               for i in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    results.sort(key=lambda r: (r["req"], r["turn"]))
    doc = {"url": base, "concurrency": args.concurrency, "turns": args.turns,
           "max_new_tokens": args.max_new_tokens, "prompt_tokens": args.prompt_tokens,
           "user_block": args.user_block, "vocab": args.vocab, "seed": args.seed,
           "temperature": args.temperature, "wall_s": round(wall, 2),
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "records": results}
    with open(args.out, "w") as fh:
        json.dump(doc, fh, indent=1)
    ok = sum(1 for r in results if "tokens" in r and r.get("n_tokens") == args.max_new_tokens)
    bad = [r for r in results if "error" in r or r.get("n_tokens") != args.max_new_tokens]
    tokens = sum(r.get("n_tokens") or 0 for r in results)
    print(f"[record] c={args.concurrency} {len(results)} turns in {wall:.1f}s, {tokens} tokens "
          f"({tokens / wall:.1f} tok/s aggregate), exact-{args.max_new_tokens}: {ok}/{len(results)}")
    for r in bad[:6]:
        print(f"[record]   BAD req {r['req']} turn {r['turn']}: n={r.get('n_tokens')} "
              f"{(r.get('error') or '')[:120]}")
    if bad:
        print(f"[record] {len(bad)} turn(s) did not return exactly {args.max_new_tokens} tokens")
    print(f"[record] wrote {args.out}")
    return 0 if not bad else 1


def prefix_len(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def do_compare(paths: list[str]) -> int:
    a, b = (json.load(open(p)) for p in paths)
    for key in ("concurrency", "turns", "max_new_tokens", "seed"):
        if a.get(key) != b.get(key):
            print(f"[compare] REFUSED: {key} differs ({a.get(key)} vs {b.get(key)}) -> not the same workload")
            return 2
    ia = {(r["req"], r["turn"]): r for r in a["records"]}
    ib = {(r["req"], r["turn"]): r for r in b["records"]}
    if set(ia) != set(ib):
        print(f"[compare] REFUSED: different (req, turn) sets")
        return 2
    pairs, mismatch = [], []
    for key in sorted(ia):
        ra, rb = ia[key], ib[key]
        if ra["prompt_sha1"] != rb["prompt_sha1"]:
            mismatch.append(key)
            continue
        ta, tb = ra.get("tokens"), rb.get("tokens")
        if ta is None or tb is None:
            if ra.get("text_sha1") and rb.get("text_sha1"):
                pairs.append({"key": key, "exact": ra["text_sha1"] == rb["text_sha1"], "plen": None,
                              "agreement": None, "la": None, "lb": None})
            continue
        n = max(len(ta), len(tb))
        agree = sum(1 for x, y in zip(ta, tb) if x == y) / n if n else 1.0
        pairs.append({"key": key, "exact": ta == tb, "plen": prefix_len(ta, tb), "agreement": agree,
                      "la": len(ta), "lb": len(tb)})
    if mismatch:
        print(f"[compare] REFUSED: prompts differ on {len(mismatch)} (req,turn) pairs "
              f"(e.g. {mismatch[:3]}) -> the two passes did not send the same input")
        return 2
    print(f"[compare] c={a['concurrency']} turns={a['turns']} max_new_tokens={a['max_new_tokens']} "
          f"seed={a['seed']}: {len(pairs)} comparable turns")
    print(f"{'turn':>4} {'pairs':>5} {'exact':>6} {'exact%':>6} {'prefix_med':>10} {'agree%':>7} "
          f"{'len_mismatch':>12}")
    by_turn: dict[int, list] = {}
    for p in pairs:
        by_turn.setdefault(p["key"][1], []).append(p)
    for turn in sorted(by_turn):
        ps = by_turn[turn]
        ex = sum(1 for p in ps if p["exact"])
        pref = [p["plen"] for p in ps if p["plen"] is not None]
        ag = [p["agreement"] for p in ps if p["agreement"] is not None]
        lm = sum(1 for p in ps if p["la"] is not None and p["la"] != p["lb"])
        print(f"{turn:>4} {len(ps):>5} {ex:>6} {100 * ex / len(ps):>5.1f}% "
              f"{(sorted(pref)[len(pref) // 2] if pref else -1):>10} "
              f"{(100 * sum(ag) / len(ag) if ag else float('nan')):>6.1f}% {lm:>12}")
    ex = sum(1 for p in pairs if p["exact"])
    ag = [p["agreement"] for p in pairs if p["agreement"] is not None]
    div = [p["plen"] for p in pairs if p["plen"] is not None]
    print(f"\n[compare] token-exact agreement: {ex}/{len(pairs)} = {100 * ex / max(1, len(pairs)):.2f}%")
    print(f"[compare] position-wise agreement: {100 * sum(ag) / len(ag) if ag else float('nan'):.2f}%")
    print(f"[compare] first divergence at token: min {min(div) if div else '-'}, "
          f"median {sorted(div)[len(div) // 2] if div else '-'}, "
          f"max {max(div) if div else '-'} (of {a['max_new_tokens']})")
    print("[compare] reading: 100% exact = stock is bit-deterministic here and our patch must be too; "
          "a lower rate is the tolerance budget the serving gate gives us.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--user-block", type=int, default=48)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs=2, default=None, metavar=("A.json", "B.json"))
    args = ap.parse_args(argv)
    if args.compare:
        return do_compare(args.compare)
    if not args.out:
        ap.error("--out is required for recording")
    return do_record(args)


if __name__ == "__main__":
    sys.exit(main())
