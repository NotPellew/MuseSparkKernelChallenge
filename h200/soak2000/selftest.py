#!/usr/bin/env python3
"""Small real CUDA ordering-race fixture, using soak.py's unchanged engine/checks.

The buggy input writer runs on an unrelated stream without an event dependency.
The graph delays then reads that buffer. With a device sync after every replay,
the copy finishes before the delayed read. Queuing launches lets later copies
overwrite inputs before earlier graph reads. Only the test deliberately violates
the stream contract. No custom extensions, unbounded spin or device deadlock.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import soak


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    draws = [{"x": torch.full((256,), float(j + 1), device="cuda")} for j in range(16)]
    info = [{"input": j, "variant": "generated"} for j in range(16)]

    def check(data, out):
        return bool(torch.equal(out, data["x"])), "toy exact identity"

    prob = SimpleNamespace(track="toy", collect=None, check_nargs=2,
                           ref=SimpleNamespace(check_implementation=check))

    class Toy:
        @staticmethod
        def call(data):
            torch.cuda._sleep(2_000_000)  # finite ~millisecond; copies are much shorter
            return data["x"].clone()

    params = SimpleNamespace(inputs=16, replays=200, ring=64, synced_repeats=3, flush_mb=0)
    clean = soak.run_shape(prob, Toy(), None, {}, 0, params, args.out, draws=draws, info=info)
    writer = torch.cuda.Stream()

    def unordered_copy(dst, src):
        with torch.cuda.stream(writer):
            # Real missing ordering: never wait on the reader or publish an event.
            torch.cuda._sleep(100_000)
            dst["x"].copy_(src["x"], non_blocking=True)

    race = soak.run_shape(prob, Toy(), None, {}, 1, params, args.out,
                          draws=draws, info=info, copy_fn=unordered_copy)

    # Exercise the second captured graph and snapshots of mutable cache writes.
    cache_draws = [{**d, "cache": torch.zeros_like(d["x"]), "config": {}} for d in draws]

    class CacheToy:
        @staticmethod
        def call(data):
            data["cache"].copy_(data["x"] * 2)
            return data["x"] + 1

    def collect(data, out):
        return torch.cat([out.view(torch.uint8), data["cache"].view(torch.uint8)])

    def unpack(raw, cfg):
        return list(raw.view(torch.float32).chunk(2))

    def check_cache(data, raw):
        out, cache = unpack(raw, {})
        return bool(torch.equal(out, data["x"] + 1) and torch.equal(cache, data["x"] * 2)), "toy output and cache"

    cache_prob = SimpleNamespace(track="toy", collect=collect, check_nargs=2,
                                 ref=SimpleNamespace(check_implementation=check_cache, unpack=unpack))
    params.ring = 67  # non-multiple of K, plus a partial final drain
    cache_result = soak.run_shape(cache_prob, CacheToy(), None, {}, 2, params, args.out,
                                  draws=cache_draws, info=info)

    class NanToy:
        @staticmethod
        def call(data):
            out = data["x"].clone()
            out[:128].fill_(float("nan"))
            out[128:].fill_(float("inf"))
            return out

    nan_result = soak.run_shape(prob, NanToy(), None, {}, 3, params, args.out, draws=draws, info=info)
    passed = (clean["verdict"] == "PASS" and cache_result["verdict"] == "PASS"
              and race["verdict"] == "FAIL" and race["mismatches"] > 0 and race["check_fail_count"] > 0
              and race["spread_fail_count"] > 0 and race["synced_check_fail_count"] == 0
              and nan_result["verdict"] == "FAIL" and nan_result["nonfinite_outputs"] == 248
              and nan_result["mismatches"] == 200 and nan_result["nan_count"] == 248 * 128
              and nan_result["inf_count"] == 248 * 128)
    result = {"verdict": "PASS" if passed else "FAIL", "clean": clean, "racy": race,
              "collected_cache": cache_result, "nan": nan_result,
              "scope": "real unordered CUDA copy/read fixture; not a proof of detecting every intra-kernel race"}
    soak.write_json(args.out / "summary.json", result)
    print(json.dumps({"selftest": result["verdict"], "clean_mismatches": clean["mismatches"],
                      "racy_mismatches": race["mismatches"], "racy_check_fail": race["check_fail_count"],
                      "racy_spread_fail": race["spread_fail_count"],
                      "racy_synced_check_fail": race["synced_check_fail_count"],
                      "collected_cache": cache_result["verdict"],
                      "nonfinite_detected": nan_result["verdict"] == "FAIL",
                      "nan_count": nan_result["nan_count"], "inf_count": nan_result["inf_count"]}), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
