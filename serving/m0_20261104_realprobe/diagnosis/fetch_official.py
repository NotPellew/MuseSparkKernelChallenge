#!/usr/bin/env python3
"""DIAGNOSIS ONLY (2026-11-04, T3's fallback diagnosis): read a few real-weight slices from the OFFICIAL gated repo with the
local token, for CPU emulation on this PC. Nothing here runs on a box or changes a sealed file.

  python3 -I serving/m0_20261104_realprobe/diagnosis/fetch_official.py --out /var/tmp/rp_diag_w_XXXX

The token is read from ~/.cache/huggingface/token into memory and sent ONLY on the HEAD resolve request to huggingface.co
for the official repo (never to the CDN, never logged, never printed). Every request is content-address checked by
box/hfrange.py's own Client (X-Linked-Etag == the pinned official oid, size, Xet hash; CDN 206 ETag, exact Content-Range).
Hard byte cap 2.0e9 (T3: at most 3 GB). The slices are deleted after the emulation (diagnosis/README in DIAGNOSIS_fallback.md).
"""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
spec = importlib.util.spec_from_file_location("hfrange", PROBE / "box/hfrange.py")
hf = importlib.util.module_from_spec(spec)
sys.modules["hfrange"] = hf   # dataclasses resolve the module by name
spec.loader.exec_module(hf)
CAP = 2_000_000_000
ESZ = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}
PFX = "model.language_model.layers"
FULL = [(1, 0), (59, 6)]                      # (layer, rank): whole 32-expert slices (T128 row failures on the box)
SINGLE = [(59, 64 + 17), (31, 96 + 26), (31, 192 + 13)]   # (layer, global expert): the three iso32 expert-gate failures
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2")
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")


def plan(tm: dict) -> list:
    items = []
    for L in sorted({L for L, _ in FULL} | {L for L, _ in SINGLE}):
        for s in SMALL:
            t = tm[f"{PFX}.{L}.mlp.experts.{s}"]
            items.append({"id": f"L{L}.{s}", "file": t["file"], "start": t["start"], "end": t["end"], "dtype": t["dtype"], "shape": t["shape"]})
    rows = [(L, 32 * r, 32 * r + 32, f"L{L}.r{r}") for L, r in FULL] + [(L, e, e + 1, f"L{L}.e{e}") for L, e in SINGLE]
    for L, a, b, tag in rows:
        for s in BIG:
            t = tm[f"{PFX}.{L}.mlp.experts.{s}"]
            per = ESZ[t["dtype"]]
            for d in t["shape"][1:]:
                per *= d
            items.append({"id": f"{tag}.{s}", "file": t["file"], "start": t["start"] + a * per, "end": t["start"] + b * per,
                          "dtype": t["dtype"], "shape": [b - a] + t["shape"][1:]})
    return items


class _TokenConn:
    """Adds the token to HEAD /<official repo>/resolve/... on huggingface.co only."""

    def __init__(self, conn, host, prefix, token):
        self._c, self._host, self._prefix, self._token = conn, host, prefix, token

    def request(self, method, url, body=None, headers=None):
        h = dict(headers or {})
        if method == "HEAD" and self._host == hf.HF_HOST and url.startswith(self._prefix):
            h["Authorization"] = "Bearer " + self._token
        return self._c.request(method, url, body=body, headers=h)

    def getresponse(self):
        return self._c.getresponse()

    def close(self):
        return self._c.close()


class OfficialClient(hf.Client):
    def __init__(self, *a, token: str, **k):
        super().__init__(*a, **k)
        self._token = token

    def _conn(self, scheme, host, port):
        c = super()._conn(scheme, host, port)
        return _TokenConn(c, host, f"/{self.repo}/resolve/", self._token)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if not str(out).startswith("/var/tmp/rp_diag_w_"):
        raise SystemExit("--out must be a fresh /var/tmp/rp_diag_w_* directory (outside the repo)")
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((PROBE / "manifest/PINNED_MANIFEST.json").read_text())
    tm = json.loads((PROBE / "manifest/tensor_map.json").read_text())["tensors"]
    items = plan(tm)
    total = sum(i["end"] - i["start"] for i in items)
    print(f"plan: {len(items)} items, {total} B ({total / 1e9:.3f} GB), cap {CAP}", flush=True)
    if total > CAP:
        raise SystemExit("plan above the cap")
    token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    if not token:
        raise SystemExit("no local token")
    off = man["official"]
    logf = open(HERE / "fetch_official_requests.jsonl", "a", buffering=1)
    cl = OfficialClient(off["repo"], off["sha"], hf.load_pins(man), hf.Budget(CAP), log=lambda r: logf.write(json.dumps(r) + "\n"), rps=4.0, token=token)
    del token
    for it in items:
        p = out / f"{it['id']}.bin"
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            for a in range(it["start"], it["end"], 64 << 20):
                b = min(it["end"], a + (64 << 20))

                def sink(o, blk, base=it["start"]):
                    os.pwrite(fd, blk, o - base)
                got = cl.fetch_range(it["file"], a, b - 1, sink, item=it["id"])
                if got != b - a:
                    raise SystemExit(f"short read {it['id']}")
        finally:
            os.close(fd)
        print(f"  {it['id']}: {it['end'] - it['start']} B", flush=True)
    (out / "index.json").write_text(json.dumps(items, indent=1))
    print(f"done: {cl.budget.used} B read; stats {cl.stats}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
