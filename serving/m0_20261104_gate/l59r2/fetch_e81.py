#!/usr/bin/env python3
"""L59.r2 analysis (2026-11-04, local CPU only): read layer 59's small tensors and global expert 81 (rank 2, local 17) from
the OFFICIAL repo with the local token, for a CPU trace of the iso32 row. Same client and token rule as
serving/m0_20261104_realprobe/diagnosis/fetch_official.py (token read into memory, sent ONLY on the HEAD resolve to
huggingface.co for the official repo; never printed or logged). Every request goes through box/hfrange.py's
content-address checks. Hard cap 1.0e8 bytes (T3: at most 2 GB). The slices are deleted after the trace.
  python3 -I serving/m0_20261104_gate/l59r2/fetch_e81.py --out /var/tmp/l59r2_w_XXXX"""
from __future__ import annotations
import argparse, importlib.util, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROBE = HERE.parents[1] / "m0_20261104_realprobe"
spec = importlib.util.spec_from_file_location("hfrange", PROBE / "box/hfrange.py")
hf = importlib.util.module_from_spec(spec)
sys.modules["hfrange"] = hf
spec.loader.exec_module(hf)
CAP = 100_000_000
ESZ = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}
PFX = "model.language_model.layers"
L, E = 59, 81
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2")
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")


def plan(tm):
    items = []
    for s in SMALL:
        t = tm[f"{PFX}.{L}.mlp.experts.{s}"]
        items.append({"id": f"L{L}.{s}", "file": t["file"], "start": t["start"], "end": t["end"], "dtype": t["dtype"], "shape": t["shape"]})
    for s in BIG:
        t = tm[f"{PFX}.{L}.mlp.experts.{s}"]
        per = ESZ[t["dtype"]]
        for d in t["shape"][1:]:
            per *= d
        items.append({"id": f"L{L}.e{E}.{s}", "file": t["file"], "start": t["start"] + E * per, "end": t["start"] + (E + 1) * per,
                      "dtype": t["dtype"], "shape": [1] + t["shape"][1:]})
    return items


class _TokenConn:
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
    def __init__(self, *a, token, **k):
        super().__init__(*a, **k)
        self._token = token

    def _conn(self, scheme, host, port):
        return _TokenConn(super()._conn(scheme, host, port), host, f"/{self.repo}/resolve/", self._token)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if not str(out).startswith("/var/tmp/l59r2_w_"):
        raise SystemExit("--out must be a fresh /var/tmp/l59r2_w_* directory (outside the repo)")
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((PROBE / "manifest/PINNED_MANIFEST.json").read_text())
    tm = json.loads((PROBE / "manifest/tensor_map.json").read_text())["tensors"]
    items = plan(tm)
    total = sum(i["end"] - i["start"] for i in items)
    print(f"plan: {len(items)} items, {total} B, cap {CAP}", flush=True)
    if total > CAP:
        raise SystemExit("plan above the cap")
    token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    if not token:
        raise SystemExit("no local token")
    off = man["official"]
    logf = open(HERE / "fetch_requests.jsonl", "a", buffering=1)
    cl = OfficialClient(off["repo"], off["sha"], hf.load_pins(man), hf.Budget(CAP), log=lambda r: logf.write(json.dumps(r) + "\n"), rps=4.0, token=token)
    del token
    for it in items:
        fd = os.open(out / f"{it['id']}.bin", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            def sink(o, blk, base=it["start"]):
                os.pwrite(fd, blk, o - base)
            if cl.fetch_range(it["file"], it["start"], it["end"] - 1, sink, item=it["id"]) != it["end"] - it["start"]:
                raise SystemExit(f"short read {it['id']}")
        finally:
            os.close(fd)
        print(f"  {it['id']}: {it['end'] - it['start']} B", flush=True)
    (out / "index.json").write_text(json.dumps(items, indent=1))
    print(f"done: {cl.budget.used} B read; stats {cl.stats}", flush=True)


if __name__ == "__main__":
    main()
