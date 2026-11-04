#!/usr/bin/env python3
"""THIS PC ONLY: pin the official Muse Spark NVFP4 checkpoint's file list and read every safetensors header.

  python3 -I serving/m0_20261104_realprobe/local/pin_manifest.py [--headers]

1. The OFFICIAL gated repo (meta-models/Muse-Spark-Open-816B-A42B-NVFP4) is listed WITH the local HF token: its commit,
   every file's size, LFS oid (sha256) and Xet hash. The token is read from ~/.cache/huggingface/token into memory, sent
   only as an Authorization header to https://huggingface.co/api/models/meta-models/... and to the same repo's resolve
   URL for small NON-LFS files (config.json, hf_quant_config.json, model.safetensors.index.json, generation_config.json);
   http.client never follows a redirect, so the token cannot reach another host; it is never printed, logged or written.
2. Both ungated mirrors (unsloth/..., ml-resources/...) are listed WITHOUT a token and compared file by file.
3. The small official files are saved under manifest/official/ after their git blob sha1 matched the official tree.
4. --headers: every safetensors header is read from the primary mirror through box/hfrange.py (the box's own code path:
   every request's X-Linked-Etag / X-Xet-Hash / ETag checked against the official pins; no token) and condensed into
   manifest/tensor_map.json (name -> file, dtype, shape, absolute byte range). Local network budget: 1 GB hard cap.
Outputs: manifest/official_tree.json, manifest/mirror_trees.json, manifest/compare.json, manifest/PINNED_MANIFEST.json,
manifest/official/*, manifest/tensor_map.json, manifest/pin_manifest.log (no secret in any of them).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import ssl
import sys
import threading
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "box"))
import hfrange  # noqa: E402

OFFICIAL = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"
MIRRORS = ("unsloth/Muse-Spark-Open-816B-A42B-NVFP4", "ml-resources/Muse-Spark-Open-816B-A42B-NVFP4")
PRIMARY = MIRRORS[0]
SMALL = ("config.json", "hf_quant_config.json", "model.safetensors.index.json", "generation_config.json")
LOCAL_CAP = 1_000_000_000
OUT = ROOT / "manifest"
LOG = []


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    LOG.append(line)
    print(line, flush=True)


class Hub:
    """GET JSON / small files from huggingface.co; `secret` (if any) only ever goes into this host's Authorization header."""

    def __init__(self, secret=None):
        self._secret = secret
        self.ctx = ssl.create_default_context()
        self.bytes = 0

    def get(self, path: str, *, accept_json: bool = True) -> tuple:
        h = {"User-Agent": hfrange.UA, "Accept-Encoding": "identity"}
        if accept_json:
            h["Accept"] = "application/json"
        if self._secret is not None:
            h["Authorization"] = "Bearer " + self._secret
        c = http.client.HTTPSConnection(hfrange.HF_HOST, 443, timeout=60, context=self.ctx)
        try:
            c.request("GET", path, headers=h)
            r = c.getresponse()
            body = r.read()
            hdr = {k.lower(): v for k, v in r.getheaders()}
        finally:
            c.close()
        self.bytes += len(body)
        if self.bytes > LOCAL_CAP:
            raise RuntimeError("local network cap reached")
        if r.status != 200:  # a redirect is NOT followed (the secret stays on huggingface.co)
            raise RuntimeError(f"GET {path.split('?')[0]}: HTTP {r.status}")
        return body, hdr

    def tree(self, repo: str, rev: str) -> list:
        out, path = [], f"/api/models/{repo}/tree/{rev}?recursive=true"
        while path:
            body, hdr = self.get(path)
            out += json.loads(body)
            nxt = None
            for part in (hdr.get("link") or "").split(","):
                if 'rel="next"' in part:
                    nxt = part.split(";")[0].strip().strip("<>")
            path = urllib.parse.urlsplit(nxt).path + "?" + urllib.parse.urlsplit(nxt).query if nxt else None
        return out


def read_secret():
    p = Path.home() / ".cache/huggingface/token"
    s = p.read_text().strip()
    if not s:
        raise RuntimeError("empty local HF token file")
    return s


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def entries(tree: list) -> dict:
    return {e["path"]: {"size": e.get("size"), "git_oid": e.get("oid"), "lfs_oid": (e.get("lfs") or {}).get("oid"),
                        "lfs_size": (e.get("lfs") or {}).get("size"), "xet_hash": e.get("xetHash")}
            for e in tree if e.get("type") == "file"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--headers", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / "official").mkdir(exist_ok=True)
    official = Hub(read_secret())
    body, _ = official.get(f"/api/models/{OFFICIAL}/revision/main")
    info = json.loads(body)
    sha = info["sha"]
    log(f"official {OFFICIAL}: commit {sha}, gated={info.get('gated')}, private={info.get('private')}, lastModified={info.get('lastModified')}")
    otree = official.tree(OFFICIAL, sha)
    small = {}
    oe = entries(otree)
    for name in SMALL:
        if name not in oe:
            log(f"official small file {name}: not in the tree")
            continue
        if oe[name]["lfs_oid"]:
            raise RuntimeError(f"{name} is an LFS file in the official repo; not fetched with the token")
        data, _ = official.get(f"/{OFFICIAL}/resolve/{sha}/{urllib.parse.quote(name)}", accept_json=False)
        if git_blob_sha1(data) != oe[name]["git_oid"]:
            raise RuntimeError(f"official {name}: git blob sha1 != tree oid")
        (OUT / "official" / name).write_bytes(data)
        small[name] = {"git_oid": oe[name]["git_oid"], "size": len(data), "md5": hashlib.md5(data).hexdigest()}
        log(f"official {name}: {len(data)} B, git blob {oe[name]['git_oid']} verified, md5 {small[name]['md5']}")
    del official  # the secret is not used past this point
    (OUT / "official_tree.json").write_text(json.dumps({"repo": OFFICIAL, "sha": sha, "gated": info.get("gated"),
                                                       "listed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                       "entries": otree}, indent=1))
    pub = Hub(None)
    mtrees, msha = {}, {}
    for m in MIRRORS:
        body, _ = pub.get(f"/api/models/{m}/revision/main")
        mi = json.loads(body)
        msha[m] = mi["sha"]
        mtrees[m] = pub.tree(m, mi["sha"])
        log(f"mirror {m}: commit {mi['sha']}, gated={mi.get('gated')}, {len(mtrees[m])} entries")
    (OUT / "mirror_trees.json").write_text(json.dumps({m: {"sha": msha[m], "entries": t} for m, t in mtrees.items()}, indent=1))
    cmp = {"official": {"repo": OFFICIAL, "sha": sha}, "mirrors": {}, "verdict": None}
    lfs_official = {p: e for p, e in oe.items() if e["lfs_oid"]}
    ok_all = True
    for m in MIRRORS:
        me = entries(mtrees[m])
        rec = {"sha": msha[m], "official_lfs_files": len(lfs_official), "missing": [], "extra_lfs": [], "lfs_mismatch": [],
               "xet_mismatch": [], "size_mismatch": [], "small_git_oid_mismatch": []}
        for p, e in lfs_official.items():
            f = me.get(p)
            if f is None:
                rec["missing"].append(p)
                continue
            if (f["lfs_oid"] or "").lower() != e["lfs_oid"].lower():
                rec["lfs_mismatch"].append(p)
            if f["size"] != e["size"]:
                rec["size_mismatch"].append(p)
            if e["xet_hash"] and (f["xet_hash"] or "").lower() != e["xet_hash"].lower():
                rec["xet_mismatch"].append(p)
        rec["extra_lfs"] = sorted(p for p, f in me.items() if f["lfs_oid"] and p not in lfs_official)
        for name in small:
            if me.get(name, {}).get("git_oid") != oe[name]["git_oid"]:
                rec["small_git_oid_mismatch"].append(name)
        rec["match"] = not (rec["missing"] or rec["lfs_mismatch"] or rec["size_mismatch"] or rec["xet_mismatch"])
        ok_all &= rec["match"]
        cmp["mirrors"][m] = rec
        log(f"compare {m}: LFS match={rec['match']} (missing {len(rec['missing'])}, oid mismatch {len(rec['lfs_mismatch'])}, "
            f"size mismatch {len(rec['size_mismatch'])}, xet mismatch {len(rec['xet_mismatch'])}, extra LFS {rec['extra_lfs']}); "
            f"small files with a different git blob: {rec['small_git_oid_mismatch']}")
    cmp["verdict"] = "MATCH" if ok_all else "MISMATCH"
    (OUT / "compare.json").write_text(json.dumps(cmp, indent=1))
    if not ok_all:
        log("MIRRORS DO NOT MATCH THE OFFICIAL OIDS: stop and tell T3 (no manifest pinned)")
        (OUT / "pin_manifest.log").write_text("\n".join(LOG) + "\n")
        return 1
    files = [{"path": p, "size": e["size"], "lfs_oid": e["lfs_oid"].lower(), "xet_hash": (e["xet_hash"] or None) and e["xet_hash"].lower()}
             for p, e in sorted(lfs_official.items())]
    pinned = {"official": {"repo": OFFICIAL, "sha": sha, "gated": info.get("gated")},
              "box_mirror": {"repo": PRIMARY, "rev": msha[PRIMARY]},
              "mirrors_verified": {m: msha[m] for m in MIRRORS}, "small_official_files": small, "files": files,
              "pinned_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "rule": "every box request: resolve X-Linked-Etag == lfs_oid, X-Linked-Size == size, X-Xet-Hash == xet_hash; "
                      "CDN 206 ETag in {xet_hash, lfs_oid}, Content-Range total == size; else abort"}
    (OUT / "PINNED_MANIFEST.json").write_text(json.dumps(pinned, indent=1))
    log(f"pinned {len(files)} LFS files ({sum(f['size'] for f in files) / 1e9:.3f} GB) from the official listing; box mirror {PRIMARY}@{msha[PRIMARY]}")
    if a.headers:
        pins = hfrange.load_pins(pinned)
        budget = hfrange.Budget(LOCAL_CAP - pub.bytes)
        reqlog = open(OUT / "header_requests.jsonl", "w")
        lk = threading.Lock()

        def rl(rec):
            with lk:
                reqlog.write(json.dumps(rec) + "\n")
        cl = hfrange.Client(PRIMARY, msha[PRIMARY], pins, budget, log=rl, rps=4.0)
        tmap, per_file = {}, {}
        index = json.loads((OUT / "official" / "model.safetensors.index.json").read_text())["weight_map"]
        st = [f["path"] for f in files if f["path"].endswith(".safetensors")]
        from concurrent.futures import ThreadPoolExecutor

        def one(p):
            return p, hfrange.read_header(cl, p)
        with ThreadPoolExecutor(max_workers=4) as ex:
            for p, (n, hdr, raw) in ex.map(one, st):
                per_file[p] = {"header_len": n, "header_md5": hashlib.md5(raw).hexdigest(), "tensors": len(hdr) - ("__metadata__" in hdr),
                               "metadata": hdr.get("__metadata__")}
                for k, v in hdr.items():
                    if k == "__metadata__":
                        continue
                    a0, b0 = v["data_offsets"]
                    tmap[k] = {"file": p, "dtype": v["dtype"], "shape": v["shape"], "start": 8 + n + a0, "end": 8 + n + b0}
        reqlog.close()
        bad = sorted(k for k in index if tmap.get(k, {}).get("file") != index[k])
        extra = sorted(k for k in tmap if k not in index)
        log(f"headers: {len(per_file)} files, {len(tmap)} tensors, {budget.used} B read; index names not matching a header: "
            f"{len(bad)} {bad[:3]}; header tensors not in the index: {len(extra)} {extra[:3]}; resolves {cl.stats}")
        if bad or extra:
            log("INDEX / HEADER DISAGREEMENT: stop")
            (OUT / "pin_manifest.log").write_text("\n".join(LOG) + "\n")
            return 1
        (OUT / "tensor_map.json").write_text(json.dumps({"source": f"{PRIMARY}@{msha[PRIMARY]} headers, oid-checked against "
                                                                  f"{OFFICIAL}@{sha}", "files": per_file, "tensors": tmap}, indent=0, sort_keys=True))
    (OUT / "pin_manifest.log").write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
