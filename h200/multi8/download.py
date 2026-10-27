#!/usr/bin/env python3
"""Resumable, parallel HF snapshot download with a live ETA and per-shard verification.

Runs inside the judge image (it has huggingface_hub; nothing is installed on the host):

    python3 h200/multi8/download.py --repo meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
        --dest /data/multi8/models/Muse-Spark-Open-816B-A42B-NVFP4

What it does, in order (each step is idempotent, so a preempted node just re-runs it):

  plan     ask the Hub for the file list (size + LFS sha256 / git blob sha1 per file) and print the total, the
           expected time at a few rates, and what is already complete
  fetch    download only the files whose size does not match, in N parallel threads, per-file progress + ETA;
           huggingface_hub keeps .incomplete staging, so an interrupted shard resumes where it stopped
  verify   hash every file (sha256 for LFS, git-blob sha1 otherwise) against the Hub's oid, in parallel threads,
           and record it in <dest>/.m8_verify.jsonl; a re-run only re-hashes files that are new or changed
           (size+mtime), so the 533 GB check costs minutes once and seconds after that

Exit codes: 0 all good, 1 verification failure, 2 usage/HTTP error, 3 some download failed.

--dry-run prints the plan and the exact calls and downloads nothing (this is what the tiny-repo test uses).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request

CHUNK = 8 << 20            # 8 MiB read size for hashing
GIT_HDR = b"blob %d\0"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1000.0
    return f"{n:.1f} TB"


def dur(sec: float) -> str:
    if sec != sec or sec <= 0 or sec > 10 * 86400:
        return "?"
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def api_tree(repo: str, rev: str, token: str) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        hint = " (gated repo: set HF_TOKEN / $M8_ROOT/hf_token)" if e.code in (401, 403) else ""
        print(f"download: HTTP {e.code} for {url}{hint}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:  # noqa: BLE001 - network
        print(f"download: cannot reach {url}: {e}", file=sys.stderr)
        sys.exit(2)
    files = []
    for it in data:
        if it.get("type") != "file":
            continue
        lfs = it.get("lfs") or {}
        files.append({
            "path": it["path"],
            "size": int(lfs.get("size") or it.get("size") or 0),
            "kind": "lfs" if lfs else "git",
            "oid": (lfs.get("oid") or lfs.get("sha256") or it.get("oid") or "").lower(),
        })
    return sorted(files, key=lambda f: f["path"])


def local_state(f: dict, dest: str) -> str:
    p = os.path.join(dest, f["path"])
    try:
        st = os.stat(p)
    except FileNotFoundError:
        return "missing"
    if st.st_size != f["size"]:
        return f"partial({st.st_size})"
    return "size-ok"


def load_manifest(path: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[rec.get("path", "")] = rec
    return out


def hash_file(path: str, kind: str) -> str:
    h = hashlib.sha256() if kind == "lfs" else hashlib.sha1()
    size = os.path.getsize(path)
    if kind == "git":
        h.update(GIT_HDR % size)
    with open(path, "rb") as fh:
        while True:
            b = fh.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Progress:
    """Bytes-on-disk progress with an EMA rate and an ETA, printed every `every` seconds."""

    def __init__(self, label: str, total: int, done0: int, files: int, files_done0: int,
                 every: float = 10.0, quiet: bool = False):
        self.label, self.total, self.done0, self.files, self.files_done0 = label, total, done0, files, files_done0
        self.every, self.quiet = every, quiet
        self.t0 = time.time()
        self.last_t = self.t0
        self.last_done = done0
        self.rate = 0.0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.bytes_now = done0
        self.files_now = files_done0
        self.th = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        if self.quiet:
            return
        self.th.start()

    def add(self, n: int, nfiles: int = 1):
        with self.lock:
            self.bytes_now += n
            self.files_now += nfiles

    def _line(self):
        now = time.time()
        with self.lock:
            done, nf = self.bytes_now, self.files_now
        dt = now - self.last_t
        if dt >= 2:
            inst = (done - self.last_done) / dt
            self.rate = inst if self.rate == 0 else 0.7 * self.rate + 0.3 * inst
            self.last_t, self.last_done = now, done
        pct = 100.0 * done / self.total if self.total else 100.0
        eta = (self.total - done) / self.rate if self.rate > 1e6 else float("inf")
        el = now - self.t0
        print(f"[{self.label}] {pct:5.1f}%  {human(done)}/{human(self.total)}  "
              f"{human(self.rate)}/s  eta {dur(eta)}  elapsed {dur(el)}  files {nf}/{self.files}", flush=True)

    def _loop(self):
        while not self.stop.wait(self.every):
            self._line()

    def finish(self):
        self.stop.set()
        if not self.quiet:
            self.th.join(timeout=1.0)
            self._line()


def do_fetch(files: list[dict], dest: str, workers: int, token: str, quiet: bool) -> int:
    todo = [f for f in files if local_state(f, dest) != "size-ok"]
    have = len(files) - len(todo)
    done_bytes = sum(f["size"] for f in files if local_state(f, dest) == "size-ok")
    total = sum(f["size"] for f in files)
    print(f"[fetch] {len(files)} files, {human(total)} total; {have} already complete "
          f"({human(done_bytes)}), {len(todo)} to fetch with {workers} parallel streams", flush=True)
    if not todo:
        return 0

    from huggingface_hub import hf_hub_download  # imported late so --dry-run needs no package

    prog = Progress("fetch", total, done_bytes, len(files), have, quiet=quiet)
    prog.start()
    fails: list[tuple[str, str]] = []
    lock = threading.Lock()

    def one(f: dict):
        last = None
        for attempt in range(4):
            try:
                p = hf_hub_download(repo_id=ARGS.repo, filename=f["path"], revision=ARGS.revision,
                                    local_dir=dest, token=token or None)
                got = os.path.getsize(p)
                if got != f["size"]:
                    raise OSError(f"size {got} != {f['size']} after download")
                prog.add(f["size"])
                return f["path"]
            except Exception as e:  # noqa: BLE001 - retry anything transient
                last = e
                time.sleep(min(30, 2 ** attempt * 2))
        with lock:
            fails.append((f["path"], str(last)))
        return None

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, f) for f in todo]
        for fu in cf.as_completed(futs):
            fu.result()
    prog.finish()
    if fails:
        print(f"[fetch] {len(fails)} file(s) FAILED:", file=sys.stderr)
        for p, e in fails[:10]:
            print(f"  {p}: {e}", file=sys.stderr)
        return 3
    return 0


def do_verify(files: list[dict], dest: str, workers: int, quiet: bool, manifest: str) -> int:
    old = load_manifest(manifest)
    todo, rehash, ok0 = [], 0, 0
    for f in files:
        p = os.path.join(dest, f["path"])
        if not os.path.exists(p):
            todo.append(f)
            continue
        st = os.stat(p)
        rec = old.get(f["path"])
        if rec and rec.get("ok") and rec.get("size") == st.st_size and rec.get("mtime") == int(st.st_mtime):
            ok0 += 1
            continue
        todo.append(f)
    total = sum(f["size"] for f in todo)
    print(f"[verify] {len(files)} files: {ok0} already verified (unchanged), {len(todo)} to hash "
          f"({human(total)}) with {workers} threads", flush=True)
    if not todo:
        return 0
    prog = Progress("verify", total, 0, len(todo), 0, quiet=quiet)
    prog.start()
    bad: list[tuple[str, str, str]] = []
    lock = threading.Lock()

    def one(f: dict):
        p = os.path.join(dest, f["path"])
        st = os.stat(p)
        if st.st_size != f["size"]:
            with lock:
                bad.append((f["path"], f"size {st.st_size}", f"{f['size']}"))
            return
        got = hash_file(p, f["kind"])
        good = (got == f["oid"]) if f["oid"] else True
        rec = {"path": f["path"], "size": st.st_size, "mtime": int(st.st_mtime), "kind": f["kind"],
               "hash": got, "oid": f["oid"], "ok": bool(good), "at": int(time.time())}
        with lock:
            with open(manifest, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if not good:
                bad.append((f["path"], got[:16], (f["oid"] or "?")[:16]))
        prog.add(f["size"])

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    prog.finish()
    if bad:
        print(f"[verify] {len(bad)} file(s) FAILED:", file=sys.stderr)
        for p, got, want in bad[:10]:
            print(f"  {p}: got {got}, expected {want}", file=sys.stderr)
        return 1
    print(f"[verify] OK: {len(todo)} file(s) hashed and matched the Hub's oid", flush=True)
    return 0


def do_sanity(files: list[dict], dest: str) -> int:
    """A checkpoint must have every shard its index references, and a config.json."""
    names = {f["path"] for f in files}
    idx = [p for p in names if p.endswith(".safetensors.index.json")]
    problems = []
    if "config.json" not in names:
        problems.append("no config.json in the repo listing")
    for i in idx:
        p = os.path.join(dest, i)
        try:
            with open(p, "r", encoding="utf-8") as fh:
                wm = json.load(fh).get("weight_map", {})
        except Exception as e:  # noqa: BLE001
            problems.append(f"{i}: cannot read ({e})")
            continue
        shards = sorted(set(wm.values()))
        missing = [s for s in shards if s not in names]
        absent = [s for s in shards if not os.path.exists(os.path.join(dest, s))]
        if missing:
            problems.append(f"{i}: references {len(missing)} shard(s) the repo does not list (e.g. {missing[:3]})")
        if absent:
            problems.append(f"{i}: {len(absent)} referenced shard(s) missing on disk (e.g. {absent[:3]})")
        else:
            print(f"[sanity] {i}: {len(shards)} shards referenced, all present")
    if problems:
        for p in problems:
            print(f"[sanity] {p}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="HF repo id, e.g. meta-models/Muse-Spark-Open-816B-A42B-NVFP4")
    ap.add_argument("--dest", required=True, help="local directory (the snapshot is written here, no symlinks)")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads (default 8)")
    ap.add_argument("--verify-workers", type=int, default=8)
    ap.add_argument("--token-file", default="", help="file holding the HF token (else $HF_TOKEN / ~/.cache/huggingface/token)")
    ap.add_argument("--allow", default="", help="comma-separated globs: only these files")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    global ARGS
    ARGS = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if not token and ARGS.token_file and os.path.exists(ARGS.token_file):
        token = open(ARGS.token_file, encoding="utf-8").read().strip()
    if not token:
        for c in (os.path.expanduser("~/.cache/huggingface/token"), "/hf_cache/token"):
            if os.path.exists(c):
                token = open(c, encoding="utf-8").read().strip()
                break

    files = api_tree(ARGS.repo, ARGS.revision, token)
    if ARGS.allow:
        import fnmatch
        pats = [p.strip() for p in ARGS.allow.split(",") if p.strip()]
        files = [f for f in files if any(fnmatch.fnmatch(f["path"], p) for p in pats)]
    total = sum(f["size"] for f in files)
    have = sum(f["size"] for f in files if local_state(f, ARGS.dest) == "size-ok")
    tok = "token set" if token else "token: none (public repo, lower rate limit)"
    print(f"[plan] {ARGS.repo}@{ARGS.revision}: {len(files)} files, {human(total)}, "
          f"{human(have)} already on disk, {tok}", flush=True)
    for rate in (200e6, 400e6, 800e6, 1.5e9):
        print(f"[plan]   at {human(rate)}/s: {(total - have) / rate / 60:.1f} min for the rest", flush=True)
    if ARGS.dry_run:
        for f in files[:8]:
            print(f"[plan]   {f['kind']:3s} {human(f['size']):>10s}  {f['path']}")
        if len(files) > 8:
            print(f"[plan]   ... {len(files) - 8} more")
        print(f"[plan] would run: hf_hub_download(..., local_dir={ARGS.dest}, max_workers={ARGS.workers}) "
              f"then verify {len(files)} oids", flush=True)
        return 0

    os.makedirs(ARGS.dest, exist_ok=True)
    rc = 0
    if not ARGS.verify_only:
        rc = do_fetch(files, ARGS.dest, ARGS.workers, token, ARGS.quiet)
        if rc:
            return rc
    if not ARGS.skip_verify:
        rc = do_verify(files, ARGS.dest, ARGS.verify_workers, ARGS.quiet,
                       os.path.join(ARGS.dest, ".m8_verify.jsonl"))
        if rc:
            return rc
    if not ARGS.skip_sanity:
        rc = do_sanity(files, ARGS.dest)
    free = shutil.disk_usage(ARGS.dest).free
    print(f"[done] {ARGS.dest}: {len(files)} files, {human(total)}, {human(free)} free left on that filesystem", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
