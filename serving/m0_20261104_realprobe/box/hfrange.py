#!/usr/bin/env python3
"""Pinned, content-addressed HTTP Range reads of Hugging Face LFS / Xet files (stdlib only; no token, no pickle).

Used on THIS PC (safetensors headers, small reads) and on the H200 host (the pinned fetch plan). Every read is two HTTP
requests, and BOTH are checked against the pinned OFFICIAL manifest before a single body byte is kept:

  1. HEAD https://huggingface.co/<mirror>/resolve/<mirror commit>/<file>   (redirects are never followed automatically)
     must answer 3xx with   X-Linked-Etag == pinned official LFS oid (sha256 of the whole file)
                            X-Linked-Size == pinned size
                            X-Xet-Hash    == pinned Xet hash (when the official listing carries one)
     and a Location on an allowed https CDN host (*.hf.co, *.huggingface.co).
  2. GET <Location> with "Range: bytes=a-b" must answer 206 with
                            Content-Range == "bytes a-b/<pinned size>"
                            ETag          == pinned Xet hash (or the LFS oid)
A missing content-address header, any mismatch, a 200 to a ranged GET (range ignored), or 401/403/404/410 fail CLOSED:
the whole fetch aborts (exit 10 / 12) and nothing more is requested. MEASURED on this PC 2026-11-04 ~09:08 UTC
(unsloth mirror, model-00001-of-00127.safetensors): resolve 302 carries x-linked-etag = the tree's lfs.oid, x-linked-size,
x-xet-hash; the CDN (us.aws.cdn.hf.co) answers 206 with etag = that Xet hash and content-range "bytes 0-7/<size>".

Connection resets (~1 per 300 MB, serving/REAL_WEIGHTS_2026-10-27.md) are retried with resume: a chunk keeps the bytes it
already wrote and re-requests (resolve + checked GET) only the remainder. The transfer cap is enforced in code: every
request reserves its byte count first (used + reserved + n > cap -> BudgetExceeded, a HARD abort, exit 11) and every body
byte received is counted. Round 2 (Sol RP-S6): what the cap counts is every response-body byte the fetcher reads; the only
bodies it reads are 206 range bodies, at most the reserved length (Content-Length must equal it); error, 200 and redirect
bodies are never read (the connection is closed), so no read can pass the cap. HTTP headers and TLS framing are not
counted (a few hundred bytes per request, ~2,300 requests: < 2 MB, CLAIMED). Downloaded bytes are only ever written to the scratch directory as raw .bin files; nothing
downloaded is parsed except the safetensors JSON header (json.loads) and never executed.

Exit codes of `fetch`: 0 every planned item done; 3 stopped early (deadline / SIGTERM; partial items stay *.part);
10 pin mismatch / missing content address (fail closed); 11 transfer cap; 12 fatal HTTP (mirror gone / range ignored);
13 retries exhausted on too many items; 2 usage / plan / disk error.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import ssl
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

HF_HOST = "huggingface.co"
CDN_SUFFIXES = (".hf.co", ".huggingface.co")
BLOCK = 1 << 20
UA = "okc-notpellew-realprobe/1 (stdlib http.client; pinned content-addressed range reads)"
EXIT = {"complete": 0, "stopped": 3, "pin": 10, "budget": 11, "fatal_http": 12, "retries": 13, "usage": 2}


class PinMismatch(Exception):
    """A content address (or size / range) differs from the pinned official manifest: fail closed."""


class MissingContentAddress(PinMismatch):
    """A response lacks the header that carries the content address: fail closed (never weaken the check)."""


class BudgetExceeded(Exception):
    """The hard transfer cap would be (or was) exceeded."""


class FatalHTTP(Exception):
    """401/403/404/410, a range that was ignored (200), or a disallowed redirect target: stop, do not retry."""


class Stopped(Exception):
    """Deadline or signal: stop between blocks."""


class FetchError(Exception):
    """Retryable (reset, timeout, 429, 5xx)."""


@dataclass(frozen=True)
class Pin:
    path: str
    size: int
    lfs_oid: str
    xet_hash: Optional[str] = None


def norm_etag(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    v = v.strip()
    if v.startswith("W/"):
        v = v[2:]
    return v.strip().strip('"').strip().lower()


class Budget:
    """Thread-safe hard byte cap: reserve before a request, count every received body byte."""

    def __init__(self, cap: int):
        self.cap, self.used, self.reserved = int(cap), 0, 0
        self.lock = threading.Lock()

    def reserve(self, n: int) -> None:
        with self.lock:
            if self.used + self.reserved + n > self.cap:
                raise BudgetExceeded(f"transfer cap {self.cap} B: used {self.used} + reserved {self.reserved} + {n} would exceed it")
            self.reserved += n

    def release(self, n: int) -> None:
        with self.lock:
            self.reserved = max(0, self.reserved - n)

    def add(self, n: int, reserved: bool = True) -> None:
        with self.lock:
            self.used += n
            if reserved:
                self.reserved = max(0, self.reserved - n)
            if self.used > self.cap:
                raise BudgetExceeded(f"transfer cap {self.cap} B exceeded: used {self.used}")


class RateLimiter:
    """At most `rps` resolve requests per second (HF 'resolvers' policy MEASURED: 3000 per 300 s per client)."""

    def __init__(self, rps: float):
        self.dt = 1.0 / rps if rps > 0 else 0.0
        self.next = 0.0
        self.lock = threading.Lock()

    def wait(self, stop: Optional[threading.Event] = None) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.dt
        while True:
            d = t - time.monotonic()
            if d <= 0:
                return
            if stop is not None and stop.is_set():
                raise Stopped("stop requested")
            time.sleep(min(d, 0.2))


class Client:
    """One mirror at one pinned commit; pins = {path: Pin} from the OFFICIAL listing. No token is ever sent."""

    def __init__(self, repo: str, rev: str, pins: dict, budget: Budget, *, log=None, timeout: float = 60.0,
                 test_base: Optional[str] = None, rps: float = 6.0, stop: Optional[threading.Event] = None):
        if not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise ValueError(f"mirror revision must be a full commit sha, got {rev!r}")
        self.repo, self.rev, self.pins, self.budget = repo, rev, pins, budget
        self.log = log or (lambda rec: None)
        self.timeout = timeout
        self.stop = stop or threading.Event()
        self.rate = RateLimiter(rps)
        self.stats = {"resolves": 0, "gets": 0, "resets": 0, "http_errors": 0}
        self.slock = threading.Lock()
        self.ctx = ssl.create_default_context()
        if test_base is not None:  # CPU fixtures only: a fake server on the loopback interface
            u = urllib.parse.urlsplit(test_base)
            if u.scheme != "http" or u.hostname != "127.0.0.1":
                raise ValueError("test_base must be http://127.0.0.1:<port>")
            self.base = (u.scheme, u.hostname, u.port)
        else:
            self.base = ("https", HF_HOST, 443)

    # ---------------------------------------------------------------------------------------------- low level
    def _bump(self, k: str) -> None:
        with self.slock:
            self.stats[k] += 1

    def _conn(self, scheme: str, host: str, port: Optional[int]):
        if scheme == "https":
            return http.client.HTTPSConnection(host, port or 443, timeout=self.timeout, context=self.ctx)
        if scheme == "http" and host == "127.0.0.1" and self.base[0] == "http":
            return http.client.HTTPConnection(host, port, timeout=self.timeout)
        raise FatalHTTP(f"refusing scheme/host {scheme}://{host}")

    def _allowed_cdn(self, scheme: str, host: str) -> bool:
        if self.base[0] == "http":  # test mode: only the fake server itself
            return scheme == "http" and host == "127.0.0.1"
        return scheme == "https" and any(host == s[1:] or host.endswith(s) for s in CDN_SUFFIXES)

    def resolve(self, path: str) -> tuple:
        """HEAD the resolve URL (no redirect following) and check every content-address header. Returns
        (scheme, host, port, path_and_query) of the CDN target."""
        pin = self.pins.get(path)
        if pin is None:
            raise PinMismatch(f"{path}: not in the pinned official manifest")
        self.rate.wait(self.stop)
        self._bump("resolves")
        scheme, host, port = self.base
        rpath = f"/{self.repo}/resolve/{self.rev}/" + urllib.parse.quote(path)
        t0 = time.monotonic()
        try:
            c = self._conn(scheme, host, port)
            c.request("HEAD", rpath, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            r = c.getresponse()
            r.read()
            hdr = {k.lower(): v for k, v in r.getheaders()}
            c.close()
        except (OSError, http.client.HTTPException) as exc:
            self._bump("resets")
            raise FetchError(f"resolve {path}: {type(exc).__name__}: {exc}") from None
        rec = {"phase": "resolve", "file": path, "status": r.status, "s": round(time.monotonic() - t0, 3)}
        if r.status in (429,) or r.status >= 500:
            self._bump("http_errors")
            rec["retry_after"] = hdr.get("retry-after")
            self.log(rec)
            raise FetchError(f"resolve {path}: HTTP {r.status}", float(hdr.get("retry-after") or 0) if (hdr.get("retry-after") or "").isdigit() else 0.0)
        if r.status in (401, 403, 404, 410):
            self.log(rec)
            raise FatalHTTP(f"resolve {path}: HTTP {r.status} (mirror gone, renamed or gated)")
        if r.status not in (301, 302, 303, 307, 308):
            self.log(rec)
            raise MissingContentAddress(f"resolve {path}: HTTP {r.status} without a redirect: no LFS content address to check")
        xle, xls, xxh = norm_etag(hdr.get("x-linked-etag")), hdr.get("x-linked-size"), norm_etag(hdr.get("x-xet-hash"))
        rec.update(x_linked_etag=xle, x_linked_size=xls, x_xet_hash=xxh)
        if xle is None:
            self.log(rec)
            raise MissingContentAddress(f"resolve {path}: no X-Linked-Etag header")
        if xle != pin.lfs_oid:
            self.log(rec)
            raise PinMismatch(f"resolve {path}: X-Linked-Etag {xle} != pinned official oid {pin.lfs_oid}")
        if xls is None or not xls.strip().isdigit() or int(xls) != pin.size:
            self.log(rec)
            raise PinMismatch(f"resolve {path}: X-Linked-Size {xls} != pinned size {pin.size}")
        if pin.xet_hash is not None:
            if xxh is None:
                self.log(rec)
                raise MissingContentAddress(f"resolve {path}: no X-Xet-Hash header while the official listing pins one")
            if xxh != pin.xet_hash:
                self.log(rec)
                raise PinMismatch(f"resolve {path}: X-Xet-Hash {xxh} != pinned {pin.xet_hash}")
        loc = hdr.get("location")
        if not loc:
            self.log(rec)
            raise FatalHTTP(f"resolve {path}: redirect without Location")
        u = urllib.parse.urlsplit(urllib.parse.urljoin(f"{scheme}://{host}{':' + str(port) if port and port != 443 else ''}{rpath}", loc))
        if not self._allowed_cdn(u.scheme, u.hostname or ""):
            self.log(rec)
            raise FatalHTTP(f"resolve {path}: redirect to a disallowed host {u.scheme}://{u.hostname}")
        rec.update(cdn=f"{u.scheme}://{u.hostname}/{u.path.split('/')[1] if '/' in u.path[1:] else ''}", checked="oid,size" + (",xet" if pin.xet_hash else ""))
        self.log(rec)
        return u.scheme, u.hostname, u.port, u.path + ("?" + u.query if u.query else "")

    def read_range(self, path: str, start: int, end: int, sink, *, item: str = "", attempt: int = 0) -> int:
        """One checked request for bytes [start, end] (inclusive); sink(offset, data) receives the body block by block.
        Returns the bytes delivered (< requested if the connection dropped: FetchError carries the count)."""
        pin = self.pins[path]
        n = end - start + 1
        if start < 0 or end >= pin.size or n <= 0:
            raise PinMismatch(f"{path}: range {start}-{end} outside the pinned size {pin.size}")
        self.budget.reserve(n)
        got = 0
        try:
            scheme, host, port, pq = self.resolve(path)
            self._bump("gets")
            t0 = time.monotonic()
            try:
                c = self._conn(scheme, host, port)
                c.request("GET", pq, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
                r = c.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                self._bump("resets")
                raise FetchError(f"GET {path} {start}-{end}: {type(exc).__name__}: {exc}") from None
            hdr = {k.lower(): v for k, v in r.getheaders()}
            rec = {"phase": "get", "file": path, "item": item, "attempt": attempt, "range": [start, end], "status": r.status,
                   "etag": norm_etag(hdr.get("etag")), "content_range": hdr.get("content-range")}
            if r.status != 206:   # round 2 (Sol RP-S6): an error / non-range body is NEVER read, so it cannot pass the cap
                c.close()
                self.log(rec)
                if r.status == 200:
                    raise FatalHTTP(f"GET {path}: HTTP 200 to a ranged request (range ignored): refused, body not read")
                if r.status == 429 or r.status >= 500:
                    self._bump("http_errors")
                    raise FetchError(f"GET {path}: HTTP {r.status}")
                raise FatalHTTP(f"GET {path}: HTTP {r.status}")
            et = norm_etag(hdr.get("etag"))
            if et is None:
                c.close()
                self.log(rec)
                raise MissingContentAddress(f"GET {path}: 206 without an ETag")
            if et not in {x for x in (pin.xet_hash, pin.lfs_oid) if x}:
                c.close()
                self.log(rec)
                raise PinMismatch(f"GET {path}: ETag {et} is neither the pinned Xet hash {pin.xet_hash} nor the oid {pin.lfs_oid}")
            m = re.fullmatch(r"\s*bytes\s+(\d+)-(\d+)/(\d+)\s*", hdr.get("content-range") or "")
            if not m or (int(m.group(1)), int(m.group(2)), int(m.group(3))) != (start, end, pin.size):
                c.close()
                self.log(rec)
                raise PinMismatch(f"GET {path}: Content-Range {hdr.get('content-range')!r} != bytes {start}-{end}/{pin.size}")
            cl = hdr.get("content-length")
            if cl is not None and (not cl.strip().isdigit() or int(cl) != n):
                c.close()
                self.log(rec)
                raise PinMismatch(f"GET {path}: Content-Length {cl} != {n}")
            try:
                while got < n:
                    if self.stop.is_set():
                        raise Stopped("stop requested")
                    try:
                        blk = r.read(min(BLOCK, n - got))
                    except http.client.IncompleteRead as exc:   # keep (and count) what did arrive, then resume after it
                        part = exc.partial or b""
                        if part:
                            self.budget.add(len(part))
                            sink(start + got, part)
                            got += len(part)
                        raise
                    if not blk:
                        self._bump("resets")
                        raise FetchError(f"GET {path}: connection closed after {got} of {n} bytes")
                    self.budget.add(len(blk))
                    sink(start + got, blk)
                    got += len(blk)
            except (OSError, http.client.HTTPException) as exc:
                self._bump("resets")
                raise FetchError(f"GET {path}: {type(exc).__name__} after {got} of {n} bytes") from None
            finally:
                try:
                    c.close()
                except Exception:  # noqa: BLE001
                    pass
                rec.update(bytes=got, s=round(time.monotonic() - t0, 3))
                self.log(rec)
            return got
        except FetchError as exc:
            exc.got = got  # type: ignore[attr-defined]
            raise
        finally:
            self.budget.release(n - got)

    def fetch_range(self, path: str, start: int, end: int, sink, *, item: str = "", attempts: int = 10) -> int:
        """[start, end] inclusive with resume: a retry asks only for what is still missing."""
        done = 0
        last = None
        for a in range(attempts):
            if self.stop.is_set():
                raise Stopped("stop requested")
            try:
                done += self.read_range(path, start + done, end, sink, item=item, attempt=a)
                return done
            except FetchError as exc:
                done += getattr(exc, "got", 0)
                last = exc
                if start + done > end:
                    return done
                wait = max(float(exc.args[1]) if len(exc.args) > 1 else 0.0, min(30.0, 0.5 * 2 ** a))
                self.log({"phase": "retry", "file": path, "item": item, "attempt": a, "resume_at": start + done, "wait_s": wait, "error": str(exc)[:200]})
                t = time.monotonic() + wait
                while time.monotonic() < t:
                    if self.stop.is_set():
                        raise Stopped("stop requested")
                    time.sleep(0.1)
        raise FetchError(f"{path} {start}-{end}: retries exhausted ({attempts}); last: {last}")

    def read_bytes(self, path: str, start: int, n: int, *, item: str = "") -> bytes:
        buf = bytearray(n)

        def sink(off, blk):
            buf[off - start:off - start + len(blk)] = blk
        got = self.fetch_range(path, start, start + n - 1, sink, item=item)
        if got != n:
            raise FetchError(f"{path}: short read {got} of {n}")
        return bytes(buf)


def read_header(client: Client, path: str, max_header: int = 64 << 20) -> tuple:
    """A safetensors header (JSON only; never executed): (header_len, header dict, raw header bytes)."""
    n = int.from_bytes(client.read_bytes(path, 0, 8, item=f"{path}#len"), "little")
    pin = client.pins[path]
    if not 2 <= n <= max_header or 8 + n > pin.size:
        raise PinMismatch(f"{path}: implausible safetensors header length {n}")
    raw = client.read_bytes(path, 8, n, item=f"{path}#header")
    hdr = json.loads(raw.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise PinMismatch(f"{path}: header is not a JSON object")
    data_len = pin.size - 8 - n
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a <= b <= data_len):
            raise PinMismatch(f"{path}: tensor {k} offsets {a}-{b} outside the data section ({data_len} B)")
    return n, hdr, raw


# ---------------------------------------------------------------------------------------------- the plan executor
def load_pins(manifest: dict) -> dict:
    return {f["path"]: Pin(f["path"], int(f["size"]), f["lfs_oid"].lower(), (f.get("xet_hash") or None) and f["xet_hash"].lower())
            for f in manifest["files"]}


class Executor:
    def __init__(self, plan: dict, pins: dict, scratch: Path, state_dir: Path, *, cap: int, deadline: float, workers: int,
                 test_base: Optional[str], rps: float, chunk: int, max_failed_items: int = 3, attempts: int = 10):
        self.plan, self.pins, self.scratch, self.state_dir = plan, pins, scratch, state_dir
        self.deadline, self.workers, self.chunk = deadline, workers, chunk
        self.max_failed_items, self.attempts = max_failed_items, attempts
        self.stop = threading.Event()
        self.budget = Budget(cap)
        self.lock = threading.Lock()
        self.logf = open(state_dir / "fetch_requests.jsonl", "a", buffering=1)
        self.client = Client(plan["mirror"]["repo"], plan["mirror"]["rev"], pins, self.budget, log=self._log,
                             test_base=test_base, rps=rps, stop=self.stop)
        self.abort = None
        self.t0 = time.time()
        self.items = {it["id"]: it for it in plan["items"]}
        self.remaining = {}
        self.fds = {}
        self.done, self.failed = [], []
        self.group_bytes = {}

    def _log(self, rec: dict) -> None:
        rec = dict(rec, t=round(time.time() - self.t0, 3))
        with self.lock:
            self.logf.write(json.dumps(rec) + "\n")

    def state(self, status: str) -> dict:
        el = max(1e-6, time.time() - self.t0)
        groups = {}
        for it in self.plan["items"]:
            g = groups.setdefault(it["group"], {"items": 0, "done": 0, "bytes_planned": 0, "bytes_done": 0})
            g["items"] += 1
            g["bytes_planned"] += it["end"] - it["start"]
        for i in self.done:
            g = groups[self.items[i]["group"]]
            g["done"] += 1
            g["bytes_done"] += self.items[i]["end"] - self.items[i]["start"]
        return {"status": status, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.t0)),
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(el, 1),
                "cap_bytes": self.budget.cap, "bytes_used": self.budget.used, "bytes_reserved": self.budget.reserved,
                "mb_per_s": round(self.budget.used / el / 1e6, 2), "items_total": len(self.items), "items_done": len(self.done),
                "items_failed": self.failed, "groups": groups, "client": dict(self.client.stats), "abort": self.abort,
                "mirror": self.plan["mirror"], "deadline_epoch": self.deadline}

    def write_state(self, status: str) -> None:
        p = self.state_dir / "fetch_state.json"
        tmp = p.with_suffix(".tmp")
        with self.lock:
            st = self.state(status)
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(p)

    def _abort(self, kind: str, exc: BaseException) -> None:
        with self.lock:
            if self.abort is None:
                self.abort = {"kind": kind, "error": f"{type(exc).__name__}: {exc}", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.stop.set()

    def _open(self, it: dict) -> int:
        with self.lock:
            fd = self.fds.get(it["id"])
            if fd is None:
                part = self.scratch / f"{it['id']}.part"
                fd = os.open(part, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
                os.ftruncate(fd, it["end"] - it["start"])
                self.fds[it["id"]] = fd
            return fd

    def _finish(self, it: dict) -> None:
        with self.lock:
            fd = self.fds.pop(it["id"])
        os.close(fd)
        part, final = self.scratch / f"{it['id']}.part", self.scratch / f"{it['id']}.bin"
        if part.stat().st_size != it["end"] - it["start"]:
            raise RuntimeError(f"{it['id']}: size {part.stat().st_size} != {it['end'] - it['start']}")
        part.replace(final)
        with self.lock:
            self.done.append(it["id"])
        self._log({"phase": "item_done", "item": it["id"], "bytes": it["end"] - it["start"]})

    def _task(self, it: dict, a: int, b: int) -> None:
        """Chunk [a, b) of item it (offsets within the file)."""
        if self.stop.is_set():
            return
        if time.time() > self.deadline:
            self.stop.set()
            return
        if it["id"] in self.failed:
            return
        fd = self._open(it)
        base = it["start"]

        def sink(off, blk):
            os.pwrite(fd, blk, off - base)
        try:
            self.client.fetch_range(it["file"], a, b - 1, sink, item=it["id"], attempts=self.attempts)
        except Stopped:
            return
        except MissingContentAddress as exc:
            self._abort("missing_content_address", exc)
            return
        except PinMismatch as exc:
            self._abort("pin_mismatch", exc)
            return
        except BudgetExceeded as exc:
            self._abort("budget", exc)
            return
        except FatalHTTP as exc:
            self._abort("fatal_http", exc)
            return
        except FetchError as exc:
            with self.lock:
                self.failed.append(it["id"])
                nfail = len(self.failed)
            self._log({"phase": "item_failed", "item": it["id"], "error": str(exc)[:300]})
            if nfail >= self.max_failed_items:
                self._abort("retries", exc)
            return
        with self.lock:
            self.remaining[it["id"]] -= 1
            last = self.remaining[it["id"]] == 0
        if last:
            self._finish(it)

    def run(self) -> int:
        total = sum(it["end"] - it["start"] for it in self.plan["items"])

        def refuse(why: str) -> int:
            print(f"FETCH refused: {why}", file=sys.stderr)
            self.abort = {"kind": "refused", "error": why}
            self.write_state("refused")
            return EXIT["usage"]
        if total > self.budget.cap:
            return refuse(f"plan {total} B exceeds the cap {self.budget.cap} B")
        free = shutil.disk_usage(self.scratch).free
        if free < total + (2 << 30):
            return refuse(f"scratch {self.scratch}: {free} B free < plan {total} B + 2 GiB")
        tasks = []
        for it in self.plan["items"]:
            if (self.scratch / f"{it['id']}.bin").exists():  # never trust a leftover: the scratch must be fresh
                return refuse(f"{it['id']}.bin already exists in a supposedly fresh scratch")
            cuts = list(range(it["start"], it["end"], self.chunk)) + [it["end"]]
            self.remaining[it["id"]] = len(cuts) - 1
            tasks += [(it, a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        mon_stop = threading.Event()

        def monitor():
            while not mon_stop.wait(2.0):
                self.write_state("running")
        th = threading.Thread(target=monitor, daemon=True)
        th.start()
        self.write_state("running")
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = [ex.submit(self._task, *t) for t in tasks]
            for f in futs:
                f.result()
        mon_stop.set()
        th.join()
        for fd in list(self.fds.values()):
            os.close(fd)
        self.fds.clear()
        if self.abort is not None:
            code = {"missing_content_address": "pin", "pin_mismatch": "pin", "budget": "budget", "fatal_http": "fatal_http",
                    "retries": "retries"}[self.abort["kind"]]
            self.write_state("aborted")
            (self.state_dir / "FETCH_ABORT.json").write_text(json.dumps(self.abort, indent=1))
            return EXIT[code]
        if len(self.done) == len(self.items):
            self.write_state("complete")
            return EXIT["complete"]
        self.write_state("stopped")
        return EXIT["stopped"] if not self.failed or len(self.failed) < self.max_failed_items else EXIT["retries"]


def cmd_fetch(a) -> int:
    plan = json.loads(Path(a.plan).read_text())
    manifest = json.loads(Path(a.manifest).read_text())
    if plan.get("manifest_md5") != hashlib.md5(Path(a.manifest).read_bytes()).hexdigest():
        print("FETCH the plan was made from a different manifest (manifest_md5 mismatch): refused", file=sys.stderr)
        return EXIT["usage"]
    pins = load_pins(manifest)
    for it in plan["items"]:
        p = pins.get(it["file"])
        if p is None or not 0 <= it["start"] < it["end"] <= p.size:
            print(f"FETCH item {it['id']} is outside the pinned manifest: refused", file=sys.stderr)
            return EXIT["usage"]
    scratch, sd = Path(a.scratch), Path(a.state_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    sd.mkdir(parents=True, exist_ok=True)
    # the launcher stops THIS process (SIGTERM), not a wrapper shell; round 3: "<pid> <start time>" (/proc/self/stat field 22),
    # so every signal to it is bound to this process's identity (a recycled pid never matches)
    start = Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19] if Path("/proc/self/stat").exists() else ""
    (sd / "fetcher.pid").write_text(f"{os.getpid()} {start}\n")
    if a.only_groups:
        keep = set(a.only_groups.split(","))
        plan = dict(plan, items=[it for it in plan["items"] if it["group"] in keep])
    ex = Executor(plan, pins, scratch, sd, cap=a.cap_bytes, deadline=a.deadline_epoch or (time.time() + 1e9),
                  workers=a.workers, test_base=a.test_base, rps=a.rps, chunk=a.chunk_bytes, attempts=a.attempts)
    signal.signal(signal.SIGTERM, lambda *_: ex.stop.set())
    signal.signal(signal.SIGINT, lambda *_: ex.stop.set())
    rc = ex.run()
    st = json.loads((sd / "fetch_state.json").read_text())
    print(f"FETCH {st['status']} rc={rc}: {st['items_done']}/{st['items_total']} items, {st['bytes_used'] / 1e9:.3f} GB "
          f"({st['mb_per_s']} MB/s), resets {st['client']['resets']}, abort {st['abort']}", flush=True)
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--plan", required=True)
    f.add_argument("--manifest", required=True)
    f.add_argument("--scratch", required=True)
    f.add_argument("--state-dir", required=True)
    f.add_argument("--cap-bytes", type=int, required=True)
    f.add_argument("--deadline-epoch", type=float, default=0.0)
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--rps", type=float, default=6.0)
    f.add_argument("--chunk-bytes", type=int, default=64 << 20)
    f.add_argument("--attempts", type=int, default=10)
    f.add_argument("--only-groups", default="")
    f.add_argument("--test-base", default=None, help="CPU fixtures only: http://127.0.0.1:<port>")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return cmd_fetch(a)
    return EXIT["usage"]


if __name__ == "__main__":
    sys.exit(main())
