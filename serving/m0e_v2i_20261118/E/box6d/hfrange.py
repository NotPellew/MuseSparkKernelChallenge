"""Content-addressed HTTP range transport from the team real-weight probe (stdlib only)."""
from __future__ import annotations

import http.client
import re
import ssl
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Optional

HF_HOST = "huggingface.co"
CDN_SUFFIXES = (".hf.co", ".huggingface.co")
BLOCK = 1 << 20
UA = "okc-notpellew-realprobe/1 (stdlib http.client; pinned content-addressed range reads)"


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
            raise FetchError(f"resolve {path}: {type(exc).__name__}") from None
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
                raise FetchError(f"GET {path} {start}-{end}: {type(exc).__name__}") from None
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
