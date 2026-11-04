#!/usr/bin/env python3
"""CPU fixtures for the real-weight probe (host python3, stdlib only; no GPU, no docker, no network unless --live).

  python3 -I serving/m0_20261104_realprobe/tests/fixtures_cpu.py [--live]

A. box/hfrange.py against a FAKE Hugging Face (resolve 302 + CDN 206 on 127.0.0.1) and a fake checkpoint: a clean fetch;
   every fail-closed case (oid, size, Xet hash, missing headers, CDN ETag, Content-Range, range ignored, 404, a disallowed
   redirect host) must abort with the right exit code and keep no wrong bytes; resume after connection resets; 429 retry;
   the transfer cap (plan refusal, reservation, received-byte hard abort); the deadline; plan / manifest / scratch guards.
B. The pinned real plan: every item inside its pinned file, equal to its tensor-map slice, all 24 Q1 (layer, rank) items,
   the plan under the cap.
C. box/rp_summary.py on synthetic stage records: a clean positive control, and a must-FAIL case for every pre-registered
   blocker (B1 crash / hang / illegal access, B2 nonfinite at Q1 / Q3 / Q4 / Q5, B3 fallback at Q1 / Q3 / Q2 guards /
   header / eps, B4 LUT at Q1 / Q2, B5 Q4 bound and bit-exact, B6 default-environment build), plus the non-blocker paths
   (incomplete, fetch failed closed -> tell T3, report-only PRMT).
D. box/rp_lib.sh stage caps with a stub container command: a stage that overruns its cap is killed at the cap (rc 124) and
   the summary calls it a HANG when it was computing, CAPPED-WAITING when it was waiting for data; the batch's hard end
   clips a cap and skips a stage that has no time left.
--live: the executor on the REAL mirror, for a plan of header bytes only (no weights), every request oid-checked.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import random
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "box"))
import hfrange  # noqa: E402
import rp_summary  # noqa: E402

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


# ============================================================================ A. fake Hugging Face
class FakeHF:
    """resolve: HEAD /<repo>/resolve/<rev>/<file> -> 302 + X-Linked-Etag / -Size / X-Xet-Hash + Location /cdn/<file>;
    CDN: GET /cdn/<file> with Range -> 206 + ETag + Content-Range. `mode[file]` injects one fault."""

    def __init__(self, files: dict):
        self.files = files            # name -> bytes
        self.oid = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
        self.xet = {n: hashlib.sha256(b"xet" + b).hexdigest() for n, b in files.items()}
        self.mode = {}
        self.resets_left = {}
        self.count = {"head": 0, "get": 0, "get_bytes": 0}
        self.lock = threading.Lock()
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_HEAD(self):
                with fake.lock:
                    fake.count["head"] += 1
                parts = urllib.parse.urlsplit(self.path).path.split("/")
                name = urllib.parse.unquote(parts[-1])
                m = fake.mode.get(name, "ok")
                if name not in fake.files or m == "404":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if m == "429_once" and not fake.resets_left.get(("429", name)):
                    fake.resets_left[("429", name)] = True
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if m == "no_redirect":
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(302)
                if m != "no_linked_etag":
                    oid = fake.oid[name] if m != "wrong_oid" else "0" * 64
                    self.send_header("X-Linked-Etag", f'"{oid}"')
                self.send_header("X-Linked-Size", str(len(fake.files[name]) + (1 if m == "wrong_size" else 0)))
                if m != "no_xet":
                    self.send_header("X-Xet-Hash", fake.xet[name] if m != "wrong_xet" else "f" * 64)
                host = f"127.0.0.1:{self.server.server_address[1]}" if m != "bad_host" else "evil.example.com"
                self.send_header("Location", f"http://{host}/cdn/{urllib.parse.quote(name)}?sig=public")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                with fake.lock:
                    fake.count["get"] += 1
                name = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path.split("/")[-1])
                m = fake.mode.get(name, "ok")
                data = fake.files[name]
                rng = self.headers.get("Range", "")
                a, b = (int(x) for x in rng.split("=")[1].split("-"))
                if m == "range_ignored":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("ETag", f'"{fake.xet[name]}"')
                    self.end_headers()
                    try:
                        self.wfile.write(data)
                    except OSError:
                        pass
                    with fake.lock:
                        fake.count["get_bytes"] += len(data)
                    return
                body = data[a:b + 1]
                if m == "slow":   # trickle: 16 KiB every 0.2 s
                    self.send_response(206)
                    self.send_header("ETag", f'"{fake.xet[name]}"')
                    self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    try:
                        for k in range(0, len(body), 16384):
                            self.wfile.write(body[k:k + 16384])
                            self.wfile.flush()
                            time.sleep(0.2)
                    except OSError:
                        pass
                    return
                self.send_response(206)
                if m not in ("no_etag",):
                    self.send_header("ETag", f'"{fake.xet[name] if m != "wrong_etag" else "e" * 64}"')
                cr = f"bytes {a}-{b}/{len(data)}" if m != "wrong_cr" else f"bytes {a}-{b + 1}/{len(data)}"
                self.send_header("Content-Range", cr)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if m == "reset":
                    with fake.lock:
                        left = fake.resets_left.get(name, 0)
                        if left > 0:
                            fake.resets_left[name] = left - 1
                    if left > 0:   # send part of the body, then drop the connection
                        cut = max(1, len(body) // 3)
                        self.wfile.write(body[:cut])
                        self.wfile.flush()
                        with fake.lock:
                            fake.count["get_bytes"] += cut
                        self.close_connection = True
                        try:
                            self.connection.shutdown(2)
                        except OSError:
                            pass
                        return
                self.wfile.write(body)
                with fake.lock:
                    fake.count["get_bytes"] += len(body)

        class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

            def handle_error(self, request, client_address):   # injected resets: expected, not noise
                pass

        self.srv = S(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def manifest(self) -> dict:
        return {"files": [{"path": n, "size": len(b), "lfs_oid": self.oid[n], "xet_hash": self.xet[n]} for n, b in self.files.items()],
                "box_mirror": {"repo": "mirror/fake", "rev": "a" * 40}}


def make_plan(man_path: Path, items: list) -> dict:
    return {"manifest_md5": hashlib.md5(man_path.read_bytes()).hexdigest(), "mirror": {"repo": "mirror/fake", "rev": "a" * 40}, "items": items}


def run_fetch(fake: FakeHF, items: list, *, cap=10**9, deadline=0.0, chunk=1 << 16, workers=4, attempts=6, manifest=None,
              plan_override=None, pre=None):
    d = Path(tempfile.mkdtemp(prefix="rp_fx_"))
    man = d / "manifest.json"
    man.write_text(json.dumps(manifest or fake.manifest()))
    plan = plan_override or make_plan(man, items)
    (d / "plan.json").write_text(json.dumps(plan))
    (d / "scratch").mkdir()
    if pre:
        pre(d)
    argv = ["fetch", "--plan", str(d / "plan.json"), "--manifest", str(man), "--scratch", str(d / "scratch"), "--state-dir", str(d / "state"),
            "--cap-bytes", str(cap), "--workers", str(workers), "--chunk-bytes", str(chunk), "--attempts", str(attempts), "--rps", "200",
            "--test-base", fake.base()]
    if deadline:
        argv += ["--deadline-epoch", str(deadline)]
    # run in a subprocess so signal handlers / exit codes are the real ones
    r = subprocess.run([sys.executable, "-I", str(ROOT / "box/hfrange.py"), *argv], capture_output=True, text=True, timeout=120)
    st = json.loads((d / "state/fetch_state.json").read_text()) if (d / "state/fetch_state.json").exists() else {}
    ab = json.loads((d / "state/FETCH_ABORT.json").read_text()) if (d / "state/FETCH_ABORT.json").exists() else None
    return r.returncode, st, ab, d, r.stdout + r.stderr


def part_a() -> None:
    rnd = random.Random(7)
    files = {"model-00001-of-00002.safetensors": bytes(rnd.getrandbits(8) for _ in range(700_000)),
             "model-00002-of-00002.safetensors": bytes(rnd.getrandbits(8) for _ in range(500_000))}
    fake = FakeHF(files)
    f1, f2 = list(files)
    items = [{"id": "a", "group": "g1", "file": f1, "start": 1000, "end": 300_000},
             {"id": "b", "group": "g2", "file": f2, "start": 0, "end": 499_999},
             {"id": "c", "group": "g2", "file": f1, "start": 650_000, "end": 700_000}]
    planned = sum(i["end"] - i["start"] for i in items)

    def content_ok(d):
        return all((d / "scratch" / f"{i['id']}.bin").read_bytes() == files[i["file"]][i["start"]:i["end"]] for i in items)

    rc, st, ab, d, _ = run_fetch(fake, items)
    check("A1 clean fetch: exit 0, every item's bytes equal the source slice, bytes counted == planned",
          rc == 0 and content_ok(d) and st.get("bytes_used") == planned and st.get("status") == "complete", f"rc {rc} used {st.get('bytes_used')}")
    for mode, code, kind in (("wrong_oid", 10, "pin_mismatch"), ("no_linked_etag", 10, "missing_content_address"),
                             ("wrong_xet", 10, "pin_mismatch"), ("no_xet", 10, "missing_content_address"), ("wrong_size", 10, "pin_mismatch"),
                             ("no_etag", 10, "missing_content_address"), ("wrong_etag", 10, "pin_mismatch"), ("wrong_cr", 10, "pin_mismatch"),
                             ("no_redirect", 10, "missing_content_address"), ("range_ignored", 12, "fatal_http"), ("404", 12, "fatal_http"),
                             ("bad_host", 12, "fatal_http")):
        fake.mode = {f2: mode}
        fake.count = {"head": 0, "get": 0, "get_bytes": 0}
        rc, st, ab, d, out = run_fetch(fake, items)
        wrong_kept = (d / "scratch/b.bin").exists()
        check(f"A2 fail closed on '{mode}': exit {code}, abort {kind}, the affected item never completes",
              rc == code and (ab or {}).get("kind") == kind and not wrong_kept, f"rc {rc} abort {ab and ab.get('kind')} b.bin {wrong_kept}")
        if mode == "range_ignored":
            other = sum(i["end"] - i["start"] for i in items if (d / "scratch" / f"{i['id']}.bin").exists())
            check("A3 a 200 to a ranged GET is refused before its body is read (no byte of the 200 body counted or kept)",
                  st.get("bytes_used", 0) - other == 0, f"used {st.get('bytes_used')} completed {other}")
    fake.mode = {f1: "reset", f2: "reset"}
    fake.resets_left = {f1: 5, f2: 5}
    rc, st, ab, d, _ = run_fetch(fake, items, chunk=1 << 20, attempts=10)
    check("A4 resume after connection resets: exit 0, content exact, resets counted, no byte fetched twice",
          rc == 0 and content_ok(d) and st["client"]["resets"] >= 5 and st.get("bytes_used") == planned,
          f"rc {rc} resets {st.get('client', {}).get('resets')} used {st.get('bytes_used')} planned {planned}")
    fake.mode = {f1: "reset"}
    fake.resets_left = {f1: 10_000}
    rc, st, ab, d, _ = run_fetch(fake, items[:1], chunk=1 << 20, attempts=3)
    check("A5 persistent resets: retries exhausted, the item is failed, not completed", rc in (3, 13) and not (d / "scratch/a.bin").exists(), f"rc {rc}")
    fake.mode = {f1: "429_once"}
    fake.resets_left = {}
    rc, st, ab, d, _ = run_fetch(fake, items[:1])
    a_ok = (d / "scratch/a.bin").exists() and (d / "scratch/a.bin").read_bytes() == files[f1][1000:300_000]
    check("A6 HTTP 429 once: retried, exit 0, content exact", rc == 0 and a_ok, f"rc {rc}")
    fake.mode = {}
    fake.count = {"head": 0, "get": 0, "get_bytes": 0}
    rc, st, ab, d, out = run_fetch(fake, items, cap=planned - 1)
    check("A7 cap: a plan above the transfer cap is refused before any request (exit 2, no request sent)",
          rc == 2 and fake.count["get"] == 0 and fake.count["head"] == 0, f"rc {rc} {fake.count}")
    b = hfrange.Budget(1000)
    b.reserve(600)
    try:
        b.reserve(401)
        ok = False
    except hfrange.BudgetExceeded:
        ok = True
    check("A8 cap: a reservation beyond the cap raises BudgetExceeded (hard abort)", ok)
    b2 = hfrange.Budget(1000)
    try:
        b2.add(1001, reserved=False)
        ok = False
    except hfrange.BudgetExceeded:
        ok = True
    check("A9 cap: received bytes beyond the cap raise BudgetExceeded", ok)
    pins = hfrange.load_pins(fake.manifest())
    cl = hfrange.Client("mirror/fake", "a" * 40, pins, hfrange.Budget(100_000), test_base=fake.base(), rps=200)
    g0 = fake.count["get"]
    try:
        cl.read_range(f1, 0, 200_000, lambda o, blk: None)
        ok = False
    except hfrange.BudgetExceeded:
        ok = fake.count["get"] == g0
    check("A10 cap: a single request larger than the remaining budget is refused before it is sent", ok)
    rc, st, ab, d, _ = run_fetch(fake, items, deadline=time.time() - 1)
    check("A11 deadline passed: exit 3 (stopped), nothing completed", rc == 3 and st.get("items_done") == 0, f"rc {rc}")
    man = Path(tempfile.mkdtemp()) / "m.json"
    man.write_text("{}")
    rc, st, ab, d, _ = run_fetch(fake, items, plan_override={"manifest_md5": "0" * 32, "mirror": {"repo": "mirror/fake", "rev": "a" * 40}, "items": items})
    check("A12 a plan made from another manifest is refused (exit 2)", rc == 2, f"rc {rc}")
    bad = [dict(items[0], end=10**9)]
    rc, st, ab, d, _ = run_fetch(fake, bad)
    check("A13 an item outside its pinned file is refused (exit 2)", rc == 2, f"rc {rc}")
    rc, st, ab, d, _ = run_fetch(fake, items, pre=lambda d: (d / "scratch/a.bin").write_bytes(b"x"))
    check("A14 a leftover .bin in the scratch is refused (exit 2)", rc == 2, f"rc {rc}")
    try:
        hfrange.Client("mirror/fake", "a" * 40, pins, hfrange.Budget(1), test_base="http://10.0.0.1:80")
        ok = False
    except ValueError:
        ok = True
    check("A15 the test server must be 127.0.0.1 (no other http target)", ok)
    prod = hfrange.Client("mirror/fake", "a" * 40, pins, hfrange.Budget(1))
    check("A16 production client: only https CDN hosts under hf.co / huggingface.co", prod._allowed_cdn("https", "us.aws.cdn.hf.co")
          and prod._allowed_cdn("https", "cas-bridge.xethub.hf.co") and not prod._allowed_cdn("http", "us.aws.cdn.hf.co")
          and not prod._allowed_cdn("https", "evilhf.co") and not prod._allowed_cdn("https", "127.0.0.1"))
    try:
        hfrange.Client("mirror/fake", "main", pins, hfrange.Budget(1))
        ok = False
    except ValueError:
        ok = True
    check("A17 the mirror revision must be a pinned commit sha, not a branch", ok)
    src = (ROOT / "box/hfrange.py").read_text()
    check("A18 hfrange sends no Authorization header and reads no token", "Authorization" not in src.replace("no Authorization", "")
          and "HF_TOKEN" not in src and ".cache/huggingface" not in src)
    # A19: the launcher stops the fetcher PROCESS through its pid file (SIGTERM): it stops between blocks, exits 3
    fake.mode = {f1: "slow", f2: "slow"}
    d = Path(tempfile.mkdtemp(prefix="rp_fx_term_"))
    man = d / "manifest.json"
    man.write_text(json.dumps(fake.manifest()))
    (d / "plan.json").write_text(json.dumps(make_plan(man, items)))
    (d / "scratch").mkdir()
    proc = subprocess.Popen([sys.executable, "-I", str(ROOT / "box/hfrange.py"), "fetch", "--plan", str(d / "plan.json"), "--manifest", str(man),
                             "--scratch", str(d / "scratch"), "--state-dir", str(d / "state"), "--cap-bytes", str(10**9), "--workers", "2",
                             "--chunk-bytes", str(1 << 20), "--rps", "200", "--test-base", fake.base()], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(50):
        if (d / "state/fetcher.pid").exists():
            break
        time.sleep(0.1)
    time.sleep(1.0)
    pid_s, start_s = (d / "state/fetcher.pid").read_text().split()
    pid = int(pid_s)
    own_start = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    os.kill(pid, 15)
    t0 = time.time()
    rc = proc.wait(timeout=60)
    st = json.loads((d / "state/fetch_state.json").read_text())
    bins = {b.stem for b in (d / "scratch").glob("*.bin")}
    exact = all((d / "scratch" / f"{i['id']}.bin").read_bytes() == files[i["file"]][i["start"]:i["end"]] for i in items if i["id"] in bins)
    check("A19 SIGTERM to the pid in fetcher.pid (the fetcher itself): exit 3 'stopped' within seconds; only complete items are .bin "
          "(exact bytes), the interrupted ones are not; round 3: the pid file is '<pid> <start time>' and the start time is the process's own",
          pid == proc.pid and start_s == own_start and rc == 3 and st["status"] == "stopped" and time.time() - t0 < 15
          and exact and len(bins) < len(items), f"rc {rc} status {st['status']} {time.time() - t0:.1f}s complete {sorted(bins)}")
    fake.mode = {}
    fake.srv.shutdown()
    # A20 (Sol RP-S6): an error body is never read, so the cap holds on bytes actually read (the reviewer's mock, adapted)
    class Resp:
        status = 503
        def getheaders(self):
            return [("Content-Length", "65536")]
        def read(self, n=-1):
            Resp.read_calls += 1
            return b"x" * (65536 if n is None or n < 0 else min(n, 65536))
    Resp.read_calls = 0
    class Conn:
        def request(self, *a, **k):
            pass
        def getresponse(self):
            return Resp()
        def close(self):
            pass
    b = hfrange.Budget(8)
    pin = hfrange.Pin("p", 100, "1" * 64, "2" * 64)
    c = hfrange.Client("r", "a" * 40, {"p": pin}, b)
    c.resolve = lambda p: ("https", "cdn.hf.co", 443, "/x")
    c._conn = lambda *a: Conn()
    try:
        c.read_range("p", 0, 7, lambda *a: None)
        how = "no exception"
    except hfrange.FetchError:
        how = "FetchError (retryable 503)"
    except hfrange.BudgetExceeded:
        how = "BudgetExceeded"
    check("A20 a 503 body is never read: 0 body bytes counted, the cap (8 B) never passed", b.used == 0 and Resp.read_calls == 0 and b.used <= b.cap,
          f"{how}; used {b.used} reads {Resp.read_calls}")


# ============================================================================ B. the pinned real plan
def part_b() -> None:
    man = ROOT / "manifest"
    plan = json.loads((man / "fetch_plan.json").read_text())
    pinned = json.loads((man / "PINNED_MANIFEST.json").read_text())
    tm = json.loads((man / "tensor_map.json").read_text())["tensors"]
    sizes = {f["path"]: f["size"] for f in pinned["files"]}
    check("B1 plan made from the pinned manifest (md5)", plan["manifest_md5"] == hashlib.md5((man / "PINNED_MANIFEST.json").read_bytes()).hexdigest())
    check("B2 every item inside its pinned file", all(0 <= i["start"] < i["end"] <= sizes[i["file"]] for i in plan["items"]))
    esz = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}
    ok = True
    for it in plan["items"]:
        t = tm[it["tensor"]]
        n = 1
        for x in it["shape"]:
            n *= x
        ok &= it["end"] - it["start"] == n * esz[it["dtype"]] and t["file"] == it["file"] and t["start"] <= it["start"] and it["end"] <= t["end"]
    check("B3 every item is a slice of its tensor (bytes == shape x dtype, inside the tensor)", ok)
    q1 = {(i["layer"], i["rank"]) for i in plan["items"] if i["group"] == "q1"}
    q1_order = []
    for i in plan["items"]:
        if i["group"] == "q1" and i["layer"] not in q1_order:
            q1_order.append(i["layer"])
    check("B4 Q1 covers layers 1, 2, 31, 59 x ranks 0..7 (32 items x 4 tensors), fetched in SERVING order 1, 2, 31, 59 (layer 1 first)",
          q1 == {(L, r) for L in (1, 2, 31, 59) for r in range(8)} and sum(1 for i in plan["items"] if i["group"] == "q1") == 128
          and q1_order == [1, 2, 31, 59], str(q1_order))
    check("B5 plan total <= 44e9 < cap 45e9 (round 2, T3 decision 6)", plan["total_bytes"] <= 44e9 and plan["cap_bytes"] == 45_000_000_000, f"{plan['total_bytes']}")
    check("B6 mirrors matched the official oids", json.loads((man / "compare.json").read_text())["verdict"] == "MATCH")
    q2l = {i["layer"] for i in plan["items"] if i["group"] in ("q2small", "q1small")}
    check("B7 small tensors for all 60 NVFP4 layers", q2l == set(range(1, 61)))
    order = [i["group"] for i in plan["items"]]
    check("B8 fetch order: q1small, q3front, q1, q2small, q2scales", [g for k, g in enumerate(order) if k == 0 or order[k - 1] != g]
          == ["q1small", "q3front", "q1", "q2small", "q2scales"])


# ============================================================================ C. the ONE validator (round 3: strict schemas)
# The positive control is GENERATED by the producer (tests/control_from_producer.py: realprobe.py's own stage functions on
# CPU stand-ins); every must-FAIL case below mutates that control. Producer-generated VARIANTS cover the admission rules.
# Independent literal inventories (not imported from rp_summary, so a wrong constant there cannot pass unnoticed).
F_RANKS = list(range(8))
F_Q1_LAYERS = [1, 2, 31, 59]
MAIN = ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1"]
DEFS = [MAIN + ["-DOKC_MRND=2", "-DOKC_DET=1"], MAIN + ["-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]]
CONTROL = HERE / "out/control_tree"


def stage_write(root, d, name, rec, rc=0, prog=None, log="fine\n"):
    (root / d / "run").mkdir(parents=True, exist_ok=True)
    (root / d / "exitcode").write_text(f"{rc}\n")
    (root / d / f"{name}.log").write_text(log)
    (root / d / "run/progress.txt").write_text((prog or f"done:{name}") + "\n2026-11-04T00:00:00Z\n")
    if rec is not None:
        (root / d / f"run/stage_{name}.json").write_text(json.dumps(rec))


def generate_controls() -> bool:
    """The producer-generated controls (clean + the admission variants), through the host venv's torch (CPU)."""
    py = REPO / ".venv/bin/python"
    r = subprocess.run([str(py), "-I", str(HERE / "control_from_producer.py"), "--variant", "all"], capture_output=True, text=True, timeout=1800)
    (HERE / "out/control_from_producer.log").write_text(r.stdout + r.stderr)
    return r.returncode == 0 and (CONTROL / "02_q1/run/stage_q1.json").exists()


def complete_tree(root: Path, variant: str = "clean") -> None:
    """The GENUINELY complete, clean record set, generated by the producer (not by hand): a copy of tests/out/control_tree."""
    src = CONTROL if variant == "clean" else HERE / f"out/control_{variant}"
    shutil.copytree(src, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("SUMMARY.json", "REPORT.md"))


def clean_tree(root: Path) -> None:
    """ROUND 1's (partial) positive control, kept byte-for-byte in behaviour because the reviewers' verbatim fixtures
    (tests/reviewers/) build on it: under the round-2 summary it is itself rejected (incomplete inventories)."""
    def stage(d, name, rec, rc=0, prog=None):
        stage_write(root, d, name, rec, rc, prog)
    def q1_item(L, r):
        gates = [{"label": f"T{t}", "T": t, "row": 1.3e-3, "nonfinite": 0, "bounds": {"row": 5.2e-3}, "pass": True} for t in range(1, 8)]
        gates += [{"label": f"T{t}", "T": t, "batch": 7e-4, "row": 1.5e-3, "nonfinite": 0, "bounds": {"batch": 1.2e-3, "row": 5.2e-3}, "pass": True}
                  for t in (8, 16, 17, 32, 128, 256, 385, 400)]
        gates += [{"label": "T<8 pooled", "rows": 28, "batch": 7.6e-4, "bounds": {"batch": 1e-3}, "pass": True},
                  {"label": "iso32", "T": 32, "batch": 6e-4, "row": 1.7e-3, "expert": 1.7e-3, "nonfinite": 0,
                   "bounds": {"batch": 1.2e-3, "row": 5.2e-3, "expert": 2.8e-3}, "pass": True}, {"label": "empty", "pass": True}]
        return {"layer": L, "rank": r, "path": "FAST", "hook_s": 4.4, "build": "SC6", "replay": {"gates": gates, "summary": "x"},
                "replay_matches_module_log": True, "forwards": [{"T": 8, "nonfinite": 0}]}
    def q3_case(name, T):
        return {"case": name, "family": name[0], "T": T, "nonfinite": {"m0d": 0, "stock_a1": 0, "stock_a2": 0, "stock_b": 0},
                "vs_marlin": 7e-4, "row_vs_marlin": 2e-3, "marlin_bit_equal": 0.96, "max_abs_vs_marlin": 1e-3,
                "stock_aa": {"batch": 2.8e-4, "row": 1.8e-3, "bit": 0.995, "max_abs": 5e-4}, "gap_over_aa": {"batch": 2.5, "row": 1.1},
                "qualification_band": {}, "local_routes": T, "tokens_routed": T}
    ranks = [{"rank": r, "rc": 0, "verdict": "OK", "build": "SC6", "forwards": [{"T": t, "nonfinite": 0} for t in (1, 8, 32, 256)],
              "log": ["[fast-moe m0d] experts@0: fast path ... build 62.8s"], "give_up": []} for r in range(8)]
    stage("01_q5build", "q5build", {"verdict": "PASS", "ranks": ranks, "build_failure_ranks": []})
    stage("01b_stockwarm", "stockwarm", {"verdict": "REPORT", "calls": []})
    stage("02_q1", "q1", {"verdict": "COMPLETE", "items": [q1_item(L, r) for L in (59, 2, 31) for r in range(8)]})
    items = [{"layer": L, "rank": r, "status": "FAST", "build": "SC6", "cases": [q3_case(f"R{t}", t) for t in (1, 8, 256)]}
             for L in (59, 2, 31) for r in range(8)]
    stage("03_q3", "q3", {"verdict": "COMPLETE", "items": items, "layer_sums": []})
    layers = [{"layer": L, "status": "MEASURED", "header_ok": True, "excluded": [False, False], "guards_pass_all_ranks": True,
               "norm": {"eff_abs_min": 0.6, "inexact_elements": 0}, "scale_bytes": [{"rank": r, "min": 0x44, "max": 0x7E, "experts": 8} for r in range(8)],
               "sampled_experts": 64, "any_outside_prmt": False, "any_below_sc6": False} for L in range(1, 61)]
    stage("04_q2", "q2", {"verdict": "COMPLETE", "layers": layers, "measured_layers": 60, "guard_failures": [], "header_failures": [],
                          "lut_layers": [], "prmt_not_sc6_layers": [], "config": {"post_norm_eps": 1e-8, "post_norm_eps_equals_kernel": True}})
    stage("05_q4", "q4", {"verdict": "PASS", "numerics_verdict": "PASS", "numerics_why": [], "soak_verdict": "PASS", "soak_complete": True,
                          "soak": [{"config": "default", "T": 24, "pass": True, "N": 300, "fail": 0, "synced_fail": [], "nonfinite": 0,
                                    "queued_bits_differ": 0, "synced_bits_differ": 0}],
                          "cases": [{"kind": "board", "lo": 0, "config": "default", "case": "T24", "nonfinite": 0, "vs_oracle": 7e-4,
                                     "row_vs_oracle": 2e-3, "vs_marlin": 7e-4, "marlin_bit_equal": 0.96}], "expected_inventory": [{}]})
    (root / "fetch").mkdir(exist_ok=True)
    (root / "fetch/fetch_state.json").write_text(json.dumps({"status": "complete", "items_done": 2236, "items_total": 2236, "abort": None,
                                                             "bytes_used": 33_451_000_000, "cap_bytes": 35_000_000_000, "groups": {}, "client": {}}))


def summarize(root: Path) -> tuple:
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = rp_summary.main(["--results", str(root)])
    s = json.loads((root / "SUMMARY.json").read_text())
    return rc, s


def mutate(root: Path, d: str, name: str, fn) -> None:
    p = root / d / f"run/stage_{name}.json"
    rec = json.loads(p.read_text())
    fn(rec)
    p.write_text(json.dumps(rec))


def q1i(L, r):
    return F_Q1_LAYERS.index(L) * 8 + r


FAST_ONLY = ("defines", "build", "selftest_logged", "natives_freed", "module_seconds", "replay", "replay_matches_module_log", "forced_full_pass",
             "forwards", "replay_note", "replay_error")


def as_fallback(it: dict, reason: str, *, oom=False, keep_replay=False) -> dict:
    """A realistic Q1 FALLBACK record from a FAST one: the hook's reason line, no FAST-only fields (as q1_record writes it)."""
    out = {k: v for k, v in it.items() if k not in FAST_ONLY or (keep_replay and k in ("replay", "forced_full_pass"))}
    out.update(path="FALLBACK", reason=reason, log=[reason], give_up=[], oom=oom, admission_mode=it["admission_expected"])
    return out


def part_c() -> None:
    check("C00 the producer-generated controls exist (tests/control_from_producer.py --variant all, host venv torch on CPU)",
          generate_controls(), (HERE / "out/control_from_producer.log").read_text()[-300:] if (HERE / "out/control_from_producer.log").exists() else "")

    def fresh(variant="clean"):
        root = Path(tempfile.mkdtemp(prefix="rp_sum_"))
        complete_tree(root, variant)
        return root

    root = fresh()
    rc, s = summarize(root)
    check("C0 positive control GENERATED BY THE PRODUCER (every inventory, every field) -> NO BLOCKER; COMPLETE, exit 0",
          rc == 0 and not s["blockers"] and not s["incomplete"] and not s["invalid"], f"rc {rc} {s['blockers'][:1]} {s['invalid'][:2]} {s['incomplete'][:2]}")
    q1 = json.loads((root / "02_q1/run/stage_q1.json").read_text())
    modes = {(i["layer"], i["admission_mode"]) for i in q1["items"]}
    check("C0a the control ran the frozen module's own admission in serving order: layer 1 full sweep, layers 2 / 31 / 59 its later-layer "
          "sweep (key cached by layer 1), every recomputation equal to the module's logged string",
          modes == {(1, "full"), (2, "short"), (31, "short"), (59, "short")} and all(i["replay_matches_module_log"] for i in q1["items"]), str(sorted(modes)))
    check("C0b REPORT.md written", "REALPROBE NO BLOCKER; COMPLETE" in (root / "REPORT.md").read_text())
    root = Path(tempfile.mkdtemp(prefix="rp_sum_legacy_"))
    clean_tree(root)
    rc, s = summarize(root)
    check("C0c round 1's partial hand-built control is REJECTED (nonzero)", rc != 0, f"rc {rc} {(s['invalid'] + s['incomplete'])[:2]}")

    # ---- producer-generated admission variants (T3 decision 4; Sol RP2-S3)
    for v, want_rc, lst, needle, what in (
            ("prmt_l2_l31", 0, "reports", "Q1 L31 r", "layer 2 caches a SECOND define key (plain PRMT); layer 31 (same key) then runs serving's "
                                                     "later-layer sweep, not a forced full one; report only"),
            ("conditional_l31", 0, "reports", "CONDITIONAL fallback", "layer 31 with a new key and unsampled history fails only full-sweep "
                                                                      "gates: CONDITIONAL, report only, named"),
            ("certain_l2", 1, "blockers", "B3 fallback (full sweep, certain in serving): Q1 L2", "layer 2 (history complete: layer 1 sampled) "
                                                                                                "fails its full sweep: a CERTAIN B3"),
            ("forced_l59", 0, "reports", "FORCED FULL SWEEP WOULD FAIL", "layer 59 passes serving's sweep; its forced full sweep would fail: report")):
        root = fresh(v)
        rc, s = summarize(root)
        q1v = json.loads((root / "02_q1/run/stage_q1.json").read_text())
        extra = True
        if v == "prmt_l2_l31":
            extra = {(i["layer"], i["admission_mode"], i["build"]) for i in q1v["items"]} == {(1, "full", "SC6"), (2, "full", "PRMT"), (31, "short", "PRMT"),
                                                                                                (59, "short", "SC6")}
        hit = [x for x in s[lst] if needle in x]
        check(f"C variant {v}: exit {want_rc}: {what}", rc == want_rc and len(hit) == 8 and extra and not s["invalid"],
              f"rc {rc} hits {len(hit)} X {s['invalid'][:1]} B {s['blockers'][:1]}")

    def case(tag, fn, want_rc, want_list, prefix):
        root = fresh()
        fn(root)
        rc, s = summarize(root)
        hit = [b for b in s[want_list] if b.startswith(prefix) or prefix in b]
        check(f"C {tag}: exit {want_rc} with '{prefix}' in {want_list}", rc == want_rc and bool(hit),
              f"rc {rc} B {s['blockers'][:1]} X {s['invalid'][:1]} I {s['incomplete'][:1]}")

    M = mutate
    # ---- B1
    case("B1 crash (Q1 exit 4)", lambda r: ((r / "02_q1/exitcode").write_text("4\n"), M(r, "02_q1", "q1", lambda x: x.update(verdict="CRASH", error="RuntimeError: boom"))), 1, "blockers", "B1 crash")
    case("B1 hang (Q3 killed while computing)", lambda r: ((r / "03_q3/exitcode").write_text("124\n"), (r / "03_q3/run/progress.txt").write_text("gpu:q3:L59.r3\n")), 1, "blockers", "B1 hang")
    case("B1 illegal access text EARLY in a long log (whole-file scan)", lambda r: (r / "05_q4/q4.log").write_text(
        "RuntimeError: CUDA error: an illegal memory access was encountered\n" + "x" * 600_001), 1, "blockers", "B1 illegal")
    case("B1 stockwarm crash (T3 decision 2)", lambda r: ((r / "01b_stockwarm/exitcode").write_text("4\n"),
                                                          M(r, "01b_stockwarm", "stockwarm", lambda x: x.update(verdict="CRASH", error="RuntimeError: x"))), 1, "blockers", "stage stockwarm")
    case("B1 stockwarm illegal access in its log", lambda r: (r / "01b_stockwarm/stockwarm.log").write_text("CUDA error: an illegal memory access\n"), 1, "blockers", "B1 illegal")
    case("B1 Q1 item raised (L59, last in serving order)", lambda r: M(r, "02_q1", "q1", lambda x: x["items"].__setitem__(q1i(59, 4), {"layer": 59, "rank": 4, "path": "ERROR", "error": "RuntimeError"})), 1, "blockers", "B1 crash: Q1")
    case("B1 Q3 item raised", lambda r: M(r, "03_q3", "q3", lambda x: x["items"].__setitem__(2, {"layer": 1, "rank": 2, "status": "ERROR", "error": "KeyError"})), 1, "blockers", "B1 crash: Q3")
    case("B6 Q5 rank crashed (not OOM)", lambda r: M(r, "01_q5build", "q5build", lambda x: x["ranks"][3].update(rc=4, verdict="CRASH", error="RuntimeError: x")), 1, "blockers", "B6")
    # ---- B2
    case("B2 nonfinite Q3 case", lambda r: M(r, "03_q3", "q3", lambda x: x["items"][5]["cases"][1]["nonfinite"].update(m0d=3)), 1, "blockers", "B2")
    case("B2 nonfinite Q3 layer sum", lambda r: M(r, "03_q3", "q3", lambda x: x["layer_sums"][3]["nonfinite"].update(m0d=1)), 1, "blockers", "B2")
    case("B2 nonfinite Q4 case", lambda r: M(r, "05_q4", "q4", lambda x: x["cases"][0].update(nonfinite=1)), 1, "blockers", "B2")
    case("B2 nonfinite Q4 soak", lambda r: M(r, "05_q4", "q4", lambda x: x["soak"][3].update(nonfinite=2)), 1, "blockers", "B2")
    case("B2 nonfinite Q5 forward", lambda r: M(r, "01_q5build", "q5build", lambda x: x["ranks"][0]["forwards"][1].update(nonfinite=2)), 1, "blockers", "B2")
    case("B2 nonfinite Q1 forward", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][0]["forwards"][0].update(nonfinite=1)), 1, "blockers", "B2")
    case("X Q1 recomputed gate nonfinite while the module admitted (contradiction)", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][2]["replay"]["gates"][0].update(nonfinite=1)), 1, "invalid", "pass")
    # ---- B3
    case("B3 Q1 fallback on CUDA OOM reads as OOM (L59)", lambda r: M(r, "02_q1", "q1", lambda x: x["items"].__setitem__(q1i(59, 1), as_fallback(
        x["items"][q1i(59, 1)], "[fast-moe m0d] experts@32: stock Marlin (OutOfMemoryError: CUDA out of memory)", oom=True))), 1, "blockers", "ON CUDA OOM")
    case("B3 Q1 later-layer fallback in serving's own (short) sweep", lambda r: M(r, "02_q1", "q1", lambda x: x["items"].__setitem__(q1i(59, 1), as_fallback(
        x["items"][q1i(59, 1)], "[fast-moe m0d] experts@32: stock Marlin (RuntimeError: self-test T16: rel L2 2.0e-03)"))), 1, "blockers", "B3 fallback (short sweep")
    case("B3 Q1 guard refusal (not a self-test)", lambda r: M(r, "02_q1", "q1", lambda x: x["items"].__setitem__(q1i(59, 2), as_fallback(
        x["items"][q1i(59, 2)], "[fast-moe m0d] experts@64: stock Marlin (post_expert_norm gain is not exactly 1 + bf16(w'))"))), 1, "blockers", "B3 fallback")
    case("B3 Q3 prepare fallback", lambda r: M(r, "03_q3", "q3", lambda x: x["items"][4].update(status="FALLBACK", prepare_log=["stock Marlin (...)"])), 1, "blockers", "B3 fallback")

    def q2_guard(r):
        def f(x):
            x["layers"][16]["ranks"][2]["refusal"] = "global scales must be finite and positive"
            x["layers"][16]["guards_pass_all_ranks"] = False
            x["guard_failures"] = [{"layer": 17, "ranks": [{"rank": 2, "refusal": "global scales must be finite and positive"}]}]
        M(r, "04_q2", "q2", f)
    case("B3 Q2 guard refusal (raw rank record, producer lists consistent)", q2_guard, 1, "blockers", "B3 certain fallback")
    case("B3 Q2 exclusion", lambda r: M(r, "04_q2", "q2", lambda x: x["layers"][43].update(excluded=[True, True])), 1, "blockers", "B3 certain fallback")
    # ---- B4
    def q1_lut(x):
        it = x["items"][q1i(59, 7)]
        it["scale_bytes"].update(below_0x40=1, outside_prmt=1)
        nolut = [[d for d in t if d not in ("-DOKC_PRMTSC=1", "-DOKC_SC6W=1")] for t in DEFS]
        it.update(build="LUT", expected_build="LUT", bytes_prmt_exact=False, bytes_sc6_ok=False, defines=nolut, own_key=[it["own_key"][0]] + nolut,
                  admission_expected="full", admission_mode="full", selftest_logged=it["replay"]["summary"])   # a new key: the full sweep ran
    case("B4 Q1 LUT (bytes, key and build agree)", lambda r: M(r, "02_q1", "q1", q1_lut), 1, "blockers", "B4 LUT")

    def q2_lut(r):
        def f(x):
            x["layers"][49]["scale_bytes"][3].update(outside_prmt=5, below_0x40=5, prmt=False, sc6=False)
            x["layers"][49].update(any_outside_prmt=True, any_below_sc6=True)
            x["lut_layers"] = [50]
        M(r, "04_q2", "q2", f)
    case("B4 Q2 sampled byte outside PRMT", q2_lut, 1, "blockers", "B4 LUT")
    # ---- B5
    case("B5 Q4 out-of-bound metric (raw value; producer says PASS)", lambda r: M(r, "05_q4", "q4", lambda x: x["cases"][5].update(vs_oracle=1.3e-3)), 1, "blockers", "B5 Q4 numerics")
    case("B5 Q4 independent reference differs", lambda r: M(r, "05_q4", "q4", lambda x: x["cases"][7].update(indep_bit_equal=0.999)), 1, "blockers", "B5 Q4 numerics")
    case("B5 Q4 bit-exact mismatch (raw counter; producer says pass)", lambda r: M(r, "05_q4", "q4", lambda x: x["soak"][0].update(queued_bits_differ=1)), 1, "blockers", "NOT BIT-EXACT")
    case("B5 Q4 stock A/A not finite (the qualification's rule)", lambda r: M(r, "05_q4", "q4", lambda x: x["cases"][9]["stock_aa"].update(finite=False, batch=float("nan"))), 1, "blockers", "stock A/A arm is not finite")
    case("B5 Q4 path gate", lambda r: M(r, "05_q4", "q4", lambda x: x["prepares"][2].update(path_ok=False)), 1, "blockers", "B5 Q4 path gate")
    # ---- B6
    case("B6 Q5 give-up latch (not OOM)", lambda r: M(r, "01_q5build", "q5build", lambda x: x["ranks"][0].update(
        give_up=["extension build/load: RuntimeError"], verdict="NOT FAST", path="FALLBACK")), 1, "blockers", "B6")
    case("B6 Q5 missing rank", lambda r: M(r, "01_q5build", "q5build", lambda x: x["ranks"].pop()), 1, "blockers", "B6 Q5 rank 7")
    # ---- INVALID: identity / schema / producer-vs-derived
    case("X Q1 duplicate items", lambda r: M(r, "02_q1", "q1", lambda x: x["items"].__setitem__(1, dict(x["items"][0]))), 1, "invalid", "duplicate")
    case("X Q1 FAST without recomputation / forwards", lambda r: M(r, "02_q1", "q1", lambda x: (x["items"][0].pop("replay"), x["items"][0].pop("forwards"))), 1, "invalid", "Q1 L1 r0")
    case("X Q1 a recomputed gate value out of bound while admitted", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][0]["replay"]["gates"][0].update(row=1.0)), 1, "invalid", "Q1 L1 r0")
    case("X Q1 wrong defines (DET=0)", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][0].update(defines=[["-DOKC_DET=0"]])), 1, "invalid", "defines")
    case("X Q1 replay-matches flag forged", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][0].update(replay_matches_module_log=False)), 1, "invalid", "replay_matches_module_log")
    case("X Q1 logged self-test string forged", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][3].update(selftest_logged="T1:r1.0e-04 T<8x28:1.0e-04")), 1, "invalid", "Q1 L1 r3")
    case("X Q1 layer 1 admitted with the short sweep", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][0].update(admission_mode="short")), 1, "invalid", "admission_mode")
    case("X Q1 seed keys not what this rank's earlier layers passed", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][q1i(31, 2)].update(seed_keys=[])), 1, "invalid", "seed_keys")
    case("X Q1 history forged complete", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][q1i(59, 2)]["history"].update(complete=True)), 1, "invalid", "history.complete")
    case("X Q1 a module bound changed (stage record)", lambda r: M(r, "02_q1", "q1", lambda x: x["module_gates"].update(_ROW_TOL=1.0)), 1, "invalid", "module_gates")
    case("X Q1 gate part string forged", lambda r: M(r, "02_q1", "q1", lambda x: x["items"][0]["replay"]["gates"][8].update(part="T16:1.0e-04/r1.0e-04")), 1, "invalid", "part")
    case("X Q1 producer verdict INCOMPLETE contradicts 32 clean items", lambda r: M(r, "02_q1", "q1", lambda x: x.update(verdict="INCOMPLETE")), 1, "invalid", "verdict")
    case("X Q3 FAST rank with zero cases", lambda r: M(r, "03_q3", "q3", lambda x: x["items"][0].update(cases=[])), 1, "invalid", "cases missing")
    case("X Q3 all eight-rank sums absent", lambda r: M(r, "03_q3", "q3", lambda x: x.update(layer_sums=[])), 1, "invalid", "eight-rank sums absent")
    case("X Q3 an m0c define tuple counted as M0d", lambda r: M(r, "03_q3", "q3", lambda x: x["items"][6].update(defines=[[d for d in t if d != "-DOKC_DET=1"] for t in DEFS])), 1, "invalid", "defines")
    case("X Q3 route counts impossible", lambda r: M(r, "03_q3", "q3", lambda x: x["items"][1]["cases"][3].update(tokens_routed=10**6)), 1, "invalid", "route counts")
    case("X Q2 zero layer records", lambda r: M(r, "04_q2", "q2", lambda x: x.update(layers=[])), 1, "invalid", "layer records absent")
    case("B3 Q2 producer list hides a raw refusal", lambda r: M(r, "04_q2", "q2", lambda x: x["layers"][0]["ranks"][0].update(refusal="x")), 1, "blockers", "B3 certain fallback")
    case("X Q4 producer FAIL on clean rows", lambda r: M(r, "05_q4", "q4", lambda x: x.update(numerics_verdict="FAIL")), 1, "invalid", "numerics_verdict")
    case("X Q4 an m0c row counted as M0d", lambda r: M(r, "05_q4", "q4", lambda x: x["cases"][0].update(variant="m0c")), 1, "invalid", "variant")
    case("X Q4 stock bound forged", lambda r: M(r, "05_q4", "q4", lambda x: x["cases"][4]["stock_bounds"].update(batch=1.0)), 1, "invalid", "stock_bounds")
    case("X Q5 eight copies of rank 0 (duplicates)", lambda r: M(r, "01_q5build", "q5build", lambda x: x.update(ranks=[dict(x["ranks"][0]) for _ in range(8)])), 1, "invalid", "duplicate")
    case("X Q5 hook started before the barrier", lambda r: M(r, "01_q5build", "q5build", lambda x: x["ranks"][2].update(t_hook_start=x["t_go"] - 5)), 1, "invalid", "barrier")
    case("X fetch receipt missing", lambda r: (r / "fetch/fetch_state.json").unlink(), 1, "invalid", "no fetch receipt")
    case("X a stage exit 0 without a record", lambda r: (r / "04_q2/run/stage_q2.json").unlink(), 1, "invalid", "without a valid stage record")
    case("X a malformed record never crashes the validator into silence", lambda r: M(r, "03_q3", "q3", lambda x: x.update(items="garbage")), 1, "invalid", "Q3")
    # ---- incomplete -> 3
    case("I capped while WAITING", lambda r: ((r / "02_q1/exitcode").write_text("124\n"), (r / "02_q1/run/progress.txt").write_text("wait:L31.r6\n")), 3, "incomplete", "CAPPED-WAITING")
    case("I Q1 items NO DATA (L59 r4-7; producer verdict INCOMPLETE)", lambda r: M(r, "02_q1", "q1", lambda x: (x["items"].__setitem__(slice(28, 32), [
        {"layer": 59, "rank": k, "path": "NO DATA", "why": "expert slices not fetched in time"} for k in range(4, 8)]), x.update(verdict="INCOMPLETE"))), 3, "incomplete", "NO DATA")
    case("I Q4 stopped early (cases absent)", lambda r: M(r, "05_q4", "q4", lambda x: x.update(cases=x["cases"][:100], numerics_verdict="FAIL", verdict="FAIL (INCOMPLETE)")), 3, "incomplete", "cases")
    case("I a skipped stage", lambda r: (shutil.rmtree(r / "05_q4"), (r / "05_q4.skipped").write_text("no time\n")), 3, "incomplete", "SKIPPED")
    case("I stockwarm absent", lambda r: shutil.rmtree(r / "01b_stockwarm"), 3, "incomplete", "stage stockwarm NOT RUN")

    def q5_oom(x):
        x["ranks"][0].update(verdict="NOT FAST", path="FALLBACK", forwards=[], oom=True, reason="[fast-moe m0d] experts@0: stock Marlin (OutOfMemoryError: CUDA out of memory)",
                             log=["[fast-moe m0d] experts@0: stock Marlin (OutOfMemoryError: CUDA out of memory)"])
        for k in ("defines", "build", "selftest_logged", "natives_freed", "module_seconds"):
            x["ranks"][0].pop(k, None)
        x.update(verdict="FAIL", oom_ranks=[0], builds_selected=sorted({str(y.get("build")) for y in x["ranks"]}))
    case("I Q5 OOM fallback reads as OOM, never COMPLETE", lambda r: M(r, "01_q5build", "q5build", q5_oom), 3, "incomplete", "Q5 OOM")

    def q5_stock(x):
        for y in x["ranks"]:
            y.update(verdict="NOT FAST", path="FALLBACK", forwards=[], reason="post_expert_norm gain refused", log=["stock Marlin (post_expert_norm gain refused)"])
        x.update(verdict="FAIL")
    case("I Q5 not fast without a build failure", lambda r: M(r, "01_q5build", "q5build", q5_stock), 3, "incomplete", "Q5 not answered")
    case("I Q5 memory peak not sampled", lambda r: M(r, "01_q5build", "q5build", lambda x: x["memory"].update(samples=0)), 3, "incomplete", "memory peak")

    # ---- fetch failed closed -> 4
    def fetch_pin(r):
        (r / "fetch/FETCH_ABORT.json").write_text(json.dumps({"kind": "pin_mismatch", "error": "PinMismatch: X-Linked-Etag ..."}))
        M(r, "02_q1", "q1", lambda x: x.update(verdict="INCOMPLETE", items=[dict(i, path="NO DATA") if i["layer"] == 59 else i for i in x["items"]]))
    case("T3 fetch failed closed (oid)", fetch_pin, 4, "stop_tell_t3", "pin_mismatch")
    case("T3 fetch byte-cap abort", lambda r: (r / "fetch/FETCH_ABORT.json").write_text(json.dumps({"kind": "budget", "error": "cap"})), 4, "stop_tell_t3", "budget")
    # ---- report-only
    root = fresh()

    def plain_prmt(x):
        x["layers"][11]["scale_bytes"][2].update(below_0x40=3, sc6=False)
        x["layers"][11]["any_below_sc6"] = True
        x["prmt_not_sc6_layers"] = [12]
    M(root, "04_q2", "q2", plain_prmt)
    rc, s = summarize(root)
    check("C plain-PRMT bytes in Q2 are REPORT only (exit 0)", rc == 0 and any("layer 12" in x and "PRMT" in x for x in s["reports"]), f"rc {rc} {s['invalid'][:1]}")
    root = fresh()

    def stock_nf(x):   # T3 decision 5 (Sol RP2-S4): stock-only nonfinite is REPORT only, never INVALID, and named prominently
        c = x["items"][0]["cases"][0]
        c["nonfinite"]["stock_a1"] = 1
        c.update(vs_marlin=float("nan"), row_vs_marlin=float("nan"), max_abs_vs_marlin=float("nan"))
        c["stock_aa"].update(batch=float("nan"), row=float("nan"))
    M(root, "03_q3", "q3", stock_nf)
    rc, s = summarize(root)
    check("C stock nonfinite (Q3) is REPORT only and named (T3 decision 5): exit 0, 'STOCK NONFINITE' in the reports",
          rc == 0 and any(x.startswith("STOCK NONFINITE") for x in s["reports"]) and "STOCK NONFINITE" in (root / "REPORT.md").read_text(), f"rc {rc} {s['invalid'][:1]}")
    root = fresh()
    (root / "cleanup_receipt.json").write_text(json.dumps({"verified": False, "container_absent": None, "scratch_absent": False}))
    rc, s = summarize(root)
    check("C an unverified cleanup receipt is named in the report (the launcher itself exits 6)", any("CLEANUP NOT VERIFIED" in x for x in s["reports"]), f"rc {rc}")


# ============================================================================ D. stage caps (bash, stub container)
def part_d() -> None:
    d = Path(tempfile.mkdtemp(prefix="rp_cap_"))
    probe = d / "probe"
    (probe / "box").mkdir(parents=True)
    shutil.copy(ROOT / "box/rp_lib.sh", probe / "box/rp_lib.sh")
    (probe / "box/realprobe.py").write_text(
        "import sys, time, pathlib\nout = pathlib.Path(sys.argv[sys.argv.index('--out') + 1]); out.mkdir(parents=True, exist_ok=True)\n"
        "step = {'q1': 'gpu:q1:L59.r0', 'q3': 'wait:q3:L2.r1'}.get(sys.argv[1], 'gpu:x')\n"
        "(out / 'progress.txt').write_text(step + '\\n')\ntime.sleep(60)\n")
    res = d / "results"
    res.mkdir()
    script = f"""
set -euo pipefail
RESULTS={res}; PROBE={probe}; LOCALP4=1; EXEC=(env)
source {probe}/box/rp_lib.sh
HARD_END=$(( $(date +%s) + 750 )); STAGE_END=$(( HARD_END - 150 ))
t0=$(date +%s); run_stage 02_q1 q1 4 1; t1=$(date +%s); echo "q1_elapsed=$((t1 - t0))"
run_stage 03_q3 q3 4 1
STAGE_END=$(( $(date +%s) + 160 )); echo "clipped=$(cap_for 600)"
STAGE_END=$(( $(date +%s) + 80 )); run_stage 05_q4 q4 600 10
"""
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=200, cwd=str(REPO))
    rc_q1 = (res / "02_q1/exitcode").read_text().strip() if (res / "02_q1/exitcode").exists() else None
    el = next((int(x.split("=")[1]) for x in r.stdout.split() if x.startswith("q1_elapsed=")), 999)
    check("D1 a stage that overruns its cap is killed at the cap (rc 124 within cap + 25 s)", rc_q1 == "124" and el <= 4 + 25, f"rc {rc_q1} elapsed {el}")
    clip = next((int(x.split("=")[1]) for x in r.stdout.split() if x.startswith("clipped=")), None)
    check("D2 the batch's stage end clips a nominal cap (STAGE_END - now - 30)", clip is not None and 120 <= clip <= 130, f"clipped {clip}")
    check("D3 a stage with no time left before the hard end is skipped with a reason", (res / "05_q4.skipped").exists())
    states = {name: rp_summary.stage_state(res, dd, name) for dd, name in (("02_q1", "q1"), ("03_q3", "q3"))}
    check("D4 killed while computing -> HANG; killed while waiting for data -> CAPPED-WAITING",
          states["q1"]["state"] == "HANG" and states["q3"]["state"] == "CAPPED-WAITING", f"{states['q1']['state']} / {states['q3']['state']}")
    # D5: HARD_END is a real deadline (Sol RP-S3, T3 decision 3). A hung FOREGROUND step (the TERM trap cannot run while
    # bash waits on it) and a Docker that hangs on every call: the watchdog TERMs at STAGE_END, KILLs at HARD_END - 15,
    # removes the scratch, and is done before HARD_END.
    stub = d / "docker_stub"
    stub.write_text("#!/bin/bash\ncase \"$1\" in ps) echo fakec;; *) exec sleep 100;; esac\n")
    stub.chmod(0o755)
    res5 = d / "results5"
    (res5 / "fetch").mkdir(parents=True)
    scr = d / "scratch5"
    scr.mkdir()
    (scr / "weights.bin").write_bytes(b"x" * 1000)
    st5 = d / "wd_state5"
    st5.write_text(f"DOCKER={stub}\nRESULTS={res5}\nSCRATCH={scr}\nKEEP=0\nCNAME=fakec\n")
    script5 = f"""
set -euo pipefail
source {probe}/box/rp_lib.sh
HARD_END=$(( $(date +%s) + 40 )); STAGE_END=$(( $(date +%s) + 10 )); echo "hard_end=$HARD_END"
trap 'echo trapped; exit 143' TERM          # like the launcher's trap: deferred while bash waits on the hung step
watchdog $$ "$(proc_start $$)" {st5} > /dev/null 2>&1 < /dev/null &
sleep 1000
"""
    t0 = time.time()
    p5 = subprocess.Popen(["bash", "-c", script5], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    hard_end = None
    for line in p5.stdout:
        if line.startswith("hard_end="):
            hard_end = int(line.split("=")[1])
            break
    p5.wait(timeout=90)
    for _ in range(60):
        if "done" in ((res5 / "WATCHDOG.txt").read_text() if (res5 / "WATCHDOG.txt").exists() else ""):
            break
        time.sleep(1)
    wd = (res5 / "WATCHDOG.txt").read_text() if (res5 / "WATCHDOG.txt").exists() else ""
    end = (res5 / "WATCHDOG.txt").stat().st_mtime if wd else 1e18
    check("D5 HARD_END is a real deadline: a hung foreground step + a hanging Docker -> TERM at STAGE_END, KILL at HARD_END - 15, "
          "scratch removed, watchdog done before HARD_END", hard_end is not None and "TERM" in wd and "KILL" in wd and "done" in wd
          and end <= hard_end and not scr.exists() and p5.returncode != 0, f"end - hard_end {end - (hard_end or 0):.1f}s, scratch {scr.exists()}, wd {wd.count(chr(10))} lines")
    # D6: the launcher's OWN cleanup function (extracted as Sol's RP-S3 fixture does) with a Docker that hangs: bounded by HARD_END
    src = (ROOT / "box/run_realprobe.sh").read_text()
    cleanup = src[src.index("cleanup() {"):src.index("\ntrap cleanup EXIT INT TERM")]
    res6 = d / "results6"
    res6.mkdir()
    scr6 = d / "scratch6"
    scr6.mkdir()
    script6 = ("set -euo pipefail\nRESULTS=" + str(res6) + "; SCRATCH=" + str(scr6) + "; CNAME=fakec; KEEP=0; TREE=''; FETCH_PID=''\n"
               "DOCKER=(" + str(stub) + ")\np4_stop() { :; }; stop_fetcher() { :; }\n" + cleanup +
               "\nHARD_END=$(( $(date +%s) + 8 )); s=$(date +%s); cleanup; e=$(date +%s); echo \"elapsed=$((e - s)) overrun=$((e - HARD_END))\"\n")
    r6 = subprocess.run(["bash", "-c", script6], capture_output=True, text=True, timeout=60)
    ov = next((int(x.split("=")[1]) for x in r6.stdout.split() if x.startswith("overrun=")), 999)
    rc6 = json.loads((res6 / "cleanup_receipt.json").read_text()) if (res6 / "cleanup_receipt.json").exists() else None
    check("D6 the launcher's cleanup with a hanging Docker ends by HARD_END (each step clipped, skipped when no time is left) and does NOT "
          "claim success: its receipt says not verified, no .cleanup_done", r6.returncode == 0 and ov <= 0 and not scr6.exists() and rc6
          and rc6["verified"] is False and not (res6 / ".cleanup_done").exists(), f"rc {r6.returncode} {r6.stdout.strip()} {rc6} {r6.stderr.strip()[:200]}")
    lib = (ROOT / "box/rp_lib.sh").read_text()
    a = lib[lib.index("rp_verify_cleanup() {"):]
    a = a[a.index("\n") + 1:a.index("\n}\n") + 3]
    b = src[src.index("type rp_verify_cleanup >/dev/null 2>&1 || rp_verify_cleanup() {"):]
    b = b[b.index("\n") + 1:b.index("\n}\n") + 3]
    check("D7 the launcher's fallback copy of rp_verify_cleanup is identical to rp_lib.sh's (so an extracted cleanup verifies the same way)", a == b and len(a) > 500)
    check("D8 the launcher checks the round-3 seal first (PINS_v3.md5) and arms the identity-bound watchdog before any preflight step",
          src.index("PINS_v3.md5") < src.index("sglang_base_tree.md5") and src.index("watchdog $$ \"$(proc_start $$)\"") < src.index("PINS_v3.md5")
          and "PINS_v2.md5" not in src)


# ============================================================================ live (optional)
def live() -> None:
    man = ROOT / "manifest"
    pinned = json.loads((man / "PINNED_MANIFEST.json").read_text())
    tm = json.loads((man / "tensor_map.json").read_text())["files"]
    files = sorted(tm)[:6]
    items = [{"id": f"hdr{k}", "group": "live", "file": f, "start": 0, "end": 8 + tm[f]["header_len"]} for k, f in enumerate(files)]
    d = Path(tempfile.mkdtemp(prefix="rp_live_"))
    plan = {"manifest_md5": hashlib.md5((man / "PINNED_MANIFEST.json").read_bytes()).hexdigest(), "mirror": pinned["box_mirror"], "items": items}
    (d / "plan.json").write_text(json.dumps(plan))
    r = subprocess.run([sys.executable, "-I", str(ROOT / "box/hfrange.py"), "fetch", "--plan", str(d / "plan.json"), "--manifest",
                        str(man / "PINNED_MANIFEST.json"), "--scratch", str(d / "s"), "--state-dir", str(d / "st"), "--cap-bytes", "2000000",
                        "--chunk-bytes", "4096", "--workers", "4", "--rps", "4"], capture_output=True, text=True, timeout=300)
    st = json.loads((d / "st/fetch_state.json").read_text())
    md5ok = all(hashlib.md5((d / "s" / f"hdr{k}.bin").read_bytes()[8:]).hexdigest() == tm[f]["header_md5"] for k, f in enumerate(files))
    check("L1 live: the executor on the real mirror (headers only, chunked 4 KiB, every request oid-checked): exit 0, "
          "bytes == the pinned header md5s", r.returncode == 0 and md5ok, f"rc {r.returncode} {st.get('bytes_used')} B {st.get('client')}")
    shutil.rmtree(d)


def main() -> int:
    t0 = time.time()
    part_a()
    part_b()
    part_c()
    part_d()
    if "--live" in sys.argv:
        live()
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\nFIXTURES {len(RESULTS) - len(bad)}/{len(RESULTS)} OK in {time.time() - t0:.0f} s" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
