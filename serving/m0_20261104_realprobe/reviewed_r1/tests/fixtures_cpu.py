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
    pid = int((d / "state/fetcher.pid").read_text())
    os.kill(pid, 15)
    t0 = time.time()
    rc = proc.wait(timeout=60)
    st = json.loads((d / "state/fetch_state.json").read_text())
    bins = {b.stem for b in (d / "scratch").glob("*.bin")}
    exact = all((d / "scratch" / f"{i['id']}.bin").read_bytes() == files[i["file"]][i["start"]:i["end"]] for i in items if i["id"] in bins)
    check("A19 SIGTERM to the pid in fetcher.pid (the fetcher itself): exit 3 'stopped' within seconds; only complete items are .bin "
          "(exact bytes), the interrupted ones are not", pid == proc.pid and rc == 3 and st["status"] == "stopped" and time.time() - t0 < 15
          and exact and len(bins) < len(items), f"rc {rc} status {st['status']} {time.time() - t0:.1f}s complete {sorted(bins)}")
    fake.mode = {}
    fake.srv.shutdown()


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
    check("B4 Q1 covers layers 59, 2, 31 x ranks 0..7 (24 items x 4 tensors)", q1 == {(L, r) for L in (59, 2, 31) for r in range(8)}
          and sum(1 for i in plan["items"] if i["group"] == "q1") == 96)
    check("B5 plan total <= 34e9 < cap 35e9", plan["total_bytes"] <= 34e9 and plan["cap_bytes"] == 35_000_000_000, f"{plan['total_bytes']}")
    check("B6 mirrors matched the official oids", json.loads((man / "compare.json").read_text())["verdict"] == "MATCH")
    q2l = {i["layer"] for i in plan["items"] if i["group"] in ("q2small", "q1small")}
    check("B7 small tensors for all 60 NVFP4 layers", q2l == set(range(1, 61)))
    order = [i["group"] for i in plan["items"]]
    check("B8 fetch order: q1small, q3front, q1, q2small, q2scales", [g for k, g in enumerate(order) if k == 0 or order[k - 1] != g]
          == ["q1small", "q3front", "q1", "q2small", "q2scales"])


# ============================================================================ C. summary rules
def q1_item(L, r, path="FAST", build="SC6", nonfin=0, **kw):
    gates = [{"label": f"T{t}", "T": t, "row": 1.3e-3, "nonfinite": nonfin, "bounds": {"row": 5.2e-3}, "pass": True} for t in range(1, 8)]
    gates += [{"label": f"T{t}", "T": t, "batch": 7e-4, "row": 1.5e-3, "nonfinite": 0, "bounds": {"batch": 1.2e-3, "row": 5.2e-3}, "pass": True}
              for t in (8, 16, 17, 32, 128, 256, 385, 400)]
    gates += [{"label": "T<8 pooled", "rows": 28, "batch": 7.6e-4, "bounds": {"batch": 1e-3}, "pass": True},
              {"label": "iso32", "T": 32, "batch": 6e-4, "row": 1.7e-3, "expert": 1.7e-3, "nonfinite": 0,
               "bounds": {"batch": 1.2e-3, "row": 5.2e-3, "expert": 2.8e-3}, "pass": True}, {"label": "empty", "pass": True}]
    rec = {"layer": L, "rank": r, "path": path, "hook_s": 4.4}
    if path == "FAST":
        rec.update(build=build, replay={"gates": gates, "summary": "x"}, replay_matches_module_log=True, forwards=[{"T": 8, "nonfinite": 0}])
    elif path == "FALLBACK":
        rec["reason"] = "[fast-moe m0d] experts@64: stock Marlin (RuntimeError: self-test T<8 pooled (28 rows): rel L2 1.05e-03)"
    rec.update(kw)
    return rec


def q3_case(name, T, nonfin=0):
    return {"case": name, "family": name[0], "T": T, "nonfinite": {"m0d": nonfin, "stock_a1": 0, "stock_a2": 0, "stock_b": 0},
            "vs_marlin": 7e-4, "row_vs_marlin": 2e-3, "marlin_bit_equal": 0.96, "max_abs_vs_marlin": 1e-3,
            "stock_aa": {"batch": 2.8e-4, "row": 1.8e-3, "bit": 0.995, "max_abs": 5e-4}, "gap_over_aa": {"batch": 2.5, "row": 1.1},
            "qualification_band": {}, "local_routes": T, "tokens_routed": T}


def clean_tree(root: Path) -> None:
    def stage(d, name, rec, rc=0, prog=None):
        (root / d / "run").mkdir(parents=True, exist_ok=True)
        (root / d / "exitcode").write_text(f"{rc}\n")
        (root / d / f"{name}.log").write_text("fine\n")
        (root / d / "run/progress.txt").write_text((prog or f"done:{name}") + "\n2026-11-04T00:00:00Z\n")
        if rec is not None:
            (root / d / f"run/stage_{name}.json").write_text(json.dumps(rec))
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


def part_c() -> None:
    def fresh():
        root = Path(tempfile.mkdtemp(prefix="rp_sum_"))
        clean_tree(root)
        return root

    root = fresh()
    rc, s = summarize(root)
    check("C0 positive control: clean records -> NO BLOCKER; COMPLETE, exit 0", rc == 0 and not s["blockers"] and not s["incomplete"],
          f"rc {rc} {s['blockers'][:2]} {s['incomplete'][:2]}")
    check("C0b REPORT.md written with every question's section", all(h in (root / "REPORT.md").read_text() for h in
                                                                       ("Q5 judge-default", "Q1 real prepare_layer", "Q3 M0d vs stock", "Q2 all 60", "Q4 the 14")))
    cases = []

    def case(tag, prefix, fn, want_rc=1):
        root = fresh()
        fn(root)
        rc, s = summarize(root)
        hit = [b for b in s["blockers"] if b.startswith(prefix)]
        cases.append(tag)
        check(f"C {tag}: exit {want_rc} with a '{prefix}' blocker", rc == want_rc and bool(hit), f"rc {rc} {s['blockers'][:2]}")

    def crash(root):
        (root / "02_q1/exitcode").write_text("4\n")
        mutate(root, "02_q1", "q1", lambda r: r.update(verdict="CRASH", error="RuntimeError: boom"))
    case("B1 crash (Q1 exit 4)", "B1 crash", crash)

    def hang(root):
        (root / "03_q3/exitcode").write_text("124\n")
        (root / "03_q3/run/progress.txt").write_text("gpu:q3:L59.r3\n")
    case("B1 hang (Q3 killed at its cap while computing)", "B1 hang", hang)

    def illegal(root):
        (root / "05_q4/q4.log").write_text("RuntimeError: CUDA error: an illegal memory access was encountered\n")
    case("B1 illegal access text in a log", "B1 illegal", illegal)

    def q5crash(root):
        mutate(root, "01_q5build", "q5build", lambda r: r["ranks"][3].update(rc=4, verdict="CRASH", error="RuntimeError: x"))
    case("B1/B6 a Q5 rank crashed", "B1/B6", q5crash)
    case("B1 a Q1 item raised (recorded ERROR, the stage went on)", "B1 crash: Q1",
         lambda root: mutate(root, "02_q1", "q1", lambda r: r["items"].__setitem__(4, {"layer": 59, "rank": 4, "path": "ERROR", "error": "RuntimeError: CUDA"})))
    case("B1 a Q3 item raised (recorded ERROR)", "B1 crash: Q3",
         lambda root: mutate(root, "03_q3", "q3", lambda r: r["items"].__setitem__(2, {"layer": 59, "rank": 2, "status": "ERROR", "error": "KeyError: x"})))
    case("B2 nonfinite Q3", "B2", lambda root: mutate(root, "03_q3", "q3", lambda r: r["items"][5]["cases"][1]["nonfinite"].update(m0d=3)))
    case("B2 nonfinite Q4", "B2", lambda root: mutate(root, "05_q4", "q4", lambda r: r["cases"][0].update(nonfinite=1)))
    case("B2 nonfinite Q5 forward", "B2", lambda root: mutate(root, "01_q5build", "q5build", lambda r: r["ranks"][0]["forwards"][1].update(nonfinite=2)))
    case("B2 nonfinite Q1 forward", "B2", lambda root: mutate(root, "02_q1", "q1", lambda r: r["items"][0]["forwards"][0].update(nonfinite=1)))
    case("B2 nonfinite Q1 self-test replay", "B2", lambda root: mutate(root, "02_q1", "q1", lambda r: r["items"][2]["replay"]["gates"][0].update(nonfinite=1)))
    case("B3 Q1 fallback on one real layer / rank", "B3 fallback", lambda root: mutate(root, "02_q1", "q1", lambda r: r["items"].__setitem__(9, q1_item(2, 1, "FALLBACK"))))
    case("B3 Q3 prepare fallback", "B3 fallback", lambda root: mutate(root, "03_q3", "q3", lambda r: r["items"][4].update(status="FALLBACK", prepare_log=["stock Marlin (...)"])))
    case("B3 Q2 guard refusal", "B3 certain fallback", lambda root: mutate(root, "04_q2", "q2", lambda r: r.update(guard_failures=[{"layer": 17, "ranks": [{"rank": 2, "refusal": "global scales must be finite and positive"}]}])))
    case("B3 Q2 header / exclusion", "B3 certain fallback", lambda root: mutate(root, "04_q2", "q2", lambda r: r.update(header_failures=[44])))
    case("B3 Q2 post_norm_eps", "B3 certain fallback", lambda root: mutate(root, "04_q2", "q2", lambda r: r["config"].update(post_norm_eps_equals_kernel=False)))
    case("B4 Q1 LUT build", "B4 LUT", lambda root: mutate(root, "02_q1", "q1", lambda r: r["items"][7].update(build="LUT")))
    case("B4 Q2 sampled byte outside PRMT", "B4 LUT", lambda root: mutate(root, "04_q2", "q2", lambda r: r.update(lut_layers=[50])))
    case("B5 Q4 bound exceeded", "B5 Q4 numerics", lambda root: mutate(root, "05_q4", "q4", lambda r: r.update(numerics_verdict="FAIL", numerics_why=["m0d default board@0 T24: vs oracle 1.30e-03, worst row 2.0e-03"])))
    case("B5 Q4 bit-exact mismatch", "B5 Q4 soak", lambda root: mutate(root, "05_q4", "q4", lambda r: r["soak"][0].update(**{"pass": False, "queued_bits_differ": 1, "fail": 1})))
    case("B6 Q5 default-env build failure", "B6 default", lambda root: mutate(root, "01_q5build", "q5build", lambda r: r.update(build_failure_ranks=[5])))
    case("B6 Q5 missing ranks", "B6 Q5", lambda root: mutate(root, "01_q5build", "q5build", lambda r: r["ranks"].pop()))

    root = fresh()
    (root / "02_q1/exitcode").write_text("124\n")
    (root / "02_q1/run/progress.txt").write_text("wait:L31.r6\n")
    mutate(root, "02_q1", "q1", lambda r: r["items"].__setitem__(slice(20, 24), [{"layer": 31, "rank": k, "path": "NO DATA"} for k in range(4, 8)]))
    rc, s = summarize(root)
    check("C capped while WAITING for data: not a blocker, INCOMPLETE (exit 3)", rc == 3 and not s["blockers"], f"rc {rc} {s['blockers'][:1]}")
    root = fresh()
    (root / "fetch/FETCH_ABORT.json").write_text(json.dumps({"kind": "pin_mismatch", "error": "PinMismatch: X-Linked-Etag ..."}))
    mutate(root, "02_q1", "q1", lambda r: r.update(items=[{"layer": 59, "rank": k, "path": "NO DATA"} for k in range(8)]))
    rc, s = summarize(root)
    check("C fetch failed closed (oid) without a blocker: exit 4, 'stop and tell T3'", rc == 4 and s["stop_tell_t3"], f"rc {rc}")
    root = fresh()
    mutate(root, "04_q2", "q2", lambda r: r.update(prmt_not_sc6_layers=[12]))
    rc, s = summarize(root)
    check("C plain-PRMT bytes are REPORT only (exit 0)", rc == 0 and any("PRMT" in x for x in s["reports"]), f"rc {rc}")
    root = fresh()
    mutate(root, "05_q4", "q4", lambda r: r.update(numerics_verdict="FAIL", numerics_why=["10 of 322 expected m0d cases missing, e.g. [...]"], soak_complete=False))
    rc, s = summarize(root)
    check("C Q4 stopped early (inventory only): INCOMPLETE, not a bound blocker", rc == 3 and not s["blockers"], f"rc {rc} {s['blockers'][:1]}")
    root = fresh()
    shutil.rmtree(root / "05_q4")
    (root / "05_q4.skipped").write_text("skipped: no time\n")
    rc, s = summarize(root)
    check("C a skipped stage is INCOMPLETE, not a pass", rc == 3, f"rc {rc}")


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
HARD_END=$(( $(date +%s) + 600 ))
t0=$(date +%s); run_stage 02_q1 q1 4 1; t1=$(date +%s); echo "q1_elapsed=$((t1 - t0))"
run_stage 03_q3 q3 4 1
HARD_END=$(( $(date +%s) + 130 )); echo "clipped=$(cap_for 600)"
HARD_END=$(( $(date +%s) + 70 )); run_stage 05_q4 q4 600 10
"""
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=200, cwd=str(REPO))
    rc_q1 = (res / "02_q1/exitcode").read_text().strip() if (res / "02_q1/exitcode").exists() else None
    el = next((int(x.split("=")[1]) for x in r.stdout.split() if x.startswith("q1_elapsed=")), 999)
    check("D1 a stage that overruns its cap is killed at the cap (rc 124 within cap + 25 s)", rc_q1 == "124" and el <= 4 + 25, f"rc {rc_q1} elapsed {el}")
    clip = next((int(x.split("=")[1]) for x in r.stdout.split() if x.startswith("clipped=")), None)
    check("D2 the batch's hard end clips a nominal cap", clip is not None and 60 <= clip <= 70, f"clipped {clip}")
    check("D3 a stage with no time left before the hard end is skipped with a reason", (res / "05_q4.skipped").exists())
    states = {name: rp_summary.stage_state(res, dd, name) for dd, name in (("02_q1", "q1"), ("03_q3", "q3"))}
    check("D4 killed while computing -> HANG; killed while waiting for data -> CAPPED-WAITING",
          states["q1"]["state"] == "HANG" and states["q3"]["state"] == "CAPPED-WAITING", f"{states['q1']['state']} / {states['q3']['state']}")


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
