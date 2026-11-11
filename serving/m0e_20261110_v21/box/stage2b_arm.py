#!/usr/bin/env python3
"""One stage 2b arm inside the judge-image container (serving/tools/STAGES.md, stage 2b). Standard library only.

  python3 -u stage2b_arm.py --arm stock_a --out DIR --model TINY --image-pkg PKG [--overlay-pkg PKG --pythonpath DIR]
                            [--health-s 900 --client-s 60 --stop-s 90]

A fresh server from STAGES.md's command (`MODEL=<dir> bash serving/tools/tiny_muse_297e54fd/launch_tiny.sh`, PY=python3, its own
process session), stock without PYTHONPATH or patched with PYTHONPATH=<overlay>/python; once /health_generate answers
200: `python3 -I serving/tools/tiny_muse/client.py --concurrency 1 --turns 3 --save-ids ids_c1.json`, then the same at
--concurrency 4. Then, while the server still runs, the package proof: every file the server's processes have mapped
(/proc/<pid>/maps), with its path and md5, each process's PYTHONPATH (/proc/<pid>/environ), and the md5 of every file of
manifest/tree_m0e.md5 under both the image's package and the overlay. Then TERM to the server's process group, KILL
after --stop-s, and the GPU memory is waited for. Writes DIR/arm.json plus the raw logs. Judges nothing:
box/stage2b_score.py recomputes every expectation. --launcher and --port exist only for tests/test_stage2b_arm.py; the
scorer requires the pinned launcher and port 30000.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = M0E.parents[1]
TINY = "serving/tools/tiny_muse_297e54fd"   # v17: the 297e54fd launcher (its REPORT.md section 6)
CLIENT_DIR = "serving/tools/tiny_muse"     # v17: client.py stays here (unchanged)
LOADS = (("c1", 1), ("c4", 4))
# A file of an sglang package: under one of the given roots, or any other install of the package (local rehearsal
# 2026-11-06: a bare "/sglang/" also matched the image's venv at /opt/sglang/ and recorded 276 unrelated files).
PKG_RE = re.compile(r"/(?:python|site-packages|dist-packages)/sglang/")
TURNS = 3


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def md5(p) -> str | None:
    try:
        h = hashlib.md5()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health_generate", timeout=5) as r:
            r.read()
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def gpu_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20)
        return int(out.stdout.split()[0]) if out.returncode == 0 and out.stdout.split() else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def session_pids(sid: int) -> list:
    """Every live pid whose session id is `sid` (the server was started in its own session)."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            rest = (d / "stat").read_text().rsplit(") ", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(rest) > 3 and rest[3] == str(sid) and rest[0] != "Z":
            out.append(int(d.name))
    return sorted(out)


def proc_record(pid: int) -> dict:
    rec = {"pid": pid}
    try:
        rec["cmdline"] = (Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip())[:400]
    except OSError:
        rec["cmdline"] = None
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        pp = [e.split(b"=", 1)[1].decode(errors="replace") for e in env if e.startswith(b"PYTHONPATH=")]
        rec["pythonpath"] = pp[0] if pp else None
    except OSError:
        rec["pythonpath"] = "unreadable"
    files = set()
    try:
        for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].startswith("/"):
                files.add(parts[5].replace(" (deleted)", ""))
    except OSError:
        rec["maps"] = "unreadable"
    rec["mapped"] = sorted(files)
    return rec


def package_proof(sid: int, image_pkg: str, overlay_pkg: str | None) -> dict:
    procs = [proc_record(p) for p in session_pids(sid)]
    roots = {"image": os.path.realpath(image_pkg)}
    if overlay_pkg:
        roots["overlay"] = os.path.realpath(overlay_pkg)
    pkg_files = {}
    for pr in procs:
        for f in pr["mapped"]:
            real = os.path.realpath(f)
            if any(real.startswith(r + "/") for r in roots.values()) or PKG_RE.search(real):
                pkg_files.setdefault(real, md5(real))
    tree = {}
    for line in (M0E / "manifest/tree_m0e.md5").read_text().splitlines():
        rel = line.split("  ", 1)[1]  # python/sglang/...
        sub = rel.split("python/sglang/", 1)[1]
        tree[sub] = {name: md5(os.path.join(root, sub)) for name, root in roots.items()}
    return {"roots": roots, "processes": procs, "mapped_package_files": [{"path": k, "md5": v} for k, v in sorted(pkg_files.items())],
            "tree_m0e_files": tree}


def stop_server(srv: subprocess.Popen, stop_s: float) -> dict:
    sid = srv.pid
    t0 = time.monotonic()
    rec = {"term_sent": False, "killed": False}
    try:
        os.killpg(sid, signal.SIGTERM)
        rec["term_sent"] = True
    except ProcessLookupError:
        pass
    while session_pids(sid) and time.monotonic() - t0 < stop_s:
        time.sleep(1)
    left = session_pids(sid)
    if left:
        rec["killed"] = True
        for p in left:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        t1 = time.monotonic()
        while session_pids(sid) and time.monotonic() - t1 < 10:
            time.sleep(0.5)
    try:
        srv.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    rec.update(seconds=round(time.monotonic() - t0, 1), left=session_pids(sid), server_rc=srv.returncode)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("stock_a", "stock_b", "patched"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--image-pkg", required=True)
    ap.add_argument("--overlay-pkg")
    ap.add_argument("--pythonpath")
    ap.add_argument("--health-s", type=float, default=900)
    ap.add_argument("--client-s", type=float, default=60)
    ap.add_argument("--stop-s", type=float, default=90)
    ap.add_argument("--launcher", default=f"{TINY}/launch_tiny.sh", help="tests only")
    ap.add_argument("--port", type=int, default=30000, help="tests only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)  # a fresh directory per arm
    rec = {"arm": a.arm, "started_utc": now(), "launcher": a.launcher, "launcher_md5": md5(REPO / a.launcher),
           "client_md5": md5(REPO / CLIENT_DIR / "client.py"), "port": a.port, "pythonpath_given": a.pythonpath,
           "caps": {"health_s": a.health_s, "client_s": a.client_s, "stop_s": a.stop_s}}
    rec["before"] = {"port_open": port_open(a.port), "gpu_used_mib": gpu_used_mib()}
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MODEL=a.model, PY="python3", PORT=str(a.port))
    if a.pythonpath:
        env["PYTHONPATH"] = a.pythonpath
    t0 = time.monotonic()
    with open(out / "server.log", "wb") as log:
        # cwd = this arm's (writable) results dir: the repo is mounted read-only in the container
        srv = subprocess.Popen(["bash", str(REPO / a.launcher)], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    rec["server_pid"] = srv.pid
    health = None
    while time.monotonic() - t0 < a.health_s:
        if srv.poll() is not None:
            rec["server_exit_before_healthy"] = srv.returncode
            break
        if healthy(a.port):
            health = round(time.monotonic() - t0, 1)
            break
        time.sleep(2)
    rec["health_s"] = health
    if health is None and "server_exit_before_healthy" not in rec:
        rec["never_healthy_within_s"] = a.health_s
    rec["clients"] = {}
    if health is not None:
        cenv = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        for name, c in LOADS:
            cmd = ["python3", "-I", f"{CLIENT_DIR}/client.py", "--concurrency", str(c), "--turns", str(TURNS),
                   "--save-ids", str(out / f"ids_{name}.json")]
            if a.port != 30000:
                cmd[3:3] = ["--url", f"http://127.0.0.1:{a.port}"]
            t1 = time.monotonic()
            try:
                r = subprocess.run(cmd, cwd=REPO, env=cenv, capture_output=True, timeout=a.client_s, stdin=subprocess.DEVNULL)
                rc, so, se = r.returncode, r.stdout, r.stderr
            except subprocess.TimeoutExpired as exc:
                rc, so, se = "timeout", exc.stdout or b"", exc.stderr or b""
            (out / f"client_{name}.out").write_bytes(so)
            (out / f"client_{name}.err").write_bytes(se)
            rec["clients"][name] = {"cmd": cmd, "rc": rc, "seconds": round(time.monotonic() - t1, 2),
                                    "server_alive_after": srv.poll() is None}
        rec["proof"] = package_proof(srv.pid, a.image_pkg, a.overlay_pkg)
    rec["stop"] = stop_server(srv, a.stop_s)
    rec["after"] = {"port_open": port_open(a.port), "health_after_stop": healthy(a.port)}
    t2 = time.monotonic()
    used = gpu_used_mib()
    while (used is None or used > 1024) and time.monotonic() - t2 < 30:
        time.sleep(2)
        used = gpu_used_mib()
    rec["after"].update(gpu_used_mib=used, gpu_wait_s=round(time.monotonic() - t2, 1))
    rec["ended_utc"] = now()
    (out / "arm.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    ran = health is not None and all(isinstance(v["rc"], int) for v in rec["clients"].values()) and len(rec["clients"]) == 2
    print(f"ARM {a.arm}: healthy {health}s, clients {[v['rc'] for v in rec['clients'].values()]}, stop {rec['stop']}")
    return 0 if ran else 3


if __name__ == "__main__":
    sys.exit(main())
