#!/usr/bin/env python3
"""v18 / v19 / v20 (Sol's v17, v18 and v19 QA, B1): no container that section 2a may start may outlive a cleanup reported as
verified, on any path: the launcher's own cleanup, the watchdog after it, and the watchdog alone after the launcher is
gone; and (v20) once a helper's docker client timed out or was killed, its create request counts as unresolved for the
rest of the session, so no receipt may say verified and no .cleanup_done may exist. With the REAL docker and the pinned
judge image (CPU only: no --gpus, --network none), the packet's own run_m0e.sh text runs (its create gate when it has one,
then from its container names and cleanup() through section 2a) under the launcher's own EXIT / signal traps, on a
watchdog state file written as the launcher writes it; then the REAL shared watchdog (rp_lib.sh, not edited; with the
packet's gate, as the launcher forks it after defining the gate) runs on that state file. A docker wrapper passes every
call to the real daemon, labels every `run --rm` (so a helper is found whatever its name), can make one helper slow (it
sleeps before its command, optionally ignoring TERM) and can make `docker rm` a no-op (exit 0) or fail (exit 1), for the
launcher and the watchdog alike. H8 / H9 put a private RPC proxy (Sol's v19 reproduction) between the client and the
daemon that delays the completion of every /containers/create request. A case FAILS whenever a labelled container is
still listed while cleanup_receipt.json says verified or .cleanup_done exists, or the watchdog skips its cleanup on a
marker meanwhile.
  H1  the write-test helper outlives its client timeout (IMG_WRITE 8 s, it sleeps 40 s): refused, nothing left; the client
      was killed, so (v20) the create is unresolved: exit 6, receipt NOT verified, no .cleanup_done
  H2  the same for the tree-copy helper (IMG_TREE 8 s)
  H3  as H1 with `docker rm` a no-op (the helper cannot be removed): exit 6, receipt NOT verified, no .cleanup_done
  H4  control: no slow helper: section 2a passes (the exact tree), exit 0, verified, nothing left
  H5  Sol's v18 receipt case: a TERM-ignoring slow helper and a failing `docker rm`: exit 6, receipt false, no marker; then
      the watchdog at its stage end must not skip ("cleanup already verified") and its own final receipt must be false
  H6  Sol's v18 gone-launcher case: the launcher is KILLed while the write-test helper runs (no fault): the watchdog's final
      cleanup leaves nothing, and (v20: the create is still pending) its receipt is NOT verified, no marker
  H7  as H6 with `docker rm` failing: the watchdog's receipt false, no marker
  H8  Sol's v19 case: the proxy delays create completion 14 s, IMG_WRITE 8 s: the client is killed with its create in
      flight; the container appears later (Created). The launcher must not report verified (exit 6, receipt false, no
      marker), and the watchdog must act (not skip) and not report verified either
  H9  causal control: the same proxy, cap and slow helper with no delay: nothing is left after the launcher, and nothing
      listed is ever reported verified
  python3 -I -B serving/m0e_20261110_v20/tests/test_helper_cleanup.py [--packet DIR] [--only H8,H9]
The last line names the failed cases and H8's observation (expected failures: v19 H1, H2, H6, H8; v18 H1, H2, H3, H5, H6,
H7, H8; v17 all but H4). Every labelled container is force-removed afterwards (with the real docker, past the proxy) and
its absence checked. `df -BG --output=avail` is stubbed to 250 GiB (this PC's free space is not the VM's; the floors are
tested by test_image_section I4 / I9); the real value is printed."""
import argparse
import http.client
import http.server
import json
import os
import secrets
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
REAL = shutil.which("docker") or "/usr/bin/docker"
DAEMON_SOCK = "/var/run/docker.sock"
RESULTS = []
FAILED = []
NOTES = []
WRAP = r'''#!/bin/bash
if [[ "$1" == rm && -n "${RM_NOOP:-}" ]]; then exit 0; fi
if [[ "$1" == rm && -n "${RM_FAIL:-}" ]]; then echo "Error response from daemon: injected rm failure" >&2; exit 1; fi
if [[ "$1" == run ]]; then
  shift
  a=()
  while [[ $# -gt 0 && "$1" != lmsysorg/sglang@sha256:* ]]; do a+=("$1"); shift; done
  img="$1"; shift
  if [[ " ${a[*]} " == *" --rm "* ]]; then
    a=(--label "m0e_helper_test=$TOKEN" "${a[@]}")
    if [[ -n "${SLOW_ON:-}" && " ${a[*]} " == *"$SLOW_ON"* ]]; then
      if [[ -n "${SLOW_TERM:-}" ]]; then
        exec "$REAL_DOCKER" run "${a[@]}" "$img" bash -c 'trap "" TERM; sleep "$0"; exec "$@"' "${SLOW_S:-40}" "$@"
      fi
      exec "$REAL_DOCKER" run "${a[@]}" "$img" bash -c 'sleep "$0"; exec "$@"' "${SLOW_S:-40}" "$@"
    fi
  fi
  exec "$REAL_DOCKER" run "${a[@]}" "$img" "$@"
fi
exec "$REAL_DOCKER" "$@"
'''


class DelayProxy:
    """Sol's v19 reproduction (L/late_create.py), as a class: an HTTP proxy on a private unix socket in front of the real
    daemon that holds every /containers/create request for DELAY seconds, then forwards it; the daemon completes it even
    when the client has gone."""

    def __init__(self, delay: float):
        self.delay, self.events = delay, []
        self.created, self.queued = threading.Event(), threading.Event()
        self.dir = Path(tempfile.mkdtemp(prefix="m0e_px_", dir="/tmp"))   # a short path (unix sockets: 108 bytes)
        self.sock = self.dir / "d.sock"
        proxy = self

        class Conn(http.client.HTTPConnection):
            def connect(self):
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.connect(DAEMON_SOCK)

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                self.forward()

            do_HEAD = do_POST = do_DELETE = do_GET

            def forward(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                create = "/containers/create" in self.path
                if create:
                    proxy.events.append(f"create request held {proxy.delay} s")
                    proxy.queued.set()
                    time.sleep(proxy.delay)
                c = Conn("localhost", timeout=20)
                try:
                    headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "transfer-encoding")}
                    c.request(self.command, self.path, body, headers)
                    res = c.getresponse()
                    out = res.read()
                    if create:
                        proxy.events.append(f"daemon completed the create: {res.status}")
                        proxy.created.set()
                    self.send_response(res.status)
                    for k, v in res.getheaders():
                        if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(out)
                except (BrokenPipeError, ConnectionResetError):
                    proxy.events.append("client gone before the response")
                except OSError as e:
                    proxy.events.append(f"proxy error {type(e).__name__}")
                finally:
                    c.close()

        class Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True
            block_on_close = False

        self.server = Server(str(self.sock), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.dir, ignore_errors=True)


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    if not cond:
        FAILED.append(name.split(" ", 1)[0])
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def labelled(token, running=False):
    r = subprocess.run([REAL, "ps"] + ([] if running else ["-a"]) + ["-q", "--filter", f"label=m0e_helper_test={token}"],
                       capture_output=True, text=True, timeout=30, env={k: v for k, v in os.environ.items() if k != "DOCKER_HOST"})
    return r.stdout.split()


def gate(sh: str) -> str:
    """The packet's create gate (v20), as the launcher defines it before forking the watchdog; empty for v17-v19."""
    a, b = "# >>> v20 create gate", "# <<< v20 create gate"
    return sh[sh.index(a):sh.index(b)] + "\n" if a in sh else ""


def script(pkt: Path, td: Path) -> str:
    sh = (pkt / "box/run_m0e.sh").read_text()
    head = [ln for ln in sh.splitlines() if ln.startswith(("IMAGE=", "IMAGE_INDEX=", "IMAGE_CONFIG=", "IMAGE_SRC=", "IMG_PULL=",
                                                           "IMG_FREE_GB="))]
    body = sh[sh.index('C2B="m0e2b_'):sh.index('echo "[m0e] image and base tree ready')]
    rel = pkt.relative_to(REPO)
    # the watchdog state file as the launcher writes it: DOCKER (section 1), RESULTS / SCRATCH / KEEP / TREE (section 2),
    # CNAME (the body's own line)
    return ("set -euo pipefail\n" f'cd "{REPO}"\nM0E="{rel}"\nREPO="{REPO}"\n'
            "source serving/m0_20261104_realprobe/box/rp_lib.sh\n" + gate(sh) + "START=$(date +%s)\nHARD_END=$(( START + 900 ))\n"
            "STAGE_END=$(( HARD_END - 120 ))\n" + "\n".join(head) + "\n"
            'IMG_WRITE="${WRITE_CAP:-$IMG_WRITE}"; IMG_TREE="${TREE_CAP:-$IMG_TREE}"\n'
            f'DOCKER=(docker)\nWD_STATE="{td}/wd_state"; : > "$WD_STATE"\nstop_watchdog() {{ :; }}\nKEEP=0\n'
            'echo "DOCKER=${DOCKER[*]}" >> "$WD_STATE"\n'
            f'RESULTS="{td}/res"; TREE="{td}/tree_dir"; SCRATCH="{td}/scratch"; S2B="$SCRATCH/stage2b"\n'
            "printf 'RESULTS=%s\\nSCRATCH=%s\\nKEEP=%s\\nTREE=%s\\n' \"$RESULTS\" \"$SCRATCH\" \"$KEEP\" \"$TREE\" >> \"$WD_STATE\"\n"
            'mkdir -p "$TREE/python" "$RESULTS/fetch" "$RESULTS/02b_tiny" "$RESULTS/00_image" "$S2B"\n'
            + body + "echo SECTION_PASSED\n")


def watchdog(pkt: Path, td: Path, env: dict, pid: int, start: str) -> str:
    """The shared watchdog (rp_lib.sh), as the launcher starts it (under set -euo pipefail, after the packet's gate), on
    the launcher's state file; its stage end is now and its hard end 20 s away: it acts at stage end and at hard end - 15 s."""
    g = gate((pkt / "box/run_m0e.sh").read_text())
    w = (f'set -euo pipefail\ncd "{REPO}"\nsource serving/m0_20261104_realprobe/box/rp_lib.sh\n{g}'
         f'STAGE_END=$(date +%s); HARD_END=$(( STAGE_END + 20 ))\nwatchdog {pid} "{start}" "{td}/wd_state"\n')
    subprocess.run(["bash", "-c", w], env=env, capture_output=True, text=True, timeout=90)
    return (td / "res/WATCHDOG.txt").read_text() if (td / "res/WATCHDOG.txt").exists() else ""


def proc_start(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def receipt_of(td: Path):
    p = td / "res/cleanup_receipt.json"
    return (json.loads(p.read_text()) if p.exists() else {}), (td / "res/.cleanup_done").exists()


def run(pkt: Path, name: str, *, slow_on="", slow_s="40", slow_term=False, rm_mode="", write_cap="", tree_cap="",
        kill_launcher=False, then_watchdog=False, proxy_delay=None, want: str):
    token = secrets.token_hex(6)
    px = DelayProxy(proxy_delay) if proxy_delay is not None else None
    extra = {}
    try:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            td = Path(td)
            bin_ = td / "bin"
            bin_.mkdir()
            (bin_ / "docker").write_text(WRAP)
            (bin_ / "docker").chmod(0o755)
            (bin_ / "df").write_text('#!/bin/bash\n[[ " $* " == *" --output=avail "* ]] && { printf " Avail\\n 250G\\n"; exit 0; }\nexec /usr/bin/df "$@"\n')
            (bin_ / "df").chmod(0o755)
            env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "TOKEN": token, "REAL_DOCKER": REAL, "SLOW_ON": slow_on,
                   "SLOW_S": slow_s, "WRITE_CAP": write_cap, "TREE_CAP": tree_cap, "LC_ALL": "C"}
            env.pop("DOCKER_HOST", None)
            if px:
                env["DOCKER_HOST"] = f"unix://{px.sock}"
            if slow_term:
                env["SLOW_TERM"] = "1"
            if rm_mode:
                env[rm_mode] = "1"
            rc, out, err, wd = None, "", "", ""
            launcher_receipt, launcher_marker, left_launcher = {}, False, []
            if kill_launcher:
                p = subprocess.Popen(["bash", "-c", script(pkt, td)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, start_new_session=True)
                t0 = time.time()
                while time.time() - t0 < 90 and not labelled(token, running=True) and p.poll() is None:
                    time.sleep(0.5)
                seen = bool(labelled(token, running=True))
                time.sleep(1)
                start = proc_start(p.pid)
                try:
                    os.killpg(p.pid, signal.SIGKILL)   # the launcher, its timeout and the docker client: no cleanup, no trap
                except ProcessLookupError:
                    pass
                out, err = p.communicate(timeout=60)
                rc = f"KILLED (helper seen running: {seen})"
                wd = watchdog(pkt, td, env, p.pid, start)
            else:
                r = subprocess.run(["bash", "-c", script(pkt, td)], env=env, capture_output=True, text=True, timeout=900)
                rc, out, err = r.returncode, r.stdout, r.stderr
                launcher_receipt, launcher_marker = receipt_of(td)
                if px:   # the create the client gave up on: wait for the daemon to complete it (H8), then look again
                    extra["create_completed"] = px.created.wait(40) and px.queued.is_set()
                    time.sleep(1)
                left_launcher = labelled(token)
                if then_watchdog or px:
                    wd = watchdog(pkt, td, env, 999999999, "")
            left = labelled(token)
            receipt, marker = receipt_of(td)
            for c in labelled(token):   # hygiene: every labelled container removed with the real docker, absence checked
                subprocess.run([REAL, "rm", "-f", c], capture_output=True, timeout=30,
                               env={k: v for k, v in os.environ.items() if k != "DOCKER_HOST"})
            gone = not labelled(token)
    finally:
        if px:
            extra["proxy_events"] = px.events
            px.close()
    skipped = "cleanup already verified" in wd
    # never: a container listed while the receipt says verified or the marker exists (at either point it was read)
    false_verified = (bool(left) and (receipt.get("verified") is True or marker)) \
        or (bool(left_launcher) and (launcher_receipt.get("verified") is True or launcher_marker)) \
        or (skipped and (bool(left) or bool(left_launcher)))
    killed = str(rc).startswith("KILLED (helper seen running: True)")
    if want == "refused_unresolved":     # the client was killed: refused, nothing left, NOT verified (v20)
        ok = rc == 6 and not left and receipt.get("verified") is False and not marker and "SECTION_PASSED" not in out
    elif want == "not_verified":
        ok = bool(left) and rc == 6 and receipt.get("verified") is False and not marker
    elif want == "not_verified_watchdog":
        ok = bool(left) and rc == 6 and launcher_receipt.get("verified") is False and not launcher_marker \
            and not skipped and receipt.get("verified") is False and receipt.get("by") == "watchdog" and not marker
    elif want == "watchdog_clean_unverified":
        ok = killed and not left and receipt.get("verified") is False and receipt.get("by") == "watchdog" and not marker
    elif want == "watchdog_not_verified":
        ok = killed and bool(left) and receipt.get("verified") is False and receipt.get("by") == "watchdog" and not marker
    elif want == "late_create":          # H8: the hazard happened (a late container), and nothing claimed verified
        ok = extra.get("create_completed") is True and bool(left_launcher) and rc == 6 \
            and launcher_receipt.get("verified") is False and not launcher_marker and not skipped \
            and receipt.get("by") == "watchdog" and receipt.get("verified") is False and not marker
        NOTES.append(f"H8 launcher_verified={launcher_receipt.get('verified') is True} launcher_marker={launcher_marker} "
                     f"late_listed={bool(left_launcher)} watchdog_skipped={skipped}")
    elif want == "causal_control":       # H9: no delay: nothing left after the launcher, nothing listed called verified
        ok = extra.get("create_completed") is True and not left_launcher and not left
    else:  # passes
        ok = rc == 0 and "SECTION_PASSED" in out and not left and receipt.get("verified") is True and marker
    check(name, ok and not false_verified and gone,
          {"rc": rc, "left_after_launcher": len(left_launcher), "left": len(left),
           "launcher_receipt_verified": launcher_receipt.get("verified"), "launcher_marker": launcher_marker,
           "receipt_by": receipt.get("by"), "receipt_verified": receipt.get("verified"), "marker": marker,
           "false_verified": false_verified, "hygiene_gone": gone, **extra,
           "watchdog": [ln.split(": ", 1)[-1][:60] for ln in wd.splitlines()],
           "err": err.strip().splitlines()[-1:] if err.strip() else []})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", default=str(HERE.parent))
    ap.add_argument("--only", default="", help="comma-separated case ids (H1..H9); default: all")
    a = ap.parse_args()
    pkt = Path(a.packet).resolve()
    only = {x for x in a.only.split(",") if x}
    if subprocess.run([REAL, "image", "inspect", IMAGE], capture_output=True).returncode != 0:
        print(f"IMAGE_ABSENT {IMAGE}")
        return 2
    real_free = subprocess.run(["df", "-BG", "--output=avail", "/var/tmp"], capture_output=True, text=True).stdout.split()[-1:]
    print(f"packet {pkt.relative_to(REPO)}; real /var/tmp free: {real_free} (df stubbed to 250G for the launcher text)")
    cases = [
        ("H1 the write-test helper outlives its 8-s client timeout: refused, nothing left; its killed client leaves the "
         "create unresolved: exit 6, receipt NOT verified, no .cleanup_done",
         dict(slow_on="/00_image:", write_cap="8", want="refused_unresolved")),
        ("H2 the same for the tree-copy helper (8-s client timeout)", dict(slow_on="/tree_dir:", tree_cap="8", want="refused_unresolved")),
        ("H3 as H1 with docker rm a no-op: the helper stays: exit 6, receipt NOT verified, no .cleanup_done",
         dict(slow_on="/00_image:", write_cap="8", rm_mode="RM_NOOP", want="not_verified")),
        ("H4 control: no slow helper: section 2a passes, exit 0, verified, nothing left", dict(want="passes")),
        ("H5 a TERM-ignoring helper and a failing docker rm: exit 6, receipt false, no marker; the watchdog does not "
         "skip and its receipt is false",
         dict(slow_on="/00_image:", slow_s="120", slow_term=True, write_cap="8", rm_mode="RM_FAIL", then_watchdog=True,
              want="not_verified_watchdog")),
        ("H6 the launcher is KILLed while the write-test helper runs: the watchdog alone leaves nothing; the create is still "
         "pending, so its receipt is NOT verified, no marker",
         dict(slow_on="/00_image:", slow_s="120", kill_launcher=True, want="watchdog_clean_unverified")),
        ("H7 as H6 with a failing docker rm: the watchdog's receipt false, no marker",
         dict(slow_on="/00_image:", slow_s="120", rm_mode="RM_FAIL", kill_launcher=True, want="watchdog_not_verified")),
        ("H8 Sol's v19 case: create completion delayed 14 s past the 8-s client timeout: C2B appears later (Created); the "
         "launcher (exit 6) and the watchdog (acting) report NOT verified, no .cleanup_done",
         dict(slow_on="/00_image:", write_cap="8", proxy_delay=14.0, want="late_create")),
        ("H9 causal control: the same proxy, cap and helper, no delay: nothing left after the launcher, none called verified",
         dict(slow_on="/00_image:", write_cap="8", proxy_delay=0.0, want="causal_control")),
    ]
    for name, kw in cases:
        if not only or name.split(" ", 1)[0] in only:
            run(pkt, name, **kw)
    n = sum(RESULTS)
    print(f"M0E_HELPER_CLEANUP_TESTS {n}/{len(RESULTS)} OK" + (f" failed={','.join(FAILED)}" if FAILED else "")
          + "".join(f"; {x}" for x in NOTES))
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
