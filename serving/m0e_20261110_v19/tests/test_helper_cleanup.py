#!/usr/bin/env python3
"""v18 / v19 (Sol's v17 and v18 QA, B1): no container that section 2a may start may outlive a cleanup reported as verified,
on any path: the launcher's own cleanup, the watchdog after it, and the watchdog alone after the launcher is gone. With the
REAL docker and the pinned judge image (CPU only: no --gpus, --network none), the packet's own run_m0e.sh text runs, from
its container names and cleanup() through section 2a, under the launcher's own EXIT / signal traps, on a watchdog state
file written as the launcher writes it; then the REAL shared watchdog (rp_lib.sh, not edited) runs on that state file.
A docker wrapper passes every call to the real daemon, labels every `run --rm` (so a helper is found whatever its name),
can make one helper slow (it sleeps before its command, optionally ignoring TERM) and can make `docker rm` a no-op (exit 0)
or fail (exit 1), for the launcher and the watchdog alike. A case FAILS whenever a labelled container is still listed while
cleanup_receipt.json says verified or .cleanup_done exists, or the watchdog skips its cleanup on a marker meanwhile.
  H1  the write-test helper outlives its client timeout (IMG_WRITE 8 s, it sleeps 40 s): refused (2), nothing left, verified
  H2  the same for the tree-copy helper (IMG_TREE 8 s)
  H3  as H1 with `docker rm` a no-op (the helper cannot be removed): exit 6, receipt NOT verified, no .cleanup_done
  H4  control: no slow helper: section 2a passes (the exact tree), exit 0, verified, nothing left
  H5  Sol's v18 receipt case: a TERM-ignoring slow helper and a failing `docker rm`: exit 6, receipt false, no marker; then
      the watchdog at its stage end must not skip ("cleanup already verified") and its own final receipt must be false
  H6  Sol's v18 gone-launcher case: the launcher is KILLed while the write-test helper runs (no fault): the watchdog's final
      cleanup must leave nothing, or not report it verified
  H7  as H6 with `docker rm` failing: the watchdog's receipt false, no marker
  python3 -I -B serving/m0e_20261110_v19/tests/test_helper_cleanup.py [--packet DIR]
The last line names the failed cases (expected on v18: H3, H5, H6, H7; on v17: H1, H2, H3, H5, H6, H7). Every labelled
container is force-removed afterwards (with the real docker) and its absence checked. `df -BG --output=avail` is stubbed to
250 GiB (this PC's free space is not the VM's; the floors are tested by test_image_section I4 / I9); the real value is
printed."""
import argparse
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
REAL = shutil.which("docker") or "/usr/bin/docker"
RESULTS = []
FAILED = []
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


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    if not cond:
        FAILED.append(name.split(" ", 1)[0])
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def labelled(token, running=False):
    r = subprocess.run([REAL, "ps"] + ([] if running else ["-a"]) + ["-q", "--filter", f"label=m0e_helper_test={token}"],
                       capture_output=True, text=True, timeout=30)
    return r.stdout.split()


def script(pkt: Path, td: Path) -> str:
    sh = (pkt / "box/run_m0e.sh").read_text()
    head = [ln for ln in sh.splitlines() if ln.startswith(("IMAGE=", "IMAGE_INDEX=", "IMAGE_CONFIG=", "IMAGE_SRC=", "IMG_PULL=",
                                                           "IMG_FREE_GB="))]
    body = sh[sh.index('C2B="m0e2b_'):sh.index('echo "[m0e] image and base tree ready')]
    rel = pkt.relative_to(REPO)
    # the watchdog state file as the launcher writes it: DOCKER (section 1), RESULTS / SCRATCH / KEEP / TREE (section 2),
    # CNAME (the body's own line)
    return ("set -euo pipefail\n" f'cd "{REPO}"\nM0E="{rel}"\nREPO="{REPO}"\n'
            "source serving/m0_20261104_realprobe/box/rp_lib.sh\nSTART=$(date +%s)\nHARD_END=$(( START + 900 ))\n"
            "STAGE_END=$(( HARD_END - 120 ))\n" + "\n".join(head) + "\n"
            'IMG_WRITE="${WRITE_CAP:-$IMG_WRITE}"; IMG_TREE="${TREE_CAP:-$IMG_TREE}"\n'
            f'DOCKER=(docker)\nWD_STATE="{td}/wd_state"; : > "$WD_STATE"\nstop_watchdog() {{ :; }}\nKEEP=0\n'
            'echo "DOCKER=${DOCKER[*]}" >> "$WD_STATE"\n'
            f'RESULTS="{td}/res"; TREE="{td}/tree_dir"; SCRATCH="{td}/scratch"; S2B="$SCRATCH/stage2b"\n'
            "printf 'RESULTS=%s\\nSCRATCH=%s\\nKEEP=%s\\nTREE=%s\\n' \"$RESULTS\" \"$SCRATCH\" \"$KEEP\" \"$TREE\" >> \"$WD_STATE\"\n"
            'mkdir -p "$TREE/python" "$RESULTS/fetch" "$RESULTS/02b_tiny" "$RESULTS/00_image" "$S2B"\n'
            + body + "echo SECTION_PASSED\n")


def watchdog(td: Path, env: dict, pid: int, start: str) -> str:
    """The shared watchdog (rp_lib.sh), as the launcher starts it (under set -euo pipefail), on the launcher's state file;
    its stage end is now and its hard end 20 s away, so it acts once at stage end and once at hard end - 15 s."""
    w = (f'set -euo pipefail\ncd "{REPO}"\nsource serving/m0_20261104_realprobe/box/rp_lib.sh\n'
         f'STAGE_END=$(date +%s); HARD_END=$(( STAGE_END + 20 ))\nwatchdog {pid} "{start}" "{td}/wd_state"\n')
    subprocess.run(["bash", "-c", w], env=env, capture_output=True, text=True, timeout=90)
    return (td / "res/WATCHDOG.txt").read_text() if (td / "res/WATCHDOG.txt").exists() else ""


def proc_start(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def run(pkt: Path, name: str, *, slow_on="", slow_s="40", slow_term=False, rm_mode="", write_cap="", tree_cap="",
        kill_launcher=False, then_watchdog=False, want: str):
    token = secrets.token_hex(6)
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
        if slow_term:
            env["SLOW_TERM"] = "1"
        if rm_mode:
            env[rm_mode] = "1"
        rc, out, err, wd = None, "", "", ""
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
            wd = watchdog(td, env, p.pid, start)
        else:
            r = subprocess.run(["bash", "-c", script(pkt, td)], env=env, capture_output=True, text=True, timeout=900)
            rc, out, err = r.returncode, r.stdout, r.stderr
            launcher_receipt = json.loads((td / "res/cleanup_receipt.json").read_text()) if (td / "res/cleanup_receipt.json").exists() else {}
            launcher_marker = (td / "res/.cleanup_done").exists()
            left_launcher = labelled(token)
            if then_watchdog:
                wd = watchdog(td, env, 999999999, "")
        left = labelled(token)
        receipt = json.loads((td / "res/cleanup_receipt.json").read_text()) if (td / "res/cleanup_receipt.json").exists() else {}
        marker = (td / "res/.cleanup_done").exists()
        # hygiene: every labelled container removed with the real docker, its absence checked
        for c in labelled(token):
            subprocess.run([REAL, "rm", "-f", c], capture_output=True, timeout=30)
        gone = not labelled(token)
    if kill_launcher:
        launcher_receipt, launcher_marker, left_launcher = {}, False, []
    # never: a container listed while the receipt says verified or the marker exists (at either point it was read)
    false_verified = (bool(left) and (receipt.get("verified") is True or marker)) \
        or (bool(left_launcher) and (launcher_receipt.get("verified") is True or launcher_marker)) \
        or ("cleanup already verified" in wd and bool(left))
    if want == "refused_clean":
        ok = rc == 2 and not left and receipt.get("verified") is True and marker and "SECTION_PASSED" not in out
    elif want == "not_verified":
        ok = bool(left) and rc == 6 and receipt.get("verified") is False and not marker
    elif want == "not_verified_watchdog":
        ok = bool(left) and rc == 6 and launcher_receipt.get("verified") is False and not launcher_marker \
            and "cleanup already verified" not in wd and receipt.get("verified") is False and receipt.get("by") == "watchdog" \
            and not marker
    elif want == "watchdog_clean":
        ok = str(rc).startswith("KILLED (helper seen running: True)") and not left and receipt.get("verified") is True \
            and receipt.get("by") == "watchdog" and marker
    elif want == "watchdog_not_verified":
        ok = str(rc).startswith("KILLED (helper seen running: True)") and bool(left) and receipt.get("verified") is False \
            and receipt.get("by") == "watchdog" and not marker
    else:  # passes
        ok = rc == 0 and "SECTION_PASSED" in out and not left and receipt.get("verified") is True and marker
    check(name, ok and not false_verified and gone,
          {"rc": rc, "left": len(left), "receipt_by": receipt.get("by"), "receipt_verified": receipt.get("verified"),
           "marker": marker, "false_verified": false_verified, "hygiene_gone": gone,
           "watchdog": [ln.split(": ", 1)[-1][:60] for ln in wd.splitlines()],
           "err": err.strip().splitlines()[-1:] if err.strip() else []})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", default=str(HERE.parent))
    a = ap.parse_args()
    pkt = Path(a.packet).resolve()
    if subprocess.run([REAL, "image", "inspect", IMAGE], capture_output=True).returncode != 0:
        print(f"IMAGE_ABSENT {IMAGE}")
        return 2
    real_free = subprocess.run(["df", "-BG", "--output=avail", "/var/tmp"], capture_output=True, text=True).stdout.split()[-1:]
    print(f"packet {pkt.relative_to(REPO)}; real /var/tmp free: {real_free} (df stubbed to 250G for the launcher text)")
    run(pkt, "H1 the write-test helper outlives its 8-s client timeout: refused, and no container left", slow_on="/00_image:",
        write_cap="8", want="refused_clean")
    run(pkt, "H2 the tree-copy helper outlives its 8-s client timeout: refused, and no container left", slow_on="/tree_dir:",
        tree_cap="8", want="refused_clean")
    run(pkt, "H3 as H1 with docker rm a no-op: the helper stays: exit 6, receipt NOT verified, no .cleanup_done",
        slow_on="/00_image:", write_cap="8", rm_mode="RM_NOOP", want="not_verified")
    run(pkt, "H4 control: no slow helper: section 2a passes, exit 0, verified, nothing left", want="passes")
    run(pkt, "H5 a TERM-ignoring helper and a failing docker rm: exit 6, receipt false, no marker; the watchdog does not "
        "skip and its receipt is false", slow_on="/00_image:", slow_s="120", slow_term=True, write_cap="8", rm_mode="RM_FAIL",
        then_watchdog=True, want="not_verified_watchdog")
    run(pkt, "H6 the launcher is KILLed while the write-test helper runs: the watchdog alone leaves nothing (verified)",
        slow_on="/00_image:", slow_s="120", kill_launcher=True, want="watchdog_clean")
    run(pkt, "H7 as H6 with a failing docker rm: the watchdog's receipt false, no marker", slow_on="/00_image:", slow_s="120",
        rm_mode="RM_FAIL", kill_launcher=True, want="watchdog_not_verified")
    n = sum(RESULTS)
    print(f"M0E_HELPER_CLEANUP_TESTS {n}/{len(RESULTS)} OK" + (f" failed={','.join(FAILED)}" if FAILED else ""))
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
