#!/usr/bin/env python3
"""v18 (Sol's v17 QA, B1): section 2a's helper containers must never outlive a verified cleanup. With the REAL docker and
the pinned judge image (CPU only: no --gpus, --network none), the packet's own run_m0e.sh text runs, from its container
names and cleanup() through section 2a, under the launcher's own EXIT / signal traps. A docker wrapper passes every call
to the real daemon, labels every `run --rm` (so a helper is found whatever its name), and can make one helper slow (it
sleeps before its command) or make `docker rm` a no-op. After the launcher text exits, the daemon is asked for every
labelled container. A run FAILS when a container is left while the launcher reports a verified cleanup (exit != 6).
  H1  the write-test helper outlives its client timeout (IMG_WRITE 8 s, the helper sleeps 40 s): refused; nothing left
  H2  the same for the tree-copy helper (IMG_TREE 8 s)
  H3  as H1 with `docker rm` a no-op (the helper cannot be removed): the launcher must report cleanup NOT verified (6)
  H4  control: no slow helper: section 2a passes (the exact tree), exit 0, nothing left
  python3 -I -B serving/m0e_20261110_v18/tests/test_helper_cleanup.py [--packet DIR]   (v17: H1-H3 must fail)
Every labelled container is force-removed afterwards and its absence checked. `df -BG --output=avail` is stubbed to 250 GiB
(this PC's own free space is not the VM's; section 2a's floors are tested by test_image_section I4 / I9)."""
import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
REAL = shutil.which("docker") or "/usr/bin/docker"
RESULTS = []
WRAP = r'''#!/bin/bash
if [[ "$1" == rm && -n "${RM_NOOP:-}" ]]; then exit 0; fi
if [[ "$1" == run ]]; then
  shift
  a=()
  while [[ $# -gt 0 && "$1" != lmsysorg/sglang@sha256:* ]]; do a+=("$1"); shift; done
  img="$1"; shift
  if [[ " ${a[*]} " == *" --rm "* ]]; then
    a=(--label "m0e_helper_test=$TOKEN" "${a[@]}")
    if [[ -n "${SLOW_ON:-}" && " ${a[*]} " == *"$SLOW_ON"* ]]; then
      exec "$REAL_DOCKER" run "${a[@]}" "$img" bash -c 'sleep "$0"; exec "$@"' 40 "$@"
    fi
  fi
  exec "$REAL_DOCKER" run "${a[@]}" "$img" "$@"
fi
exec "$REAL_DOCKER" "$@"
'''


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def labelled(token):
    r = subprocess.run([REAL, "ps", "-a", "-q", "--filter", f"label=m0e_helper_test={token}"], capture_output=True, text=True, timeout=30)
    return r.stdout.split()


def script(pkt: Path, td: Path) -> str:
    sh = (pkt / "box/run_m0e.sh").read_text()
    head = [ln for ln in sh.splitlines() if ln.startswith(("IMAGE=", "IMAGE_INDEX=", "IMAGE_CONFIG=", "IMAGE_SRC=", "IMG_PULL=",
                                                           "IMG_FREE_GB="))]
    body = sh[sh.index('C2B="m0e2b_'):sh.index('echo "[m0e] image and base tree ready')]
    rel = pkt.relative_to(REPO)
    return ("set -euo pipefail\n" f'cd "{REPO}"\nM0E="{rel}"\nREPO="{REPO}"\n'
            "source serving/m0_20261104_realprobe/box/rp_lib.sh\nSTART=$(date +%s)\nHARD_END=$(( START + 900 ))\n"
            "STAGE_END=$(( HARD_END - 120 ))\n" + "\n".join(head) + "\n"
            'IMG_WRITE="${WRITE_CAP:-$IMG_WRITE}"; IMG_TREE="${TREE_CAP:-$IMG_TREE}"\n'
            f'DOCKER=(docker)\nWD_STATE="{td}/wd_state"; : > "$WD_STATE"\nstop_watchdog() {{ :; }}\nKEEP=0\n'
            f'RESULTS="{td}/res"; TREE="{td}/tree_dir"; SCRATCH="{td}/scratch"; S2B="$SCRATCH/stage2b"\n'
            'mkdir -p "$TREE/python" "$RESULTS/fetch" "$RESULTS/02b_tiny" "$RESULTS/00_image" "$S2B"\n'
            + body + "echo SECTION_PASSED\n")


def run(pkt: Path, name: str, *, slow_on="", rm_noop=False, write_cap="", tree_cap="", want: str):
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
               "WRITE_CAP": write_cap, "TREE_CAP": tree_cap, "LC_ALL": "C"}
        if rm_noop:
            env["RM_NOOP"] = "1"
        r = subprocess.run(["bash", "-c", script(pkt, td)], env=env, capture_output=True, text=True, timeout=900)
        left = labelled(token)
        receipt = {}
        if (td / "res/cleanup_receipt.json").exists():
            receipt = json.loads((td / "res/cleanup_receipt.json").read_text())
        final = (td / "res/00_image/helpers_final.txt").read_text().split("\n") if (td / "res/00_image/helpers_final.txt").exists() else []
        # hygiene: every labelled container removed, its absence checked
        for c in left:
            subprocess.run([REAL, "rm", "-f", c], capture_output=True, timeout=30)
        gone = not labelled(token)
    false_verified = bool(left) and r.returncode != 6
    if want == "refused_clean":
        ok = r.returncode == 2 and not left and receipt.get("verified") is True and "SECTION_PASSED" not in r.stdout
    elif want == "not_verified":
        ok = bool(left) and r.returncode == 6 and any("PRESENT_OR_UNKNOWN" in x for x in final)
    else:  # passes
        ok = r.returncode == 0 and "SECTION_PASSED" in r.stdout and not left and receipt.get("verified") is True
    check(name, ok and not false_verified and gone,
          {"rc": r.returncode, "left_after_launcher": len(left), "receipt_verified": receipt.get("verified"),
           "false_verified": false_verified, "helpers_final": [x for x in final if x], "hygiene_gone": gone,
           "err": r.stderr.strip().splitlines()[-1:] if r.stderr.strip() else []})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", default=str(HERE.parent))
    a = ap.parse_args()
    pkt = Path(a.packet).resolve()
    if subprocess.run([REAL, "image", "inspect", IMAGE], capture_output=True).returncode != 0:
        print(f"IMAGE_ABSENT {IMAGE}")
        return 2
    print(f"packet {pkt.relative_to(REPO)}")
    run(pkt, "H1 the write-test helper outlives its 8-s client timeout: refused, and no container left", slow_on="/00_image:",
        write_cap="8", want="refused_clean")
    run(pkt, "H2 the tree-copy helper outlives its 8-s client timeout: refused, and no container left", slow_on="/tree_dir:",
        tree_cap="8", want="refused_clean")
    run(pkt, "H3 as H1 with docker rm a no-op: the helper stays, and cleanup is NOT verified (exit 6)", slow_on="/00_image:",
        write_cap="8", rm_noop=True, want="not_verified")
    run(pkt, "H4 control: no slow helper: section 2a passes, exit 0, verified, nothing left", want="passes")
    n = sum(RESULTS)
    print(f"M0E_HELPER_CLEANUP_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
