"""T3-side admission, one production release, and incremental off-VM receipts."""

import argparse
import fcntl
import json
from datetime import datetime, timezone
from decimal import Decimal
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

BOX = Path(__file__).resolve().parent
ROOT = BOX.parents[3]
REL = BOX.relative_to(ROOT)
RESULTS = ROOT / "h200/results"
RELEASE = ["bash", "h200/release_batch.sh", str(REL / "request.spec")]
VMCTL = ["bash", "h200/vmctl.sh"]
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
HOST = "okc-h200p"
NEBIUS = Path.home() / ".nebius/bin/nebius"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc(epoch=None):
    if epoch is None:
        epoch = time.time()
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def capture(args, timeout=30, env=None):
    return subprocess.run(args, cwd=ROOT, capture_output=True, timeout=timeout, env=env)


def logged(ops, name, args, timeout=30, must=True, env=None):
    result = capture(args, timeout, env)
    (ops / f"{name}.stdout").write_bytes(result.stdout)
    (ops / f"{name}.stderr").write_bytes(result.stderr)
    if must:
        require(result.returncode == 0, f"{name} exited {result.returncode}")
    return result


def save(ops, name, value):
    (ops / name).write_text(json.dumps(value, indent=2) + "\n")


def select_price(raw):
    rows = [
        item for item in json.loads(raw)["items"]
        if item.get("region") == "eu-north1"
        and item.get("compute_instance", {}).get("platform") == "gpu-h200-sxm"
    ]
    require(len(rows) == 1, "ambiguous or missing eu-north1 H200 SXM spot quote")
    price = rows[0]["price"]
    amount = Decimal(price["value"])
    return {
        "observed_utc": utc(),
        "region": "eu-north1",
        "platform": "gpu-h200-sxm",
        "price": {key: price[key] for key in ("value", "currency", "unit_title")},
        "pass": (
            amount.is_finite() and 0 <= amount < 3
            and price["currency"].lower() == "usd" and price["unit_title"] == "GPU hour"
        ),
    }


def quote():
    result = capture([
        str(NEBIUS), "--profile", "okc-vm-control", "--format", "json",
        "--timeout", "20s", "--retries", "1", "billing", "v1alpha1", "spot-price", "list",
    ])
    require(result.returncode == 0, "spot quote command failed")
    return select_price(result.stdout)


def stopped(ops, name):
    try:
        result = logged(ops, name, [*VMCTL, "status"], timeout=20, must=False)
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0 and result.stdout.startswith(b"state STOPPED ")


def checkpoint(ops, directories):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for directory in directories:
        dest = ops / "checkpoints" / Path(directory).name
        dest.mkdir(parents=True, exist_ok=True)
        try:
            result = logged(ops, f"checkpoint_{stamp}_{dest.name}", [
                "rsync", "-a", "--no-owner", "--no-group", "--modify-window=-1",
                "-e", shlex.join(["ssh", *SSH_OPTS]),
                f"{HOST}:/home/okc/MuseSparkKernelChallenge/{directory}/", f"{dest}/",
            ], timeout=12, must=False)
            with (ops / "checkpoints.log").open("a") as log:
                print(stamp, directory, result.returncode, file=log)
        except subprocess.TimeoutExpired:
            with (ops / "checkpoints.log").open("a") as log:
                print(stamp, directory, "timeout", file=log)


def config():
    args = ["bash", "-c",
            'source "$1"; printf "%s\\n" "$batch" "$gate_rel" "$evidence_rel" "$work_rel" '
            '"$cap" "$setup_end" "$work_end" "$fuse_end"', "_", str(BOX / "config.sh")]
    return subprocess.check_output(args, cwd=ROOT, text=True).splitlines()


def check(seal):
    proposed = (BOX / "queue.txt").read_text().strip()
    template = (BOX / "queue.template").read_text().strip()
    require(proposed == template.replace("@SEAL@", seal), "queue differs from the sealed template")
    queue = ROOT / "h200/next_window/queue.txt"
    require(queue.read_text().splitlines().count(proposed) == 1, "append the exact held line once")
    subprocess.run(["bash", str(BOX / "host_entry.sh"), seal, "--check"], cwd=ROOT, check=True)
    subprocess.run([*RELEASE, "--check"], cwd=ROOT, check=True)


def timer_verified(ops, timer, fuse):
    active = capture(["systemctl", "--user", "is-active", timer], timeout=5)
    target = capture([
        "systemctl", "--user", "--timestamp=unix", "show", timer,
        "--property=NextElapseUSecRealtime", "--value",
    ], timeout=5)
    save(ops, "fuse_readback.json", {
        "active": active.stdout.decode().strip(),
        "target": target.stdout.decode().strip(),
        "active_rc": active.returncode, "target_rc": target.returncode,
    })
    require(active.returncode == 0 and active.stdout.strip() == b"active", "stop fuse is inactive")
    require(target.returncode == 0 and target.stdout.strip() == f"@{fuse}".encode(),
            "stop fuse target mismatch")


def admit(path):
    ops = Path(path).resolve(strict=True)
    require(ops.parent == RESULTS and re.fullmatch(r"pr4a_ops_\d{8}T\d{6}Z", ops.name),
            "launch via release.py --release with an approved seal")
    quote_record = json.loads((ops / "price_gate.json").read_text())
    checked = select_price(json.dumps({"items": [{
        "region": quote_record["region"],
        "compute_instance": {"platform": quote_record["platform"]},
        "price": quote_record["price"],
    }]}))
    observed = datetime.fromisoformat(quote_record["observed_utc"]).timestamp()
    require(checked["pass"] and (ops / "release.requested").is_file(), "price admission refused")
    require(0 <= time.time() - observed <= 25, "fresh price admission required")
    envelope = json.loads((ops / "deadlines.json").read_text())
    fuse_readback = json.loads((ops / "fuse_readback.json").read_text())
    require(fuse_readback == {
        "active": "active", "target": f'@{envelope["fuse_epoch"]}', "active_rc": 0, "target_rc": 0,
    }, "stop fuse readback missing or mismatched")


def result_retained(ops, gate, evidence, seal, deadline):
    snapshots = ops / "checkpoints"
    for root in (RESULTS, snapshots):
        gate_dir = root / Path(gate).name
        done = gate_dir / "done"
        started = gate_dir / "started"
        packet = root / Path(evidence).name / "packet"
        if not started.is_file() or started.read_text().split() != [seal, str(deadline)]:
            continue
        if not done.is_file() or done.read_text().strip() != "0":
            continue
        if all(
            (packet / name).is_file() and (packet / name).stat().st_size
            for name in ("finished-utc.txt", "timing.json", "profile_phase_us.json")
        ):
            return True
    return False


def release(seal):
    batch, gate, evidence, work, cap, setup_end, work_end, fuse_end = config()
    cap, setup_end, work_end, fuse_end = map(int, (cap, setup_end, work_end, fuse_end))
    lock_path = RESULTS / ".h200_exclusive_operations.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(seal)
        require(all(not (ROOT / path).exists() for path in (
            f"h200/results/{batch}", gate, evidence, work
        )), "a result path already exists")
        hold = ROOT / "h200/HOLD_START"
        require(hold.is_file() and not (ROOT / "h200/WANT_BOX").exists(), "expected an idle HOLD_START")
        last_start = RESULTS / ".last_start_attempt"
        require(not last_start.exists() or time.time() - last_start.stat().st_mtime >= 3600,
                "last start attempt was less than one hour ago")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ops = RESULTS / f"pr4a_ops_{stamp}"
        ops.mkdir()
        print(f"Receipts: {ops.relative_to(ROOT)}", flush=True)
        (ops / "hold_original").write_bytes(hold.read_bytes())
        require(stopped(ops, "state_before"), "expected STOPPED before release")

        admission = quote()
        quote_at = time.monotonic()
        save(ops, "price_gate.json", admission)
        require(admission["pass"], "price gate refused release")
        t0 = int(time.time())
        deadline = t0 + cap
        fuse = t0 + fuse_end
        unit = f"pr4a-stop-{stamp.lower()}"
        calendar = datetime.fromtimestamp(fuse, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        save(ops, "deadlines.json", {
            "t0_epoch": t0, "t0_utc": utc(t0), "setup_by_utc": utc(t0 + setup_end),
            "work_end_utc": utc(t0 + work_end), "fuse_epoch": fuse, "fuse_utc": utc(fuse),
            "deadline_epoch": deadline, "deadline_utc": utc(deadline), "timer": f"{unit}.timer",
        })
        requested = False
        released = False
        try:
            logged(ops, "fuse_arm", [
                "systemd-run", "--user", f"--unit={unit}", f"--on-calendar={calendar}",
                "--timer-property=AccuracySec=1s", "--property=RuntimeMaxSec=180s",
                "--property=KillMode=control-group", "--property=TimeoutStopSec=5s",
                "/usr/bin/bash", str(BOX / "external_stop.sh"), str(ROOT), str(ops),
            ], timeout=12)
            timer_verified(ops, f"{unit}.timer", fuse)
            require(time.monotonic() - quote_at <= 20, "spot quote expired before release")
            requested = True
            (ops / "release.requested").write_text(utc() + "\n")
            logged(ops, "release", RELEASE, timeout=setup_end - 40,
                   env={**os.environ, "PR4A_ADMISSION_OPS": str(ops)})
            released = True
            host_log = f"/home/okc/pr4a_host_{stamp}.log"
            args = shlex.join(["bash", str(REL / "host_entry.sh"), seal, str(deadline)])
            remote = (
                f'cd ~/MuseSparkKernelChallenge && '
                f'(set -C; : > {shlex.quote(host_log)}) && '
                f'{{ setsid nohup {args} >>{shlex.quote(host_log)} 2>&1 </dev/null & echo "$!"; }}'
            )
            try:
                launch = logged(ops, "host_entry", ["ssh", *SSH_OPTS, HOST, remote], timeout=20, must=False)
                if launch.returncode:
                    print("Host entry transport failed. Observing the guard without relaunching.", flush=True)
            except subprocess.TimeoutExpired:
                (ops / "host_entry.timeout").write_text(utc() + "\n")
                print("Host entry transport timed out. Observing the guard without relaunching.", flush=True)

            # Copy every completed file off the guest during the batch. Use a
            # separate tree so the final batch_watch fetch can run concurrently.
            while time.time() < deadline:
                checkpoint(ops, (gate, evidence))
                if stopped(ops, "state_latest"):
                    break
                time.sleep(20)
        except (RuntimeError, subprocess.TimeoutExpired):
            if requested and not released and not stopped(ops, "state_after_release_error"):
                hold.write_bytes((ops / "hold_original").read_bytes())
                (ROOT / "h200/WANT_BOX").unlink(missing_ok=True)
                logged(ops, "stop_after_release_error", [*VMCTL, "stop"], timeout=60, must=False)
            raise
        finally:
            if requested:
                if not stopped(ops, "state_final"):
                    print(f"STOPPED unconfirmed. Fuse {unit}.timer owns the independent stop path.", flush=True)
                else:
                    (ops / "STOPPED").write_text(utc() + "\n")
                    logged(ops, "fuse_disarm", [
                        "systemctl", "--user", "stop", f"{unit}.timer"
                    ], timeout=10)
            else:
                logged(ops, "fuse_disarm_no_release", [
                    "systemctl", "--user", "stop", f"{unit}.timer"
                ], timeout=10, must=False)
        require((ops / "STOPPED").exists(), "STOPPED unconfirmed; inspect independent fuse receipts")
        require(result_retained(ops, gate, evidence, seal, deadline),
                "STOPPED without retained VALID evidence from this release")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--release", action="store_true")
    mode.add_argument("--admission", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("seal")
    opt = ap.parse_args()
    if opt.admission:
        admit(opt.seal)
        return
    require(re.fullmatch("[0-9a-f]{32}", opt.seal), "expected the reviewed seal")
    if opt.check:
        check(opt.seal)
    else:
        release(opt.seal)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"PR4a release: {exc}", file=sys.stderr)
        raise SystemExit(3) from None
