"""Exercise the production release parser and the actual host/guard using CPU stubs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import release

BOX = release.BOX
ROOT = release.ROOT
REL = release.REL
PACKET = REL.parent / "h200"


def run(argv, *, cwd=ROOT, expected=0, env=None):
    proc = subprocess.run(argv, cwd=cwd, env=env, timeout=50)
    if proc.returncode != expected:
        raise RuntimeError(f"{argv}: expected {expected}, got {proc.returncode}")
    return proc.returncode


def source_check(tmp):
    bare = tmp / "sglang.git"
    run(["bash", BOX / "unpack.sh", BOX / "stage", bare])
    run(["bash", ROOT / PACKET / "run.sh", "--check", ROOT, bare])
    commits = dict(
        line.split("=", 1) for line in (ROOT / PACKET / "pins.sh").read_text().splitlines()
    )
    def archive(repo, rev):
        command = ["git", "-C", repo, "archive", rev, "python", "test/registered/kernels/ops/moe", "test/registered/kernels/benchmark/moe"]
        output = subprocess.run(command, capture_output=True, check=True, timeout=35)
        assert not output.stderr, output.stderr
        return hashlib.sha256(output.stdout).hexdigest()

    for label in ("BASE", "WGS"):
        rev = commits[label]
        assert archive(bare, rev) == archive(ROOT / "serving/sglang_upstream", rev), label
    print("source unpack, exact packet --check, archive byte comparison: 0", flush=True)


def fixture(tmp):
    tmp.mkdir()
    local_box = tmp / REL
    local_box.mkdir(parents=True)
    members = [line.split()[1] for line in (BOX / "SEALED.md5").read_text().splitlines()]
    for name in [*members, str(REL / "SEALED.md5"), str(REL / "queue.txt")]:
        dest = tmp / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.parent == local_box:
            shutil.copy2(ROOT / name, dest)
        else:
            dest.symlink_to(ROOT / name)
    (tmp / "serving/sglang_upstream").symlink_to(ROOT / "serving/sglang_upstream", target_is_directory=True)
    queue = tmp / "h200/next_window/queue.txt"
    queue.parent.mkdir(parents=True)
    (tmp / "h200/results").mkdir()
    (tmp / "h200/HOLD_START").touch()
    source_queue = (ROOT / "h200/next_window/queue.txt").read_text()
    line = (BOX / "queue.txt").read_text()
    queue.write_text(source_queue.rstrip("\n") + "\n" + line)
    shutil.copy2(ROOT / "h200/release_batch.sh", tmp / "h200/release_batch.sh")
    return local_box


def stub(path, body):
    path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
    path.chmod(0o755)


def host_case(tmp, seal, behavior, expected):
    local_box = fixture(tmp)
    stubs = tmp / "stubs"
    stubs.mkdir()
    stub(stubs / "sudo", "exit 99\n")
    stub(stubs / "nvidia-smi", "echo 'NVIDIA H200, 580, Disabled, 1830 MHz, 3201 MHz'\n")
    stub(stubs / "docker", """case "$1" in
info) exit 0 ;;
image) echo 'sha256:stub amd64' ;;
container) exit 1 ;;
rm) exit 0 ;;
run)
    for arg in "$@"; do
        case "$arg" in
            *:/work) work=${arg%:/work} ;;
            *:/evidence) out=${arg%:/evidence} ;;
        esac
    done
    echo 'setup receipt' > "$out/setup.log"
    if [[ $STUB_MODE == setup_failure ]]; then
        echo 7 > "$out/setup.rc"
        exit 3
    fi
    echo 0 > "$out/setup.rc"
    mkdir -p "$work/packet/src" "$work/packet/cache"
    echo 'private source' > "$work/packet/src/example"
    echo 'registered tests' > "$work/packet/tests.log"
    for ((i=0; i<35; i++)); do
        [[ -s "$out/packet/tests.log" ]] && break
        sleep 1
    done
    [[ -s "$out/packet/tests.log" ]]
    if [[ $STUB_MODE == interrupted ]]; then
        echo '1830 MHz' > "$work/packet/p4-clean.csv"
        exit 137
    fi
    if [[ $STUB_MODE == body_timeout ]]; then
        echo 124 > "$out/measurement.rc"
        printf 'tests done\nparity done\nwarm done\nclean done\nprofile start\n' > "$work/packet/phases.tsv"
        echo '{}' > "$work/packet/timing-clean.json"
        echo '{}' > "$work/packet/time-3-humming.json"
        echo 'partial profile' > "$work/packet/profile-wgs.log"
        exit 3
    fi
    echo 0 > "$out/measurement.rc"
    echo 'completed' > "$work/packet/finished-utc.txt"
    echo '{}' > "$work/packet/timing.json"
    echo '{}' > "$work/packet/profile_phase_us.json"
    ;;
*) exit 98 ;;
esac
""")
    env = {**os.environ, "PATH": f'{stubs}:{os.environ["PATH"]}', "STUB_MODE": behavior}
    guard = subprocess.Popen(["bash", local_box / "queue_guard.sh", seal], cwd=tmp, env=env)
    deadline = str(int(time.time()) + 7200)
    try:
        host_rc = run(["bash", local_box / "host_entry.sh", seal, deadline],
                      cwd=tmp, env=env, expected=expected)
        guard_rc = guard.wait(timeout=20)
        assert guard_rc == expected
        gate = tmp / "h200/results/pr4a_20261120_r1_gate"
        assert (gate / "done").read_text().strip() == str(expected)
        out = tmp / "h200/results/pr4a_20261120_r1_measure"
        assert "1830 MHz" in (out / "host-gpu.csv").read_text()
        assert not (out / "packet/src").exists()
        if behavior == "interrupted":
            assert (out / "packet/tests.log").is_file() and (out / "packet/p4-clean.csv").is_file()
            assert not (out / "packet/finished-utc.txt").exists()
        if behavior == "body_timeout":
            assert (out / "measurement.rc").read_text().strip() == "124"
            for name in ("tests.log", "phases.tsv", "timing-clean.json", "time-3-humming.json", "profile-wgs.log"):
                assert (out / "packet" / name).is_file(), name
            assert not (out / "packet/finished-utc.txt").exists()
        if behavior == "setup_failure":
            assert (out / "setup.rc").read_text().strip() == "7"
            assert not (out / "packet/tests.log").exists()
        duplicate = run(["bash", local_box / "host_entry.sh", seal, deadline], cwd=tmp,
                        env=env, expected=3)
        assert (gate / "done").read_text().strip() == str(expected)
        print(f"{behavior}: host={host_rc}, guard={guard_rc}, duplicate={duplicate}", flush=True)
    finally:
        if guard.poll() is None:
            guard.terminate()
            guard.wait(timeout=5)


def main():
    seal = hashlib.md5((BOX / "SEALED.md5").read_bytes()).hexdigest()
    for shell_file in sorted([*BOX.glob("*.sh"), BOX / "request.spec"]):
        run(["bash", "-n", shell_file])
    run(["bash", "-n", ROOT / PACKET / "run.sh"])
    print("bash -n: 0 for each script and request.spec", flush=True)
    run(["python3", "-B", BOX / "local_score_check.py"])
    run(["bash", BOX / "host_entry.sh", seal, "--check"])
    print("host_entry --check on source checkout: 0", flush=True)
    with tempfile.TemporaryDirectory(dir=BOX, prefix=".check.") as directory:
        tmp = Path(directory)
        source_check(tmp)
        local_box = fixture(tmp / "release")
        run(["python3", "-B", local_box / "release.py", "--check", seal], cwd=tmp / "release")
        print("T3 --check and real release_batch.sh --check on copied queue: 0", flush=True)
        env = {key: value for key, value in os.environ.items() if key != "PR4A_ADMISSION_OPS"}
        run(["bash", "h200/release_batch.sh", str(REL / "request.spec")],
            cwd=tmp / "release", expected=1, env=env)
        assert (tmp / "release/h200/HOLD_START").is_file()
        print("bare production release without admission: 1 before HOLD removal", flush=True)
        for behavior, expected in (("valid", 0), ("setup_failure", 3), ("interrupted", 3), ("body_timeout", 3)):
            host_case(tmp / behavior, seal, behavior, expected)
    for value, expected in (("2.99", True), ("3", False), ("3.01", False), ("NaN", False)):
        row = {"region": "eu-north1", "compute_instance": {"platform": "gpu-h200-sxm"},
               "price": {"value": value, "currency": "usd", "unit_title": "GPU hour"}}
        assert release.select_price(json.dumps({"items": [row]}))["pass"] == expected
    print("strict price fixture (<3 pass, ==3, >3 and NaN reject): 0", flush=True)


if __name__ == "__main__":
    main()
