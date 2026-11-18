"""Exercise the shipping entry, guard and body limiter in an isolated tree with a stand-in host."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REL = Path("serving/m0e_v2i_20261118/C/box2")
RELEASE = 1794992351
END = RELEASE + 3300


def check(root, name, now, arguments, expected_body=None, guard=False, stale=False):
    case = root / name
    box = case / REL
    box.mkdir(parents=True)
    results = case / "h200/results"
    results.mkdir(parents=True)
    out = results / "m0ec2_20261118_measure"
    gate = results / "m0ec2_20261118_gate"
    for fn in ("run.sh", "host_entry.sh", "queue_guard.sh"):
        shutil.copyfile(HERE / fn, box / fn)
    # The seal verification and the GNU timeout around the host run for real.
    (box / "host.sh").write_text('set -eu\necho "$3" > "$2/received-body"\necho \'{"verdict":"KEEP_B"}\' > "$2/decision.json"\n')
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    manifest = box / "SEALED.md5"
    manifest.write_text("".join(f"{md5(p)}  {p.relative_to(case)}\n" for p in sorted(box.iterdir())))
    seal = md5(manifest)
    date = case / "date"
    date.write_text(f'#!/bin/bash\ntest "$1" = +%s || exit 1\necho {now}\n')
    date.chmod(0o700)
    env = dict(os.environ, PATH=str(case) + ":" + os.environ["PATH"])
    if stale:
        out.mkdir()
        (out / "keep").write_text("original")
    proc = None
    entry = "run.sh"
    if guard:
        entry = "host_entry.sh"
        proc = subprocess.Popen(["bash", str(box / "queue_guard.sh"), seal], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        args = ["bash", str(box / entry), seal, *map(str, arguments)]
        run = subprocess.run(args, env=env, text=True, capture_output=True, timeout=12)
        assert run.returncode == (0 if expected_body else 3), (name, run.stdout, run.stderr)
        if proc:
            output, _ = proc.communicate(timeout=10)
            assert proc.returncode == run.returncode and "MOEC VERDICT KEEP_B" in output
        if expected_body:
            assert int((out / "received-body").read_text()) == expected_body
            assert (out / "window.txt").read_text().strip() == (
                f"release={RELEASE} deadline={END} fuse={END-300} body_start={now} body_timeout={expected_body}")
        elif stale:
            assert sorted(p.name for p in out.iterdir()) == ["keep"] and (out / "keep").read_text() == "original"
        else:
            assert not out.exists()
    finally:
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()
    print(name, "PASS")


with tempfile.TemporaryDirectory(dir=os.environ["DEV_JOB_SCRATCH"]) as tmp:
    root = Path(tmp)
    check(root, "exact_cap_end_to_end", RELEASE + 190, (RELEASE, END), 2520, guard=True)
    check(root, "late_entry_shrinks_body", RELEASE + 1000, (RELEASE, END), 1880)
    check(root, "one_second_over_cap_after_boot", RELEASE + 190, (RELEASE, END + 1))
    check(root, "late_arrival", END - 420, (RELEASE, END))
    check(root, "future_release", RELEASE - 1, (RELEASE, END))
    check(root, "missing_release", RELEASE + 190, (END,))
    check(root, "malformed_release", RELEASE + 190, ("invalid", END))
    check(root, "refuse_stale_output", RELEASE + 190, (RELEASE, END), stale=True)
print("WINDOW_CHECKS_PASS")
