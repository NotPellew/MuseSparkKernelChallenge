#!/usr/bin/env python3
"""CPU checks of operator and launcher paths that Sol's v3 review (B3, B5, suggestions) found uncovered. No VM, no ssh, no
Docker, no GPU: the real code is executed with stubs.
  B5  session.py's cleanup inspection (AST-extracted, with the module's own exception handler) on real-shaped receipts and
      a stub docker daemon: a stage 2b negative keeps the launcher's exit code (20), it is not an operator error (90).
  B3  session.py's receipt of the VM's live idle-check script (a stub ssh returns its text): one of the two known
      versions -> receipts written, the session goes on; anything else -> STOP before the launch.
  P1  remote_preflight.sh: a separately mounted Docker data root is checked for free space.
  L1  run_m0e.sh stop_fetcher with no fetcher: nothing on stderr.   L2  run_m0e.sh: a wrong pre-existing symlink is fixed.
  v17: P1's floor is 45 GiB on a separate Docker data root (the image pull lands there; v16: 5 GiB), so v16's "9 GiB passes"
  case is now a refusal and 44 / 46 GiB bracket the floor; L2 covers 297e54fd's six symlinks.
  v18 (Sol's v17 QA): P1 runs the preflight's disk-floor block, which sums the floors of every path on one filesystem (B2,
  incl. Sol's mixed-device case); B5 adds the two section 2a helper containers to the session's inspection (B1).
  v19 (Sol's v18 QA): the helpers run under the stage 2b name (container_2b), so session.py is v17's again and v18's B5g-B5j
  (separate helper names) are gone; B5g: a record without container_2b (a section 2a refusal) -> 90. P1b's Docker root is
  a real directory (the block canonicalizes every path); P1c: real devices and a real symlinked Docker root (B2).
  M0E_SESSION_PACKET / M0E_PREFLIGHT_PACKET=<packet dir> run B5 / P1 against another packet's session.py /
  remote_preflight.sh (the fail-first: on v17 its P1b Sol's-v17 case, on v18 its P1c Sol's-v18 case must fail).
  python3 -I -B serving/m0e_20261113_v24/tests/test_operator_paths.py"""
import ast
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = M0E.parents[1]
REL = str(M0E.relative_to(REPO))
SESSION = Path(os.environ.get("M0E_SESSION_PACKET") or M0E).resolve() / "box/operator/session.py"
PREFLIGHT = Path(os.environ.get("M0E_PREFLIGHT_PACKET") or M0E).resolve() / "box/operator/remote_preflight.sh"
RESULTS = []
spec = importlib.util.spec_from_file_location("stop_plan", M0E / "box/operator/stop_plan.py")
SP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SP)


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def stub(d: Path, name: str, body: str) -> None:
    (d / name).write_text("#!/bin/bash\n" + body)
    (d / name).chmod(0o755)


# ------------------------------------------------------------------------------------------------- B5
def session_tail():
    """The module-level try's statements from the cleanup inspection (`if newresult:`) to `mark('session.exitcode', ...)`,
    wrapped in the module's own first exception handler (operator_error.txt, session.exitcode 90)."""
    tree = ast.parse(SESSION.read_text())
    tr = next(n for n in tree.body if isinstance(n, ast.Try))
    i = next(k for k, s in enumerate(tr.body) if isinstance(s, ast.If) and "batch_cleanup_inspection" in ast.unparse(s))
    body = "\n".join("    " + ln for s in tr.body[i:] for ln in ast.unparse(s).splitlines())
    h = tr.handlers[0]
    hand = "\n".join("    " + ln for s in h.body for ln in ast.unparse(s).splitlines())
    return f"try:\n{body}\nexcept BaseException as {h.name}:\n{hand}\n"


def run_tail(td: Path, receipt: dict, env_lines: list, present: list, launcher_rc: str) -> tuple:
    remote = td / "box_repo"
    rel = "h200/results/m0e_20261106T081140Z_Kq7Zp2"
    rd = remote / rel
    rd.mkdir(parents=True)
    (rd / "cleanup_receipt.json").write_text(json.dumps(receipt) + "\n")
    (rd / "batch_env.txt").write_text("\n".join(env_lines) + "\n")
    ops = td / "ops"
    ops.mkdir()
    (ops / "run.exitcode").write_text(launcher_rc + "\n")
    bin_ = td / "bin"
    bin_.mkdir()
    stub(bin_, "sudo", '[[ "$1" == -n ]] && shift; exec "$@"\n')
    # a stub daemon: `docker ps -a -q --filter name=^NAME$` prints an id only for the names in STUB_PRESENT
    stub(bin_, "docker", 'n="${@: -1}"; n="${n#name=^}"; n="${n%?}"; for p in $STUB_PRESENT; do [[ "$p" == "$n" ]] && echo 3f2a9c; done; exit 0\n')
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "STUB_PRESENT": " ".join(present), "CUDA_VISIBLE_DEVICES": ""}

    def retry(label, args, timeout=30, data=None):
        p = subprocess.run(["bash", "-c", args[-1]], env=env, capture_output=True, timeout=60)
        (ops / f"{label}.stdout").write_bytes(p.stdout)
        (ops / f"{label}.stderr").write_bytes(p.stderr)
        if p.returncode:
            raise RuntimeError(f"{label} rc={p.returncode}")
        return p.stdout

    def mark(n, s=None):
        (ops / n).write_text(("now" if s is None else str(s)) + "\n")

    ns = {"remote": str(remote), "newresult": rel, "ops": ops, "retry": retry, "mark": mark, "ssh": ["ssh", "okc-h200p"],
          "event": lambda label, **kw: None, "json": json, "re": re, "shlex": shlex, "Path": Path, "SP": SP, "print": lambda *a, **k: None}
    exec(compile(session_tail(), "session.py(tail)", "exec"), ns)
    err = (ops / "operator_error.txt").read_text().strip() if (ops / "operator_error.txt").exists() else ""
    return (ops / "session.exitcode").read_text().strip(), err


def b5():
    c2b, c3 = "m0e2b_1601499_1793952441", "m0e_1601499_1793953300"
    shaped = {"verified": True, "by": "launcher", "container": c2b, "container_absent": True,
              "scratch": "/var/tmp/m0e_weights_Kq7Zp2_absent", "scratch_absent": True, "checked_utc": "2026-11-06T08:11:40Z"}
    env2b = ["utc=20261106T080721Z", "start_epoch=1793952441", f"container_2b={c2b}"]
    cases = [
        ("B5a a stage 2b negative (real-shaped receipt: the stage 2b container, stage 3 never ran), daemon: absent -> the "
         "launcher's own exit code 20 stays the session's", shaped, env2b, [], "20", ("20", "")),
        ("B5b stage 3 ran: the receipt names the stage 3 container, batch_env both; daemon: both absent -> exit code kept (1)",
         {**shaped, "container": c3}, env2b + [f"container={c3}"], [], "1", ("1", "")),
        ("B5c stage 3 ran but the stage 2b container is still there (daemon) -> CLEANUP_NOT_VERIFIED, operator exit 90",
         {**shaped, "container": c3}, env2b + [f"container={c3}"], [c2b], "0", ("90", "CLEANUP_NOT_VERIFIED")),
        ("B5d a stage 2b negative whose container is still there (daemon) -> CLEANUP_NOT_VERIFIED, 90",
         shaped, env2b, [c2b], "20", ("90", "CLEANUP_NOT_VERIFIED")),
        ("B5e a name outside the launcher's scheme (the rehearsal's m0e2b_reh_...) -> refused, 90 (boundary not widened)",
         {**shaped, "container": "m0e2b_reh_1601499_1793952441"}, ["container_2b=m0e2b_reh_1601499_1793952441"], [], "20",
         ("90", "")),
        ("B5f a receipt container the launcher never recorded (batch_env names another) -> refused, 90",
         {**shaped, "container": "m0e_999_1793953300"}, env2b + [f"container={c3}"], [], "0", ("90", "")),
        # v19 (Sol's v18 B1): section 2a's helpers carry container_2b's name, so B5c / B5d cover a helper still listed;
        # a section 2a refusal ends before batch_env.txt names container_2b: the inspection cannot run and fails closed
        ("B5g v19: a record without container_2b (the launcher stopped in section 2a) -> refused, 90",
         shaped, ["utc=20261106T080721Z"], [], "2", ("90", "")),
    ]
    for name, rec, envl, present, lrc, (want_rc, want_err) in cases:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            try:
                got_rc, err = run_tail(Path(td), rec, envl, present, lrc)
            except Exception as e:  # noqa: BLE001
                got_rc, err = f"harness error {type(e).__name__}", str(e)
        check(name, got_rc == want_rc and want_err in err and (want_rc != "90" or err), (got_rc, err[:140]))


# ------------------------------------------------------------------------------------------------- B3 receipt
def known_variants():
    spec2 = importlib.util.spec_from_file_location("tig", HERE / "test_idle_guard.py")
    tig = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(tig)
    live = tig.script_from_yaml((REPO / "h200/h100_cloud_init.yaml").read_text())
    raw = tig.API.read_text()
    k = raw.index('"cloud_init_user_data"')
    creation = tig.script_from_yaml(json.loads("{" + raw[k:raw.index('",\n', k) + 1] + "}")["cloud_init_user_data"])
    return live, creation


def b3_receipt():
    live, creation = known_variants()
    src = SESSION.read_text()
    tree = ast.parse(src)
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "idle_check_receipt"), None)
    check("B3r0 session.py defines idle_check_receipt()", fn is not None)
    pins = getattr(SP, "IDLE_CHECKS", {})
    check("B3r1 stop_plan.IDLE_CHECKS pins exactly the two reviewed versions (normalized md5 of the yaml and of the VM's "
          "creation-time user data, recomputed here from those sources)",
          hasattr(SP, "idle_check_md5") and set(pins) == {SP.idle_check_md5(live), SP.idle_check_md5(creation)}
          and SP.idle_check_variant(live) != SP.idle_check_variant(creation), sorted(pins.values()))
    tr = next(n for n in tree.body if isinstance(n, ast.Try))
    order = [ast.unparse(s) for s in tr.body]
    pos = lambda txt: next((k for k, s in enumerate(order) if txt in s), -1)  # noqa: E731
    check("B3r2 session.py (source check): the receipt runs after ssh_ready and before the sync and the one launch",
          -1 < pos("'ssh_ready'") < pos("idle_check_receipt()") < pos("'sync_exact_files'") < pos("'launch_once'"),
          [pos("'ssh_ready'"), pos("idle_check_receipt()"), pos("'sync_exact_files'"), pos("'launch_once'")])
    if fn is None:
        return
    for name, text, stops in (("live yaml 20/15/90", live, False), ("creation-time 45/60", creation, False),
                              ("live yaml with one value changed", live.replace("IDLE_MIN=20", "IDLE_MIN=25"), True),
                              ("an empty answer", "", True)):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            ops = Path(td)
            calls = []

            def retry(label, args, timeout=30, data=None, _t=text):
                calls.append((label, args[-1]))
                return _t.encode()

            ns = {"retry": retry, "ssh": ["ssh", "okc-h200p"], "ops": ops, "SP": SP, "json": json}
            exec(compile(ast.unparse(fn), "session.py(idle_check_receipt)", "exec"), ns)
            try:
                ns["idle_check_receipt"]()
                raised = ""
            except RuntimeError as e:
                raised = str(e)
            saved = (ops / "vm_idle_check.sh").read_bytes() if (ops / "vm_idle_check.sh").exists() else None
            rec = json.loads((ops / "vm_idle_check.json").read_text()) if (ops / "vm_idle_check.json").exists() else {}
        ok = saved == text.encode() and calls and "/usr/local/sbin/okc-idle-check" in calls[0][1] \
            and (("STOP" in raised and rec.get("variant") is None) if stops else (not raised and rec.get("variant")))
        check(f"B3r3 stub ssh returns the {name}: " + ("STOP before the launch, receipt kept" if stops else
                                                        "receipt saved with its variant, the session goes on"), ok,
              (raised, rec.get("variant"), calls[:1]))


# ------------------------------------------------------------------------------------------------- P1, L1, L2
def p1_docker_root():
    """v18 (Sol's v17 B2): the preflight's disk-floor block, executed under stubs (stat: a device per path; df: the free bytes
    of that device). Every filesystem must hold the sum of the floors of the paths on it: /var/tmp 100 GiB, repo 5, /tmp 5,
    Docker's root 45. Also runs against v17's block (its 'v17: 100 GiB' ... 'docker data root' section) for the fail-first."""
    src = PREFLIGHT.read_text()
    if "# >>> disk floors" in src:
        a, b = "# >>> disk floors", "# <<< disk floors"
    else:   # v17's layout (for M0E_PREFLIGHT_PACKET=v17)
        a, b = "# v17: 100 GiB on /var/tmp", "# <<< docker data root"
    has = a in src and b in src
    check("P1a remote_preflight.sh has its disk-floor block", has)
    if not has:
        return
    block = src[src.index(a):src.index(b)]
    G = 1 << 30
    for name, devs, free, want in (
            ("all four on one filesystem (the VM's layout), 285 GB free -> passes", "AAAA", {"A": 285_000_000_000}, True),
            ("all four on one filesystem, 154 GiB free -> refused (the floors sum to 155)", "AAAA", {"A": 154 * G}, False),
            ("all four on one filesystem, 156 GiB free -> passes", "AAAA", {"A": 156 * G}, True),
            ("Sol's v17 B2 case: /var/tmp alone with 200 GiB, Docker + repo + /tmp on another with 6 GiB -> refused",
             "ABBB", {"A": 200 * G, "B": 6 * G}, False),
            ("the same with 56 GiB on the shared one (needs 55) -> passes", "ABBB", {"A": 200 * G, "B": 56 * G}, True),
            ("Docker alone with 44 GiB -> refused", "ABBC", {"A": 200 * G, "B": 20 * G, "C": 44 * G}, False),
            ("Docker alone with 46 GiB -> passes", "ABBC", {"A": 200 * G, "B": 20 * G, "C": 46 * G}, True),
            ("Docker on /var/tmp's filesystem with 144 GiB (needs 145) -> refused", "ABBA", {"A": 144 * G, "B": 20 * G}, False),
            ("Docker on /var/tmp's filesystem with 146 GiB -> passes", "ABBA", {"A": 146 * G, "B": 20 * G}, True),
            ("v17's separate Docker root with 9 GiB -> refused", "ABBC", {"A": 200 * G, "B": 20 * G, "C": 9 * G}, False),
            ("Docker's root unreadable (stat fails) -> refused", "ABBX", {"A": 200 * G, "B": 20 * G}, False)):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            bin_, cwd = Path(td) / "bin", Path(td) / "repo"
            bin_.mkdir(); cwd.mkdir()
            droot = Path(td).resolve() / "docker-alt"   # v19: a real directory (the block canonicalizes every path)
            droot.mkdir()
            paths = ["/var/tmp", str(cwd.resolve()), "/tmp", str(droot)]
            devmap = "\n".join(f"{q} {ord(d)}" for q, d in zip(paths, devs) if d != "X")
            freemap = "\n".join(f"{ord(d)} {v}" for d, v in free.items())
            (Path(td) / "dev").write_text(devmap + "\n")
            (Path(td) / "free").write_text(freemap + "\n")
            stub(bin_, "docker", f'[[ "$1 $2" == "info --format" ]] && echo {droot}; exit 0\n')
            stub(bin_, "sudo", '[[ "$1" == -n ]] && shift; exec "$@"\n')
            stub(bin_, "stat", f'p="${{@: -1}}"; d=$(awk -v p="$p" \'$1==p{{print $2}}\' {td}/dev); [[ -n "$d" ]] || exit 1; echo "$d"\n')
            stub(bin_, "df", f'p="${{@: -1}}"; d=$(awk -v p="$p" \'$1==p{{print $2}}\' {td}/dev); [[ -n "$d" ]] || exit 1; '
                             f'f=$(awk -v d="$d" \'$1==d{{print $2}}\' {td}/free); echo "Filesystem 1-blocks Used Available Capacity Mounted"; '
                             f'echo "/dev/x 1 1 $f 1% /x"\n')
            r = subprocess.run(["bash", "-c", "set -euo pipefail\nDOCKER=(docker)\n" + block + "\necho BLOCK_PASSED"], cwd=cwd,
                               env={"PATH": f"{bin_}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=30)
        check(f"P1b disk floors: {name}", ("BLOCK_PASSED" in r.stdout) == want, (r.returncode, r.stdout.strip()[-160:]))
    # v19 (Sol's v18 B2): the REAL stat and readlink, a REAL symlink from this filesystem to another one (/dev/shm); only df's
    # free bytes are synthetic, looked up by the device of the path df is given, followed as df follows it (stat -L).
    td0 = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()).resolve()
    shm = Path("/dev/shm")
    if not shm.is_dir() or os.stat(shm).st_dev == os.stat(td0).st_dev:
        check("P1c precondition: /dev/shm is a directory on another filesystem than TMPDIR", False, str(td0))
        return
    for name, target_free, other_free, exists, want in (
            ("Sol's v18 B2 case: Docker's root a symlink to another filesystem with 200 GiB; the link's own filesystem "
             "(/var/tmp, the repo) 6 GiB -> refused", 200 * G, 6 * G, True, False),
            ("the same layout, 200 GiB on every filesystem -> passes", 200 * G, 200 * G, True, True),
            ("the same layout, the symlink's target filesystem 40 GiB (Docker needs 45), 200 elsewhere -> refused",
             40 * G, 200 * G, True, False),
            ("Docker's root does not exist -> refused", 200 * G, 200 * G, False, False)):
        with tempfile.TemporaryDirectory(dir=str(td0)) as td:
            tdp = Path(td).resolve()
            bin_, cwd = tdp / "bin", tdp / "repo"
            bin_.mkdir(); cwd.mkdir()
            link = tdp / "docker-link"
            if exists:
                link.symlink_to(shm)
            (tdp / "free").write_text(f"{os.stat(shm).st_dev} {target_free}\n")
            stub(bin_, "docker", f'[[ "$1 $2" == "info --format" ]] && echo {link}; exit 0\n')
            stub(bin_, "sudo", '[[ "$1" == -n ]] && shift; exec "$@"\n')
            stub(bin_, "df", f'p="${{@: -1}}"; d=$(stat -L -c %d "$p" 2>/dev/null) || exit 1; '
                             f'f=$(awk -v d="$d" \'$1==d{{print $2}}\' {tdp}/free); f="${{f:-{other_free}}}"; '
                             f'echo "Filesystem 1-blocks Used Available Capacity Mounted"; echo "/dev/x 1 1 $f 1% /x"\n')
            r = subprocess.run(["bash", "-c", "set -euo pipefail\nDOCKER=(docker)\n" + block + "\necho BLOCK_PASSED"], cwd=cwd,
                               env={"PATH": f"{bin_}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=30)
        check(f"P1c disk floors, real devices: {name}", ("BLOCK_PASSED" in r.stdout) == want,
              (r.returncode, r.stdout.strip()[-200:]))


def l1_stop_fetcher():
    sh = (M0E / "box/run_m0e.sh").read_text()
    f = sh[sh.index("stop_fetcher() {"):sh.index("\n}\n", sh.index("stop_fetcher() {")) + 2]
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        (Path(td) / "fetch").mkdir()
        script = (f'set -euo pipefail\nRESULTS="{td}"\nsignal_bound() {{ :; }}\nsame_proc() {{ return 1; }}\nclip() {{ echo 0; }}\n'
                  f'{f}\nstop_fetcher\necho rc=$?\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    check("L1 run_m0e.sh stop_fetcher when stage 3 never started a fetcher: exit 0, nothing on stderr",
          "rc=0" in r.stdout and r.stderr == "", r.stderr.strip()[:160])


def l2_symlinks():
    sh = (M0E / "box/run_m0e.sh").read_text()
    line = next(ln for ln in sh.splitlines() if "297e54fd_symlinks.tsv" in ln and ln.startswith("while"))
    links = [ln.split("\t") for ln in (M0E / "manifest/297e54fd_symlinks.tsv").read_text().splitlines()]   # v17: six
    f, target = links[0]
    for name, prep in (("a wrong pre-existing symlink is corrected", lambda p: p.symlink_to("../wrong/skills")),
                       ("a regular file in its place is replaced", lambda p: p.write_text("x")),
                       ("a missing symlink is created", lambda p: None),
                       ("a correct symlink is kept", lambda p: p.symlink_to(target))):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            for g, _ in links:   # the copied tree has every parent directory
                (Path(td) / g).parent.mkdir(parents=True, exist_ok=True)
            p = Path(td) / f
            prep(p)
            r = subprocess.run(["bash", "-c", f'set -euo pipefail\nM0E="{REL}"\nTREE="{td}"\n{line}\n'], cwd=REPO,
                               capture_output=True, text=True, timeout=30)
            got = os.readlink(p) if p.is_symlink() else None
            all_ok = all((Path(td) / g).is_symlink() and os.readlink(Path(td) / g) == t for g, t in links)
        check(f"L2 run_m0e.sh tree symlinks: {name} (-> {target}); all {len(links)} correct after",
              r.returncode == 0 and got == target and all_ok and len(links) == 6, (r.returncode, got, all_ok, r.stderr[-120:]))


def main() -> int:
    b5()
    b3_receipt()
    p1_docker_root()
    l1_stop_fetcher()
    l2_symlinks()
    n = sum(RESULTS)
    print(f"M0E_OPERATOR_PATHS_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
