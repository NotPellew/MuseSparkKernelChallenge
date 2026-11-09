#!/usr/bin/env python3
"""CPU checks of the report-only job's operator side (the main job's v16 harness for B5, B3, P1, L1, L2, adapted; plus O1-O8).
No VM, no ssh, no Docker, no GPU, no network: the real code is executed with stubs, or compared with the main job's bytes.
  B5  session.py's cleanup inspection (AST-extracted, with the module's own exception handler) on report-only receipts and a
      stub docker daemon: the launcher's exit code is kept when every recorded container is gone; a container still there,
      a name outside this job's scheme or the main job's scratch -> operator exit 90.
  B3  session.py's receipt of the VM's live idle check (unchanged from the main job).   P1  remote_preflight.sh's data root.
  L1  ro_lib.sh ro_fetch_stop with no fetcher: nothing on stderr.   L2  ro_tree.sh: a wrong pre-existing symlink is fixed.
  O1  session.py = the main job's v16 session with ONLY the listed path / name substitutions and the inspection block.
  O2  stop_plan.py = v16's apart from BOX_HARD_END (functions AST-identical).   O3  byte-identical operator copies.
  O4  the session's result / ops / fuse names accept this job's and refuse the main job's.
  O5  tools/prepare_ops.py's checks on fixture packets (sync expansion, permissions, local paths, check_pins, refusals).
  O6  detached.sh executed: one launch per op dir; a hard end in the past never starts the launcher.
  O7  SYNC_FILES.txt: this packet and the pinned helpers only; no h200/results path.
  python3 -I -B serving/m0e_reportonly_20261109_v3/tests/test_operator_ro.py"""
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
SESSION = M0E / "box/operator/session.py"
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
    rel = "h200/results/m0e_ro_20261109T150000Z_Kq7Zp2"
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
    dec, comp = "m0e_ro_dec_1601499_1793952441", "m0e_ro_comp_1601499_1793953300"
    shaped = {"verified": True, "by": "launcher", "container": comp, "container_absent": True,
              "scratch": "/var/tmp/m0e_ro_weights_Kq7Zp2", "scratch_absent": True, "checked_utc": "2026-11-09T15:11:40Z"}
    env = ["utc=20261109T150000Z", "start_epoch=1793952441", f"container_decode={dec}", f"container_companion={comp}"]
    cases = [
        ("B5a both steps ran, the daemon says both containers are gone -> the launcher's exit code stays the session's (3)",
         shaped, env, [], "3", ("3", "")),
        ("B5b the companion never started (receipt: the decode container), gone -> exit code kept (0)",
         {**shaped, "container": dec}, env[:3], [], "0", ("0", "")),
        ("B5c refused after its results dir, no container ever made (receipt: empty name) -> exit code kept (2)",
         {**shaped, "container": ""}, env[:2], [], "2", ("2", "")),
        ("B5d the decode container still there (daemon) -> CLEANUP_NOT_VERIFIED, operator exit 90",
         shaped, env, [dec], "0", ("90", "CLEANUP_NOT_VERIFIED")),
        ("B5e a main-job container name in the receipt (m0e_<pid>_<epoch>) -> refused, 90 (boundary not widened)",
         {**shaped, "container": "m0e_2725_1794231117"}, env, [], "0", ("90", "")),
        ("B5f the main job's scratch in the receipt (/var/tmp/m0e_weights_*) -> refused, 90",
         {**shaped, "scratch": "/var/tmp/m0e_weights_RKuGb4"}, env, [], "0", ("90", "")),
        ("B5g batch_env names a stage 2b container of the main job -> refused, 90",
         shaped, env + ["container_decode=m0e2b_2725_1794230430"], [], "0", ("90", "")),
        ("B5h v3: the summary container recorded and gone -> exit code kept (0)",
         shaped, env + ["container_summary=m0e_ro_sum_1601499_1793953900"], [], "0", ("0", "")),
        ("B5i v3: the summary container recorded and still there (daemon) -> CLEANUP_NOT_VERIFIED, 90",
         shaped, env + ["container_summary=m0e_ro_sum_1601499_1793953900"], ["m0e_ro_sum_1601499_1793953900"], "0", ("90", "CLEANUP_NOT_VERIFIED")),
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
    src = (M0E / "box/operator/remote_preflight.sh").read_text()
    a, b = "# >>> docker data root", "# <<< docker data root"
    has = a in src and b in src
    check("P1a remote_preflight.sh has a Docker data-root check", has)
    if not has:
        return
    block = src[src.index(a):src.index(b)]
    for name, droot_dev, free, want in (("separate filesystem, 1 GiB free -> refused", "99", 1 << 30, False),
                                        ("separate filesystem, 9 GiB free -> passes", "99", 9 << 30, True),
                                        ("same filesystem as a checked path -> passes (already checked)", "1", 1 << 30, True)):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            bin_ = Path(td)
            stub(bin_, "docker", '[[ "$1 $2" == "info --format" ]] && echo /var/lib/docker-alt; exit 0\n')
            stub(bin_, "sudo", '[[ "$1" == -n ]] && shift; exec "$@"\n')
            stub(bin_, "stat", f'[[ "${{@: -1}}" == /var/lib/docker-alt ]] && echo {droot_dev} || echo 1\n')
            stub(bin_, "df", f'echo "Filesystem 1-blocks Used Available Capacity Mounted"; echo "/dev/x 1 1 {free} 1% /x"\n')
            r = subprocess.run(["bash", "-c", "set -euo pipefail\nDOCKER=(docker)\n" + block + "\necho BLOCK_PASSED"],
                               env={"PATH": f"{bin_}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=30)
        check(f"P1b Docker data root on a {name}", ("BLOCK_PASSED" in r.stdout) == want, (r.returncode, r.stdout.strip()[-120:]))


def l1_stop_fetcher():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        (Path(td) / "fetch").mkdir()
        script = (f'set -uo pipefail\nsource {REPO}/serving/m0_20261104_realprobe/box/rp_lib.sh\nsource {M0E}/box/ro_lib.sh\n'
                  f'RESULTS="{td}"\nro_fetch_stop $(( $(date +%s) + 30 ))\necho rc=$?\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
        stopped = (Path(td) / "fetch/stopped.txt").read_text().strip() if (Path(td) / "fetch/stopped.txt").exists() else None
    check("L1 ro_lib.sh ro_fetch_stop when no fetcher ever started: exit 0, nothing on stderr, recorded stopped",
          "rc=0" in r.stdout and r.stderr == "" and stopped == "stopped", (r.stderr.strip()[:160], stopped))


def l2_symlinks():
    sh = (M0E / "box/ro_tree.sh").read_text()
    line = next(ln for ln in sh.splitlines() if "a55ab7d5_symlinks.tsv" in ln and ln.startswith("while"))
    f, target = (M0E / "manifest/a55ab7d5_symlinks.tsv").read_text().rstrip("\n").split("\t")
    for name, prep in (("a wrong pre-existing symlink is corrected", lambda p: p.symlink_to("../wrong/skills")),
                       ("a regular file in its place is replaced", lambda p: p.write_text("x")),
                       ("a missing symlink is created", lambda p: None),
                       ("a correct symlink is kept", lambda p: p.symlink_to(target))):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            p = Path(td) / f
            p.parent.mkdir(parents=True)
            prep(p)
            r = subprocess.run(["bash", "-c", f'set -euo pipefail\nPK="{REL}"\nTREE="{td}"\n{line}\n'], cwd=REPO,
                               capture_output=True, text=True, timeout=30)
            got = os.readlink(p) if p.is_symlink() else None
        check(f"L2 ro_tree.sh symlinks: {name} (-> {target})", r.returncode == 0 and got == target, (r.returncode, got, r.stderr[-120:]))


# ------------------------------------------------------------------------------------------------- O1-O8
V16 = REPO / "serving/m0e_20261109_v16"
SESSION_SUBS = [  # (v16 text, this packet's text, count): the ONLY changes besides the inspection block (SESSION_DIFF.md)
    ("stamp=ops.name.removeprefix('m0e_ops_')", "stamp=ops.name.removeprefix('m0e_ro_ops_')", 1),
    ("fuse='m0e-stop-'+stamp.lower()", "fuse='m0e-ro-stop-'+stamp.lower()", 1),
    ("assert re.fullmatch(r'h200/results/m0e_[0-9TZ]+_[A-Za-z0-9]+',rel)", "assert re.fullmatch(r'h200/results/m0e_ro_[0-9TZ]+_[A-Za-z0-9]+',rel)", 1),
    ("assert val.startswith(remote+'/h200/results/m0e_')", "assert val.startswith(remote+'/h200/results/m0e_ro_')", 1),
    ("p.name.startswith('m0e_ops_')", "p.name.startswith('m0e_ro_ops_')", 2),
    ("serving/m0e_20261109_v16/box/idle_guard.py", "serving/m0e_reportonly_20261109_v3/box/idle_guard.py", 1),
    ('mktemp -d "$HOME/m0e_ops_XXXXXX"', 'mktemp -d "$HOME/m0e_ro_ops_XXXXXX"', 1),
    ("re.fullmatch('/home/okc/m0e_ops_[A-Za-z0-9]+',remoteop)", "re.fullmatch('/home/okc/m0e_ro_ops_[A-Za-z0-9]+',remoteop)", 1),
    ("bash serving/m0e_20261109_v16/box/detached.sh", "bash serving/m0e_reportonly_20261109_v3/box/detached.sh", 1),
    ("r'/(h200/results/m0e_[0-9TZ]+_[A-Za-z0-9]+)$'", "r'/(h200/results/m0e_ro_[0-9TZ]+_[A-Za-z0-9]+)$'", 1),
]


def o1_session():
    old = (V16 / "box/operator/session.py").read_text()
    new = SESSION.read_text()
    s = old
    for a, b, n in SESSION_SUBS:
        s = s.replace(a, b) if s.count(a) == n else s + "\nMISSING " + a
    oi = s.index("        # v4 (Sol B5): the launcher's recorded containers")
    ni = new.index("        # Report-only job: the launcher's recorded containers")
    tail_old = s[s.index("        out=retry('batch_cleanup_inspection'", oi):]
    tail_new = new[new.index("        out=retry('batch_cleanup_inspection'", ni):]
    check("O1 session.py = v16's session.py with ONLY the 10 listed substitutions (11 places) and the cleanup-inspection block "
          "(its two comment lines and its one `inspect=` line) replaced", s[:oi] == new[:ni] and tail_old == tail_new
          and new[ni:new.index("        out=retry('batch_cleanup_inspection'", ni)].count("\n") == 3,
          (s[:oi] == new[:ni], tail_old == tail_new))
    import difflib
    d = [ln for ln in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0) if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
    check("O1b the diff against v16 is 14 changed lines (14 removed, 14 added)", sum(ln.startswith("-") for ln in d) == 14 and sum(ln.startswith("+") for ln in d) == 14,
          len(d))


def o2_stop_plan():
    old, new = (V16 / "box/operator/stop_plan.py").read_text(), (M0E / "box/operator/stop_plan.py").read_text()
    fo = {n.name: ast.dump(n) for n in ast.parse(old).body if isinstance(n, ast.FunctionDef)}
    fn = {n.name: ast.dump(n) for n in ast.parse(new).body if isinstance(n, ast.FunctionDef)}
    check("O2a stop_plan.py: every function of v16's (retry_end, release_timeout, the idle-check helpers, stop_sequence, envelope) "
          "is AST-identical; the one new function is ceiling()", all(fn.get(k) == v for k, v in fo.items()) and set(fn) - set(fo) == {"ceiling"},
          sorted(set(fn) ^ set(fo)))
    co = {t.id: ast.unparse(n.value) for n in ast.parse(old).body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    cn = {t.id: ast.unparse(n.value) for n in ast.parse(new).body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    changed = sorted(k for k in set(co) | set(cn) if co.get(k) != cn.get(k))
    check("O2b stop_plan.py: the constants differ from v16's only in BOX_HARD_END (1170, was 1050 + STAGE2B_CAP), STAGE2B_CAP gone, "
          "and the two new ones CAP_S and LAST_LOCAL_AFTER_CONFIRM", changed == ["BOX_HARD_END", "CAP_S", "LAST_LOCAL_AFTER_CONFIRM", "STAGE2B_CAP"]
          and cn["BOX_HARD_END"] == "1170" and "STAGE2B_CAP" not in cn, changed)


def o3_bytes():
    import hashlib
    same = {n: (M0E / "box/operator" / n).read_bytes() == (V16 / "box/operator" / n).read_bytes() for n in ("remote_preflight.sh", "host_memory.sh")}
    check("O3a remote_preflight.sh and host_memory.sh are byte-identical to the main job's (run on the H200 twice)", all(same.values()), same)
    check("O3b box/idle_guard.py is v12's bytes (md5 456a9e61..., decision E's minimal guard), = the main job's copy",
          hashlib.md5((M0E / "box/idle_guard.py").read_bytes()).hexdigest() == "456a9e61163fdffe9c73966832bdbd92"
          and (M0E / "box/idle_guard.py").read_bytes() == (V16 / "box/idle_guard.py").read_bytes())
    t_old = (V16 / "box/operator/check_pins.template.sh").read_text()
    t_new = (M0E / "box/operator/check_pins.template.sh").read_text()
    body = lambda t: [ln for ln in t.splitlines() if not ln.startswith("#")]  # noqa: E731
    conv = [ln.replace("m0e_20261109_v16", "m0e_reportonly_20261109_v3").replace("PREREG_m0e.md", "PREREG.md").replace("PINS_m0e.md5", "PINS.md5")
            .replace("MD5SUMS_m0e", "MD5SUMS") for ln in body(t_old)]
    check("O3c check_pins.template.sh = v16's with only this packet's path and seal file names (code lines; comments rewritten)",
          conv == body(t_new), [x for x in zip(conv, body(t_new)) if x[0] != x[1]][:3])


def o4_names():
    src = SESSION.read_text()
    fr = re.search(r"assert re\.fullmatch\(r'([^']+)',rel\)", src).group(1)
    poll = re.search(r"r'\^RESULT '\+re\.escape\(remote\)\+r'/\(([^)]+)\)\$'", src).group(1)
    rop = re.search(r"re\.fullmatch\('(/home/okc/[^']+)',remoteop\)", src).group(1)
    ok_r, main_r = "h200/results/m0e_ro_20261109T150000Z_Ab12Cd", ["h200/results/m0e_20261109T130658Z", "h200/results/m0e_20261109T132029Z_Ei2Vjd"]
    check("O4a fetch_result and the poll accept this job's results dir and refuse the main job's",
          re.fullmatch(fr, ok_r) and re.fullmatch(poll, ok_r) and not any(re.fullmatch(fr, m) or re.fullmatch(poll, m) for m in main_r), (fr, poll))
    check("O4b the remote ops dir: m0e_ro_ops_* accepted, the main job's m0e_ops_* refused; the fuse unit is m0e-ro-stop-<stamp>",
          re.fullmatch(rop, "/home/okc/m0e_ro_ops_Ab12Cd") and not re.fullmatch(rop, "/home/okc/m0e_ops_Ab12Cd")
          and "fuse='m0e-ro-stop-'+stamp.lower()" in src and "stamp=ops.name.removeprefix('m0e_ro_ops_')" in src, rop)


def o5_prepare():
    spec3 = importlib.util.spec_from_file_location("prepare_ops", M0E / "tools/prepare_ops.py")
    po = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(po)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        repo = Path(td) / "repo"
        pk = repo / "serving/m0e_reportonly_20261109_v3"
        (pk / "box").mkdir(parents=True)
        (pk / "box/a.sh").write_text("a\n")
        (pk / "PREREG.md").write_text("p\n")
        (pk / "DECISIONS.log").write_text("T3 appends here\n")
        (pk / "REPORT.md").write_text("r\n")
        (pk / "MD5SUMS").write_text("x  box/a.sh\nx  PREREG.md\n")
        (pk / "PINS.md5").write_text("x\n")
        (repo / "serving/other").mkdir(parents=True)
        (repo / "serving/other/f.py").write_text("f\n")
        (repo / "serving/m0e_20261109_v16").mkdir(parents=True)
        (repo / "serving/m0e_20261109_v16/run_m0e.sh").write_text("main\n")
        files, probs = po.expand_sync(repo, pk, ["# c", "serving/m0e_reportonly_20261109_v3/", "serving/other/"])
        check("O5a the packet entry expands to its MD5SUMS files + PINS.md5 + MD5SUMS only: DECISIONS.log and REPORT.md never sync",
              files == ["serving/m0e_reportonly_20261109_v3/MD5SUMS", "serving/m0e_reportonly_20261109_v3/PINS.md5", "serving/m0e_reportonly_20261109_v3/PREREG.md",
                        "serving/m0e_reportonly_20261109_v3/box/a.sh", "serving/other/f.py"] and not probs, (files, probs))
        _, probs = po.expand_sync(repo, pk, ["h200/results/m0e_20261109T130658Z/", "serving/m0e_20261109_v16/"])
        check("O5b an h200/results entry and a main-job packet in the sync list are refused", any("h200/results" in p for p in probs)
              and any("main-job packet" in p for p in probs), probs)
        (pk / "MD5SUMS").write_text("x  box/a.sh\nx  DECISIONS.log\n")
        _, probs = po.expand_sync(repo, pk, ["serving/m0e_reportonly_20261109_v3/"])
        check("O5c a sealed DECISIONS.log is refused (the offline add-on's refused start)", any("decisions log" in p for p in probs), probs)
        (pk / "box/a.sh").chmod(0o640)
        (repo / "serving/other").chmod(0o750)
        bf, bd, nd = po.permission_problems(repo, ["serving/m0e_reportonly_20261109_v3/box/a.sh", "serving/other/f.py"])
        (repo / "serving/other").chmod(0o755)
        check("O5d permissions: a file without o+r and a parent directory without o+rx are listed (never chmodded)",
              bf == ["serving/m0e_reportonly_20261109_v3/box/a.sh"] and bd == ["serving/other"] and nd == 4
              and (pk / "box/a.sh").stat().st_mode & 0o777 == 0o640, (bf, bd, nd))
        ops, dest = Path(td) / "ops", Path(td) / "dest"
        ops.mkdir()
        dest.mkdir()
        lp = po.local_path_problems(repo, Path(td), ops, dest)
        check("O5e local paths: a repo without HOLD_START, .last_start_attempt and vmctl.sh is refused, each named",
              any("HOLD_START" in p for p in lp) and any(".last_start_attempt" in p for p in lp) and any("vmctl.sh" in p for p in lp), lp)
        (repo / "h200/results").mkdir(parents=True)
        (repo / "h200/HOLD_START").write_text("")
        (repo / "h200/results/.last_start_attempt").write_text("")
        (repo / "h200/vmctl.sh").write_text("")
        lp = po.local_path_problems(repo, Path(td), ops, dest)
        check("O5f local paths: with them present, only the machine's own items can remain (the nebius CLI, the /tmp lock parent)",
              all(("nebius" in p) or ("/tmp" in p) for p in lp), lp)
        (repo / "h200/HOLD_START").unlink()
        (repo / "h200/HOLD_START").symlink_to("results/.last_start_attempt")
        lp = po.local_path_problems(repo, Path(td), ops, dest)
        check("O5g a HOLD_START symlink is refused (a regular file is required)", any("HOLD_START is not a regular file" in p for p in lp), lp)
    seal = {"PREREG.md": "a" * 32, "PINS.md5": "b" * 32, "MD5SUMS": "c" * 32}
    t = po.check_pins_text(M0E, seal)
    tmpl = (M0E / "box/operator/check_pins.template.sh").read_text()
    check("O5h check_pins.sh = the template with exactly its three placeholders replaced",
          "__" not in t.replace("__PREREG", "").split("set -euo")[1] and t == tmpl.replace("__PREREG_MD5__", "a" * 32).replace("__PINS_MD5__", "b" * 32)
          .replace("__MD5SUMS_MD5__", "c" * 32))
    rows = po.session_paths(SESSION)
    check("O5i every local path session.py names is in the audit list with its line", {r["path"] for r in rows} == {
        "h200/HOLD_START", "h200/results/.last_start_attempt", "h200/vmctl.sh", "/home/yannic/.nebius/bin/nebius", *po.LOCKS}, rows)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        (Path(td) / "m0e_ro_ops_20261109T150000Z").mkdir()
        r = subprocess.run([sys.executable, "-I", "-B", str(M0E / "tools/prepare_ops.py"), "--stamp", "20261109T150000Z", "--results-root", td],
                           capture_output=True, text=True, timeout=60)
        r2 = subprocess.run([sys.executable, "-I", "-B", str(M0E / "tools/prepare_ops.py"), "--stamp", "2026-11-09", "--results-root", td],
                            capture_output=True, text=True, timeout=60)
        left = sorted(p.name for p in Path(td).iterdir())
    check("O5j prepare_ops refuses an existing ops dir and a malformed stamp, and creates nothing then",
          r.returncode != 0 and "exists" in r.stderr and r2.returncode != 0 and left == ["m0e_ro_ops_20261109T150000Z"], (r.stderr[-160:], r2.stderr[-120:], left))
    check("O5k the main job's name scheme is refused for a prepared dir", bool(po.MAIN_RE.search("m0e_ops_20261109T130658Z"))
          and bool(po.MAIN_RE.search("m0e_20261109T130658Z")) and not po.MAIN_RE.search("m0e_ro_ops_20261109T150000Z")
          and not po.MAIN_RE.search("m0e_ro_20261109T150000Z"))


def o6_detached():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        r1 = subprocess.run(["bash", str(M0E / "box/detached.sh"), td, "--fix-perms", "--hard-end-epoch", "1000"], capture_output=True, text=True, timeout=30)
        rc_file = (Path(td) / "launcher.exitcode").read_text().strip()
        r2 = subprocess.run(["bash", str(M0E / "box/detached.sh"), td, "--fix-perms", "--hard-end-epoch", "1000"], capture_output=True, text=True, timeout=30)
    check("O6 detached.sh (executed): a hard end in the past never starts the launcher (exit 124, launcher.exitcode 124); a second "
          "launch in the same op dir is refused (exit 91)", r1.returncode == 124 and rc_file == "124" and r2.returncode == 91, (r1.returncode, rc_file, r2.returncode))


def o7_sync():
    lines = [ln.strip() for ln in (M0E / "box/operator/SYNC_FILES.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    check("O7 SYNC_FILES.txt: this packet, the pinned realprobe helpers and manifest, the sglang tree; no h200/results path, no "
          "main-job packet, every entry present", lines == ["serving/m0e_reportonly_20261109_v3/", "serving/m0_20261104_realprobe/box/realprobe.py",
                                                            "serving/m0_20261104_realprobe/box/rp_lib.sh", "serving/m0_20261104_realprobe/box/hfrange.py",
                                                            "serving/m0_20261104_realprobe/manifest/", "serving/sglang/python/sglang/"]
          and all((REPO / ln).exists() for ln in lines), lines)


def main() -> int:
    b5()
    b3_receipt()
    p1_docker_root()
    l1_stop_fetcher()
    l2_symlinks()
    o1_session()
    o2_stop_plan()
    o3_bytes()
    o4_names()
    o5_prepare()
    o6_detached()
    o7_sync()
    n = sum(RESULTS)
    print(f"RO_OPERATOR_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
