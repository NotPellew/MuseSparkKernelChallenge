#!/usr/bin/env python3
"""Seal the M0e companion packet (stdlib only), from the repo root, ONLY after every suite has run on the final bytes:

  python3 -I -B serving/m0e_companion_20261109_v3/tools/seal_companion.py            # refuse or seal
  python3 -I -B serving/m0e_companion_20261109_v3/tools/seal_companion.py --check    # re-verify a sealed packet, write nothing

Yannic's decision G (2026-11-09): the companion GPU test runs as its own job, rebuilt ON TOP OF the v16 main-job harness
(Sol rated v16 CLEAN), with only v16's stage step replaced. This tool proves that, file by file. Every file here is exactly
one of:
  V16       v16's bytes, the packet path m0e_20261109_v16 read as m0e_companion_20261109_v3 (nothing else differs);
  COMPANION the companion PR's bytes (serving/m0e_reshape_20261109_v4_companion/, its MD5SUMS) or a55ab7d5's
            test/pytest.ini (git show a55ab7d5:test/pytest.ini);
  CHANGED   a v16 file with listed changes, each proven below and its diff against v16 written to tests/out/diffs/;
  NEW       a listed new file;
and REMOVED lists v16's files that this packet does not carry (none is referenced by a kept file). Proofs for CHANGED:
  box/run_m0e.sh   v16's text in every segment outside the stage step: the option parsing, the start / watchdog block,
                   sections 0-2 (pins, GPU, preflight, results, the exact-a55ab7d5 tree build and the patch), the
                   container names, stop_fetcher, cleanup, on_signal / on_exit, the GPU lock, final_cleanup and the exit
                   tail; the rest is the listed replacement (header, caps, HARD_END formula, one batch_env key, the
                   companion files' copy, section 4, the first lines of final_verdicts) and the one deleted line TINYT;
  box/flow.sh      flow_main is comp_run, final_cleanup, final_verdicts;
  box/operator/stop_plan.py  AST-identical to v16's apart from its docstring and the two assignments STAGE2B_CAP /
                   BOX_HARD_END -> COMP_CAP / BOX_HARD_END; COMP_CAP equals run_m0e.sh's, BOX_HARD_END = 90 + COMP_CAP;
  box/operator/SESSION_DIFF.md  v16's text with one inserted section (17);
  tests/test_idle_guard.py  v16's text with its one stage marker string replaced;
  tests/test_stop_plan.py, tests/dryrun_flow.py, PREREG_m0e.md: rewritten (diffs written).
Companion v3 (T3 decisions A and B, after Sol's re-check of companion v2): box/operator/session.py is in CHANGED. It must
be v16's text with differences ONLY inside three regions: the command runner (each command in its own systemd scope:
cg_root / cg_state / cg_procs / end_scope / run_scoped, cmd() through run_scoped(), no PID signalled), the cleanup (v16's
steps split into cleanup_recover / cleanup_hold / cleanup_stop, AST-identical to v16's cleanup() body, under a cleanup() that
defers interrupts and runs cleanup_stop() in finally), and the fuse statement (v16's prefix plus the scoped fuse_call, stop
180 s, status 60 s). Every file outside V3_CHANGED / V3_NEW is companion v2's bytes (its path read as ours; the real-pytest
recordings byte for byte), and companions v1 and v2 still match their seals. A reviewer's REVIEW_*.md is outside the seal.
Diffs against v16 go to tests/out/diffs/, against companion v2 to tests/out/diffs_vs_companion_v2/.
Also: patch.diff is 8c74d628 and v16's bytes; PREREG records decision G and the GO verbatim; the v16, report-only v1-v3 and
companion packets still match their own seals; no __pycache__ / .pyc here. Then writes PINS_m0e.md5 (pin_list(): every input
the launcher reads) and MD5SUMS_m0e (every file except REPORT.md, MD5SUMS_m0e and tests/out/), verifies both, and prints the
three seal md5s.
"""
import ast
import difflib
import hashlib
import os
import subprocess
import sys
from pathlib import Path

PKT = Path(__file__).resolve().parents[1]
REPO = PKT.parents[1]
REL = PKT.relative_to(REPO).as_posix()
V16 = REPO / "serving/m0e_20261109_v16"
COMP = REPO / "serving/m0e_reshape_20261109_v4_companion"
V2 = REPO / "serving/m0e_companion_20261109_v2"
V2_PATH = "m0e_companion_20261109_v2"
V2_SEALS = {"PREREG_m0e.md": "39185c55ff026e66d3693a87a33c6df0", "PINS_m0e.md5": "69dd6b06d306fe96ee3e2105d69d29ce",
            "MD5SUMS_m0e": "03a978f2a19f1d7f9fa156b696e808bc"}
# Companion v3 (T3 decisions A and B, after Sol's re-check of companion v2): the files v3 changes against companion v2.
# Every other file must be companion v2's bytes (its packet path read as ours; the real-pytest recordings byte for byte).
V3_CHANGED = ["box/operator/session.py", "box/operator/SESSION_DIFF.md", "tools/desk_companion.py", "tools/seal_companion.py",
              "tests/test_desk_companion.py", "tests/test_operator_procs.py", "tests/test_stop_plan.py", "tests/test_seal_rules.py",
              "tests/run_suites.sh", "tests/test_idle_guard.py", "PREREG_m0e.md"]
V3_NEW = []
# session.py = v16 + changes only inside three regions: the command runner (decision B), the cleanup split under its
# deferring wrapper (Sol's v2 finding 3), the fuse statement (B); each from an anchor line to an end anchor
SESSION_REGIONS = [("# Companion v3 (T3 decision B; Sol's re-check of companion v2, findings 2 and 3)", "def must(label,args,timeout=30,data=None):"),
                   ("def cleanup_recover():", "def interrupt(sig,frame):"),
                   ("    # Companion v3 (T3 decision B; Sol's re-check of companion v2): each fuse call", "    # This is the unchanged recovery fuse shape")]
SESSION_V16_REGIONS = [("def cmd(label,args,timeout=30,data=None):", "def must(label,args,timeout=30,data=None):"),
                       ("def cleanup():", "def interrupt(sig,frame):"),
                       ("    emergency.write_text(", "    # This is the unchanged recovery fuse shape")]
SESSION_NEW_FUNCS = ["cg_root", "cg_state", "cg_procs", "end_scope", "run_scoped", "cleanup_recover", "cleanup_hold", "cleanup_stop", "deferred"]
RUNNER_FUNCS = ["cg_root", "cg_state", "cg_procs", "end_scope", "run_scoped", "cmd"]
V2_ROUND = ("Issues 2-3 are inherited from v16. Fix them HERE only; never edit v16 (it already ran). Note in REPORT that any "
            "future main job must take the same fix.")
V2_GO = "The GO carries over (standing rule)."
V3_A = "The desk verdict comes ONLY from the JUnit XML, parsed strictly"
V3_B = "Run each operator command in its own systemd transient unit or scope"
V3_GO = "The GO carries over."
NEW_PATH, V16_PATH = "m0e_companion_20261109_v3", "m0e_20261109_v16"
PATCH_MD5 = "8c74d628c594bf6cc44854312005b360"
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
SEALS = {  # packets that must still match their own seals (md5 of each seal file)
    V16: {"PREREG_m0e.md": "d7eb8e2320302a198e324ac53503b805", "PINS_m0e.md5": "21a7e352b67796e80e12f47b5fbc2aad",
          "MD5SUMS_m0e": "d5d155e1bfc41c862d1add51d4cc367e"},
    REPO / "serving/m0e_reportonly_20261109": {"MD5SUMS": None},
    REPO / "serving/m0e_reportonly_20261109_v2": {"MD5SUMS": None},
    REPO / "serving/m0e_reportonly_20261109_v3": {"PREREG.md": "46a963f1b03da07eaebad0c97658be9b",
                                                   "PINS.md5": "1cd071e2fa8c3c06d71dbe4702449df3",
                                                   "MD5SUMS": "6db2223039751f75962356dc7fc803bf"},
    COMP: {"MD5SUMS": None},
    REPO / "serving/m0e_companion_20261109": {"PREREG_m0e.md": "900fd9b4be72754a7abc366c6f8fd1a2",
                                              "PINS_m0e.md5": "80a7b3bda753d91a934d1b0818dc61be",
                                              "MD5SUMS_m0e": "22baf651a376ff78ea266bbca2fdfec0"},
    REPO / "serving/m0e_companion_20261109_v2": {"PREREG_m0e.md": "39185c55ff026e66d3693a87a33c6df0",
                                                 "PINS_m0e.md5": "69dd6b06d306fe96ee3e2105d69d29ce",
                                                 "MD5SUMS_m0e": "03a978f2a19f1d7f9fa156b696e808bc"},
}
V16_FILES = [
    "box/detached.sh", "box/idle_guard.py", "box/operator/SYNC_FILES.txt", "box/operator/check_pins.template.sh",
    "box/operator/host_memory.sh", "box/operator/paths.template.json", "box/operator/remote_preflight.sh",
    "manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv", "manifest/base_a55ab7d5.md5",
    "manifest/base_a55ab7d5/python/sglang/srt/environ.py", "manifest/base_a55ab7d5/python/sglang/srt/layers/muse_spark_fp4_moe.py",
    "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py", "manifest/tree_m0e.md5",
    "patch.diff", "tests/make_tree.sh", "tests/test_operator_paths.py"]
CHANGED = ["box/run_m0e.sh", "box/flow.sh", "box/operator/stop_plan.py", "box/operator/SESSION_DIFF.md", "box/operator/session.py",
           "tests/test_idle_guard.py", "tests/test_stop_plan.py", "tests/dryrun_flow.py", "PREREG_m0e.md"]
NEW = ["manifest/companion_tests.md5", "manifest/companion_gpu_cases.txt", "manifest/companion_cpu_cases.txt",
       "tools/desk_companion.py", "tools/seal_companion.py", "tests/test_desk_companion.py", "tests/dryrun_launcher.py",
       "tests/record_real_pytest.sh", "tests/run_suites.sh", "tests/check_prep_permissions.py", "tests/test_seal_rules.py",
       "tests/test_operator_procs.py",
       "tests/fixtures/real_pytest/env.txt"] + [f"tests/fixtures/real_pytest/{r}/{f}" for r in ("gpu", "cpu", "probe")
                                                 for f in ("exitcode", f"{r}.log", f"{r}.raw", f"{r}_companion.xml")]
GENERATED = ["PINS_m0e.md5"]   # written by this tool (in MD5SUMS_m0e)
UNSEALED = ["REPORT.md", "MD5SUMS_m0e"]   # and everything under tests/out/, and reviewers' REVIEW_*.md (v2)
COMPANION_FILES = [ln.split("  ", 1)[1] for ln in (PKT / "manifest/companion_tests.md5").read_text().splitlines()]
DECISION_G = ("(G1) Stop fixing the report-only packet. Sol's re-check of v3 says FIX FIRST again "
              "(serving/m0e_reportonly_20261109_v3/REVIEW_sol.md: post-sweep host children survive COMPLETE, contradictory "
              "evidence still COMPLETE, operator/fuse timeouts without hard kill). Rebuild the job ON TOP OF the v16 main-job "
              "harness, which Sol rated CLEAN.")
DECISION_G2 = "(G2) Drop the decode rows. Only the companion GPU test runs."
GO_TEXT = ("Yannic's report-only GO (cap 30 GPU-min, spot < $3/GPU-h, numerics-only exemption, its own start once sealed and "
           "Sol's re-check finds nothing to fix) applies to this rebuilt job.")
RUN_SEGMENTS = [  # (start anchor, end anchor exclusive) of run_m0e.sh segments that must be v16's text (path read as ours)
    ('while (($#)); do\n', 'HARD_END=$(( START + '),
    ('(( HARD_END_ARG > 0 && HARD_END_ARG < HARD_END )) && HARD_END=$HARD_END_ARG\n', 'echo "[m0e] repo=$REPO image=$IMAGE '),
    ('# ------------------------------------------------------------------------------------------ 0. pins, GPU\n',
     'cp "$M0E/manifest/tree_m0e.md5" "$RESULTS/tree_m0e.md5"\n'),
    ('C2B="m0e2b_$$_$(date +%s)"', '  echo "scratch=$SCRATCH"; echo "tree=$TREE";'),
    ('  echo "scratch=$SCRATCH"; echo "tree=$TREE";', '  echo "stage2b_cap_s=|  echo "comp_cap_s='),
    ('echo "container_2b=$C2B"; echo "watchdog_pid=$WD_PID"', '\n# -----'),
    ('final_cleanup() {\n', 'final_verdicts() {'),
    ('  echo "[m0e] results=$RESULTS job_exit=$vrc', None),
]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    print(f"SEAL REFUSED: {msg}", file=sys.stderr)
    sys.exit(1)


def ok(msg: str):
    print(f"ok   {msg}")


def v16_text(rel: str) -> str:
    return (V16 / rel).read_text().replace(V16_PATH, NEW_PATH)


def v2_text(rel: str) -> str:
    return (V2 / rel).read_text().replace(V2_PATH, NEW_PATH)


def region_lines(lines: list, a: str, b: str) -> range:
    i = next((k for k, ln in enumerate(lines) if ln.startswith(a)), None)
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith(b)), None) if i is not None else None
    if i is None or j is None:
        refuse(f"session.py: region anchor not found ({a[:50]!r} / {b[:40]!r})")
    return range(i, j)


def prove_session(diffs: dict):
    """session.py is v16's text with changes ONLY inside three regions (the command runner, the cleanup, the fuse
    statement): every difflib difference lies inside a v3 region and its matching v16 region. Then: the new top-level
    functions are exactly SESSION_NEW_FUNCS; cmd() keeps its signature and runs through run_scoped(); the three cleanup
    parts are v16's cleanup() body statement for statement (AST); the runner signals no PID; the rendered fuse script is
    v16's prefix plus the scoped fuse_call with the stop plan's 180 / 60 s."""
    new, old = (PKT / "box/operator/session.py").read_text(), v16_text("box/operator/session.py")
    nl, ol = new.splitlines(), old.splitlines()
    nreg = [region_lines(nl, a, b) for a, b in SESSION_REGIONS]
    oreg = [region_lines(ol, a, b) for a, b in SESSION_V16_REGIONS]
    sm = difflib.SequenceMatcher(None, ol, nl, autojunk=False)
    hunks = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        where = [k for k, (o, n) in enumerate(zip(oreg, nreg)) if i1 >= o.start and i2 <= o.stop and j1 >= n.start and j2 <= n.stop]
        if not where:
            refuse(f"session.py differs from v16 outside the v3 regions: v16 lines {i1 + 1}-{i2}, v3 lines {j1 + 1}-{j2} ({tag})")
        hunks.append((tag, i1 + 1, i2, j1 + 1, j2, ("runner", "cleanup", "fuse")[where[0]]))
    t_new, t_old = ast.parse(new), ast.parse(old)
    fn_new = [n.name for n in t_new.body if isinstance(n, ast.FunctionDef)]
    fn_old = [n.name for n in t_old.body if isinstance(n, ast.FunctionDef)]
    if [f for f in fn_new if f not in fn_old] != SESSION_NEW_FUNCS or [f for f in fn_old if f not in fn_new]:
        refuse(f"session.py: new / removed top-level functions are not exactly {SESSION_NEW_FUNCS}")
    fnn = {n.name: n for n in t_new.body if isinstance(n, ast.FunctionDef)}
    fno = {n.name: n for n in t_old.body if isinstance(n, ast.FunctionDef)}
    if ast.dump(fnn["cmd"].args) != ast.dump(fno["cmd"].args) or "run_scoped(label,args,data,timeout)" not in ast.get_source_segment(new, fnn["cmd"]):
        refuse("session.py: cmd() changed its signature or does not run its command through run_scoped()")
    parts = fnn["cleanup_recover"].body + fnn["cleanup_hold"].body + fnn["cleanup_stop"].body[1:]
    if not (isinstance(fnn["cleanup_stop"].body[0], ast.Global) and fnn["cleanup_stop"].body[0].names == ["armed"]) or \
            ast.dump(ast.Module(body=parts, type_ignores=[])) != ast.dump(ast.Module(body=fno["cleanup"].body, type_ignores=[])):
        refuse("session.py: cleanup_recover + cleanup_hold + cleanup_stop are not v16's cleanup() body, statement for statement")
    seg = ast.get_source_segment(new, fnn["cleanup"])
    if not (seg.index("signal.signal(signal.SIGTERM,deferred)") < seg.index("cleanup_recover()") < seg.index("cleanup_hold()")
            < seg.index("cleanup_stop()") and "finally:cleanup_stop()" in seg.replace(" ", "")):
        refuse("session.py: cleanup() does not defer interrupts first and run cleanup_stop() in finally")
    for f in RUNNER_FUNCS:
        for c in ast.walk(fnn[f]):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and \
                    (ast.unparse(c.func.value), c.func.attr) in (("os", "kill"), ("os", "killpg"), ("os", "pidfd_send_signal"), ("signal", "pthread_kill")):
                refuse(f"session.py: {f} signals a process by PID ({ast.unparse(c.func.value)}.{c.func.attr})")

    def render(src):
        class SP:
            FUSE_STOP_TIMEOUT, FUSE_STATUS_TIMEOUT = 180, 60
        node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "write_text"
                    and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == "emergency")
        out = {}

        class Em:
            def write_text(self, t):
                out["t"] = t
        exec(compile(ast.Module(body=[node], type_ignores=[]), "emergency", "exec"),   # noqa: S102 - our own file
             {"emergency": Em(), "root": Path("/R"), "ops": Path("/O"), "shlex": __import__("shlex"), "SP": SP, "stamp": "20261109T000000Z"})
        return out["t"].splitlines()
    rn, ro = render(new), render(old)
    body = "\n".join(rn)
    if rn[:6] != ro[:6] or ro[6:] != ["timeout 180 bash h200/vmctl.sh stop", "timeout 60 bash h200/vmctl.sh status", "date -u"] \
            or rn[-3:] != ["fuse_call 180 stop bash h200/vmctl.sh stop", "fuse_call 60 status bash h200/vmctl.sh status", "date -u"] \
            or "systemd-run --user --scope --quiet --collect --slice=app.slice --unit=\"$unit\" --property=RuntimeMaxSec=$((bound - 5)) " \
               "--property=TimeoutStopSec=2 -- \"$@\"" not in body or "kill -KILL --" in body or "kill -TERM --" in body:
        refuse("session.py: the rendered fuse script is not v16's prefix + the scoped fuse_call (RuntimeMaxSec bound-5, "
               "TimeoutStopSec 2) for stop 180 s and status 60 s")
    ok(f"box/operator/session.py: v16's text with {len(hunks)} difflib hunks, all inside the three v3 regions (the runner: new "
       "cg_root / cg_state / cg_procs / end_scope / run_scoped and cmd() through run_scoped(), no PID signalled; the cleanup: "
       "v16's steps split into cleanup_recover / _hold / _stop, AST-identical, under a deferring cleanup() with the stop in "
       "finally; the fuse: v16's prefix + the scoped fuse_call, stop 180 s, status 60 s)")
    for h in hunks:
        print(f"     hunk {h[0]} ({h[5]}): v16 lines {h[1]}-{h[2]} -> v3 lines {h[3]}-{h[4]}")
    diffs["box/operator/session.py"] = (old, new)
    return hunks


def prove_v2(diffs_v2: dict):
    """Companion v3 keeps every companion-v2 file outside V3_CHANGED / V3_NEW: v2's bytes, its path read as ours."""
    for f, want in V2_SEALS.items():
        if md5(V2 / f) != want:
            refuse(f"companion v2's {f} changed")
    def files_of(pkt):
        fs = sorted(p.relative_to(pkt).as_posix() for p in pkt.rglob("*") if p.is_file())
        return [f for f in fs if not f.startswith("tests/out/") and f not in UNSEALED + GENERATED and not f.startswith("REVIEW")]
    files, v2_files = files_of(PKT), files_of(V2)
    if sorted(set(files) - set(V3_NEW)) != v2_files:
        refuse(f"file set differs from companion v2's beyond {V3_NEW}: {sorted(set(files) ^ set(v2_files))[:6]}")
    same = 0
    for f in files:
        if f in V3_CHANGED or f in V3_NEW:
            continue
        if f.startswith("tests/fixtures/"):
            if (PKT / f).read_bytes() != (V2 / f).read_bytes():
                refuse(f"{f} is not companion v2's recording, byte for byte")
        elif (PKT / f).read_text() != v2_text(f):
            refuse(f"{f} is not companion v2's bytes (path read as ours)")
        same += 1
    for f in V3_CHANGED:
        diffs_v2[f] = (v2_text(f), (PKT / f).read_text())
    ok(f"V2: {same} files are companion v2's bytes (path read as ours; the recordings byte for byte); {len(V3_CHANGED)} changed "
       f"and {len(V3_NEW)} new in v3; companion v2's seals (39185c55 / 69dd6b06 / 03a978f2) intact")


def pin_list() -> list:
    """Every input the launcher reads, repo-relative (the launcher checks them all with md5sum -c before anything else)."""
    own = ["PREREG_m0e.md", "patch.diff", "box/run_m0e.sh", "box/flow.sh", "box/detached.sh", "box/idle_guard.py",
           "box/operator/session.py", "box/operator/stop_plan.py", "manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv",
           "manifest/base_a55ab7d5.md5", "manifest/base_a55ab7d5/python/sglang/srt/environ.py",
           "manifest/base_a55ab7d5/python/sglang/srt/layers/muse_spark_fp4_moe.py",
           "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py", "manifest/tree_m0e.md5",
           "manifest/companion_tests.md5"] + [f"companion/{f}" for f in COMPANION_FILES]
    return [f"{REL}/{f}" for f in own] + ["serving/m0_20261104_realprobe/box/rp_lib.sh",
                                         "serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5"]


def segment(text: str, a: str, b) -> str:
    alts = a.split("|")
    i = next((text.index(x) for x in alts if x in text), None)
    if i is None:
        refuse(f"run_m0e.sh segment anchor not found: {a[:60]!r}")
    if b is None:
        return text[i:]
    j = min((text.index(x, i + 1) for x in b.split("|") if x in text[i + 1:]), default=None)
    if j is None:
        refuse(f"run_m0e.sh segment end not found: {b[:60]!r}")
    return text[i:j]


def prove_run(diffs: dict):
    new, old = (PKT / "box/run_m0e.sh").read_text(), v16_text("box/run_m0e.sh")
    for a, b in RUN_SEGMENTS:
        if segment(new, a, b) != segment(old, a, b):
            refuse(f"run_m0e.sh: the segment starting {a[:50]!r} is not v16's text")
    # the start of the file up to the caps: v16's set/REPO/M0E/RPB/IMAGE/flags lines minus the one TINYT line
    pre_new = new[new.index("set -euo pipefail\n"):new.index("# Companion step caps (s).")]
    pre_old = old[old.index("set -euo pipefail\n"):old.index("# Stage 2b step caps (s).")]
    if pre_new != pre_old.replace('TINYT="serving/tools/tiny_muse"\n', "", 1) or 'TINYT="serving/tools/tiny_muse"\n' not in pre_old:
        refuse("run_m0e.sh: the variables before the caps are not v16's minus TINYT")
    w_s = old[old.index("watchdog $$ "):old.index('echo "[m0e] repo=$REPO image=$IMAGE ')]
    if w_s not in new:
        refuse("run_m0e.sh: the watchdog / stop_watchdog / EXIT-trap block is not v16's")
    ok(f"box/run_m0e.sh: {len(RUN_SEGMENTS) + 2} segments outside the stage step are v16's text (option parsing, watchdog, "
       "sections 0-2 with the tree build, container names, stop_fetcher, cleanup, traps, GPU lock, final_cleanup, exit tail)")
    for must in ("HARD_END=$(( START + COMP_CAP ))", "H3=$(( T3S + COMP_CAP ))", "(( H3 < HARD_END )) && HARD_END=$H3",
                 "STAGE_END=$(( HARD_END - 120 ))", 'echo "comp_cap_s=$COMP_CAP"; echo "container_2b=$C2B";',
                 'timeout --signal=KILL $(( cap + 25 )) "${EXEC[@]}" timeout --signal=TERM --kill-after=15s "${cap}s"',
                 CUDA_SHA256, "sgl_muse_wgs_moe_*", 'done < "$M0E/manifest/companion_tests.md5"'):
        if must not in new:
            refuse(f"run_m0e.sh lacks {must[:60]!r}")
    for gone in ("s2b_", "s3_run", "STAGE2B", "hfrange.py", "m0e_probe.py", "m0e_score.py", "verdicts.py", "stage2b_", "-lms 500"):
        if gone in new:
            refuse(f"run_m0e.sh still names {gone!r}")
    ok("box/run_m0e.sh: the replacement has v16's deadline structure (COMP_CAP for STAGE2B_CAP + 960 / 960), v16's per-step "
       "timeout pattern, the CUDA pin and build check; no stage 2b / 3 step, fetcher, NVML sampler or scorer")
    diffs["box/run_m0e.sh"] = (old, new)


def prove_stop_plan(diffs: dict):
    new, old = (PKT / "box/operator/stop_plan.py").read_text(), v16_text("box/operator/stop_plan.py")

    def body(src, drop):
        t = ast.parse(src)
        keep = []
        for n in t.body[1:]:  # [0] is the docstring
            if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id in drop for x in n.targets):
                continue
            keep.append(n)
        return ast.dump(ast.Module(body=keep, type_ignores=[]))
    if not (isinstance(ast.parse(new).body[0], ast.Expr) and isinstance(ast.parse(old).body[0], ast.Expr)):
        refuse("stop_plan.py: docstring expected first")
    if body(new, {"COMP_CAP", "BOX_HARD_END"}) != body(old, {"STAGE2B_CAP", "BOX_HARD_END"}):
        refuse("stop_plan.py: code other than the two stage assignments differs from v16's")
    ns = {}
    exec(compile(new, "stop_plan.py", "exec"), ns)  # noqa: S102 - our own file, stdlib only, no I/O
    sh = (PKT / "box/run_m0e.sh").read_text()
    cap = int(next(ln for ln in sh.splitlines() if ln.startswith("COMP_CAP=")).split("=")[1].split()[0])
    if not (ns["COMP_CAP"] == cap == 1050 and ns["BOX_HARD_END"] == 90 + ns["COMP_CAP"] and "STAGE2B_CAP" not in ns):
        refuse(f"stop_plan.py: COMP_CAP {ns.get('COMP_CAP')} / run_m0e.sh {cap} / BOX_HARD_END {ns.get('BOX_HARD_END')}")
    if (ns["CONFIRM_END"] + 90) / 60 >= 30:
        refuse(f"stop_plan.py: the arithmetic ceiling {(ns['CONFIRM_END'] + 90) / 60:.2f} GPU-min is not below 30")
    ok(f"box/operator/stop_plan.py: AST-identical to v16's but COMP_CAP = {cap} (= run_m0e.sh) and BOX_HARD_END = 90 + COMP_CAP "
       f"= {ns['BOX_HARD_END']}; CONFIRM_END S+{ns['CONFIRM_END']}, ceiling {(ns['CONFIRM_END'] + 90) / 60:.2f} GPU-min < 30")
    diffs["box/operator/stop_plan.py"] = (old, new)


def prove_docs_and_tests(diffs: dict):
    new, old = (PKT / "box/operator/SESSION_DIFF.md").read_text(), v16_text("box/operator/SESSION_DIFF.md")
    i, j = new.find("## 17. "), new.find("## Unchanged (inherited behaviour")
    if not (0 < i < j) or new[:i] + new[j:] != old or not all(i < new.find(f"## {k}. ") < j for k in (18, 19)):
        refuse("SESSION_DIFF.md is not v16's text with inserted sections 17, 18 and 19")
    ok("box/operator/SESSION_DIFF.md: v16's text with inserted sections 17 (the companion job), 18 (companion v2), 19 (v3)")
    diffs["box/operator/SESSION_DIFF.md"] = (old, new)
    new, old = (PKT / "tests/test_idle_guard.py").read_text(), v16_text("tests/test_idle_guard.py")
    a, b = 'i_2b = sh.find("3. stage 2b steps")', 'i_2b = sh.find("4. the companion step")'
    a2 = ('    cleanup = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cleanup")\n'
          '    seg = ast.get_source_segment(ses, cleanup)\n')
    b2 = ('    seg = "\\n".join(ast.get_source_segment(ses, n) for n in tree.body if isinstance(n, ast.FunctionDef)   # companion v3: v16\'s\n'
          '                    and n.name in ("cleanup_recover", "cleanup_hold", "cleanup_stop"))                          # cleanup(), split\n')
    if old.count(a) != 1 or old.count(a2) != 1 or new != old.replace(a, b).replace(a2, b2):
        refuse("tests/test_idle_guard.py is not v16's with its stage marker and (v3) S3's cleanup source replaced")
    ok("tests/test_idle_guard.py: v16's text with its stage marker string and (v3) the source S3 reads (v16's cleanup steps, "
       "now in the three split parts) replaced; S3's assertions unchanged")
    diffs["tests/test_idle_guard.py"] = (old, new)
    fl = (PKT / "box/flow.sh").read_text()
    body = fl[fl.index("flow_main() {"):]
    if [ln.split()[0] for ln in body.splitlines()[1:] if ln.startswith("  ")] != ["comp_run", "final_cleanup", "final_verdicts"]:
        refuse("box/flow.sh: flow_main is not comp_run, final_cleanup, final_verdicts")
    ok("box/flow.sh: flow_main = comp_run; final_cleanup; final_verdicts")
    diffs["box/flow.sh"] = (v16_text("box/flow.sh"), fl)
    for rel in ("tests/test_stop_plan.py", "tests/dryrun_flow.py", "PREREG_m0e.md"):
        diffs[rel] = (v16_text(rel), (PKT / rel).read_text())
    pre = (PKT / "PREREG_m0e.md").read_text()
    flat = " ".join(pre.split())
    for t, what in ((DECISION_G, "decision G1"), (DECISION_G2, "decision G2"), (GO_TEXT, "the GO"), (PATCH_MD5, "the patch md5"),
                    (CUDA_SHA256, "the CUDA pin"), ("Mon Nov  9 06:41:58 PM UTC 2026", "the decision time (date -u, verbatim)"),
                    (V2_ROUND, "the v2 round's instruction (fix 2-3 here only)"), (V2_GO, "the v2 GO carry-over"),
                    (V3_A, "v3 decision A"), (V3_B, "v3 decision B"), (V3_GO, "the v3 GO carry-over")):
        if " ".join(t.split()) not in flat and t not in pre:
            refuse(f"PREREG_m0e.md does not record {what} verbatim")
    ok("PREREG_m0e.md records decisions G1, G2, the GO, the decision time verbatim, the v2 round and its GO, v3 decisions A "
       "and B and the GO carry-over, the patch md5 and the CUDA pin")


def classify():
    files = sorted(p.relative_to(PKT).as_posix() for p in PKT.rglob("*") if p.is_file())
    if any("__pycache__" in f or f.endswith(".pyc") for f in files):
        refuse("__pycache__ or .pyc present")
    files = [f for f in files if not f.startswith("tests/out/") and not (f.startswith("REVIEW_") and f.endswith(".md"))]
    comp = [f"companion/{f}" for f in COMPANION_FILES]
    want = set(V16_FILES) | set(CHANGED) | set(NEW) | set(comp) | set(GENERATED) | set(UNSEALED)
    extra, missing = sorted(set(files) - want), sorted(want - set(files) - set(GENERATED) - set(UNSEALED))
    if extra or missing:
        refuse(f"file set: extra {extra}, missing {missing}")
    for f in V16_FILES:
        if (PKT / f).read_text() != v16_text(f):
            refuse(f"{f} is not v16's bytes (path read as ours)")
        if (PKT / f).read_bytes() != (V16 / f).read_bytes() and V16_PATH not in (V16 / f).read_text():
            refuse(f"{f}: differs from v16 without a path occurrence")
    nsame = sum((PKT / f).read_bytes() == (V16 / f).read_bytes() for f in V16_FILES)
    ok(f"V16: {len(V16_FILES)} files are v16's bytes ({nsame} identical, {len(V16_FILES) - nsame} differing only in the packet path)")
    cm = dict(reversed(ln.split("  ", 1)) for ln in (COMP / "MD5SUMS").read_text().splitlines())
    for f in COMPANION_FILES:
        if f == "test/pytest.ini":
            src = subprocess.run(["git", "-C", str(REPO / "serving/sglang"), "show", "a55ab7d5:test/pytest.ini"], capture_output=True,
                                 check=True).stdout
            if (PKT / "companion" / f).read_bytes() != src:
                refuse("companion/test/pytest.ini is not a55ab7d5's test/pytest.ini")
        elif (PKT / "companion" / f).read_bytes() != (COMP / f).read_bytes() or md5(COMP / f) != cm.get(f):
            refuse(f"companion/{f} is not the companion packet's (sealed) bytes")
    ok(f"COMPANION: the companion's 8 test files (its MD5SUMS) and a55ab7d5's test/pytest.ini, byte for byte; "
       f"manifest/companion_tests.md5 lists exactly these {len(COMPANION_FILES)}")
    v16_all = sorted(p.relative_to(V16).as_posix() for p in V16.rglob("*") if p.is_file())
    kept = set(V16_FILES) | set(CHANGED)
    removed = [f for f in v16_all if f not in kept and f not in ("PINS_m0e.md5", "MD5SUMS_m0e")]
    code = [f for f in files if f.startswith("box/") and f.endswith((".py", ".sh", ".txt", ".json"))]
    for f in code:
        t = (PKT / f).read_text()
        for r in removed:
            if r.startswith(("box/", "tools/", "offline/")) and r.endswith((".py", ".sh")) and Path(r).name in t:
                refuse(f"{f} names the removed {r}")
    recs = [r for r in removed if r.startswith("tests/out/") or "/" not in r and not r.endswith((".py", ".sh"))]
    ok(f"REMOVED: {len(removed) - len(recs)} v16 code / data files not carried (stage 2b / 3 producers, scorers, probe, offline "
       f"qualifier, fetch plan, items, their tests and tools) and {len(recs)} v16 records and evidence (tests/out, REPORT, "
       "reviews, logs); no kept box file names a removed box / tools / offline script")
    return removed


def check_seals():
    for pkt, seals in SEALS.items():
        for f, want in seals.items():
            if want and md5(pkt / f) != want:
                refuse(f"{pkt.relative_to(REPO)}/{f} md5 changed")
        mf = next(f for f in seals if f.startswith("MD5SUMS"))
        r = subprocess.run(["md5sum", "-c", "--quiet", mf], cwd=pkt, capture_output=True, text=True)
        if r.returncode:
            refuse(f"{pkt.relative_to(REPO)}/{mf} does not verify: {r.stdout[-200:]}")
    if md5(PKT / "patch.diff") != PATCH_MD5 or (PKT / "patch.diff").read_bytes() != (V16 / "patch.diff").read_bytes():
        refuse("patch.diff is not 8c74d628 / v16's bytes")
    ok("v16 (PREREG d7eb8e23, MD5SUMS_m0e), report-only v1, v2, v3, the companion packet and companion v1 (their seal md5s) "
       "match their seals; patch.diff is 8c74d628 = v16's")


def write_diffs(diffs: dict, sub="diffs", label="v16"):
    out = PKT / f"tests/out/{sub}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rel, (old, new) in sorted(diffs.items()):
        d = list(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"{label}/{rel} (path read as ours)", f"v2/{rel}"))
        (out / (rel.replace("/", "__") + ".diff")).write_text("".join(d))
        rows.append((rel, sum(1 for x in d if x.startswith("-") and not x.startswith("---")),
                     sum(1 for x in d if x.startswith("+") and not x.startswith("+++"))))
    for rel, minus, plus in rows:
        print(f"diff vs {label} {rel}: -{minus} +{plus} lines (tests/out/{sub}/{rel.replace('/', '__')}.diff)")


def seal(check_only: bool):
    pins = PKT / "PINS_m0e.md5"
    lines = [f"{md5(REPO / p)}  {p}" for p in pin_list()]
    if check_only:
        if pins.read_text() != "\n".join(lines) + "\n":
            refuse("PINS_m0e.md5 does not match the pinned files")
    else:
        pins.write_text("\n".join(lines) + "\n")
    allf = sorted(p.relative_to(PKT).as_posix() for p in PKT.rglob("*") if p.is_file())
    sums = [f"{md5(PKT / f)}  {f}" for f in allf if f not in UNSEALED and not f.startswith("tests/out/")
            and not (f.startswith("REVIEW_") and f.endswith(".md"))]
    mf = PKT / "MD5SUMS_m0e"
    if check_only:
        if mf.read_text() != "\n".join(sums) + "\n":
            refuse("MD5SUMS_m0e does not match the packet's files")
    else:
        mf.write_text("\n".join(sums) + "\n")
    for args, cwd in ((["md5sum", "-c", "--quiet", f"{REL}/PINS_m0e.md5"], REPO), (["md5sum", "-c", "--quiet", "MD5SUMS_m0e"], PKT)):
        r = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
        if r.returncode:
            refuse(f"{args[-1]} does not verify: {r.stdout[-300:]}")
    ok(f"PINS_m0e.md5 ({len(lines)} files) and MD5SUMS_m0e ({len(sums)} files) {'match' if check_only else 'written'} and verify")
    for f in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(PKT / f)}  {REL}/{f}")


def main() -> int:
    os.umask(0o022)   # PINS, MD5SUMS and the diffs world-readable (the box reads them as another user; dev-job's umask is 077)
    check_only = "--check" in sys.argv
    check_seals()
    removed = classify()
    diffs = {}
    prove_run(diffs)
    prove_stop_plan(diffs)
    prove_session(diffs)
    prove_docs_and_tests(diffs)
    diffs_v2 = {}
    prove_v2(diffs_v2)
    if not check_only:
        write_diffs(diffs)
        write_diffs(diffs_v2, "diffs_vs_companion_v2", "companion-v2")
        (PKT / "tests/out/removed_from_v16.txt").write_text("\n".join(removed) + "\n")
    seal(check_only)
    print("SEAL CHECK OK" if check_only else "SEALED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
