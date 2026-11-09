#!/usr/bin/env python3
"""Seal the M0e companion packet (stdlib only), from the repo root, ONLY after every suite has run on the final bytes:

  python3 -I -B serving/m0e_companion_20261109/tools/seal_companion.py            # refuse or seal
  python3 -I -B serving/m0e_companion_20261109/tools/seal_companion.py --check    # re-verify a sealed packet, write nothing

Yannic's decision G (2026-11-09): the companion GPU test runs as its own job, rebuilt ON TOP OF the v16 main-job harness
(Sol rated v16 CLEAN), with only v16's stage step replaced. This tool proves that, file by file. Every file here is exactly
one of:
  V16       v16's bytes, the packet path m0e_20261109_v16 read as m0e_companion_20261109 (nothing else differs);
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
NEW_PATH, V16_PATH = "m0e_companion_20261109", "m0e_20261109_v16"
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
}
V16_FILES = [
    "box/detached.sh", "box/idle_guard.py", "box/operator/SYNC_FILES.txt", "box/operator/check_pins.template.sh",
    "box/operator/host_memory.sh", "box/operator/paths.template.json", "box/operator/remote_preflight.sh",
    "box/operator/session.py", "manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv", "manifest/base_a55ab7d5.md5",
    "manifest/base_a55ab7d5/python/sglang/srt/environ.py", "manifest/base_a55ab7d5/python/sglang/srt/layers/muse_spark_fp4_moe.py",
    "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py", "manifest/tree_m0e.md5",
    "patch.diff", "tests/make_tree.sh", "tests/test_operator_paths.py"]
CHANGED = ["box/run_m0e.sh", "box/flow.sh", "box/operator/stop_plan.py", "box/operator/SESSION_DIFF.md",
           "tests/test_idle_guard.py", "tests/test_stop_plan.py", "tests/dryrun_flow.py", "PREREG_m0e.md"]
NEW = ["manifest/companion_tests.md5", "manifest/companion_gpu_cases.txt", "manifest/companion_cpu_cases.txt",
       "tools/desk_companion.py", "tools/seal_companion.py", "tests/test_desk_companion.py", "tests/dryrun_launcher.py",
       "tests/record_real_pytest.sh", "tests/run_suites.sh", "tests/check_prep_permissions.py", "tests/test_seal_rules.py",
       "tests/fixtures/real_pytest/env.txt"] + [f"tests/fixtures/real_pytest/{r}/{f}" for r in ("gpu", "cpu", "probe")
                                                 for f in ("exitcode", f"{r}.log", f"{r}.raw", f"{r}_companion.xml")]
GENERATED = ["PINS_m0e.md5"]   # written by this tool (in MD5SUMS_m0e)
UNSEALED = ["REPORT.md", "MD5SUMS_m0e"]   # and everything under tests/out/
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
    if not (0 < i < j) or new[:i] + new[j:] != old:
        refuse("SESSION_DIFF.md is not v16's text with one inserted section 17")
    ok("box/operator/SESSION_DIFF.md: v16's text with one inserted section 17 (the companion job)")
    diffs["box/operator/SESSION_DIFF.md"] = (old, new)
    new, old = (PKT / "tests/test_idle_guard.py").read_text(), v16_text("tests/test_idle_guard.py")
    a, b = 'i_2b = sh.find("3. stage 2b steps")', 'i_2b = sh.find("4. the companion step")'
    if old.count(a) != 1 or new != old.replace(a, b):
        refuse("tests/test_idle_guard.py is not v16's with its one stage marker replaced")
    ok("tests/test_idle_guard.py: v16's text with its one stage marker string replaced")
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
                    (CUDA_SHA256, "the CUDA pin"), ("Mon Nov  9 06:41:58 PM UTC 2026", "the decision time (date -u, verbatim)")):
        if " ".join(t.split()) not in flat and t not in pre:
            refuse(f"PREREG_m0e.md does not record {what} verbatim")
    ok("PREREG_m0e.md records decisions G1, G2, the GO, the decision time verbatim, the patch md5 and the CUDA pin")


def classify():
    files = sorted(p.relative_to(PKT).as_posix() for p in PKT.rglob("*") if p.is_file())
    if any("__pycache__" in f or f.endswith(".pyc") for f in files):
        refuse("__pycache__ or .pyc present")
    files = [f for f in files if not f.startswith("tests/out/")]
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
    ok("v16 (PREREG d7eb8e23, MD5SUMS_m0e), report-only v1, v2, v3 (its three seal md5s) and the companion packet match their seals; "
       "patch.diff is 8c74d628 = v16's")


def write_diffs(diffs: dict):
    out = PKT / "tests/out/diffs"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rel, (old, new) in sorted(diffs.items()):
        d = list(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"v16/{rel} (path read as ours)", f"companion/{rel}"))
        (out / (rel.replace("/", "__") + ".diff")).write_text("".join(d))
        rows.append((rel, sum(1 for x in d if x.startswith("-") and not x.startswith("---")),
                     sum(1 for x in d if x.startswith("+") and not x.startswith("+++"))))
    for rel, minus, plus in rows:
        print(f"diff {rel}: -{minus} +{plus} lines (tests/out/diffs/{rel.replace('/', '__')}.diff)")


def seal(check_only: bool):
    pins = PKT / "PINS_m0e.md5"
    lines = [f"{md5(REPO / p)}  {p}" for p in pin_list()]
    if check_only:
        if pins.read_text() != "\n".join(lines) + "\n":
            refuse("PINS_m0e.md5 does not match the pinned files")
    else:
        pins.write_text("\n".join(lines) + "\n")
    allf = sorted(p.relative_to(PKT).as_posix() for p in PKT.rglob("*") if p.is_file())
    sums = [f"{md5(PKT / f)}  {f}" for f in allf if f not in UNSEALED and not f.startswith("tests/out/")]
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
    prove_docs_and_tests(diffs)
    if not check_only:
        write_diffs(diffs)
        (PKT / "tests/out/removed_from_v16.txt").write_text("\n".join(removed) + "\n")
    seal(check_only)
    print("SEAL CHECK OK" if check_only else "SEALED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
