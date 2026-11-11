#!/usr/bin/env python3
"""Seal the M0e v22 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  SGL_REPO=<git repo with 297e54fd> python3 -I -B serving/m0e_20261110_v22/tools/seal_v22.py [--write-diff]

v22 = v21 (serving/m0e_20261110_v21, sealed 63852c88 / a2e8d96a / a2a45937; Sol's re-check FIX FIRST, REVIEW_v21_sol.md)
plus default-deny creation records (B1) and the sync list without tests/out. This tool proves v22 against v21 (and v17)
and refuses unless:
- patch.diff is v21's bytes (79ee7d9d, the rebase packet's, STAGE 1 PASS recorded there);
- the file set is v21's minus REMOVED (v21's seal tool and runner) plus ADDED (v22's runner and this tool);
- every other file is v21's bytes (the packet path read as v21's; RAW files compared as written) or a declared CHANGED file
  whose unified diff against v21 equals tools/v21_to_v22.diff (--write-diff writes it; reviewers read that one file);
- box/run_m0e.sh: the create gate's code is exactly GATE_CODE, between sourcing rp_lib.sh and forking the watchdog, with
  bash's own text of rp_shared_verify_cleanup equal to the shared rp_verify_cleanup's (rp_lib.sh pinned 229f9acb); the
  two "no start yet" lines (INIT_LINES) once each, the watchdog's before its fork and the results dir's right after
  CNAME is recorded and before any start; against v21 nothing else changes but v21's gate code (replaced) and comment
  lines; exactly three container starts, each through create_run, and none elsewhere in the box files; stage 3 to the end
  v21's; cleanup() and batch_env.txt v17's;
- box/operator/SYNC_FILES.txt: v21's lines but the whole-packet line, which becomes explicit packet lines expanding (as
  the operator expands them) to exactly MD5SUMS_m0e's files plus MD5SUMS_m0e and REPORT.md, nothing under tests/out;
- box/operator/session.py, remote_preflight.sh, stop_plan.py and every other box file: v21's bytes;
- the 297e54fd manifests re-derived from SGL_REPO's git archive; PREREG_m0e.md names the patch md5, the carried-over GO and
  its conditions, and keeps v21's text after its first line; SESSION_DIFF.md is v21's plus its title and section 22;
- the v1 to v21 packets still match their seals; the tiny-model tools, their ref/ files, client.py and the reused pins
  have their bytes; no __pycache__ or .pyc; every file o+r and every directory o+rx.
Then writes PINS_m0e.md5 (v21's list) and MD5SUMS_m0e (every file except REPORT.md, STAGES.log, DECISIONS.log.t3,
MD5SUMS_m0e and tests/out/), verifies both and prints the three seal md5s.
"""
import difflib
import hashlib
import io
import os
import re
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

V22 = Path(__file__).resolve().parents[1]
REPO = V22.parents[1]
V21 = REPO / "serving/m0e_20261110_v21"
V17 = REPO / "serving/m0e_20261110_v17"
REBASE = REPO / "serving/m0e_rebase_297e54fd_20261110"
REL = V22.relative_to(REPO)
NEW_PATH, OLD_PATH, V17_PATH = "m0e_20261110_v22", "m0e_20261110_v21", "m0e_20261110_v17"
PATCH_MD5 = "79ee7d9d931d8658f699fa49fed5a5e9"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
V21_SEAL = ("63852c88947aa26d57c530c51aeec9cb", "a2e8d96adcdb0aba235b59536987ab96", "a2a4593781172094dcfa22cf7a580214")
SEALS = {REPO / k: v for k, v in {
    "serving/m0e_20261105": ("58936cc66a758e6f051b2ee80c6f1ba8", "cdc3159e00e2ab93dca8d39631b91776", "2cbaffd84b4c8784012c7602b84cf660"),
    "serving/m0e_20261105_v2": ("18c20788499d38620b383c73be8a4644", "596fb3efb60efb00c2abf73d7f95b5e4", "a9cf4c0fdc7e7835b068e760c5a572e3"),
    "serving/m0e_20261105_v3": ("454716ed90c0d987a4d4e290f39772ef", "dc2c27b23cb0edc8ee637e4efe488022", "7ea24060c49890ebd3e0c15c9e39ec5b"),
    "serving/m0e_20261105_v4": ("6206b30d615ffbf7b6cd5c9b2c746e7d", "8635dda45e3a21becd39d77377eec186", "40bde761b2e191f634032ac118cf868b"),
    "serving/m0e_20261105_v5": ("2523f47fb038840b88afc6ec0b94910c", "f40488886bd4234300964d12718b6739", "3ed19b0c6a14586763b1bae647e0851c"),
    "serving/m0e_20261105_v6": ("612a2c2b5203ea2e42c9440878888f27", "d3514ac5234be0bcef6298d8368d71be", "cce5b6cf79188588539cf79154e3db87"),
    "serving/m0e_20261105_v7": ("14fd830fe3c7c2a78455960c7bb505bb", "a5b455c91d38d9a9ba2bd4f9444bd992", "30b66fd799d959e7f94615cb2253396d"),
    "serving/m0e_20261105_v8": ("44ce641d60bc5fb0f7c146cbf857604b", "29c050f7a194291ebcb4452d2246e194", "2981b75914682c11c2eed5acad067de3"),
    "serving/m0e_20261105_v9": ("3917f61994166e8e04de39a28fab56ef", "7519e98ddf3cfcb37adc1bd135d6a972", "e2fe7610f8ed2bab05e365220b2ff2f8"),
    "serving/m0e_20261105_v10": ("69f8c6a5dfcee78b3e8de5cfa826dcc9", "95e3ee48852675bcab4e3a3dbe5f4018", "901e59b266ed50fd04c97144c6a09b8a"),
    "serving/m0e_20261105_v11": ("1d85552177c7a79211ac85bd63c52689", "f9c11c5eb90a850e20bcd5c768f09c4f", "3cc914742e1a3ccb1c53719468cf976c"),
    "serving/m0e_20261105_v12": ("6593a4c930902270be498d62f5db587e", "8d9fafc0fcd9dc6523965f0c2f2b548e", "b16fcc981e4df958404c17f068a15ab8"),
    "serving/m0e_20261109_v13": ("ef046c0f1ec092b4fcccfca59a023aad", "932457104830db294e51777fe61e0c96", "f277c24f55339c9fb6c8725a11097bd9"),
    "serving/m0e_20261109_v14": ("befd4a0154824e6d01fdab46c1e175cb", "60d27c13be4ea05393512f9d4071dd3a", "139068f79847c060e51bfdc23955c3eb"),
    "serving/m0e_20261109_v15": ("153e54c5291ca121375911e2e5062fa4", "b674e9aeae4ef7fd4177099a84853696", "841c3bbf4771634cdd4493210522fce7"),
    "serving/m0e_20261109_v16": ("d7eb8e2320302a198e324ac53503b805", "21a7e352b67796e80e12f47b5fbc2aad", "d5d155e1bfc41c862d1add51d4cc367e"),
    "serving/m0e_20261110_v17": ("b1ee1dcd760e45ac35d26587d65693fd", "11df2856b5a568d7b296f11d6771fd92", "e40a8eb310468552b6e22655d7fc05b2"),
    "serving/m0e_20261110_v18": ("c39d2b4aafd41ba6ea0c4d52ddf9e0d4", "90f7158a0613e8b6c1e2c94405135187", "022a6325e558fa7593bd78b1da1813d1"),
    "serving/m0e_20261110_v19": ("bf7825e092a61285c51225b23a310f9d", "718ca1bc4e1efceadc158ff78e98ebe2", "c541a41016516c1f0769ea9a7725b735"),
    "serving/m0e_20261110_v20": ("ff84c3889536694387229e7d847acf47", "b76631ee7b1508db6905c3ef2b8dd35d", "bcbfef658507a0690e2e29df538369bd"),
    "serving/m0e_20261110_v21": V21_SEAL}.items()}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5", "DECISIONS.log.t3", "tools/v20_to_v21.diff",
                "tools/v21_to_v22.diff"}
REMOVED = {"tools/seal_v21.py", "tools/run_tests_v21.sh"}
ADDED = {"tools/run_tests_v22.sh", "tools/seal_v22.py"}
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}
CHANGED = {
    "PREREG_m0e.md": "doc: section 0 (v22) ahead of v21's text kept as written",
    "box/operator/SESSION_DIFF.md": "doc: title and section 22 (the sync list; no session code change)",
    "box/run_m0e.sh": "B1: default-deny creation records (the gate's reader and grammar; the two 'no start yet' records)",
    "box/operator/SYNC_FILES.txt": "the packet's files listed explicitly, without the generated tests/out outputs",
    "tests/test_helper_cleanup.py": "G0-G8 (the exact gate on faulted records), R5 / R6 (Sol's launcher and watchdog paths), N1 / N2 (no false failure)",
}
GATE_A, GATE_B = "# >>> create gate", "# <<< create gate"
GATE_CODE = [  # the create gate's exact code lines (its comments aside), in order
    "CREATE_TS='[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z'",
    "create_state() {  # STATE WHAT: pending | resolved | unresolved, appended to both records, then to the launcher's own copy",
    '  echo "CREATE_STATE=$1" >> "$WD_STATE" && echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ) $2" >> "$RESULTS/create_state.txt" && CREATE_SEQ+="$1 "',
    '}',
    'create_resolved() {  # BY: 0 only when everything above holds; anything else (missing, unreadable, malformed, truncated,',
    '  local w f s1 s2 last',
    '  [[ -n "${WD_STATE:-}" && -f "$WD_STATE" && -r "$WD_STATE" ]] || return 1',
    '  [[ -n "${RESULTS:-}" && -f "$RESULTS/create_state.txt" && -r "$RESULTS/create_state.txt" ]] || return 1',
    '  w="$(grep -a \'^CREATE_STATE=\' "$WD_STATE")" || return 1',
    '  f="$(cat "$RESULTS/create_state.txt")" || return 1',
    '  grep -qavE \'^CREATE_STATE=(none|pending|resolved|unresolved)$\' <<< "$w" && return 1',
    '  grep -qavE "^none $CREATE_TS session\\$|^(pending|resolved|unresolved) $CREATE_TS (helper|stage2b|stage3) m0e(2b)?_[0-9]+_[0-9]+\\$" <<< "$f" && return 1',
    '  s1="$(sed \'s/^CREATE_STATE=//\' <<< "$w" | tr \'\\n\' \' \')"',
    '  s2="$(cut -d\' \' -f1 <<< "$f" | tr \'\\n\' \' \')"',
    '  [[ "$s1" == "$s2" && "$s1" =~ ^none\\ (pending\\ resolved\\ )*$ ]] || return 1',
    '  [[ "${1:-}" != launcher || "$s1" == "${CREATE_SEQ:-}" ]] || return 1',
    '  last="$(tail -n 1 <<< "$f")"',
    '  [[ "$last" == none\\ * || "${last##* }" == "${CNAME:-}" ]] || return 1',
    '  [[ "${CNAME:-}" =~ ^m0e(2b)?_[0-9]+_[0-9]+$ && -n "${SCRATCH:-}" && -n "${DOCKER[*]:-}" ]]',
    '}',
    "create_run() {  # WHAT CMD...: one container start (CMD: its bounded client); returns CMD's exit code (125: not started)",
    '  local what="$1" rc=0',
    '  shift',
    '  create_state pending "$what" || return 125',
    '  "$@" || rc=$?',
    '  if (( rc == 124 || rc == 125 || rc >= 128 )); then create_state unresolved "$what" || true; else create_state resolved "$what" || true; fi',
    '  return "$rc"',
    '}',
    'eval "rp_shared_verify_cleanup() $(declare -f rp_verify_cleanup | tail -n +2)"   # the shared function\'s own text',
    'rp_verify_cleanup() {  # BY: the shared check when every create is resolved; else an unverified receipt and no marker',
    '  local sj=false',
    '  if create_resolved "${1:-}"; then rp_shared_verify_cleanup "$@"; return; fi',
    '  rm -f "$RESULTS/.cleanup_done" 2>/dev/null || true',
    '  [[ -z "${SCRATCH:-}" || ! -e "${SCRATCH:-}" ]] && sj=true',
    '  printf \'{"verified": false, "by": "%s", "container": "%s", "container_absent": null, "scratch": "%s", "scratch_absent": %s, "checked_utc": "%s"}\\n\' \\',
    '    "$1" "${CNAME:-}" "${SCRATCH:-}" "$sj" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RESULTS/cleanup_receipt.json" 2>/dev/null || true',
    '  return 1',
    '}',
]
INIT_LINES = [  # the two "no start yet" records: the watchdog's (before its fork) and the results dir's (before any start)
    'echo "CREATE_STATE=none" >> "$WD_STATE"; CREATE_SEQ="none "   # v22: "no start yet", recorded before the watchdog is forked',
    'echo "none $(date -u +%Y-%m-%dT%H:%M:%SZ) session" > "$RESULTS/create_state.txt"   # v22: "no start yet", before any start',
]
OWN = ["PREREG_m0e.md", "patch.diff", "box/run_m0e.sh", "box/flow.sh", "box/detached.sh", "box/m0e_probe.py", "box/m0e_score.py",
       "box/realprobe_297e54fd.py", "box/stage2b_arm.py", "box/make_overlay_m0e.py", "box/stage2b_score.py", "box/stage2b_handoff.py",
       "box/verdicts.py", "box/idle_guard.py", "box/strict_schema.py", "box/operator/session.py", "box/operator/stop_plan.py",
       "manifest/items.json", "manifest/fetch_plan.json", "manifest/tree_m0e.md5", "manifest/297e54fd_files.txt",
       "manifest/297e54fd_symlinks.tsv", "manifest/base_297e54fd.md5", "manifest/image/index_f832b5c3.json",
       "manifest/image/amd64_manifest_f7876bef.json", "manifest/image/config_f3a303d4.json"]
TINY = {"serving/tools/tiny_muse_297e54fd/make_tiny.py": "f1b882799ca7582aae2b4dcfefddbe0d",
        "serving/tools/tiny_muse_297e54fd/st_io.py": "539a6f4bce55e4dce42498f91f6804c2",
        "serving/tools/tiny_muse_297e54fd/verify_tiny.py": "b9ff570a87cc619f7eff5ee577c6f5b6",
        "serving/tools/tiny_muse_297e54fd/launch_tiny.sh": "8992c58901069dd24332dd80dc7eca00",
        "serving/tools/tiny_muse_297e54fd/ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_config.json": "961e27a14f54d7b350f56d8f9fec5512",
        "serving/tools/tiny_muse_297e54fd/ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0",
        "serving/tools/tiny_muse_297e54fd/ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_processor_config.json": "7581ea136d7a796155b265d02bd5dbca",
        "serving/tools/tiny_muse_297e54fd/ref/RadixArk_Muse-Spark-Open-DFlash2_config.json": "8928591e9a61a246333cbff3f7b606ac",
        "serving/tools/tiny_muse_297e54fd/ref/RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json": "029ae9499ca7dff173a7873aefe56a97",
        "serving/tools/tiny_muse/client.py": "9d00f2b16c7a908e235ef6e8e4b593c2"}
REUSED = {"serving/m0_20261104_realprobe/box/rp_lib.sh": "229f9acb3c148d20e43a1de9ca89ea99",
          "serving/m0_20261104_realprobe/box/hfrange.py": "d6706adb16f4887b787fdba8154285ee",
          "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json": "657f5e2600cbbe3b0e8a7415843cbb17",
          "serving/m0_20261104_realprobe/manifest/tensor_map.json": "b1cd25ebb82868d3bd67919d941a0e88",
          "serving/m0_20261104_realprobe/manifest/official/config.json": "961e27a14f54d7b350f56d8f9fec5512",
          "serving/m0_20261104_realprobe/manifest/official/hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0",
          "serving/m0_20261104_gate/box/gate_lib.py": "610a74c0301c2bfc4a8379bdb484892e"}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    raise SystemExit(f"REFUSED: {msg}")


def files_of(pkt: Path) -> set:
    return {str(p.relative_to(pkt)) for p in pkt.rglob("*") if p.is_file() and not str(p.relative_to(pkt)).startswith("tests/out/")
            and str(p.relative_to(pkt)) not in NOT_COMPARED and not p.name.startswith("REVIEW_")}


def v21_text(f: str) -> str:
    t = (V21 / f).read_text()
    return t if f in RAW else t.replace(OLD_PATH, NEW_PATH)


def v17_text(f: str) -> str:
    return (V17 / f).read_text().replace(V17_PATH, NEW_PATH)


def recorded_diff() -> str:
    out = io.StringIO()
    out.write(f"# v21 ({OLD_PATH}) -> v22 ({NEW_PATH}): every CHANGED file's unified diff, v21's packet path read as v22's.\n")
    for f in sorted(REMOVED):
        out.write(f"# REMOVED {f}\n")
    for f in sorted(ADDED):
        out.write(f"# ADDED {f}" + (f" md5 {md5(V22 / f)}" if f != "tools/seal_v22.py" else "") + "\n")
    for f in sorted(CHANGED):
        out.write(f"# CHANGED {f}: {CHANGED[f]}\n")
    for f in sorted(CHANGED):
        out.writelines(difflib.unified_diff(v21_text(f).splitlines(keepends=True), (V22 / f).read_text().splitlines(keepends=True),
                                            f"v21/{f}", f"v22/{f}", n=2))
    return out.getvalue()


def line_ops(old: str, new: str):
    a, b = old.splitlines(), new.splitlines()
    return a, b, [o for o in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if o[0] != "equal"]


def cut(t: str, a: str, b: str) -> str:
    return t[t.index(a):t.index(b)]


def git_archive_listing():
    repo = os.environ.get("SGL_REPO")
    if not repo:
        refuse("set SGL_REPO to a git repo that has 297e54fd (the base manifests are re-derived from it)")
    raw = subprocess.run(["git", "-C", repo, "archive", BASE, "python/sglang"], capture_output=True, check=True).stdout
    files, links, sums = [], [], []
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        for m in t.getmembers():
            if m.issym():
                files.append(m.name)
                links.append(f"{m.name}\t{m.linkname}")
            elif m.isfile():
                files.append(m.name)
                sums.append((m.name, hashlib.md5(t.extractfile(m).read()).hexdigest()))
    return (sorted(files, key=lambda s: s.encode()), sorted(links, key=lambda s: s.encode()),
            [f"{h}  {n}" for n, h in sorted(sums, key=lambda x: x[0].encode())])


def check_launcher():
    sh, sh21, sh17 = (V22 / "box/run_m0e.sh").read_text(), v21_text("box/run_m0e.sh"), v17_text("box/run_m0e.sh")
    sh_start = re.compile(r'(\bdocker|"\$\{DOCKER\[@\]\}")\s+(create|start|run)\b')
    py_start = re.compile(r'\+\s*\[\s*["\'](create|start|run)["\']')
    runs = [ln for ln in sh.splitlines() if '"${DOCKER[@]}" run ' in ln and not ln.lstrip().startswith("#")]
    if len(runs) != 3 or not all(ln.lstrip().startswith('create_run "') for ln in runs):
        refuse(f"box/run_m0e.sh: not exactly the three container starts, each through create_run: {len(runs)}")
    for p in sorted((V22 / "box").rglob("*")):
        if p.is_file() and p.suffix in (".sh", ".py"):
            t = p.read_text(errors="replace")
            hits = [ln for ln in t.splitlines() if sh_start.search(ln) and not ln.lstrip().startswith("#")
                    and not ln.lstrip().startswith('create_run "')]
            if hits or ("docker" in t and p.suffix == ".py" and py_start.search(t)):
                refuse(f"{p.relative_to(V22)} may create or start a container outside create_run: {hits[:1]}")
    mark = "# ------------------------------------------------------------------------------------------ 4. stage 3"
    if sh[sh.index(mark):] != sh21[sh21.index(mark):]:
        refuse("box/run_m0e.sh: the stage 3, cleanup and verdict sections differ from v21's")
    for a, b, what in (("CLEANUP_VERIFIED=0\ncleanup() {", "on_signal()", "cleanup()"),
                       ('{\n  echo "utc=$STAMP"', 'cp "$M0E/PINS_m0e.md5"', "the batch_env.txt block")):
        if cut(sh, a, b) != cut(sh17, a, b):
            refuse(f"box/run_m0e.sh: {what} is not v17's")
    if cut(sh, "helper_gone() {", "stop_fetcher() {") != cut(sh21, "helper_gone() {", "stop_fetcher() {"):
        refuse("box/run_m0e.sh: helper_gone / run_helper are not v21's")
    gate = cut(sh, GATE_A, GATE_B + "\n")
    if [ln for ln in gate.splitlines() if not ln.lstrip().startswith("#")] != GATE_CODE:
        refuse("box/run_m0e.sh: the create gate's code is not the declared GATE_CODE")
    gate21 = cut(sh21, GATE_A, GATE_B + "\n")
    a, b, ops = line_ops(sh21, sh)
    dropped = {ln for o in ops if o[0] in ("replace", "delete") for ln in a[o[1]:o[2]] if not ln.lstrip().startswith("#")}
    added = {ln for o in ops if o[0] in ("replace", "insert") for ln in b[o[3]:o[4]] if not ln.lstrip().startswith("#")}
    if not dropped <= set(gate21.splitlines()) or not added <= set(GATE_CODE) | set(INIT_LINES):
        refuse(f"box/run_m0e.sh vs v21: changes beyond the gate and its two records: "
               f"{sorted(dropped - set(gate21.splitlines()))[:2]} {sorted(added - set(GATE_CODE) - set(INIT_LINES))[:2]}")
    lines = sh.splitlines()
    if [lines.count(x) for x in INIT_LINES] != [1, 1]:
        refuse("box/run_m0e.sh: the two 'no start yet' records are not there once each")
    k_wd, k_res = lines.index(INIT_LINES[0]), lines.index(INIT_LINES[1])
    k_mk = next(k for k, ln in enumerate(lines) if ln.startswith('WD_STATE="$(mktemp'))
    k_fork = next(k for k, ln in enumerate(lines) if ln.startswith('watchdog $$ "$(proc_start $$)"'))
    k_cn = lines.index('echo "CNAME=$CNAME" >> "$WD_STATE"')
    k_first = min(k for k, ln in enumerate(lines) if "create_run " in ln and not ln.lstrip().startswith(("#", "create_run()")))
    if not (k_mk < k_wd < k_fork and k_cn < k_res < k_first and k_res == k_cn + 1):
        refuse("box/run_m0e.sh: a 'no start yet' record is not before the watchdog's fork / before the first start")
    if not sh.index('source "$RPB/box/rp_lib.sh"') < sh.index(GATE_A) < sh.index(GATE_B) < sh.index('watchdog $$ "$(proc_start $$)"'):
        refuse("box/run_m0e.sh: the create gate is not between sourcing rp_lib.sh and forking the watchdog")
    probe = ('set -euo pipefail; source serving/m0_20261104_realprobe/box/rp_lib.sh; a="$(declare -f rp_verify_cleanup)"; '
             'eval "$1"; b="$(declare -f rp_shared_verify_cleanup)"; '
             '[[ "${a#rp_verify_cleanup }" == "${b#rp_shared_verify_cleanup }" ]] && declare -f watchdog | grep -q "rp_verify_cleanup watchdog" '
             '&& echo GATE_COPY_IDENTICAL')
    r = subprocess.run(["bash", "-c", probe, "bash", gate], cwd=REPO, capture_output=True, text=True, timeout=30)
    if r.stdout.strip() != "GATE_COPY_IDENTICAL":
        refuse(f"the gate's rp_shared_verify_cleanup is not the shared function's own text ({r.stderr.strip()[-120:]})")


def check_sync(rows: list):
    """SYNC_FILES.txt: v21's dependency lines unchanged; the packet lines expand, as the operator expands them
    (directories = every file under them minus __pycache__), to exactly the sealed files plus MD5SUMS_m0e and REPORT.md."""
    t22 = [ln for ln in (V22 / "box/operator/SYNC_FILES.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    t21 = [ln for ln in v21_text("box/operator/SYNC_FILES.txt").splitlines() if ln and not ln.startswith("#")]
    pkt = f"{REL}/"
    if [x for x in t22 if not x.startswith(pkt)] != [x for x in t21 if not x.startswith(pkt)] or [x for x in t21 if x.startswith(pkt)] != [pkt]:
        refuse("box/operator/SYNC_FILES.txt: the dependency lines are not v21's")
    got = set()
    for x in (y for y in t22 if y.startswith(pkt)):
        q = REPO / x
        if x.endswith("/"):
            got |= {str(f.relative_to(V22)) for f in q.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
        else:
            got.add(x[len(pkt):])
    want = set(rows) | {"MD5SUMS_m0e", "REPORT.md"}
    if got != want or any(g.startswith("tests/out/") for g in got):
        refuse(f"box/operator/SYNC_FILES.txt: the packet lines expand to {sorted(got - want)[:3]} extra, {sorted(want - got)[:3]} missing")


def main() -> int:
    write = "--write-diff" in sys.argv[1:]
    if md5(V22 / "patch.diff") != PATCH_MD5 or (V22 / "patch.diff").read_bytes() != (V21 / "patch.diff").read_bytes() \
            or (V22 / "patch.diff").read_bytes() != (REBASE / "patch.diff").read_bytes():
        refuse("patch.diff is not v21's / the rebase packet's 79ee7d9d")
    if not any(ln.startswith(f"STAGE 1 PASS md5={PATCH_MD5} ") for ln in (REBASE / "STAGES.log").read_text().splitlines()):
        refuse("the rebase packet's STAGES.log has no STAGE 1 PASS for 79ee7d9d")
    for name, w in zip(("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"), V21_SEAL):
        if md5(V21 / name) != w:
            refuse(f"v21's {name} changed")
    have, v21 = files_of(V22), files_of(V21)
    want = (v21 - REMOVED) | ADDED
    if have != want:
        refuse(f"the file set is not v21's - REMOVED + ADDED: extra {sorted(have - want)}, missing {sorted(want - have)}")
    for f in sorted(have - ADDED - set(CHANGED)):
        if (V22 / f).read_bytes() != v21_text(f).encode():
            refuse(f"{f} is not declared CHANGED but differs from v21's (packet path read as v21's)")
    for f in sorted(CHANGED):
        if (V22 / f).read_text() == v21_text(f):
            refuse(f"{f} is declared CHANGED but equals v21's")
    rd = recorded_diff()
    if write:
        (V22 / "tools/v21_to_v22.diff").write_text(rd)
        print(f"wrote tools/v21_to_v22.diff ({len(rd.splitlines())} lines); rerun without --write-diff to seal")
        return 0
    if not (V22 / "tools/v21_to_v22.diff").is_file() or (V22 / "tools/v21_to_v22.diff").read_text() != rd:
        refuse("tools/v21_to_v22.diff is not the diff of the CHANGED files (run --write-diff, review it, then seal)")
    check_launcher()                                                                     # B1: the create gate
    files, links, sums = git_archive_listing()
    if ((V22 / "manifest/297e54fd_files.txt").read_text().splitlines() != files
            or (V22 / "manifest/297e54fd_symlinks.tsv").read_text().splitlines() != links
            or (V22 / "manifest/base_297e54fd.md5").read_text().splitlines() != sums):
        refuse("the 297e54fd manifests are not the git archive's file list, symlinks and md5s")
    pre = (V22 / "PREREG_m0e.md").read_text()
    v21_pre = (V21 / "PREREG_m0e.md").read_text().split("\n", 1)[1]
    if v21_pre not in pre or not all(t in pre for t in (PATCH_MD5, "The GO carries over", "2026-11-10T20:22:59Z", "cap 90 GPU-min",
                                                         "numerics-only exemption", "v16's 20 stage 3 items", "900 s",
                                                         "Carried over to v22, decided")):
        refuse("PREREG_m0e.md lacks v21's text, the patch md5 or the carried-over GO and its conditions")
    sd, sd21 = (V22 / "box/operator/SESSION_DIFF.md").read_text(), v21_text("box/operator/SESSION_DIFF.md")
    i, j = sd.index("## 22. v22"), sd.index("## Unchanged (inherited behaviour")
    back = (sd[:i] + sd[j:]).replace("kept in v14 and v16 to v22 (the two", "kept in v14, v16, v17, v18, v19, v20 and v21 (the two")
    if back.split("\n", 1)[1] != sd21.split("\n", 1)[1]:
        refuse("box/operator/SESSION_DIFF.md is not v21's plus its title and section 22")
    for pkt, (pre_m, pins_m, sums_m) in SEALS.items():
        for name, w in (("PREREG_m0e.md", pre_m), ("PINS_m0e.md5", pins_m), ("MD5SUMS_m0e", sums_m)):
            if md5(pkt / name) != w:
                refuse(f"{pkt.name}/{name} changed")
        for line in (pkt / "MD5SUMS_m0e").read_text().splitlines():
            h, f = line.split("  ", 1)
            if md5(pkt / f) != h:
                refuse(f"{pkt.name}/{f} changed")
        if any(pkt.rglob("__pycache__")):
            refuse(f"{pkt.name} has a __pycache__")
    for f, w in {**TINY, **REUSED}.items():
        if md5(REPO / f) != w:
            refuse(f"pinned {f} changed")
    if any(V22.rglob("__pycache__")) or any(V22.rglob("*.pyc")):
        refuse("a __pycache__ or .pyc is in the packet")
    modes = [str(p.relative_to(V22)) for p in [V22, *V22.rglob("*")]
             if not (p.stat().st_mode & (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))) == (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))]
    if modes:
        refuse(f"files without o+r or directories without o+rx: {modes[:5]}")
    pins = ("".join(f"{md5(V22 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V22 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log", "DECISIONS.log.t3"}
    rows = sorted(str(p.relative_to(V22)) for p in V22.rglob("*") if p.is_file() and str(p.relative_to(V22)) not in skip
                  and not str(p.relative_to(V22)).startswith("tests/out/"))
    check_sync(rows)
    (V22 / "MD5SUMS_m0e").write_text("".join(f"{md5(V22 / r)}  ./{r}\n" for r in rows))
    for p in (V22 / "PINS_m0e.md5", V22 / "MD5SUMS_m0e"):
        p.chmod(p.stat().st_mode | stat.S_IROTH)
    for line in (V22 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V22 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V22 / f) == h, f
    n_same = len(have - ADDED - set(CHANGED))
    print(f"patch {PATCH_MD5} (= v21's); {n_same} files = v21's apart from the packet path, {len(CHANGED)} CHANGED "
          f"(tools/v21_to_v22.diff, {len(rd.splitlines())} lines), {len(ADDED)} added, {len(REMOVED)} removed; default-deny gate "
          f"(GATE_CODE, its two records, before the watchdog fork, the shared function's own text kept), the sync list = the "
          f"sealed files + MD5SUMS + REPORT (no tests/out), manifests re-derived, docs: all checked; v1-v21 seals intact; "
          f"PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V22 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
