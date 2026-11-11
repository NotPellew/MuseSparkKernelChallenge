#!/usr/bin/env python3
"""Seal the M0e v21 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  SGL_REPO=<git repo with 297e54fd> python3 -I -B serving/m0e_20261110_v21/tools/seal_v21.py [--write-diff]

v21 = v20 (serving/m0e_20261110_v20, sealed ff84c388 / b76631ee / bcbfef65) plus v20's create rule for EVERY container
start of the job (section 2a's helpers, stage 2b's container, stage 3's container), through one create_run. This tool
proves v21 against v20 (and v17) and refuses unless:
- patch.diff is v20's bytes (79ee7d9d, the rebase packet's, STAGE 1 PASS recorded there);
- the file set is v20's minus REMOVED (v20's seal tool and runner) plus ADDED (v21's runner and this tool);
- every other file is v20's bytes (the packet path read as v20's; RAW files compared as written) or a declared CHANGED file
  whose unified diff against v20 equals tools/v20_to_v21.diff (--write-diff writes it; reviewers read that one file);
- box/run_m0e.sh: the create gate's code is exactly GATE_CODE, between sourcing rp_lib.sh and forking the watchdog, with
  bash's own text of rp_shared_verify_cleanup equal to the shared rp_verify_cleanup's (rp_lib.sh pinned 229f9acb); each of
  the three container starts is v20's line with `create_run "WHAT" ` put in front, and no other `docker run`, `create` or
  `start` exists in any box file; against v20 nothing else changes but v20's gate and run_helper's two v20 record lines
  (removed) and comment lines; stage 3 to the end is v20's but its start line; cleanup() and batch_env.txt v17's;
- box/operator/session.py, remote_preflight.sh, stop_plan.py and every other box file: v20's bytes;
- the 297e54fd manifests re-derived from SGL_REPO's git archive; PREREG_m0e.md names the patch md5, the carried-over GO and
  its conditions, and keeps v20's text after its first line; SESSION_DIFF.md is v20's plus its title and section 21;
- the v1 to v20 packets still match their seals; the tiny-model tools, their ref/ files, client.py and the reused pins
  have their bytes; no __pycache__ or .pyc; every file o+r and every directory o+rx.
Then writes PINS_m0e.md5 (v20's list) and MD5SUMS_m0e (every file except REPORT.md, STAGES.log, DECISIONS.log.t3,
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

V21 = Path(__file__).resolve().parents[1]
REPO = V21.parents[1]
V20 = REPO / "serving/m0e_20261110_v20"
V17 = REPO / "serving/m0e_20261110_v17"
REBASE = REPO / "serving/m0e_rebase_297e54fd_20261110"
REL = V21.relative_to(REPO)
NEW_PATH, OLD_PATH, V17_PATH = "m0e_20261110_v21", "m0e_20261110_v20", "m0e_20261110_v17"
PATCH_MD5 = "79ee7d9d931d8658f699fa49fed5a5e9"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
V20_SEAL = ("ff84c3889536694387229e7d847acf47", "b76631ee7b1508db6905c3ef2b8dd35d", "bcbfef658507a0690e2e29df538369bd")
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
    "serving/m0e_20261110_v20": V20_SEAL}.items()}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5", "DECISIONS.log.t3", "tools/v19_to_v20.diff",
                "tools/v20_to_v21.diff"}
REMOVED = {"tools/seal_v20.py", "tools/run_tests_v20.sh"}
ADDED = {"tools/run_tests_v21.sh", "tools/seal_v21.py"}
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}
CHANGED = {
    "PREREG_m0e.md": "doc: section 0 (v21) ahead of v20's text kept as written",
    "box/operator/SESSION_DIFF.md": "doc: title and section 21 (no session change)",
    "box/run_m0e.sh": "the create gate for every container start: create_run at the helpers', stage 2b's and stage 3's start",
    "tests/test_helper_cleanup.py": "S1-S4 (stage 2b / stage 3 starts, delayed and zero-delay); a streaming proxy; every run labelled, --gpus dropped",
    "tests/test_image_section.py": "the gate's v21 markers",
    "tests/image_dryrun.py": "the gate's v21 markers",
}
GATE_A, GATE_B = "# >>> create gate", "# <<< create gate"
GATE_CODE = [  # the create gate's exact code lines (its comments aside), in order
    'create_state() {  # STATE WHAT: pending | resolved | unresolved, appended to both records; unresolved is final',
    '  [[ "$(wd_get CREATE_STATE)" == unresolved || "$(tail -n 1 "$RESULTS/create_state.txt" 2>/dev/null)" == unresolved* ]] && return 0',
    '  echo "CREATE_STATE=$1" >> "$WD_STATE" && echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ) $2" >> "$RESULTS/create_state.txt"',
    '}',
    'create_resolved() {  # 0 only if neither record names a pending or unresolved start (both empty: none has started)',
    '  local w f',
    '  w="$(wd_get CREATE_STATE)"',
    '  f="$(tail -n 1 "$RESULTS/create_state.txt" 2>/dev/null || true)"',
    '  [[ ( -z "$w" || "$w" == resolved ) && ( -z "$f" || "$f" == "resolved "* ) ]]',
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
    '  if create_resolved; then rp_shared_verify_cleanup "$@"; return; fi',
    '  rm -f "$RESULTS/.cleanup_done" 2>/dev/null || true',
    '  [[ -z "${SCRATCH:-}" || ! -e "${SCRATCH:-}" ]] && sj=true',
    '  printf \'{"verified": false, "by": "%s", "container": "%s", "container_absent": null, "scratch": "%s", "scratch_absent": %s, "checked_utc": "%s"}\\n\' \\',
    '    "$1" "${CNAME:-}" "${SCRATCH:-}" "$sj" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RESULTS/cleanup_receipt.json" 2>/dev/null || true',
    '  return 1',
    '}',
]
V20_GATE_A, V20_GATE_B = "# >>> v20 create gate", "# <<< v20 create gate\n"
V20_RECORDS = {  # run_helper's two v20 record lines, replaced by create_run
    '  create_state pending   # v20: before the client starts (a launcher killed meanwhile leaves it pending)',
    '  if (( rc == 124 || rc == 125 || rc >= 128 )); then create_state unresolved; else create_state resolved; fi   # v20',
}
STARTS = {  # v20's start line (stripped) -> what create_run records for it
    'timeout --signal=KILL "$s" "${DOCKER[@]}" run --rm --pull=never --network none --name "$name" --user "$(id -u):$(id -g)" \\': "helper $name",
    'c2a "$S2B_RUN" "${DOCKER[@]}" run -d --pull=never --name "$C2B" --gpus all --ipc=host --ulimit memlock=-1 \\': "stage2b $C2B",
    'bounded 120 "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \\': "stage3 $CNAME",
}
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


def v20_text(f: str) -> str:
    t = (V20 / f).read_text()
    return t if f in RAW else t.replace(OLD_PATH, NEW_PATH)


def v17_text(f: str) -> str:
    return (V17 / f).read_text().replace(V17_PATH, NEW_PATH)


def recorded_diff() -> str:
    out = io.StringIO()
    out.write(f"# v20 ({OLD_PATH}) -> v21 ({NEW_PATH}): every CHANGED file's unified diff, v20's packet path read as v21's.\n")
    for f in sorted(REMOVED):
        out.write(f"# REMOVED {f}\n")
    for f in sorted(ADDED):
        out.write(f"# ADDED {f}" + (f" md5 {md5(V21 / f)}" if f != "tools/seal_v21.py" else "") + "\n")
    for f in sorted(CHANGED):
        out.write(f"# CHANGED {f}: {CHANGED[f]}\n")
    for f in sorted(CHANGED):
        out.writelines(difflib.unified_diff(v20_text(f).splitlines(keepends=True), (V21 / f).read_text().splitlines(keepends=True),
                                            f"v20/{f}", f"v21/{f}", n=2))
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
    sh, sh20, sh17 = (V21 / "box/run_m0e.sh").read_text(), v20_text("box/run_m0e.sh"), v17_text("box/run_m0e.sh")
    # each start: v20's line with create_run "WHAT" in front, and no other container start in any box file
    want20 = sh20
    for old, what in STARTS.items():
        k = [ln for ln in sh20.splitlines() if ln.strip() == old]
        if len(k) != 1:
            refuse(f"v20's start line not found once: {old[:60]}")
        ind = k[0][:len(k[0]) - len(k[0].lstrip())]
        new = f'{ind}create_run "{what}" {old}'
        if sh.count(new + "\n") != 1:
            refuse(f"box/run_m0e.sh: the start is not v20's line behind create_run: {new[:80]}")
        want20 = want20.replace(k[0] + "\n", new + "\n")
    runs = [ln for ln in sh.splitlines() if '"${DOCKER[@]}" run ' in ln and not ln.lstrip().startswith("#")]
    if len(runs) != 3 or not all(ln.lstrip().startswith('create_run "') for ln in runs):
        refuse(f"box/run_m0e.sh: not exactly the three container starts, each through create_run: {len(runs)}")
    sh_start = re.compile(r'(\bdocker|"\$\{DOCKER\[@\]\}")\s+(create|start|run)\b')
    py_start = re.compile(r'\+\s*\[\s*["\'](create|start|run)["\']')
    for p in sorted((V21 / "box").rglob("*")):
        if p.is_file() and p.suffix in (".sh", ".py"):
            t = p.read_text(errors="replace")
            hits = [ln for ln in t.splitlines() if sh_start.search(ln) and not ln.lstrip().startswith("#")
                    and not ln.lstrip().startswith('create_run "')]
            if hits or ("docker" in t and p.suffix == ".py" and py_start.search(t)):
                refuse(f"{p.relative_to(V21)} may create or start a container outside create_run: {hits[:1]}")
    mark = "# ------------------------------------------------------------------------------------------ 4. stage 3"
    if sh[sh.index(mark):] != want20[want20.index(mark):]:
        refuse("box/run_m0e.sh: the stage 3, cleanup and verdict sections differ from v20's beyond the start line")
    for a, b, what in (("CLEANUP_VERIFIED=0\ncleanup() {", "on_signal()", "cleanup()"),
                       ('{\n  echo "utc=$STAMP"', 'cp "$M0E/PINS_m0e.md5"', "the batch_env.txt block")):
        if cut(sh, a, b) != cut(sh17, a, b):
            refuse(f"box/run_m0e.sh: {what} is not v17's")
    if cut(sh, "helper_gone() {", "run_helper() {") != cut(sh20, "helper_gone() {", "run_helper() {"):
        refuse("box/run_m0e.sh: helper_gone is not v20's")
    gate = cut(sh, GATE_A, GATE_B + "\n")
    if [ln for ln in gate.splitlines() if not ln.lstrip().startswith("#")] != GATE_CODE:
        refuse("box/run_m0e.sh: the create gate's code is not the declared GATE_CODE")
    gate20 = cut(sh20, V20_GATE_A, V20_GATE_B)
    a, b, ops = line_ops(want20, sh)
    dropped = {ln for o in ops if o[0] in ("replace", "delete") for ln in a[o[1]:o[2]] if not ln.lstrip().startswith("#")}
    added = {ln for o in ops if o[0] in ("replace", "insert") for ln in b[o[3]:o[4]] if not ln.lstrip().startswith("#")}
    if not dropped <= set(gate20.splitlines()) | V20_RECORDS or not added <= set(GATE_CODE):
        refuse(f"box/run_m0e.sh vs v20: changes beyond the gate, the records and the starts: "
               f"{sorted(dropped - set(gate20.splitlines()) - V20_RECORDS)[:2]} {sorted(added - set(GATE_CODE))[:2]}")
    if not sh.index('source "$RPB/box/rp_lib.sh"') < sh.index(GATE_A) < sh.index(GATE_B) < sh.index('watchdog $$ "$(proc_start $$)"'):
        refuse("box/run_m0e.sh: the create gate is not between sourcing rp_lib.sh and forking the watchdog")
    probe = ('set -euo pipefail; source serving/m0_20261104_realprobe/box/rp_lib.sh; a="$(declare -f rp_verify_cleanup)"; '
             'eval "$1"; b="$(declare -f rp_shared_verify_cleanup)"; '
             '[[ "${a#rp_verify_cleanup }" == "${b#rp_shared_verify_cleanup }" ]] && declare -f watchdog | grep -q "rp_verify_cleanup watchdog" '
             '&& echo GATE_COPY_IDENTICAL')
    r = subprocess.run(["bash", "-c", probe, "bash", gate], cwd=REPO, capture_output=True, text=True, timeout=30)
    if r.stdout.strip() != "GATE_COPY_IDENTICAL":
        refuse(f"the gate's rp_shared_verify_cleanup is not the shared function's own text ({r.stderr.strip()[-120:]})")


def main() -> int:
    write = "--write-diff" in sys.argv[1:]
    if md5(V21 / "patch.diff") != PATCH_MD5 or (V21 / "patch.diff").read_bytes() != (V20 / "patch.diff").read_bytes() \
            or (V21 / "patch.diff").read_bytes() != (REBASE / "patch.diff").read_bytes():
        refuse("patch.diff is not v20's / the rebase packet's 79ee7d9d")
    if not any(ln.startswith(f"STAGE 1 PASS md5={PATCH_MD5} ") for ln in (REBASE / "STAGES.log").read_text().splitlines()):
        refuse("the rebase packet's STAGES.log has no STAGE 1 PASS for 79ee7d9d")
    for name, w in zip(("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"), V20_SEAL):
        if md5(V20 / name) != w:
            refuse(f"v20's {name} changed")
    have, v20 = files_of(V21), files_of(V20)
    want = (v20 - REMOVED) | ADDED
    if have != want:
        refuse(f"the file set is not v20's - REMOVED + ADDED: extra {sorted(have - want)}, missing {sorted(want - have)}")
    for f in sorted(have - ADDED - set(CHANGED)):
        if (V21 / f).read_bytes() != v20_text(f).encode():
            refuse(f"{f} is not declared CHANGED but differs from v20's (packet path read as v20's)")
    for f in sorted(CHANGED):
        if (V21 / f).read_text() == v20_text(f):
            refuse(f"{f} is declared CHANGED but equals v20's")
    rd = recorded_diff()
    if write:
        (V21 / "tools/v20_to_v21.diff").write_text(rd)
        print(f"wrote tools/v20_to_v21.diff ({len(rd.splitlines())} lines); rerun without --write-diff to seal")
        return 0
    if not (V21 / "tools/v20_to_v21.diff").is_file() or (V21 / "tools/v20_to_v21.diff").read_text() != rd:
        refuse("tools/v20_to_v21.diff is not the diff of the CHANGED files (run --write-diff, review it, then seal)")
    check_launcher()                                                                     # B1: the create gate
    files, links, sums = git_archive_listing()
    if ((V21 / "manifest/297e54fd_files.txt").read_text().splitlines() != files
            or (V21 / "manifest/297e54fd_symlinks.tsv").read_text().splitlines() != links
            or (V21 / "manifest/base_297e54fd.md5").read_text().splitlines() != sums):
        refuse("the 297e54fd manifests are not the git archive's file list, symlinks and md5s")
    pre = (V21 / "PREREG_m0e.md").read_text()
    v20_pre = (V20 / "PREREG_m0e.md").read_text().split("\n", 1)[1]
    if v20_pre not in pre or not all(t in pre for t in (PATCH_MD5, "The GO carries over", "2026-11-10T20:22:59Z", "cap 90 GPU-min",
                                                         "numerics-only exemption", "v16's 20 stage 3 items", "900 s",
                                                         "Carried over to v21, decided")):
        refuse("PREREG_m0e.md lacks v20's text, the patch md5 or the carried-over GO and its conditions")
    sd, sd20 = (V21 / "box/operator/SESSION_DIFF.md").read_text(), v20_text("box/operator/SESSION_DIFF.md")
    i, j = sd.index("## 21. v21"), sd.index("## Unchanged (inherited behaviour")
    back = (sd[:i] + sd[j:]).replace("kept in v14, v16, v17, v18, v19, v20 and v21 (the two", "kept in v14, v16, v17, v18, v19 and v20 (the two")
    if back.split("\n", 1)[1] != sd20.split("\n", 1)[1]:
        refuse("box/operator/SESSION_DIFF.md is not v20's plus its title and section 21")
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
    if any(V21.rglob("__pycache__")) or any(V21.rglob("*.pyc")):
        refuse("a __pycache__ or .pyc is in the packet")
    modes = [str(p.relative_to(V21)) for p in [V21, *V21.rglob("*")]
             if not (p.stat().st_mode & (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))) == (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))]
    if modes:
        refuse(f"files without o+r or directories without o+rx: {modes[:5]}")
    pins = ("".join(f"{md5(V21 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V21 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log", "DECISIONS.log.t3"}
    rows = sorted(str(p.relative_to(V21)) for p in V21.rglob("*") if p.is_file() and str(p.relative_to(V21)) not in skip
                  and not str(p.relative_to(V21)).startswith("tests/out/"))
    (V21 / "MD5SUMS_m0e").write_text("".join(f"{md5(V21 / r)}  ./{r}\n" for r in rows))
    for p in (V21 / "PINS_m0e.md5", V21 / "MD5SUMS_m0e"):
        p.chmod(p.stat().st_mode | stat.S_IROTH)
    for line in (V21 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V21 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V21 / f) == h, f
    n_same = len(have - ADDED - set(CHANGED))
    print(f"patch {PATCH_MD5} (= v20's); {n_same} files = v20's apart from the packet path, {len(CHANGED)} CHANGED "
          f"(tools/v20_to_v21.diff, {len(rd.splitlines())} lines), {len(ADDED)} added, {len(REMOVED)} removed; the create gate "
          f"(GATE_CODE, before the watchdog fork, the shared function's own text kept) at all three container starts, nothing "
          f"else changed, manifests re-derived, docs: all checked; v1-v20 seals intact; PINS {len(OWN) + len(TINY) + len(REUSED)} "
          f"lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V21 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
