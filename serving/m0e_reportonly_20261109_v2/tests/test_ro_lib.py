#!/usr/bin/env python3
"""Host control-flow fixtures for the report-only launcher (box/run_ro.sh + box/ro_lib.sh, the REAL bytes), with stub
commands and a FAKE CLOCK, plus fail-first mutants. No GPU, VM, network or container: every external command the job runs
on the box is a stub in a private PATH (docker, nvidia-smi, sudo, timeout, sleep, date, mktemp, md5sum, python3 for the
probe / pytest / idle guard / fetcher); the summary is the real box/ro_summary.py.

The fake clock (one file): `date +%s` (rp_now) reads it; the `timeout` stub records each bounded command's fake start,
deadline and end, and passes its deadline down; a stub that "runs" D seconds advances the clock by D, or to the innermost
deadline and exits 124 (TERM) / 137 (KILL) like coreutils. A bare `sleep` (rp_lib's watchdog) polls the fake clock, so the
pinned watchdog acts in fake time too. /tmp and /var/tmp are mapped into the fixture dir; a foreign results dir, a foreign
scratch and a foreign container (the main job's name schemes) are planted and must survive (R4).

  python3 -I -B serving/m0e_reportonly_20261109_v2/tests/test_ro_lib.py [--only NAME] [--keep]

Checks per scenario (K1-K6): the exit code; the summary status and findings; a verified cleanup (our containers absent,
our scratch and tree gone) and the planted foreign objects intact; every bounded command ended by HARD_END - 15 (the
watchdog's KILL time) and every observation command by CLEAN_AT; the cleanup started by CLEAN_AT + 5; no fetcher left.
Mutants (fail-first): each re-introduces one known failure pattern (Sol's v15 findings among them) into a copy of the
launcher; each must FAIL at least one of its named scenarios, and the real bytes must pass all of them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PK = HERE.parent
REPO = PK.parents[1]
PKREL = "serving/m0e_reportonly_20261109_v2"
RPBREL = "serving/m0_20261104_realprobe"
REAL_PY = sys.executable
T0 = 1_900_000_000
CUDA_SHA = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
MAIN_IMAGE_ID = "sha256:11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61"
FOREIGN_CTR = "m0e_2725_1794231117"
RESULTS = []

# ------------------------------------------------------------------------------------------ stubs (bash)
COMMON = r'''
REAL=/usr/bin
clk() { cat "$FAKE_CLOCK"; }
setclk() { echo "$1" > "$FAKE_CLOCK.$$"; "$REAL/mv" -f "$FAKE_CLOCK.$$" "$FAKE_CLOCK"; }
has() { [[ ",$FAKE_SCEN," == *",$1,"* ]]; }
delay() { local k="$1" v; v="$(printf '%s\n' "$FAKE_SLOW" | tr ',' '\n' | awk -F: -v k="$k" '$1==k{print $2}' | tail -1)"; echo "${v:-0}"; }
sim() {  # D: run for D fake seconds, or until the innermost timeout's deadline (exit 124 / 137 as coreutils)
  local d="$1" now
  now=$(clk)
  if [[ -n "${FAKE_DEADLINE:-}" ]] && (( now + d > FAKE_DEADLINE )); then setclk "$FAKE_DEADLINE"; exit "${FAKE_RC:-124}"; fi
  setclk $(( now + d ))
}
'''
STUBS = {
"timeout": r'''
sig=TERM
while [[ "${1:-}" == --* ]]; do case "$1" in --signal=*) sig="${1#--signal=}";; esac; shift; done
dur="${1%s}"; shift
now=$(clk); dl=$(( now + dur )); rc=124; [[ "$sig" == KILL ]] && rc=137
if [[ -z "${FAKE_DEADLINE:-}" ]] || (( dl < FAKE_DEADLINE )); then export FAKE_DEADLINE=$dl FAKE_RC=$rc; fi
echo "S $now $dl $*" >> "$FAKE_LOG"
"$@"; r=$?
echo "E $(clk) $r $*" >> "$FAKE_LOG"
exit $r
''',
"sleep": r'''
n="${1%s}"; n="${n%.*}"
if [[ -n "${FAKE_DEADLINE:-}" ]]; then sim "${n:-1}"; exit 0; fi
start=$(clk); real0=$("$REAL/date" +%s)
while :; do
  c=$(clk); [[ "$c" =~ ^[0-9]+$ ]] && (( c >= start + ${n:-1} )) && break
  "$REAL/sleep" 0.05
  (( $("$REAL/date" +%s) - real0 > 120 )) && exit 0
done
''',
"date": r'''
for a in "$@"; do case "$a" in -d|-d*|--date*) exec "$REAL/date" "$@";; esac; done
exec "$REAL/date" -d "@$(clk)" "$@"
''',
"mktemp": r'''
args=()
for a in "$@"; do
  case "$a" in /var/tmp/m0e_*) a="$FAKE_ROOT/var_tmp/${a#/var/tmp/}";; /tmp/m0e_*) a="$FAKE_ROOT/tmp/${a#/tmp/}";; esac
  args+=("$a")
done
sim "$(delay mktemp)"
exec "$REAL/mktemp" "${args[@]}"
''',
"md5sum": r'''
[[ "$*" == *-c* ]] && sim "$(delay md5sum)"     # the -c checks only (rp_lib's own pin check is a plain md5sum)
if [[ "$*" == *PINS.md5* ]] && has md5_hang_real; then echo $$ > "$FAKE_ROOT/md5_child.pid"; exec "$REAL/sleep" 120; fi
exec "$REAL/md5sum" "$@"
''',
"mkdir": r'''
[[ "$*" == *20_companion* ]] && has mkdir_hang_comp && sim 100000
exec "$REAL/mkdir" "$@"
''',
"df": r'''
echo " Avail"; echo " 400G"
''',
"nvidia-smi": r'''
case "$*" in *query-compute-apps*) exit 0;; *query-gpu=name*) echo "NVIDIA H200, 143771 MiB";; esac
''',
"sudo": r'''
[[ "${1:-}" == -n ]] && shift
exec "$@"
''',
"docker": r'''
st="$FAKE_ROOT/docker"; "$REAL/mkdir" -p "$st"
cmd="$1"; shift
case "$cmd" in
  info) exit 0;;
  image) echo "$FAKE_IMAGE_ID"; exit 0;;
  run)
    printf '%s\n' "$*" >> "$FAKE_ROOT/docker_runs.log"
    name=""; while (($#)); do [[ "$1" == --name ]] && name="$2"; shift; done
    sim "$(delay docker_run)"
    if has run_fail; then echo "docker: failed" >&2; exit 125; fi
    echo up > "$st/$name"; echo "id_$name"; exit 0;;
  exec)
    name="$1"; shift
    [[ -e "$st/$name" ]] || { echo "Error: No such container: $name" >&2; exit 1; }
    export FAKE_CTR="$name"
    exec "$@";;
  rm)
    [[ "${1:-}" == -f ]] && shift
    name="$1"
    if has rm_hang && [[ "$name" == m0e_ro_dec_* ]]; then sim 100000; fi
    sim "$(delay docker_rm)"
    sim 1; "$REAL/rm" -f "$st/$name"; exit 0;;
  ps)
    has ps_fail && { echo "Cannot connect to the Docker daemon" >&2; exit 1; }
    f=""; while (($#)); do [[ "$1" == --filter ]] && f="$2"; shift; done
    if [[ "$f" == name=^*\$ ]]; then n="${f#name=^}"; n="${n%\$}"; [[ -e "$st/$n" ]] && echo "id_$n"
    else pat="${f#name=}"; for x in "$st"/*; do b="$(basename "$x")"; [[ "$b" == *"$pat"* ]] && echo "id_$b"; done; fi
    exit 0;;
esac
exit 0
''',
"python3": r'''
case "$*" in
  *ro_summary.py*) exec "$FAKE_PY" "$@";;
  *idle_guard.py\ start*) has guard_fail && { echo "refusing" >&2; exit 1; }
    res="$(printf '%s\n' "$@" | awk 'f{print; exit} $0=="start"{f=1}')"; echo '{"fake": true}' > "$res/idle_guard.json"
    if has refresher_lingers; then ( exec -a refresher_stub "$REAL/sleep" 120 ) & echo $! > "$FAKE_ROOT/refresher.pid"; fi
    exit 0;;
  *idle_guard.py*) exit 0;;
  *hfrange.py\ fetch*)
    sd=""; for ((i=1;i<=$#;i++)); do [[ "${!i}" == --state-dir ]] && { j=$((i+1)); sd="${!j}"; }; done
    s="$(cat /proc/$$/stat)"; s="${s##*) }"; set -- $s
    echo "$$ ${20}" > "$sd/fetcher.pid"
    if has fetch_hang; then echo '{"status": "running"}' > "$sd/fetch_state.json"; exec "$REAL/sleep" 300; fi
    echo '{"status": "complete", "items_done": 110, "items_total": 110, "bytes_used": 18119479296, "elapsed_s": 62.1}' > "$sd/fetch_state.json"
    exit 0;;
  *"import hashlib, sglang"*) sim 3; if has wrong_sha; then echo 0000; else echo "$FAKE_CUDA_SHA"; fi; exit 0;;
  *"import glob"*) sim 3; echo "ROOT /root/.cache/torch_extensions"; echo CHECKED; exit 0;;
  *ro_probe.py*) exec "$FAKE_PY" "$FAKE_PROBE" "$@";;
  *"import pytest"*) sim 2; if has no_pytest; then echo "ModuleNotFoundError: No module named 'pytest'" >&2; exit 1; fi; echo 8.3.4; exit 0;;
  *"-m pytest"*) exec "$FAKE_PY" "$FAKE_PYTEST" "$@";;
esac
exec "$FAKE_PY" "$@"
''',
}
TREE_STUB = r'''#!/usr/bin/env bash
# stub of box/ro_tree.sh (fixtures): runs for $FAKE_TREE_S fake seconds; tree_fail exits 3
source "$FAKE_COMMON"
sim "${FAKE_TREE_S:-15}"
has tree_fail && { echo "the patch does not apply" >&2; exit 3; }
mkdir -p "$1/python" "$1/test"; echo ok > "$1/python/x"
echo 8c74d628c594bf6cc44854312005b360 > "$2/tree_patch_md5.txt"
'''
# python stubs (run by the real interpreter through the python3 stub)
PROBE_STUB = r'''
import json, os, sys, time, random
from pathlib import Path
sc = set(os.environ["FAKE_SCEN"].split(","))
def setclk(v):   # atomic, as the bash stubs' setclk (a reader never sees a half-written clock)
    t = os.environ["FAKE_CLOCK"] + f".{os.getpid()}"; open(t, "w").write(str(v)); os.replace(t, os.environ["FAKE_CLOCK"])
def sim(d):
    now = int(open(os.environ["FAKE_CLOCK"]).read()); dl = os.environ.get("FAKE_DEADLINE")
    if dl and now + d > int(dl):
        setclk(dl); sys.exit(int(os.environ.get("FAKE_RC", "124")))
    setclk(now + d)
a = sys.argv; out = Path(a[a.index("--out") + 1]); (out / "items").mkdir(parents=True, exist_ok=True)
plan = [it for it in json.load(open(os.environ["FAKE_ITEMS"]))["items"] if it["part"] == "B"]
res = {"stage": "decode", "started_utc": "x", "schema": "m0e_ro_decode_v2",
       "configs_md5": {"config.json": "961e27a14f54d7b350f56d8f9fec5512", "hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0"},
       "cuda_sha256": os.environ["FAKE_CUDA_SHA"],
       "main_bounds": [0.13, 0.0027], "items_planned": [it["tag"] for it in plan], "items_done": [], "items_failed": [],
       "started_epoch": 1.0, "build": {"family": "SC6", "defines": ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"],
       "name": "sgl_muse_wgs_moe_738f2613_sc6_sm90a", "seconds": 53.5}}
def save(): (out / "stage_decode.json").write_text(json.dumps(res))
if "probe_real_hang" in sc:
    save(); time.sleep(300)
sim(60); save()
rnd = random.Random(5)
if "fetch_hang" in sc:   # the real probe waits for the data until its budget, then records every item as failed
    sim(int(float(a[a.index("--budget-s") + 1])) - 60)
    res["items_failed"] = [{"item": it["tag"], "why": "ERROR RuntimeError: NO DATA: the item's fetched data is not on the scratch"} for it in plan]
    res["status"] = "DONE"; res["ended_utc"] = "x"; save(); sys.exit(0)
for n, it in enumerate(plan):
    if "probe_hang" in sc: sim(100000)
    if "probe_crash" in sc and n == 5: sys.exit(134)
    sim(2 if "probe_slow" not in sc else 30)
    rows = {}
    for T in (1, 8):
        r = {"T": T, "calls": 32, "finite": True, "per_expert": {"bias": [rnd.uniform(0, .2) for _ in range(32)],
             "excess": [rnd.uniform(0, 4e-3) for _ in range(32)]}, "pooled": {"bias": 0.02, "excess": 3e-4}, "error": None}
        if "cuda_error" in sc:
            r = {"T": T, "calls": 32, "finite": None, "per_expert": None, "pooled": None, "error": "AcceleratorError: CUDA error: an illegal memory access"}
        if "nonfinite" in sc and T == 1:
            r["finite"] = False
        rows[f"t{T}"] = r
    rec = {"item": it["tag"], "layer": it["layer"], "rank": it["rank"], "build": "SC6", "ext": "sgl_muse_wgs_moe_738f2613_sc6_sm90a",
           "decode_rows": rows, "seconds": 1.1, "utc": "x"}
    (out / "items" / f"{it['tag']}.json").write_text(json.dumps(rec)); res["items_done"].append(it["tag"]); save()
    print(f"{it['tag']}: done 1.1s", flush=True)
res["status"] = "DONE"; res["ended_utc"] = "x"; save()
'''
PYTEST_STUB = r'''
import importlib.util, json, os, sys, time
sc = set(os.environ["FAKE_SCEN"].split(","))
def setclk(v):
    t = os.environ["FAKE_CLOCK"] + f".{os.getpid()}"; open(t, "w").write(str(v)); os.replace(t, os.environ["FAKE_CLOCK"])
def sim(d):
    now = int(open(os.environ["FAKE_CLOCK"]).read()); dl = os.environ.get("FAKE_DEADLINE")
    if dl and now + d > int(dl):
        setclk(dl); sys.exit(int(os.environ.get("FAKE_RC", "124")))
    setclk(now + d)
spec = importlib.util.spec_from_file_location("ce", os.environ["FAKE_EVIDENCE"]); CE = importlib.util.module_from_spec(spec); spec.loader.exec_module(CE)
inv = json.load(open(os.environ["FAKE_INVENTORY"]))
a = sys.argv; xml = next(x.split("=", 1)[1] for x in a if x.startswith("--junitxml="))
gpu = any(x.endswith("test_muse_spark_wgs.py") for x in a)
planned, outcomes = (inv["gpu"], {}) if gpu else (inv["cpu"], {})
if not gpu:
    if "cpu_hang" in sc: sim(100000)
    sim(15)
else:
    if "gpu_real_hang" in sc: time.sleep(30)
    if "gpu_hang" in sc: sim(100000)
    sim(400)
    if "gpu_fail" in sc: outcomes = {x: "failed" for x in planned[:2]}
    if "gpu_count" in sc: outcomes = {x: "skipped" for x in planned[-6:]}
log, junit, rc = CE.evidence(planned, outcomes, xml_name=os.path.basename(xml))
sys.stdout.write(log)
if gpu and "gpu_nojunit" in sc: sys.exit(rc)
open(xml, "w").write(junit)
sys.exit(rc)
'''

# ------------------------------------------------------------------------------------------ mutants (fail-first)
MUTANTS = {
    "M1_no_final_reserve": ("run_ro.sh", "CLEAN_AT=$(( HARD_END - RO_FINAL_RESERVE ))", "CLEAN_AT=$(( HARD_END - 1 ))",
                            "the cleanup and summary are not reserved first"),
    "M2_stale_left_unclipped": ([("ro_lib.sh", "  c=$(( end - $(rp_now) - 1 ))\n  (( c > cap + RO_KILL_MARGIN ))", "  c=999999\n  (( c > cap + RO_KILL_MARGIN ))"),
                                 ("ro_lib.sh", "  cap=$(( work - $(rp_now) - RO_KILL_MARGIN - 1 ))\n  (( cap > RO_COMP_GPU_CAP ))",
                                  "  cap=$(( left - RO_KILL_MARGIN - 1 ))\n  (( cap > RO_COMP_GPU_CAP ))")],
                                "Sol v15 finding 2 (second half): a cap from a stale `left`, not clipped to the absolute deadline"),
    "M10_unbounded_step_io": ([("ro_lib.sh", '  ro_t "$CLEAN_AT" 5 mkdir -p "$d" || { ro_log "companion: could not create $d"; return 0; }',
                                '  mkdir -p "$d" || { ro_log "companion: could not create $d"; return 0; }')],
                              "Sol v15 finding 2 (first half): step I/O (here mkdir) without a timeout"),
    "M11_decode_mounts_the_repo": ([("ro_lib.sh", '-v "$REPO/$PK:$REPO/$PK:ro" -v "$REPO/$RPB:$REPO/$RPB:ro"', '-v "$REPO:$REPO:ro"')],
                                   "the decode container sees the whole repo, the box's other results (the main job's) among them"),
    "M12_kill_only_the_leader_no_sweep": ([("ro_lib.sh", '    ro_sess_kill "$RO_CHILD"\n', '    kill -KILL "$RO_CHILD" 2>/dev/null\n'),
                                          ("ro_lib.sh", '  ro_sweep main "$ce"', '  SESS_OK=1')],
                                         "Sol's blocker 1 as in the first packet: the cleanup KILLs only the running step's leader and never sweeps"),
    "M13_child_not_in_its_own_session": ([("ro_lib.sh", '  setsid timeout --signal=KILL "$c" "$@" > "$out" 2>&1 &', '  timeout --signal=KILL "$c" "$@" > "$out" 2>&1 &')],
                                         "R6: a step's command runs outside its own recorded session, so the sweep cannot see its grandchildren"),
    "M3_wide_scratch_delete": ("ro_lib.sh", '  ro_t "$end" 20 rm -rf "$SCRATCH" 2>/dev/null', '  ro_t "$end" 20 rm -rf "$(dirname "$SCRATCH")"/m0e_* 2>/dev/null',
                               "R4: deletes by pattern, not by the recorded name"),
    "M4_containers_by_pattern": ("ro_lib.sh", '    ro_scratch_remove "$ce"\n',
                                 '    for x in $("${DOCKER[@]}" ps -a -q --filter name=m0e_ | sed s/^id_//); do "${DOCKER[@]}" rm -f "$x" >/dev/null 2>&1; done\n    ro_scratch_remove "$ce"\n',
                                 "R4: removes containers by a name pattern"),
    "M5_no_companion_reserve": ("ro_lib.sh", "  (( end > lim )) && end=$lim\n", "",
                                "R2: the decode step does not leave the companion its minimum window"),
    "M6_no_teardown_reserve": ("ro_lib.sh", "  work=$(( end - RO_DEC_TEARDOWN ))                   # R2", "  work=$end  # R2",
                               "R2: the decode step's teardown is not reserved inside its window"),
    "M7_foreground_long_commands": ("ro_lib.sh", '    > "$d/$name.log" 2>&1 &\n  RO_CHILD=$!\n  ro_sess_rec "$RO_CHILD" "exec:$name"\n  wait "$RO_CHILD"\n',
                                    '    > "$d/$name.log" 2>&1\n  RO_CHILD=""\n  (exit $?)\n',
                                    "R5: a TERM waits for the running container command"),
    "M8_companion_ignores_decode_container": ("ro_lib.sh", '  if [[ -n "$DEC_NAME" && "$(cat "$RESULTS/10_decode/container_final.txt" 2>/dev/null)" != absent ]]; then',
                                              '  if false; then', "the companion starts while the decode container may hold the GPU"),
    "M9_failed_inventory_as_absent": ("ro_lib.sh", '  if out="$(ro_t "$end" 10 "${DOCKER[@]}" ps -a -q --filter "name=^${n}\\$" 2>/dev/null)" && [[ -z "$out" ]]; then',
                                      '  out="$(ro_t "$end" 10 "${DOCKER[@]}" ps -a -q --filter "name=^${n}\\$" 2>/dev/null)"; if [[ -z "$out" ]]; then',
                                      "Sol v15 finding 1's pattern: a failed inventory command's status is ignored"),
}


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:600]}]" if detail and not cond else ""), flush=True)
    return bool(cond)


def build_world(td: Path, mutant=None, tree_grandchild=False) -> Path:
    fake = td / "repo"
    box = fake / PKREL / "box"
    box.mkdir(parents=True)
    for n in ("run_ro.sh", "ro_lib.sh", "ro_summary.py"):
        shutil.copy2(PK / "box" / n, box / n)
    (box / "ro_probe.py").write_text("raise SystemExit('the stub dispatch runs instead')\n")
    (box / "idle_guard.py").write_text("raise SystemExit('the stub dispatch runs instead')\n")
    (box / "ro_tree.sh").write_text(TREE_STUB if not tree_grandchild else
                                    "#!/bin/bash\n# Sol's reproduction: an ordinary tree-building shell running a foreground child\n"
                                    "bash -c 'echo $$ > \"$FAKE_ROOT/tree_child.pid\"; exec /usr/bin/sleep 120'\necho done\n")
    (fake / PKREL / "manifest").mkdir()
    for n in ("items.json", "fetch_plan.json", "companion_inventory.json"):
        shutil.copy2(PK / "manifest" / n, fake / PKREL / "manifest" / n)
    shutil.copy2(PK / "patch.diff", fake / PKREL / "patch.diff")
    rp = fake / RPBREL
    (rp / "box").mkdir(parents=True)
    (rp / "manifest").mkdir()
    shutil.copy2(REPO / RPBREL / "box/rp_lib.sh", rp / "box/rp_lib.sh")
    (rp / "box/hfrange.py").write_text("raise SystemExit('stub')\n")
    (rp / "manifest/PINNED_MANIFEST.json").write_text("{}\n")
    (fake / "serving/sglang/python/sglang").mkdir(parents=True)
    (fake / "serving/sglang/python/sglang/__init__.py").write_text("")
    subprocess.run("md5sum serving/sglang/python/sglang/__init__.py > " + RPBREL + "/manifest/sglang_base_tree.md5", shell=True, cwd=fake, check=True)
    if mutant:
        edits = MUTANTS[mutant][0]
        if isinstance(edits, str):
            edits = [MUTANTS[mutant][:3]]
        for f, a, b in edits:
            p = box / f
            s = p.read_text()
            assert s.count(a) >= 1, (mutant, "pattern not found", a[:60])
            p.write_text(s.replace(a, b))
    subprocess.run("cd " + PKREL + " && find box manifest patch.diff -type f | LC_ALL=C sort | xargs md5sum > MD5SUMS && "
                   "find box manifest patch.diff -type f | LC_ALL=C sort | sed 's#^#" + PKREL + "/#' | (cd ../.. && xargs md5sum) > PINS.md5",
                   shell=True, cwd=fake, check=True)
    (fake / "h200/results").mkdir(parents=True)
    foreign = fake / "h200/results/m0e_20261109T130658Z_FOREIGN"
    foreign.mkdir()
    (foreign / "VERDICTS.md").write_text("the main job's\n")
    for d in ("var_tmp/m0e_weights_FOREIGN", "tmp", "docker"):
        (td / d).mkdir(parents=True, exist_ok=True)
    (td / "var_tmp/m0e_weights_FOREIGN/w.bin").write_text("x")
    (td / "docker" / FOREIGN_CTR).write_text("up\n")
    bindir = td / "bin"
    bindir.mkdir()
    (td / "common.sh").write_text(COMMON)
    for name, body in STUBS.items():
        (bindir / name).write_text("#!/usr/bin/env bash\nsource \"$FAKE_COMMON\"\n" + body)
        (bindir / name).chmod(0o755)
    (td / "probe_stub.py").write_text(PROBE_STUB)
    (td / "pytest_stub.py").write_text(PYTEST_STUB)
    (td / "clock").write_text(str(T0))
    (td / "op").mkdir()
    return fake


def run(name, *, scen=(), slow="", launch=104, tree_s=15, mutant=None, signal_after=None, keep=False, tree_grandchild=False,
        real_timeout=False, signal_on=None):
    td = Path(tempfile.mkdtemp(prefix="ro_lib_", dir=os.environ.get("TMPDIR")))
    fake = build_world(td, mutant, tree_grandchild=tree_grandchild)
    if real_timeout:   # Sol's reproduction: GNU timeout itself (its own process group), not the fake-clock stub
        (td / "bin/timeout").unlink()
        (td / "bin/timeout").symlink_to("/usr/bin/timeout")
    hard_end = T0 + 1170 - launch
    env = {"PATH": f"{td / 'bin'}:/usr/bin:/bin", "HOME": str(td), "LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1", "FAKE_CLOCK": str(td / "clock"),
           "FAKE_LOG": str(td / "timeouts.log"), "FAKE_ROOT": str(td), "FAKE_SCEN": ",".join(scen), "FAKE_SLOW": slow,
           "FAKE_COMMON": str(td / "common.sh"), "FAKE_PY": REAL_PY, "FAKE_PROBE": str(td / "probe_stub.py"),
           "FAKE_PYTEST": str(td / "pytest_stub.py"), "FAKE_ITEMS": str(PK / "manifest/items.json"), "FAKE_CUDA_SHA": CUDA_SHA,
           "FAKE_IMAGE_ID": MAIN_IMAGE_ID, "FAKE_TREE_S": str(tree_s), "FAKE_EVIDENCE": str(HERE / "companion_evidence.py"),
           "FAKE_INVENTORY": str(PK / "manifest/companion_inventory.json")}
    t0 = time.time()
    p = subprocess.Popen(["bash", f"{PKREL}/box/run_ro.sh", "--hard-end-epoch", str(hard_end), "--op-dir", str(td / "op"), "--fix-perms"],
                         cwd=fake, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    t_sig = None
    if signal_on is not None:      # TERM as soon as the named stub has started its real child
        end = time.monotonic() + 30
        while not (td / signal_on).exists() and time.monotonic() < end and p.poll() is None:
            time.sleep(0.02)
        time.sleep(0.2)
        signal_after = 0
    if signal_after is not None:
        time.sleep(signal_after)
        t_sig = time.time()
        os.kill(p.pid, signal.SIGTERM)
    try:
        out, _ = p.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
    rc = p.returncode
    real_s = time.time() - (t_sig or t0)
    leftovers = subprocess.run(["ps", "-e", "-o", "pgid=,args="], capture_output=True, text=True).stdout
    fetchers = [ln for ln in leftovers.splitlines() if ln.split(None, 1)[0] == str(p.pid) and "sleep 300" in ln]
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    # K9's evidence, read BEFORE the group is killed: every recorded session's live processes, and the named child
    def live(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            return False
    sess = []
    for f in list(fake.glob("h200/results/m0e_ro_*/host_sessions.txt")) + list((td / "tmp").glob("m0e_ro_sess_*")):
        sess += [ln.split()[0] for ln in f.read_text().splitlines() if ln.split()]
    in_sess = []
    for st in Path("/proc").glob("[0-9]*/stat"):
        try:
            f = st.read_text().rsplit(") ", 1)[1].split()
        except (OSError, IndexError):
            continue
        if f[3] in sess and f[0] != "Z":
            in_sess.append((st.parent.name, f[3]))
    children = {n: (int((td / n).read_text()), live(int((td / n).read_text()))) for n in ("tree_child.pid", "md5_child.pid", "refresher.pid") if (td / n).exists()}
    for n, (pid, alive) in children.items():
        if alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    res = sorted((fake / "h200/results").glob("m0e_ro_*"))
    w = {"rc": rc, "out": out.decode(errors="replace"), "td": td, "fake": fake, "hard_end": hard_end, "clean_at": hard_end - 200,
         "res": res[0] if res else None, "real_s": real_s, "fetchers_left": fetchers}
    w["report"] = json.loads((w["res"] / "report.json").read_text()) if w["res"] and (w["res"] / "report.json").exists() else None
    w["cmds"] = parse_log(td / "timeouts.log")
    w["containers_left"] = sorted(x.name for x in (td / "docker").iterdir() if x.name != FOREIGN_CTR)
    w["foreign_ok"] = ((td / "docker" / FOREIGN_CTR).exists() and (td / "var_tmp/m0e_weights_FOREIGN/w.bin").exists()
                       and (fake / "h200/results/m0e_20261109T130658Z_FOREIGN/VERDICTS.md").exists())
    w["ours_left"] = sorted(str(x.relative_to(td)) for x in list((td / "var_tmp").glob("m0e_ro_*")) + list((td / "tmp").glob("m0e_ro_tree_*")))
    w["keep"] = keep
    w["sessions"], w["in_sessions"], w["children"] = sess, in_sess, children
    w["tmp_left"] = sorted(x.name for x in (td / "tmp").glob("m0e_ro_sess_*"))
    return w


def parse_log(p: Path) -> list:
    """[(start, deadline, end, rc, args)] of every bounded command (the timeout stub's S / E lines, matched in order)."""
    rows, open_ = [], []
    if not p.exists():
        return rows
    for line in p.read_text().splitlines():
        parts = line.split(" ", 3)
        if parts[0] == "S":
            open_.append([int(parts[1]), int(parts[2]), None, None, parts[3] if len(parts) > 3 else ""])
        elif parts[0] == "E":
            args = parts[3] if len(parts) > 3 else ""
            for r in reversed(open_):
                if r[2] is None and r[4] == args:
                    r[2], r[3] = int(parts[1]), int(parts[2])
                    break
    for r in open_:
        rows.append(tuple(r))
    return rows


OBS = re.compile(r"^docker run|ro_probe\.py|-m pytest|import pytest|import hashlib|import glob")   # observation commands


def judge(name, w, *, rc, status, findings=(), verified=True, comp_ran=None, dec_ran=None, real_max=None, n_findings=None,
          none_with=(), allow_unended=False, report=True, child=None):
    rep = w["report"] or {}
    F = rep.get("findings", [])
    ce, he = w["clean_at"], w["hard_end"]
    late = [(c[2] - T0 if c[2] else None, c[4][:80]) for c in w["cmds"] if c[2] is not None and c[2] > he - 15]
    obs_late = [(c[2] - T0, c[4][:80]) for c in w["cmds"] if c[2] is not None and OBS.search(c[4]) and c[2] > ce]
    unended = [] if allow_unended else [c[4][:80] for c in w["cmds"] if c[2] is None and "sleep 300" not in c[4]]
    cs = None
    if w["res"] and (w["res"] / "cleanup_started_utc.txt").exists():
        cs = int(subprocess.run(["/usr/bin/date", "-u", "-d", (w["res"] / "cleanup_started_utc.txt").read_text().strip(), "+%s"],
                                capture_output=True, text=True).stdout)
    ok = True
    k9 = not w["in_sessions"] and (child is None or (child in w["children"] and not w["children"][child][1])) and not w["tmp_left"]
    ok &= check(f"{name} K9 no process of any recorded host session is alive after the launcher ended"
                + (f", the step's real child ({child}) included" if child else "") + "; the session record removed", k9,
                (w["in_sessions"][:5], w["children"], w["tmp_left"], w["out"][-600:]))
    if not report:   # refused before its results dir: no summary, nothing created, nothing of ours left
        ok &= check(f"{name} K2 refused before any results dir: no summary, no container, no scratch or tree of ours",
                    w["res"] is None and not w["containers_left"] and not w["ours_left"] and w["foreign_ok"],
                    (w["res"], w["containers_left"], w["ours_left"], w["out"][-800:]))
        ok &= check(f"{name} K1 exit code {rc}", w["rc"] == rc, (w["rc"], w["out"][-800:]))
        if not w["keep"]:
            shutil.rmtree(w["td"], ignore_errors=True)
        return ok
    ok &= check(f"{name} K1 exit code {rc}", w["rc"] == rc, (w["rc"], w["out"][-1500:]))
    ok &= check(f"{name} K2 summary {status}" + (f" with findings {list(findings)}" if findings else "")
                + (f", exactly {n_findings} findings" if n_findings is not None else "") + (f", none about {list(none_with)}" if none_with else ""),
                rep.get("status") == status and rep.get("verdict", "x") is None and all(any(f in x for x in F) for f in findings)
                and (n_findings is None or len(F) == n_findings) and not [x for x in F for n in none_with if n in x],
                (rep.get("status"), F))
    if verified:
        ok &= check(f"{name} K3 cleanup verified: our containers, scratch and tree gone; the foreign objects intact",
                    rep.get("cleanup", {}).get("verified") is True and not w["containers_left"] and not w["ours_left"] and w["foreign_ok"],
                    (rep.get("cleanup"), w["containers_left"], w["ours_left"], w["foreign_ok"]))
    else:
        ok &= check(f"{name} K3 cleanup NOT verified, as it must not be; our scratch and tree gone; the foreign objects intact",
                    rep.get("cleanup", {}).get("verified") is False and not w["ours_left"] and w["foreign_ok"],
                    (rep.get("cleanup"), w["ours_left"], w["foreign_ok"]))
    ok &= check(f"{name} K4 every bounded command ended by HARD_END - 15, every observation command by CLEAN_AT",
                not late and not obs_late and not unended, {"late": late[:4], "obs_late": obs_late[:4], "unended": unended[:4]})
    ok &= check(f"{name} K5 the cleanup started by CLEAN_AT + 5 and no fetcher is left", cs is not None and cs <= ce + 5 and not w["fetchers_left"],
                (None if cs is None else cs - T0, ce - T0, w["fetchers_left"]))
    comp = (rep.get("companion") or {}).get("outcome") or ""
    dec = (rep.get("decode") or {}).get("outcome") or ""
    if comp_ran is not None:
        ok &= check(f"{name} K6 companion {'ran' if comp_ran else 'not run'}", comp.startswith("ran:") == comp_ran, comp)
    if dec_ran is not None:
        ok &= check(f"{name} K6 decode {'ran' if dec_ran else 'not run'}", dec.startswith("ran:") == dec_ran, dec)
    runs = (w["td"] / "docker_runs.log").read_text().splitlines() if (w["td"] / "docker_runs.log").exists() else []
    srcs = {r_.split("--name ")[1].split()[0]: re.findall(r"-v (\S+?):", r_) for r_ in runs}
    res_ = str(w["res"]) if w["res"] else "<none>"
    allowed = {"m0e_ro_dec": {f"{w['fake']}/{PKREL}", f"{w['fake']}/{RPBREL}", f"{res_}/10_decode", f"{res_}/fetch"},
               "m0e_ro_comp": {f"{res_}/20_companion"}}
    bad_m = [(n, v) for n, vs in srcs.items() for v in vs if v not in allowed["m0e_ro_dec" if n.startswith("m0e_ro_dec") else "m0e_ro_comp"]
             and not re.search(r"/(tmp|var_tmp)/m0e_ro_(tree|weights)_", v)]
    ok &= check(f"{name} K8 the containers mount only this packet, the realprobe dir, their own record dir, the fetch state, the "
                "tree and the scratch: never the repo root or another results dir", not bad_m, bad_m)
    if real_max is not None:
        ok &= check(f"{name} K7 the cleanup and exit came {w['real_s']:.1f} s after the TERM (at most {real_max} s)", w["real_s"] <= real_max, w["real_s"])
    if not w["keep"]:
        shutil.rmtree(w["td"], ignore_errors=True)
    return ok


SCENARIOS = {
    "S0_normal": dict(run={}, judge=dict(rc=0, status="COMPLETE", n_findings=0, comp_ran=True, dec_ran=True)),
    "S1_launch_at_240": dict(run=dict(launch=240), judge=dict(rc=0, status="COMPLETE", n_findings=0, comp_ran=True, dec_ran=True)),
    "S2_launch_at_the_300_cutoff": dict(run=dict(launch=300), judge=dict(rc=3, status="INCOMPLETE", findings=("decode rows NOT RUN",),
                                                                          none_with=("companion",), comp_ran=True, dec_ran=False)),
    "D1_decode_crash": dict(run=dict(scen=("probe_crash",)), judge=dict(rc=3, status="INCOMPLETE", findings=("decode process exit 134",), comp_ran=True)),
    "D2_decode_hang": dict(run=dict(scen=("probe_hang",)), judge=dict(rc=3, status="INCOMPLETE", findings=("decode process TIMED OUT",),
                                                                      none_with=("companion",), comp_ran=True)),
    "D2b_decode_hang_launch_at_240": dict(run=dict(scen=("probe_hang",), launch=240),
                                          judge=dict(rc=3, status="INCOMPLETE", findings=("decode process TIMED OUT",), none_with=("companion",), comp_ran=True)),
    "D3_cuda_error": dict(run=dict(scen=("cuda_error",)), judge=dict(rc=3, status="INCOMPLETE", findings=("ERROR AcceleratorError",), comp_ran=True)),
    "D4_nonfinite": dict(run=dict(scen=("nonfinite",)), judge=dict(rc=0, status="COMPLETE", findings=("NON-FINITE",), comp_ran=True)),
    "C1_gpu_fail": dict(run=dict(scen=("gpu_fail",)), judge=dict(rc=0, status="COMPLETE", findings=("GPU test FAILED: pytest exit 1", "2 failed, 0 errors"))),
    "C2_gpu_timeout": dict(run=dict(scen=("gpu_hang",)), judge=dict(rc=3, status="INCOMPLETE", findings=("GPU test TIMED OUT",))),
    "C3_gpu_no_junit": dict(run=dict(scen=("gpu_nojunit",)), judge=dict(rc=3, status="INCOMPLETE", findings=("JUnit: no JUnit file",))),
    "C4_no_pytest": dict(run=dict(scen=("no_pytest",)), judge=dict(rc=3, status="INCOMPLETE", findings=("pytest is not importable",), comp_ran=False)),
    "C5_gpu_six_skipped": dict(run=dict(scen=("gpu_count",)), judge=dict(rc=0, status="COMPLETE", findings=("6 of 141 skipped",))),
    "X1_decode_container_rm_hangs": dict(run=dict(scen=("rm_hang",)),
                                         judge=dict(rc=6, status="INCOMPLETE", findings=("not confirmed removed",), verified=False, comp_ran=False)),
    "X2_inventory_fails": dict(run=dict(scen=("ps_fail",)),
                               judge=dict(rc=6, status="INCOMPLETE", findings=("not confirmed removed",), verified=False, comp_ran=False)),
    "X3_sol_slow_setup": dict(run=dict(slow="md5sum:30,mktemp:2", tree_s=100000),
                              judge=dict(rc=3, status="INCOMPLETE", findings=("the tree was not built",), comp_ran=False, dec_ran=False)),
    "X3b_setup_slower_than_its_cap": dict(run=dict(slow="md5sum:59", tree_s=15), judge=dict(rc=2, status=None, report=False)),
    "X4_everything_at_its_cap": dict(run=dict(scen=("probe_hang", "cpu_hang", "gpu_hang"), slow="docker_run:29", tree_s=110),
                                     judge=dict(rc=3, status="INCOMPLETE", findings=("decode process TIMED OUT", "CPU test TIMED OUT", "GPU test TIMED OUT"))),
    "X5_fetch_never_ends": dict(run=dict(scen=("fetch_hang",)), judge=dict(rc=3, status="INCOMPLETE", findings=("weight fetch status 'running'", "NO DATA"),
                                                                           none_with=("companion",), comp_ran=True)),
    "X6_wrong_cuda": dict(run=dict(scen=("wrong_sha",)), judge=dict(rc=3, status="INCOMPLETE", findings=("assembled CUDA is not the patch's",), comp_ran=True, dec_ran=False)),
    "X7_tree_fails": dict(run=dict(scen=("tree_fail",)), judge=dict(rc=3, status="INCOMPLETE", findings=("the tree was not built",), comp_ran=False, dec_ran=False)),
    "X8_companion_mkdir_hangs": dict(run=dict(scen=("mkdir_hang_comp",)),
                                     judge=dict(rc=3, status="INCOMPLETE", findings=("companion: the step left no outcome record",), comp_ran=False)),
    "G1_idle_guard_refuses": dict(run=dict(scen=("guard_fail",)), judge=dict(rc=2, status="INCOMPLETE", comp_ran=False)),
    "T1_real_TERM_during_the_gpu_test": dict(run=dict(scen=("gpu_real_hang",), signal_after=4.0),
                                             judge=dict(rc=143, status="INCOMPLETE", real_max=8, allow_unended=True)),
    # v2 (Sol's blocker 1): a TERM while the host tree builder's foreground grandchild runs, with REAL GNU timeout (Sol's
    # reproduction), then with the stub timeout; and a TERM during the very first pin check, before any results dir
    "T2_sol_TERM_during_the_tree_real_timeout": dict(run=dict(tree_grandchild=True, real_timeout=True, signal_on="tree_child.pid"),
                                                     judge=dict(rc=143, status="INCOMPLETE", allow_unended=True, real_max=8, child="tree_child.pid",
                                                                findings=("killed the interrupted step's session at once",))),
    "T2b_TERM_during_the_tree_stub_timeout": dict(run=dict(tree_grandchild=True, signal_on="tree_child.pid"),
                                                  judge=dict(rc=143, status="INCOMPLETE", allow_unended=True, real_max=8, child="tree_child.pid")),
    "T3_TERM_during_the_first_pin_check": dict(run=dict(scen=("md5_hang_real",), real_timeout=True, signal_on="md5_child.pid"),
                                               judge=dict(rc=143, status=None, report=False, child="md5_child.pid", real_max=8)),
    "X10_a_refresher_that_outlives_its_stop": dict(run=dict(scen=("refresher_lingers",)),
                                                   judge=dict(rc=0, status="COMPLETE", findings=("the cleanup killed leftover host process(es)",), child="refresher.pid")),
}
# each mutant must fail at least one of these scenarios (and the real bytes pass all of them)
FAIL_FIRST = {
    "M1_no_final_reserve": ("X4_everything_at_its_cap",),
    "M2_stale_left_unclipped": ("X4_everything_at_its_cap",),
    "M10_unbounded_step_io": ("X8_companion_mkdir_hangs",),
    "M11_decode_mounts_the_repo": ("S0_normal",),
    "M12_kill_only_the_leader_no_sweep": ("T2_sol_TERM_during_the_tree_real_timeout",),
    "M13_child_not_in_its_own_session": ("T2_sol_TERM_during_the_tree_real_timeout",),
    "M3_wide_scratch_delete": ("S0_normal",),
    "M4_containers_by_pattern": ("S0_normal",),
    "M5_no_companion_reserve": ("D2b_decode_hang_launch_at_240",),
    "M6_no_teardown_reserve": ("D2b_decode_hang_launch_at_240",),
    "M7_foreground_long_commands": ("T1_real_TERM_during_the_gpu_test",),
    "M8_companion_ignores_decode_container": ("X1_decode_container_rm_hangs",),
    "M9_failed_inventory_as_absent": ("X2_inventory_fails",),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--no-mutants", action="store_true")
    a = ap.parse_args()
    passed = {}
    for name, sc in SCENARIOS.items():
        if a.only and a.only not in name:
            continue
        w = run(name, keep=a.keep, **sc["run"])
        passed[name] = judge(name, w, **sc["judge"])
    table = []
    if not a.no_mutants and not a.only:
        for m, scen_names in FAIL_FIRST.items():
            outcomes = []
            for sn in scen_names:
                n0 = len(RESULTS)
                w = run(f"{m}/{sn}", mutant=m, **SCENARIOS[sn]["run"])
                print(f"---- mutant {m} on {sn} (expected to FAIL a check):")
                ok = judge(f"[{m}] {sn}", w, **SCENARIOS[sn]["judge"])
                del RESULTS[n0:]          # a mutant's failures are the expected outcome, not a suite failure
                outcomes.append((sn, ok))
            caught = any(not ok for _, ok in outcomes)
            table.append((m, MUTANTS[m][-1], outcomes, caught))
            check(f"FAIL-FIRST {m} ({MUTANTS[m][-1]}): caught by {[s for s, ok in outcomes if not ok]}; real bytes pass "
                  f"{[s for s in scen_names if passed.get(s)]}", caught and all(passed.get(s) for s in scen_names))
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    if table:
        (out / "fail_first_ro_lib.json").write_text(json.dumps([{"mutant": m, "pattern": d, "scenarios": o, "caught": c} for m, d, o, c in table], indent=1) + "\n")
    n = sum(RESULTS)
    print(f"RO_LIB_TESTS {n}/{len(RESULTS)} OK ({len(passed)} scenarios, {len(table)} mutants)")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
