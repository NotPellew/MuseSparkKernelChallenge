#!/usr/bin/env python3
"""End-to-end CPU dry run of the REAL launcher (box/detached.sh -> box/run_m0e.sh, unmodified) in a copied repo, with stub
docker / nvidia-smi / sudo and a fake pytest inside the stub container. No VM, no GPU, no real container, no network.

  python3 -I -B serving/m0e_companion_20261109_v3/tests/dryrun_launcher.py [--json OUT.json]     (run inside dev-job)

The world: a copy of this packet, the pinned rp_lib.sh and sglang_base_tree.md5, and serving/sglang/python/sglang (hard
links where possible), with PINS_m0e.md5 generated from tools/seal_companion.py's pin list. HOME and IDLE_FLAG point into
the world. The launcher's own TREE / SCRATCH / watchdog state go where it puts them (/tmp/m0e_tree_*, /var/tmp/m0e_weights_*,
/tmp/m0e_wd_*); every scenario checks they are gone afterwards.
The stub docker keeps each container as a directory: `run -d` records its -w and -e; `exec` runs the command in that working
directory and environment, in its own session (so `rm -f` kills it as a container's processes die); `ps -a -q --filter`
answers from the directories. Inside a container, python3 answers the launcher's two probes (the CUDA sha, the build
directories) and runs the fake pytest for `-m pytest`; pkill only logs.
The fake pytest records its argv, working directory, CUDA_VISIBLE_DEVICES, PYTHONPATH and the md5s of the test files it
finds there, then writes a JUnit file and a pytest -v log in pytest 9.2's MEASURED format for the planned inventory
(manifest/companion_*_cases.txt), or hangs.
Scenarios: E1 clean; E2 GPU failures; E3 GPU hang (TERM honoured: exit 124, CPU skipped for time); E3b GPU hang ignoring
TERM (KILL: 137, pkill of the build child); E4 wrong CUDA sha; E5 a build directory in the fresh container; E6 docker run
fails; E7 no time for the GPU step; E8 TERM to the launcher during the GPU step; E9 a companion file differing from
manifest/companion_tests.md5 although PINS passes; E10 the CPU run interrupted.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
REPO = PKT.parents[1]
REL = PKT.relative_to(REPO)
RESULTS = []
LOCK = threading.Lock()
CUDA = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
HANG_S = 240   # --hard-end-epoch now + 240: STAGE_END now + 120, so the GPU step's cap_for is about 85 s (>= 60 under load)


def check(name, cond, detail=""):
    with LOCK:
        RESULTS.append(bool(cond))
        print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail and not cond else ""), flush=True)


DOCKER = r'''#!/usr/bin/env bash
st="$FAKE_STATE"; echo "docker $*" >> "$FAKE_LOG"
cmd="$1"; shift
case "$cmd" in
  info) exit 0 ;;
  image) [[ "$*" == *"{{.Id}}"* ]] && echo "sha256:fakeimage"; exit 0 ;;
  run)
    [[ "${FAKE_RUN_FAIL:-0}" == 1 ]] && { echo "docker: fake run failure" >&2; exit 125; }
    name=""; wd="/"; envs=()
    while (($#)); do
      case "$1" in
        -d|--pull=never|--ipc=host) shift ;;
        --gpus|-v|--ulimit) shift 2 ;;
        --name) name="$2"; shift 2 ;;
        -w) wd="$2"; shift 2 ;;
        -e) envs+=("$2"); shift 2 ;;
        *) break ;;
      esac
    done
    [[ -n "$name" && ! -e "$st/$name" ]] || { echo "docker: name conflict" >&2; exit 125; }
    mkdir -p "$st/$name"; echo "$wd" > "$st/$name/wd"; printf '%s\n' "${envs[@]}" > "$st/$name/env"; echo "$*" > "$st/$name/cmd"
    echo "fakeid_$name"; exit 0 ;;
  exec)
    name="$1"; shift
    [[ -d "$st/$name" ]] || { echo "Error: No such container: $name" >&2; exit 1; }
    wd="$(cat "$st/$name/wd")"
    (
      cd "$wd" || exit 126
      while IFS= read -r e; do [[ -n "$e" ]] && export "${e?}"; done < "$st/$name/env"
      export PATH="$FAKE_CBIN:$PATH" FAKE_CONTAINER="$name"
      exec setsid "$@"
    ) &
    pid=$!
    echo "$pid" >> "$st/$name/pids"
    wait "$pid"; exit $? ;;
  rm)
    name="${*: -1}"
    [[ -d "$st/$name" ]] || { echo "Error: No such container: $name" >&2; exit 1; }
    for p in $(cat "$st/$name/pids" 2>/dev/null); do kill -KILL -- "-$p" 2>/dev/null; done
    rm -rf "$st/$name"; echo "$name"; exit 0 ;;
  ps)
    f="${*: -1}"; name="${f#name=^}"; name="${name%\$}"
    [[ -d "$st/$name" ]] && echo "fakeid_$name"; exit 0 ;;
  *) echo "fake docker: unsupported $cmd" >&2; exit 2 ;;
esac
'''
NVSMI = r'''#!/usr/bin/env bash
echo "nvidia-smi $*" >> "$FAKE_LOG"
[[ "$*" == *"--query-gpu=name,memory.total"* ]] && echo "NVIDIA H200, 143771 MiB"
exit 0
'''
SUDO = r'''#!/usr/bin/env bash
[[ "$1" == -n ]] && shift
echo "sudo $*" >> "$FAKE_LOG"
exec "$@"
'''
CPY = r'''#!/usr/bin/env bash
echo "container-python3 $1 ${2:0:40}" >> "$FAKE_LOG"
if [[ "$1" == -c && "$2" == *cuda_source* ]]; then echo "${FAKE_CUDA_SHA}"; exit 0; fi
if [[ "$1" == -c && "$2" == *get_default_build_root* ]]; then
  echo "ROOT /root/.cache/torch_extensions/py312_cu128"
  [[ "${FAKE_BUILD_HIT:-0}" == 1 ]] && echo "HIT /root/.cache/torch_extensions/py312_cu128/sgl_muse_wgs_moe_0"
  echo CHECKED; exit 0
fi
if [[ "$1" == -m && "$2" == pytest ]]; then shift 2; exec /usr/bin/python3 -I "$FAKE_PYTEST" "$@"; fi
exec /usr/bin/python3 "$@"
'''
PKILL = '#!/usr/bin/env bash\necho "container-pkill $*" >> "$FAKE_LOG"\nexit 0\n'
FAKE_PYTEST = r'''
import hashlib, json, os, signal, sys, time
from pathlib import Path
args = sys.argv[1:]
junit = next(a.split("=", 1)[1] for a in args if a.startswith("--junitxml="))
paths = [a for a in args if not a.startswith("-") and a != "no:cacheprovider"]
run = "gpu" if paths == ["test/registered/kernels/ops/moe/test_muse_spark_wgs.py"] else "cpu"
pkt = Path(os.environ["FAKE_PKT"])
md5s = {}
for line in (pkt / "manifest/companion_tests.md5").read_text().splitlines():
    f = line.split("  ", 1)[1]
    p = Path(f)
    md5s[f] = hashlib.md5(p.read_bytes()).hexdigest() if p.is_file() else None
rec = {"argv": args, "cwd": os.getcwd(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
       "pythonpath": os.environ.get("PYTHONPATH"), "container": os.environ.get("FAKE_CONTAINER"), "test_md5s": md5s, "pid": os.getpid()}
with open(os.environ["FAKE_CALLS"], "a") as fh:
    fh.write(json.dumps({run: rec}) + "\n")
mode = os.environ.get(f"FAKE_{run.upper()}_MODE", "pass")
print("============================= test session starts ==============================")
print("platform linux -- Python 3.12.3, pytest-9.2.0, pluggy-1.7.0 -- /usr/bin/python3")
print(f"rootdir: {os.getcwd()}/test")
print("configfile: pytest.ini")
if mode == "hang_ignore_term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode.startswith("hang"):
    time.sleep(3600)
cases = (pkt / f"manifest/companion_{run}_cases.txt").read_text().split()
print(f"collecting ... collected {len(cases)} items", flush=True)   # companion v2: pytest 9.2's sections, as recorded
print("")
fail = set(cases[:3]) if mode == "fail3" else set()
if mode == "interrupted":
    print("!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!")
    print("=============================== 1 error in 0.50s ===============================")
    sys.exit(2)
out = []
for i, c in enumerate(cases):
    print(f"{c} {'FAILED' if c in fail else 'PASSED'} [{int(100 * (i + 1) / len(cases)):3d}%]")
    path, name = c.split("::", 1)
    cn = path.removeprefix("test/").removesuffix(".py").replace("/", ".")
    body = '<failure message="AssertionError: fake">fake</failure>' if c in fail else ""
    out.append(f'<testcase classname="{cn}" name="{name}" time="0.010">{body}</testcase>' if body else
               f'<testcase classname="{cn}" name="{name}" time="0.010" />')
n, f = len(cases), len(fail)
print("")
if fail:
    print("=================================== FAILURES ===================================")
    for c in cases[:3]:
        print(f"_________________ {c.split('::', 1)[1]} _________________")
        print("")
        print(">       assert False")
        print("E       AssertionError: fake")
        print("")
print(f"- generated xml file: {junit} -")
if fail:
    print("=========================== short test summary info ============================")
    for c in cases[:3]:
        print(f"FAILED {c} - AssertionError: fake")
Path(junit).write_text('<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests"><testsuite name="pytest" '
                       f'errors="0" failures="{f}" skipped="0" tests="{n}" time="1.0" timestamp="x" hostname="fake">'
                       + "".join(out) + "</testsuite></testsuites>")
body = (f"{f} failed, " if f else "") + f"{n - f} passed, 1 warning"
print(f"=============== {body} in 1.23s ===============")
sys.exit(1 if f else 0)
'''


def pin_list():
    spec = importlib.util.spec_from_file_location("seal_companion", PKT / "tools/seal_companion.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.pin_list()


def make_base(w: Path) -> Path:
    base = w / "base_repo"
    (base / "h200/results").mkdir(parents=True)
    shutil.copytree(PKT, base / REL, ignore=shutil.ignore_patterns("out", "__pycache__", "fixtures"))
    for rel in ("serving/m0_20261104_realprobe/box/rp_lib.sh", "serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5"):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, base / rel)
    (base / "serving/sglang/python").mkdir(parents=True)
    subprocess.run(["cp", "-a", str(REPO / "serving/sglang/python/sglang"), str(base / "serving/sglang/python/")], check=True)
    return base


def write_pins(repo: Path):
    lines = [f"{hashlib.md5((repo / p).read_bytes()).hexdigest()}  {p}" for p in pin_list()]
    pins = repo / REL / "PINS_m0e.md5"
    if pins.exists():
        pins.unlink()
    pins.write_text("\n".join(lines) + "\n")


def proc_start(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
        return None


def scenario(w: Path, base: Path, sid: str, hard_in: int, env: dict, prep=None, signal_after=None) -> dict:
    sw = w / sid
    repo = sw / "repo"
    sw.mkdir()
    subprocess.run(["cp", "-al", str(base), str(repo)], check=True)
    if prep:
        prep(repo)
    write_pins(repo)
    for d in ("bin", "cbin", "state", "home/okc_dev", "op"):
        (sw / d).mkdir(parents=True, exist_ok=True)
    for name, text, d in (("docker", DOCKER, "bin"), ("nvidia-smi", NVSMI, "bin"), ("sudo", SUDO, "bin"),
                          ("python3", CPY, "cbin"), ("pkill", PKILL, "cbin")):
        (sw / d / name).write_text(text)
        (sw / d / name).chmod(0o755)
    (sw / "fake_pytest.py").write_text(FAKE_PYTEST)
    e = {"PATH": f"{sw / 'bin'}:/usr/bin:/bin", "HOME": str(sw / "home"), "IDLE_FLAG": str(sw / "home/okc_dev/NO_IDLE_SHUTDOWN"),
         "FAKE_STATE": str(sw / "state"), "FAKE_LOG": str(sw / "calls.log"), "FAKE_CBIN": str(sw / "cbin"),
         "FAKE_PYTEST": str(sw / "fake_pytest.py"), "FAKE_CALLS": str(sw / "pytest_calls.jsonl"), "FAKE_PKT": str(repo / REL),
         "FAKE_CUDA_SHA": CUDA, "LANG": "C.UTF-8"}
    e.update(env)
    t0 = time.time()
    hard = int(t0) + hard_in
    op = sw / "op"
    p = subprocess.Popen(["bash", str(repo / REL / "box/detached.sh"), str(op), "--fix-perms", "--hard-end-epoch", str(hard)],
                         env=e, stdout=open(sw / "detached.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    if signal_after:
        time.sleep(signal_after)
        kids = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()
        launcher = next((k for k in kids if "run_m0e.sh" in Path(f"/proc/{k}/cmdline").read_bytes().decode(errors="replace")), None)
        if launcher:
            os.kill(int(launcher), signal.SIGTERM)
    try:
        p.wait(timeout=hard_in + 120)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    elapsed = time.time() - t0
    rel = (op / "results_path").read_text().strip() if (op / "results_path").exists() else None
    res = Path(rel) if rel else None
    benv = {}
    if res and (res / "batch_env.txt").exists():
        benv = dict(x.split("=", 1) for x in (res / "batch_env.txt").read_text().splitlines() if "=" in x)
    time.sleep(1)  # the watchdog and the idle refresher end on TERM: give them a moment
    left = {
        "tree": bool(benv.get("tree")) and Path(benv["tree"]).exists(),
        "scratch": bool(benv.get("scratch")) and Path(benv["scratch"]).exists(),
        "containers": sorted(x.name for x in (sw / "state").iterdir()),
        "watchdog": bool(benv.get("watchdog_pid")) and proc_start(benv["watchdog_pid"]) == benv.get("watchdog_start"),
        "pytest_procs": [], "refresher": False}
    if (sw / "pytest_calls.jsonl").exists():
        for ln in (sw / "pytest_calls.jsonl").read_text().splitlines():
            pid = list(json.loads(ln).values())[0]["pid"]
            if proc_start(pid) is not None and "fake_pytest" in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace"):
                left["pytest_procs"].append(pid)
    if res and (res / "idle_guard.pid").exists():
        try:
            pid, st = (res / "idle_guard.pid").read_text().split()[:2]
            left["refresher"] = proc_start(pid) == st
        except ValueError:
            pass
    calls = [json.loads(x) for x in (sw / "pytest_calls.jsonl").read_text().splitlines()] if (sw / "pytest_calls.jsonl").exists() else []
    return {"sid": sid, "rc": (op / "launcher.exitcode").read_text().strip() if (op / "launcher.exitcode").exists() else None,
            "res": res, "benv": benv, "left": left, "calls": calls, "elapsed": round(elapsed, 1), "sw": sw, "repo": repo,
            "log": (sw / "calls.log").read_text() if (sw / "calls.log").exists() else "",
            "detached": (sw / "detached.log").read_text()}


def cleanup_world(r):
    """Kill whatever a failed scenario left (identity-checked) so the dry run never leaves a process behind."""
    for pid in r["left"]["pytest_procs"]:
        try:
            os.killpg(int(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
    if r["left"]["watchdog"]:
        os.kill(int(r["benv"]["watchdog_pid"]), signal.SIGKILL)
    for k in ("tree", "scratch"):
        if r["left"][k]:
            shutil.rmtree(r["benv"][k], ignore_errors=True)


def desk(r, td: Path):
    out = td / f"desk_{r['sid']}"
    p = subprocess.run([sys.executable, "-I", "-B", str(PKT / "tools/desk_companion.py"), "--results", str(r["res"]), "--out", str(out)],
                       capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout


def receipt(r):
    try:
        return json.loads((r["res"] / "cleanup_receipt.json").read_text())
    except (FileNotFoundError, ValueError, TypeError):
        return {}


def no_leftovers(r):
    left = r["left"]
    return not left["tree"] and not left["scratch"] and not left["containers"] and not left["watchdog"] and not left["pytest_procs"] \
        and not left["refresher"]


def session_inspection(r):
    """session.py's own batch_cleanup_inspection script (the expression read from session.py), run against these records
    with the stub docker answering: the companion's batch_env and receipt must satisfy the unchanged session."""
    ses = (PKT / "box/operator/session.py").read_text()
    line = next(ln for ln in ses.splitlines() if ln.strip().startswith('inspect="import pathlib,json,subprocess,re;'))
    expr = line.strip()[len("inspect="):]
    remote = str(r["repo"])
    newresult = str(r["res"].relative_to(r["repo"]))
    script = eval(expr, {"repr": repr, "remote": remote, "newresult": newresult})  # noqa: S307 - our own sealed file
    env = {"PATH": f"{r['sw'] / 'bin'}:/usr/bin:/bin", "FAKE_STATE": str(r["sw"] / "state"), "FAKE_LOG": str(r["sw"] / "calls.log")}
    p = subprocess.run(["python3", "-c", script], env=env, capture_output=True, text=True, timeout=60)
    ok_rel = re.fullmatch(r"h200/results/m0e_[0-9TZ]+_[A-Za-z0-9]+", newresult) is not None
    return p.returncode, p.stdout, p.stderr, ok_rel


def main() -> int:
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    w = Path(tempfile.mkdtemp(prefix="dl_", dir=os.environ.get("TMPDIR")))
    rep = {}
    try:
        base = make_base(w)
        fast = [("E1", 940, {}, None, None), ("E2", 940, {"FAKE_GPU_MODE": "fail3"}, None, None),
                ("E4", 940, {"FAKE_CUDA_SHA": "0" * 64}, None, None), ("E5", 940, {"FAKE_BUILD_HIT": "1"}, None, None),
                ("E6", 940, {"FAKE_RUN_FAIL": "1"}, None, None), ("E7", 150, {}, None, None),
                ("E10", 940, {"FAKE_CPU_MODE": "interrupted"}, None, None)]

        def drift(repo):
            f = repo / REL / "companion/test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py"
            data = f.read_bytes()
            f.unlink()
            f.write_bytes(data + b"\n# drifted\n")
        fast.append(("E9", 940, {}, drift, None))
        slow = [("E3", HANG_S, {"FAKE_GPU_MODE": "hang"}, None, None), ("E3b", HANG_S, {"FAKE_GPU_MODE": "hang_ignore_term"}, None, None),
                ("E8", HANG_S, {"FAKE_GPU_MODE": "hang"}, None, 8)]
        runs = {}

        def go(spec):
            sid, h, env, prep, sig = spec
            runs[sid] = scenario(w, base, sid, h, env, prep, sig)
        th = [threading.Thread(target=go, args=(s,)) for s in slow]
        for t in th:
            t.start()
        for s in fast:
            go(s)
        for t in th:
            t.join()
        td = w / "desk"
        td.mkdir()
        # ---- E1 clean
        r = runs["E1"]
        g = next((c["gpu"] for c in r["calls"] if "gpu" in c), {})
        c = next((c["cpu"] for c in r["calls"] if "cpu" in c), {})
        tree = r["benv"].get("tree", "?")
        want_md5 = dict(ln.split("  ", 1)[::-1] for ln in (PKT / "manifest/companion_tests.md5").read_text().splitlines())
        check("E1 clean: launcher exit 0 via detached.sh, cleanup verified (receipt, .cleanup_done), no leftover tree / scratch / "
              "container / watchdog / pytest / idle refresher", r["rc"] == "0" and receipt(r).get("verified") is True
              and (r["res"] / ".cleanup_done").exists() and no_leftovers(r), (r["rc"], receipt(r), r["left"], r["detached"][-600:]))
        check("E1 the GPU file ran first, then the CPU check, each once, in the stub container, from the tree root, with "
              "PYTHONPATH=<tree>/python", [list(x)[0] for x in r["calls"]] == ["gpu", "cpu"] and g.get("cwd") == tree
              and c.get("cwd") == tree and g.get("pythonpath") == f"{tree}/python" and g.get("container") == r["benv"].get("container"),
              (r["calls"], tree))
        check("E1 GPU_RUN.md's commands exactly: CUDA_VISIBLE_DEVICES 0 / empty; pytest -v -p no:cacheprovider --junitxml=<results>/"
              "40_companion/<run>/<run>_companion.xml and the GPU file / the two CPU paths",
              g.get("argv") == ["-v", "-p", "no:cacheprovider", f"--junitxml={r['res']}/40_companion/gpu/gpu_companion.xml",
                                "test/registered/kernels/ops/moe/test_muse_spark_wgs.py"] and g.get("cuda_visible_devices") == "0"
              and c.get("argv") == ["-v", "-p", "no:cacheprovider", f"--junitxml={r['res']}/40_companion/cpu/cpu_companion.xml",
                                    "test/registered/unit/layers/moe/muse_spark_wgs",
                                    "test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py"]
              and c.get("cuda_visible_devices") == "", (g.get("argv"), c.get("argv")))
        check("E1 the 8 companion files and test/pytest.ini were in the tree at their SGLang paths, with the pinned md5s, when "
              "pytest ran", g.get("test_md5s") == want_md5, (g.get("test_md5s"), want_md5))
        caps = {k: (r["res"] / f"40_companion/{k}/cap").read_text().strip() for k in ("gpu", "cpu")}
        check("E1 the caps: GPU 780 s (its nominal), CPU 120 s", caps == {"gpu": "780", "cpu": "120"}, caps)
        dk = desk(r, td)
        check("E1 the desk parser on the fetched-shape records: gpu PASS 141 passed, cpu PASS 72 passed, exit 0",
              dk[0] == 0 and "gpu: PASS, 141 passed" in dk[1] and "cpu: PASS, 72 passed" in dk[1], dk)
        rc, so, se, ok_rel = session_inspection(r)
        try:
            insp = json.loads(so)
        except ValueError:
            insp = {}
        check("E1 session.py's unchanged batch_cleanup_inspection accepts these records: the results path matches its pattern, "
              "container_2b and the companion container are named by its schemes, both absent, scratch absent",
              rc == 0 and ok_rel and insp.get("container_absent_now") is True and insp.get("scratch_absent_now") is True
              and re.fullmatch(r"m0e2b_[0-9]+_[0-9]+", r["benv"].get("container_2b", "")) and re.fullmatch(r"m0e_[0-9]+_[0-9]+", r["benv"].get("container", "")),
              (rc, so[-300:], se[-300:], ok_rel))
        check("E1 batch_env.txt records comp_cap_s=1050 and the companion window, and no stage 2b cap",
              r["benv"].get("comp_cap_s") == "1050" and "comp_start_epoch" in r["benv"] and "stage2b_cap_s" not in r["benv"], r["benv"])
        check("E1 no stage 2b container was ever started (the reserved name is only verified absent): one docker run",
              r["log"].count("docker run -d") == 1 and (r["res"] / "02b_tiny/container_final.txt").read_text().strip() == "absent",
              r["log"].count("docker run -d"))
        check("E1 the idle-shutdown flag stays (the session deletes it after its fetch) and its refresher stopped",
              (r["sw"] / "home/okc_dev/NO_IDLE_SHUTDOWN").exists() and not r["left"]["refresher"], r["left"])
        # ---- E2
        r = runs["E2"]
        dk = desk(r, td)
        check("E2 GPU failures: launcher exit 0 (the test ran), cleanup verified; desk: gpu FAIL, failed 3, passed 138 (exit 1)",
              r["rc"] == "0" and receipt(r).get("verified") is True and no_leftovers(r) and dk[0] == 1
              and "gpu: FAIL, failed 3, errors 0, passed 138, skipped 0 (of 141 planned)" in dk[1], (r["rc"], dk, r["left"]))
        # ---- E3 / E3b hang
        for sid, code, pk in (("E3", "124", False), ("E3b", "137", True)):
            r = runs[sid]
            gx = (r["res"] / "40_companion/gpu/exitcode").read_text().strip() if r["res"] else None
            cap = int((r["res"] / "40_companion/gpu/cap").read_text()) if r["res"] else 0
            dk = desk(r, td)
            check(f"{sid} GPU hang{' ignoring TERM' if pk else ''}: the step's exit {code}, cap {cap} s from cap_for, the CPU "
                  f"check skipped for time, launcher exit 0, cleanup verified, nothing left; desk: gpu INCOMPLETE (X)",
                  gx == code and 60 <= cap <= 780 and (r["res"] / "40_companion/cpu/skipped").exists() and r["rc"] == "0"
                  and receipt(r).get("verified") is True and no_leftovers(r) and dk[0] == 3 and "gpu: INCOMPLETE" in dk[1]
                  and f"X: pytest exit {code}" in dk[1] and "container-pkill -9 -f wgs_build_child" in r["log"],
                  (gx, cap, r["rc"], r["left"], dk, r["elapsed"]))
            check(f"{sid} the step ended within its outer KILL bound (cap + 25 s) and the job before its hard end",
                  r["elapsed"] <= HANG_S + 5, r["elapsed"])
        # ---- E4 / E5 / E6 / E7 / E9: the step does not run
        for sid, code, why in (("E4", "2", "wrong CUDA sha: exit 2"), ("E5", "21", "build directory present: not_run, exit 21"),
                               ("E6", "125", "docker run fails: exit 125 (set -e), the container never existed"),
                               ("E7", "21", "no time for the GPU step: gpu/skipped and cpu/skipped, exit 21"),
                               ("E9", "2", "companion file drift with PINS passing: the tree check refuses, exit 2")):
            r = runs[sid]
            extra = True
            if sid == "E5":
                extra = (r["res"] / "40_companion/not_run").exists()
            if sid == "E7":
                extra = (r["res"] / "40_companion/gpu/skipped").exists() and (r["res"] / "40_companion/cpu/skipped").exists()
            if sid == "E9":
                extra = "differ from manifest/companion_tests.md5" in r["detached"] and not (r["res"] / "cleanup_receipt.json").exists()
            ver = receipt(r).get("verified") is True if sid != "E9" else True
            dk = desk(r, td) if r["res"] else (3, "")
            check(f"{sid} {why}; no pytest ran; cleanup verified where the launcher's cleanup ran; nothing left; desk INCOMPLETE",
                  r["rc"] == code and not r["calls"] and extra and ver and no_leftovers(r) and dk[0] == 3,
                  (r["rc"], r["calls"], extra, receipt(r), r["left"], dk, r["detached"][-400:]))
        # ---- E8 TERM to the launcher during the GPU step
        r = runs["E8"]
        check("E8 TERM to the launcher while the GPU step hangs: handled when the step returns (bash defers the trap), exit 143, "
              "cleanup verified, the container and its pytest gone, nothing left; no CPU run",
              r["rc"] == "143" and receipt(r).get("verified") is True and no_leftovers(r)
              and [list(x)[0] for x in r["calls"]] == ["gpu"], (r["rc"], receipt(r), r["left"], r["calls"], r["detached"][-400:]))
        # ---- E10 CPU interrupted
        r = runs["E10"]
        dk = desk(r, td)
        check("E10 the CPU run interrupted (pytest exit 2): launcher exit 0; desk: gpu PASS 141 passed, cpu INCOMPLETE (X)",
              r["rc"] == "0" and no_leftovers(r) and dk[0] == 3 and "gpu: PASS, 141 passed" in dk[1] and "cpu: INCOMPLETE" in dk[1]
              and "X: pytest exit 2" in dk[1], (r["rc"], dk))
        for r in runs.values():
            cleanup_world(r)
        rep = {k: {"rc": v["rc"], "elapsed_s": v["elapsed"], "left": v["left"]} for k, v in runs.items()}
        # ---- LM: launcher mutants (each edits the copied run_m0e.sh once; PINS is regenerated, so only the scenario can
        # catch it). Each must change its scenario's outcome: (exit code, pytest runs in order, their working directory).
        def shape(r):
            return (r["rc"], [list(x)[0] for x in r["calls"]], sorted({list(x.values())[0]["cwd"] == r["benv"].get("tree") for x in r["calls"]}))
        clean = {sid: shape(runs[sid]) for sid in ("E1", "E4", "E5", "E9")}
        lm = [("LM1", "the companion md5 check removed", "E9",
               '( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/companion_tests.md5" ) \\\n  || { echo "[m0e] the companion test files in the tree differ from manifest/companion_tests.md5" >&2; exit 2; }\n', ""),
              ("LM2", "the container's working directory back to v16's -w $REPO", "E1", '-v "$SCRATCH:$SCRATCH:ro" -w "$TREE"', '-v "$SCRATCH:$SCRATCH:ro" -w "$REPO"'),
              ("LM3", "the CUDA pin not enforced", "E4", "|| { echo \"[m0e] the container's assembled CUDA is not the one-build patch's (b3a158ce)\" >&2; exit 2; }", "|| true"),
              ("LM4", "the build-directory check ignored", "E5", 'grep -q \'^HIT \' "$RESULTS/40_companion/m0e_build_dirs_before.txt"; then', 'false; then'),
              ("LM5", "the CPU check before the GPU file", "E1", '  comp_stage gpu "$COMP_GPU"', '  comp_stage cpu "$COMP_CPU" env CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider --junitxml="$RESULTS/40_companion/cpu/cpu_companion.xml" $COMP_CPU_TESTS\n  comp_stage gpu "$COMP_GPU"')]
        env_of = {"E1": {}, "E4": {"FAKE_CUDA_SHA": "0" * 64}, "E5": {"FAKE_BUILD_HIT": "1"}, "E9": {}}
        lres = []
        for mid, what, sid, a_, b_ in lm:
            def prep(repo, a_=a_, b_=b_, sid=sid):
                f = repo / REL / "box/run_m0e.sh"
                t = f.read_text()
                assert t.count(a_) == 1, (mid, t.count(a_))
                f.unlink()
                f.write_text(t.replace(a_, b_, 1))
                if sid == "E9":
                    drift(repo)
            try:
                r = scenario(w, base, f"{mid}_{sid}", 940, env_of[sid], prep, None)
                got = shape(r)
                cleanup_world(r)
            except AssertionError as exc:
                got = f"mutant did not apply: {exc}"
            check(f"LM {mid} {what}: {sid}'s outcome changes", got != clean[sid], (clean[sid], got))
            lres.append({"id": mid, "what": what, "scenario": sid, "clean": clean[sid], "mutant": got})
        rep["launcher_mutants"] = lres
    finally:
        shutil.rmtree(w, ignore_errors=True)
    n = sum(RESULTS)
    print(f"M0E_LAUNCHER_DRYRUN {n}/{len(RESULTS)} OK")
    if out_json:
        Path(out_json).write_text(json.dumps({"scenarios": rep, "ok": n == len(RESULTS)}, indent=1) + "\n")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
