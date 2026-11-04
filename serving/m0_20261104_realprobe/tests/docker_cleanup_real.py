#!/usr/bin/env python3
"""ROUND 3 (T3 decisions 2 and 3): the launcher's cleanup and watchdog against the REAL Docker daemon on this PC.

  python3 -I serving/m0_20261104_realprobe/tests/docker_cleanup_real.py

No stubs for Docker: the local judge image (--pull=never, --network none, no GPU, 256 MB, half a CPU) running a harmless
`sleep infinity`. The launcher under test is box/run_realprobe.sh ITSELF, cut into its three segments by text (arming
the watchdog; stop_fetcher / cleanup / the traps; the final cleanup + summary + exit code) with only the deadline
constants shortened; the preflight and the GPU stages are replaced by the scenario's step. A stand-in fetcher (a sleeping
python process) writes its pid file exactly as hfrange.py does ("<pid> <start time>").

Scenarios: S1 normal completion; S2 a hung stage (run_stage on a stage that ignores TERM, plus a detached in-container
process that survives its exec client); S3 the watchdog firing (a hung FOREGROUND step blocks the launcher's trap: the
watchdog KILLs at HARD_END - 15 and cleans up itself); S4 identity: a verified cleanup stops the watchdog before any
signal, and a pid whose start time does not match (a recycled pid) is never signalled. After each: the daemon is asked
directly (docker ps -a by name), the scratch and every process checked. Receipts: tests/out/docker_real/. Every
container created here is removed at the end (and checked).
"""
from __future__ import annotations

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
PROBE = HERE.parent
REPO = PROBE.parents[1]
IMAGE = "lmsysorg/sglang:dev-muse-spark-open"
OUT = HERE / "out/docker_real"
LAUNCHER = (PROBE / "box/run_realprobe.sh").read_text()
RES, CREATED = [], []


def check(name, ok, detail=""):
    RES.append((name, bool(ok)))
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def seg(a: str, b: str, incl_b=True) -> str:
    i = LAUNCHER.index(a)
    j = LAUNCHER.index(b, i)
    return LAUNCHER[i:j + (len(b) if incl_b else 0)]


SEG_A = seg("START=$(date +%s)", "trap stop_watchdog EXIT")
SEG_B = seg("stop_fetcher() {", "trap on_exit EXIT\n")
SEG_C = LAUNCHER[LAUNCHER.index("\ncleanup\ntrap - EXIT INT TERM"):]


def proc_start(pid: int):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def alive(pid, start) -> bool:
    return pid is not None and proc_start(int(pid)) == start


def daemon_has(name: str):
    r = subprocess.run(["docker", "ps", "-a", "-q", "--filter", f"name=^{name}$"], capture_output=True, text=True, timeout=30)
    return r.returncode, r.stdout.strip()


FAKE_FETCHER = ("import os, sys, time, pathlib\n"
                "s = pathlib.Path('/proc/self/stat').read_text().rsplit(') ', 1)[1].split()[19]\n"
                "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {s}\\n')\n"
                "time.sleep(900)\n")
FAKE_STAGE = ("import signal, sys, time, pathlib\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
              "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1]); out.mkdir(parents=True, exist_ok=True)\n"
              "(out / 'progress.txt').write_text('gpu:q1:L1.r0\\n')\ntime.sleep(900)\n")


def scenario(name: str, hard_s: int, reserve_s: int, step: str, wait_s: float):
    """Run the launcher's own segments with a real container; returns (rc, results dir, facts)."""
    work = Path(tempfile.mkdtemp(prefix=f"rp_dreal_{name}_"))
    fakeprobe = work / "probe"
    (fakeprobe / "box").mkdir(parents=True)
    shutil.copy(PROBE / "box/rp_lib.sh", fakeprobe / "box/rp_lib.sh")
    shutil.copy(PROBE / "box/rp_summary.py", fakeprobe / "box/rp_summary.py")
    shutil.copytree(PROBE / "manifest", fakeprobe / "manifest", ignore=shutil.ignore_patterns("*.safetensors"))
    (fakeprobe / "box/realprobe.py").write_text(FAKE_STAGE)
    (work / "fetcher.py").write_text(FAKE_FETCHER)
    cname = f"rp_dreal_{name}_{os.getpid()}"
    CREATED.append(cname)
    seg_a = SEG_A.replace("START + 2280", f"START + {hard_s}").replace("HARD_END - 150", f"HARD_END - {reserve_s}")
    script = f"""set -euo pipefail
REPO={REPO}; PROBE={fakeprobe}; IMAGE={IMAGE}; KEEP=0; LOCALP4=1
cd "$REPO"
source "$PROBE/box/rp_lib.sh"
{seg_a}
echo "hard_end=$HARD_END stage_end=$STAGE_END wd_pid=$WD_PID wd_start=$WD_START wd_state=$WD_STATE launcher=$$ launcher_start=$(proc_start $$)"
DOCKER=(docker)
echo "DOCKER=${{DOCKER[*]}}" >> "$WD_STATE"
RESULTS="$(mktemp -d {work}/results_XXXXXX)"
TREE="$(mktemp -d /tmp/rp_tree_XXXXXX)"
SCRATCH="$(mktemp -d /var/tmp/rp_weights_XXXXXX)"
mkdir -p "$RESULTS/fetch"
head -c 1048576 /dev/zero > "$SCRATCH/weights.bin"
printf 'RESULTS=%s\\nSCRATCH=%s\\nKEEP=%s\\nTREE=%s\\n' "$RESULTS" "$SCRATCH" "$KEEP" "$TREE" >> "$WD_STATE"
CNAME={cname}
echo "CNAME=$CNAME" >> "$WD_STATE"
FETCH_PID=""
SW_PID=""
SW_START=""
echo "results=$RESULTS scratch=$SCRATCH tree=$TREE"
{SEG_B}
timeout --signal=KILL 60 docker run -d --pull=never --network none --memory 256m --memory-swap 256m --cpus 0.5 -e CUDA_VISIBLE_DEVICES= \\
  --name "$CNAME" -v "$RESULTS:$RESULTS" -v "$PROBE:$PROBE:ro" -w "$REPO" "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
EXEC=(docker exec "$CNAME")
python3 -I {work}/fetcher.py "$RESULTS/fetch/fetcher.pid" > /dev/null 2>&1 &
for _ in $(seq 1 50); do [[ -s "$RESULTS/fetch/fetcher.pid" ]] && break; sleep 0.1; done
echo "fetcher=$(cat "$RESULTS/fetch/fetcher.pid")"
{step}
{SEG_C}
"""
    sp = work / "launcher_under_test.sh"
    sp.write_text(script)
    t0 = time.time()
    p = subprocess.Popen(["bash", str(sp)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(REPO),
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=wait_s)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
    facts = {"rc": p.returncode, "wall_s": round(time.time() - t0, 1)}
    kv = dict(re.findall(r"(\w+)=(\S+)", " ".join(ln for ln in out.splitlines() if ln.startswith(("hard_end=", "results=", "fetcher=")))))
    facts.update(kv)
    m = re.search(r"^fetcher=(\d+) (\d+)", out, re.M)
    facts["fetcher_pid"], facts["fetcher_start"] = (m.group(1), m.group(2)) if m else (None, None)
    return out, facts, work, cname


def post(name, out, facts, work, cname, *, settle_s=0.0):
    time.sleep(settle_s)
    res = Path(facts.get("results", "/nonexistent"))
    rc_ps, ids = daemon_has(cname)
    rec = {"scenario": name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "launcher_rc": facts["rc"], "wall_s": facts["wall_s"],
           "daemon_ps_rc": rc_ps, "daemon_container_ids": ids, "scratch": facts.get("scratch"),
           "scratch_exists": Path(facts.get("scratch", "/nonexistent")).exists() if facts.get("scratch") else None,
           "fetcher_alive": alive(facts.get("fetcher_pid"), facts.get("fetcher_start")),
           "watchdog_alive": alive(facts.get("wd_pid"), facts.get("wd_start")),
           "launcher_alive": alive(facts.get("launcher"), facts.get("launcher_start")),
           "hard_end": int(facts["hard_end"]) if facts.get("hard_end") else None, "checked_epoch": round(time.time(), 1),
           "receipt": json.loads((res / "cleanup_receipt.json").read_text()) if (res / "cleanup_receipt.json").exists() else None,
           "cleanup_done_marker": (res / ".cleanup_done").exists(),
           "tree_exists": Path(facts["tree"]).exists() if facts.get("tree") else None,
           "watchdog_state_exists": Path(facts["wd_state"]).exists() if facts.get("wd_state") else None,
           "watchdog_log": (res / "WATCHDOG.txt").read_text() if (res / "WATCHDOG.txt").exists() else "",
           "launcher_tail": out.strip().splitlines()[-8:]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return rec


def s1():
    out, f, work, cname = scenario("S1_normal", 600, 150, 'bounded 30 "${EXEC[@]}" sleep 1\necho "stage: done"', 120)
    r = post("S1_normal", out, f, work, cname)
    check("S1 normal completion: launcher exits with the summary's code (not 6); receipt verified by the launcher; the daemon "
          "lists no container of that name; scratch gone; fetcher (identity-bound) stopped; watchdog stopped",
          r["launcher_rc"] not in (6, None, -9) and r["receipt"] and r["receipt"]["verified"] is True and r["receipt"]["by"] == "launcher"
          and r["daemon_ps_rc"] == 0 and r["daemon_container_ids"] == "" and r["scratch_exists"] is False and not r["fetcher_alive"]
          and not r["watchdog_alive"] and r["cleanup_done_marker"] and r["tree_exists"] is False and r["watchdog_state_exists"] is False,
          json.dumps({k: r[k] for k in ("launcher_rc", "receipt", "daemon_container_ids", "scratch_exists", "fetcher_alive", "watchdog_alive",
                                        "tree_exists", "watchdog_state_exists")}))
    return work


def s2():
    step = ('docker exec -d "$CNAME" sleep 900   # a detached in-container process: no host client holds it\n'
            'run_stage 02_q1 q1 5 1                # a stage that ignores TERM: the inner timeout KILLs it after 15 s\n'
            'echo "stage rc=$(cat "$RESULTS/02_q1/exitcode")"\n'
            'echo "in-container before cleanup: $(docker top "$CNAME" -eo pid,args 2>/dev/null | grep -c "sleep 900" || true)"')
    out, f, work, cname = scenario("S2_hung_stage", 600, 150, step, 180)
    r = post("S2_hung_stage", out, f, work, cname)
    m = re.search(r"stage rc=(\d+)", out)
    n = re.search(r"in-container before cleanup: (\d+)", out)
    check("S2 hung stage: killed at its cap (rc 124/137); an in-container process survived its client (as Sol showed) and the "
          "cleanup's removal BY NAME took it with the container; receipt verified; daemon lists nothing; scratch gone",
          m and m.group(1) in ("124", "137") and n and int(n.group(1)) >= 1 and r["receipt"] and r["receipt"]["verified"] is True
          and r["daemon_container_ids"] == "" and r["scratch_exists"] is False and r["launcher_rc"] != 6 and not r["watchdog_alive"],
          f"stage rc {m.group(1) if m else None}, survivors {n.group(1) if n else None}, rc {r['launcher_rc']}, receipt {r['receipt']}")
    return work


def s3():
    step = '"${EXEC[@]}" sleep 900   # a hung FOREGROUND step: bash defers the TERM trap while it waits'
    out, f, work, cname = scenario("S3_watchdog_fires", 45, 25, step, 90)
    r = post("S3_watchdog_fires", out, f, work, cname, settle_s=1.0)
    wl = r["watchdog_log"]
    check("S3 watchdog firing: TERM at STAGE_END (deferred by the hung foreground step), KILL of the launcher tree at HARD_END - 15, "
          "container removed by name and scratch removed BY THE WATCHDOG, verified with the daemon, all before HARD_END",
          "TERM to the launcher" in wl and "KILL the launcher tree" in wl and "cleanup VERIFIED" in wl and r["receipt"]
          and r["receipt"]["verified"] is True and r["receipt"]["by"] == "watchdog" and r["daemon_container_ids"] == ""
          and r["scratch_exists"] is False and not r["fetcher_alive"] and not r["launcher_alive"] and r["hard_end"]
          and r["tree_exists"] is False and r["watchdog_state_exists"] is False
          and (OUT / "S3_watchdog_fires.json").exists() and Path(f["results"], "WATCHDOG.txt").stat().st_mtime <= r["hard_end"],
          f"rc {r['launcher_rc']} wall {r['wall_s']} s; log: {wl.strip().replace(chr(10), ' | ')[:400]}")
    return work


def s5():
    """Cleanup that CANNOT be verified (a root-owned directory in the weight scratch, written by a container; no passwordless
    sudo here): the launcher must not report success: receipt verified false with scratch_absent false, exit 6, and the
    watchdog stays armed and retries at HARD_END - 15 (still unverifiable: its receipt says so). The test then removes the
    root-owned files through Docker and stops the armed watchdog (identity-bound)."""
    step = ('timeout --signal=KILL 60 docker run --rm --pull=never --network none -v "$SCRATCH:/s" "$IMAGE" sh -c '
            '"mkdir /s/rootdir && touch /s/rootdir/w && chmod 500 /s/rootdir"')
    out, f, work, cname = scenario("S5_unverified", 50, 30, step, 120)
    r_exit = post("S5_unverified", out, f, work, cname)
    wd_armed = r_exit["watchdog_alive"]
    hard_end = r_exit["hard_end"] or time.time()
    time.sleep(max(0.0, hard_end - time.time() + 1))
    r_end = post("S5_unverified_after_hard_end", out, f, work, cname)
    wl = r_end["watchdog_log"]
    check("S5 an unverifiable cleanup is never success: exit 6, receipt verified false (scratch present), no .cleanup_done, the "
          "watchdog stays armed after the launcher exits and its own retry at HARD_END - 15 also reports NOT verified",
          r_exit["launcher_rc"] == 6 and r_exit["receipt"] and r_exit["receipt"]["verified"] is False and r_exit["receipt"]["scratch_absent"] is False
          and not r_exit["cleanup_done_marker"] and wd_armed and r_exit["daemon_container_ids"] == "" and "cleanup NOT verified" in wl,
          f"rc {r_exit['launcher_rc']} receipt {r_exit['receipt']} armed {wd_armed} | {wl.strip().replace(chr(10), ' | ')[:300]}")
    scr = f.get("scratch")
    if scr and Path(scr).exists():
        subprocess.run(["docker", "run", "--rm", "--pull=never", "--network", "none", "-v", f"{scr}:/s", IMAGE, "rm", "-rf", "/s/rootdir"],
                       capture_output=True, timeout=120)
        shutil.rmtree(scr, ignore_errors=True)
    if alive(f.get("wd_pid"), f.get("wd_start")):
        os.kill(int(f["wd_pid"]), signal.SIGTERM)
    time.sleep(0.5)
    check("S5 cleanup of the test itself: the root-owned scratch removed through Docker, the armed watchdog stopped (its state file with it)",
          not (scr and Path(scr).exists()) and not alive(f.get("wd_pid"), f.get("wd_start")) and not Path(f.get("wd_state", "/x")).exists())
    return work


def s4():
    """Identity: (a) a verified cleanup ends the watchdog before any signal; (b) a pid with the wrong start time (a recycled
    pid) is never signalled, neither as the launcher nor as the fetcher."""
    work = Path(tempfile.mkdtemp(prefix="rp_dreal_S4_"))
    victim = subprocess.Popen(["sleep", "120"])
    vs = proc_start(victim.pid)
    try:
        resa = work / "a"
        (resa / "fetch").mkdir(parents=True)
        (resa / ".cleanup_done").write_text("")
        st = work / "state_a"
        st.write_text(f"RESULTS={resa}\nDOCKER=docker\n")
        ra = subprocess.run(["bash", "-c", f'set -euo pipefail; source {PROBE}/box/rp_lib.sh; HARD_END=$(( $(date +%s) + 20 )); '
                                           f'STAGE_END=$(( $(date +%s) + 1 )); watchdog {victim.pid} {vs} {st}'], capture_output=True, text=True, timeout=30)
        a_ok = victim.poll() is None and "already verified, no signal" in (resa / "WATCHDOG.txt").read_text()
        resb = work / "b"
        (resb / "fetch").mkdir(parents=True)
        (resb / "fetch/fetcher.pid").write_text(f"{victim.pid} 1\n")   # the victim's pid with a start time that is not its own
        st = work / "state_b"
        st.write_text(f"RESULTS={resb}\nDOCKER=docker\nCNAME=rp_dreal_S4_none_{os.getpid()}\n")
        t0 = time.time()
        rb = subprocess.run(["bash", "-c", f'set -euo pipefail; source {PROBE}/box/rp_lib.sh; HARD_END=$(( $(date +%s) + 17 )); '
                                           f'STAGE_END=$(( $(date +%s) + 1 )); watchdog {victim.pid} 1 {st}'], capture_output=True, text=True, timeout=40)
        wl = (resb / "WATCHDOG.txt").read_text()
        b_ok = victim.poll() is None and "is gone: no signal" in wl and "done" in wl and time.time() - t0 < 20
        rec = {"scenario": "S4_identity", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "victim_pid": victim.pid, "victim_start": vs,
               "a_rc": ra.returncode, "a_log": (resa / "WATCHDOG.txt").read_text(), "b_rc": rb.returncode, "b_log": wl,
               "b_receipt": json.loads((resb / "cleanup_receipt.json").read_text()) if (resb / "cleanup_receipt.json").exists() else None,
               "victim_alive_after_both": victim.poll() is None}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "S4_identity.json").write_text(json.dumps(rec, indent=1))
        check("S4a completion before signalling: with a verified cleanup the watchdog sends nothing at STAGE_END (the 'launcher' lives)", a_ok,
              rec["a_log"].strip())
        check("S4b a recycled pid (start time mismatch) is never signalled, as the launcher or as the fetcher; the watchdog still "
              "verifies with the daemon and ends before HARD_END", b_ok, wl.strip().replace("\n", " | ")[:300])
    finally:
        victim.kill()
        victim.wait()
    return work


def main() -> int:
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode != 0:
        print(f"the judge image {IMAGE} is not present locally (never pulled here): cannot run")
        return 2
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)
    works = []
    try:
        for fn in (s1, s2, s3, s4, s5):
            works.append(fn())
    finally:
        left = []
        for c in CREATED:
            subprocess.run(["docker", "rm", "-f", c], capture_output=True, timeout=60)
            if daemon_has(c)[1]:
                left.append(c)
        check("Z every container this test created is gone (daemon asked by name)", not left, str(left))
        for w in works:
            shutil.rmtree(w, ignore_errors=True)
    bad = [n for n, ok in RES if not ok]
    print(f"\nDOCKER_REAL {len(RES) - len(bad)}/{len(RES)} OK" + (f"; FAILED {bad}" if bad else ""))
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
