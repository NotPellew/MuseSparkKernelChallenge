#!/usr/bin/env python3
"""The v24 launcher's memory section (box/run_m0e.sh, "4m.", REPORT ONLY; PREREG_m0e.md section 0.M) and its lines in
final_verdicts, run for real in bash under the launcher's own `set -euo pipefail`, with the pinned rp_lib.sh and stub
commands: a fake packet (a three-file base tree, a fake v2d patch and a fake v2c patch with their manifests), a fake
fetcher, a fake probe, a logging stand-in for `docker exec` and a fake nvidia-smi. No Docker, no GPU, no network.
The section's text and the two call-site lines of s3_run (`S3_RAN=1`, `mem_part || true`) are cut from the launcher;
nothing of them is rewritten. (v26: the extension's call `ext_part "$wrc" || true` sits between those two lines; S0
checks exactly that order, and the cut leaves it out: tests/test_ext_section.py runs it.)
  T1 a clean run: both trees verify (stock = the patched tree with the patch reversed; v2c = stock + v2c's patch), one
     fetch into $SCRATCH/mem with its own state dir, then the arms in the order stock, v2c, v2d, each with its own tree as
     PYTHONPATH and RP_SCRATCH=$SCRATCH/mem; $SCRATCH/mem removed after; nothing outside 60_memory/, $SCRATCH/mem and
     $TREE/mem changes (batch_env.txt gains its lines)
  T2 a tree that does not verify (v2c's md5s, then the base list): not run, no fetch, no arm
  T3 the fetch fails: not run, no arm;  T4 the fetch hangs: killed at its cap, not run
  T5 an arm hangs: TERM at its cap, the next arms still run;  T5b an arm ignores TERM: KILL 15 s later
  T6 no time for the fetch: not run;  T6b no time for the arms after the fetch: each arm recorded as skipped
  T7 MEM_END holds with the real caps: an arm that ignores TERM ends by MEM_END, the later arms are skipped
  In every case the call site returns and the caller's next line runs (no exit, no errexit).
  V1-V3 final_verdicts: the job's exit code is verdicts.py's whatever box/mem_report.py does (0, 1, 3, a crash, a hang
     past its 30-s cap); its code is recorded in 60_memory/report_exitcode; without 60_memory/ it is not run at all
  python3 -I -B serving/m0e_20261114_v27/tests/test_mem_section.py"""
import difflib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
REPO = PKT.parents[1]
SH = (PKT / "box/run_m0e.sh").read_text()
RPLIB = REPO / "serving/m0_20261104_realprobe/box/rp_lib.sh"
RESULTS_ = []
SEC0 = "# ------------------------------------------------------------------------------------------ 4m."
SEC1 = "# ------------------------------------------------------------------------------------------ 5. cleanup"


def check(name, cond, detail=""):
    RESULTS_.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail else ""), flush=True)


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def cut_section() -> str:
    return SH[SH.index(SEC0):SH.index(SEC1)]


def call_site() -> str:
    s3 = SH[SH.index("\ns3_run() {"):]
    s3 = s3[:s3.index("\n}\n")]
    lines = s3.splitlines()
    k = lines.index("  S3_RAN=1")
    rest = lines[k + 1:k + 3]
    if rest and rest[0].split("#")[0].strip() == EXT_CALL:   # v26: the extension's call sits between them (S0 checks it;
        rest = rest[1:]                                      # tests/test_ext_section.py runs it), so it is not cut here
    return "\n".join([lines[k]] + rest[:1]) + "\n"


EXT_CALL = 'ext_part "$wrc" || true'


def s3_after_ran() -> list:
    """The two lines of s3_run after `S3_RAN=1`, comments stripped."""
    s3 = SH[SH.index("\ns3_run() {"):]
    lines = s3[:s3.index("\n}\n")].splitlines()
    k = lines.index("  S3_RAN=1")
    return [ln.split("#")[0].strip() for ln in lines[k + 1:k + 3]]


def final_verdicts_fn() -> str:
    i = SH.index("\nfinal_verdicts() {")
    return SH[i + 1:SH.index("\n}\n", i) + 3]


def gitdiff(path: str, old, new) -> str:
    """One file's diff in git's format (old None = a new file)."""
    a = [] if old is None else old.splitlines(keepends=True)
    b = new.splitlines(keepends=True)
    head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n" if old is None else "")
    body = "".join(difflib.unified_diff(a, b, "/dev/null" if old is None else f"a/{path}", f"b/{path}", n=3))
    return head + body


BASE = {"python/sglang/a.py": "x = 1\ny = 2\nz = 3\n", "python/sglang/b.py": "b = 1\n", "python/sglang/sub/c.py": "c = 1\n"}
V2D = {"python/sglang/a.py": "x = 1\ny = 20\nz = 3\n", "python/sglang/new.py": "n = 'v2d'\n"}
V2C = {"python/sglang/a.py": "x = 1\ny = 200\nz = 3\n", "python/sglang/new.py": "n = 'v2c'\n"}
FAKE_FETCH = r'''import os, sys, time, json
a = sys.argv[1:]
def arg(k): return a[a.index(k) + 1]
mode = os.environ.get("FAKE_FETCH", "ok")
open(os.path.join(os.environ["LOGDIR"], "fetch_calls.txt"), "a").write(json.dumps(a) + "\n")
if mode == "hang":
    time.sleep(1000)
if mode == "slow":
    time.sleep(3)
if mode == "fail":
    sys.exit(3)
open(os.path.join(arg("--scratch"), "L1.r0.gate_up_proj.bin"), "wb").write(b"\0" * 16)
open(os.path.join(arg("--state-dir"), "fetch_state.json"), "w").write('{"status": "complete"}')
print("FETCH complete rc=0: 1/1 items (fake)")
'''
FAKE_PROBE = r'''import os, sys, time, json, signal
a = sys.argv[1:]
def arg(k): return a[a.index(k) + 1]
arm = arg("--arm")
mode = os.environ.get("FAKE_ARM_" + arm, "ok")
open(os.path.join(os.environ["LOGDIR"], "arm_calls.txt"), "a").write(json.dumps(
    {"arm": arm, "PYTHONPATH": os.environ.get("PYTHONPATH"), "RP_SCRATCH": os.environ.get("RP_SCRATCH"), "t": time.time(),
     "budget": arg("--budget-s"), "scratch_has": sorted(os.listdir(os.environ["RP_SCRATCH"]))}) + "\n")
if mode == "hang_noterm":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode.startswith("hang"):
    time.sleep(1000)
os.makedirs(arg("--out"), exist_ok=True)
open(os.path.join(arg("--out"), f"mem_{arm}.json"), "w").write(json.dumps({"arm": arm}))
print(f"M0E_MEM {arm} done (fake)")
'''
FAKE_PY = {  # final_verdicts' stand-ins: box/m0e_score.py, box/verdicts.py, box/mem_report.py
    "m0e_score.py": "import sys; print('M0E VERDICT PASS (fake)'); sys.exit(0)\n",
    "verdicts.py": "import os, sys; print('VERDICTS (fake)'); sys.exit(int(os.environ['FAKE_VRC']))\n",
    "mem_report.py": ("import os, sys, time\nm = os.environ.get('FAKE_MR', '0')\n"
                      "open(os.path.join(os.environ['LOGDIR'], 'mem_report_ran'), 'w').write(m)\n"
                      "print('M0E MEMORY (report only): fake ' + m)\n"
                      "if m == 'crash': raise RuntimeError('boom')\n"
                      "if m == 'hang': time.sleep(1000)\nsys.exit(int(m))\n"),
}


def make_world(td: Path, v2c_md5_bad=False, base_md5_bad=False) -> dict:
    root = td / "root"
    pkt, rpb, logd, bin_ = root / "pkt", root / "rpb", td / "log", td / "bin"
    for d in (pkt / "box", pkt / "manifest", rpb / "box", rpb / "manifest", logd, bin_):
        d.mkdir(parents=True)
    patch = "".join(gitdiff(p, BASE.get(p), t) for p, t in sorted(V2D.items()))
    v2c_patch = "".join(gitdiff(p, BASE.get(p), t) for p, t in sorted(V2C.items()))
    (pkt / "patch.diff").write_text(patch)
    (pkt / "manifest/v2c_patch.diff").write_text(v2c_patch)
    (pkt / "manifest/297e54fd_files.txt").write_text("".join(f"{p}\n" for p in sorted(BASE, key=str.encode)))
    (pkt / "manifest/base_297e54fd.md5").write_text("".join(f"{md5(t.encode()) if not (base_md5_bad and p.endswith('b.py')) else '0' * 32}  {p}\n"
                                                            for p, t in sorted(BASE.items())))
    v2c_tree = {**BASE, **V2C}
    (pkt / "manifest/tree_v2c.md5").write_text("".join(f"{md5(v2c_tree[p].encode()) if not v2c_md5_bad else '1' * 32}  {p}\n"
                                                       for p in sorted(V2C)))
    (pkt / "box/mem_probe.py").write_text(FAKE_PROBE)
    for n, t in FAKE_PY.items():
        (pkt / "box" / n).write_text(t)
    (rpb / "box/hfrange.py").write_text(FAKE_FETCH)
    (rpb / "manifest/PINNED_MANIFEST.json").write_text("{}")
    # the stand-in for `docker exec CNAME`: logs, then runs the command here. The launcher's `pkill -9 -f wgs_build_child`
    # after a timed-out arm runs inside the container on the box; here it is logged, not run (on this host it would match
    # the harness's own bash, whose script text contains the pattern)
    (bin_ / "fake_exec").write_text(f'#!/usr/bin/env bash\necho "$*" >> "{logd}/exec_calls.txt"\n'
                                    '[[ "$1" == pkill ]] && exit 0\nexec "$@"\n')
    (bin_ / "nvidia-smi").write_text("#!/usr/bin/env bash\necho '0 MiB'\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    tree, scratch, results = td / "tree", td / "scratch", root / "results"
    for d in (tree, scratch, results / "fetch"):
        d.mkdir(parents=True)
    for p, t in BASE.items():
        (tree / p).parent.mkdir(parents=True, exist_ok=True)
        (tree / p).write_text(t)
    subprocess.run(["git", "apply", "--whitespace=error-all", str(pkt / "patch.diff")], cwd=tree, check=True)
    (results / "batch_env.txt").write_text("utc=fake\n")
    (results / "fetch/fetch_state.json").write_text('{"status": "complete", "stage3": true}')
    (scratch / "L17.r0.down_proj.bin").write_bytes(b"\1" * 8)   # stage 3's weight file: must stay untouched
    return {"root": root, "pkt": pkt, "rpb": rpb, "log": logd, "bin": bin_, "tree": tree, "scratch": scratch, "results": results}


def inventory(w) -> dict:
    out = {}
    for base in (w["results"], w["scratch"], w["tree"]):
        for p in sorted(base.rglob("*")):
            rel = str(p.relative_to(w["root"].parent))
            if p.is_file() and "/60_memory/" not in f"/{rel}/" and "/mem/" not in f"/{rel}/" and not rel.endswith("batch_env.txt"):
                out[rel] = md5(p.read_bytes())
    return out


def run_section(w, stage_end_in: int, env: dict, caps: str = "MEM_FETCH=120 MEM_TREE=60 MEM_STOCK=150 MEM_V2C=180 MEM_V2D=180",
                timeout: int = 200):
    script = (f"set -euo pipefail\nsource '{RPLIB}'\nREPO='{w['root']}'\ncd \"$REPO\"\nM0E=pkt\nRPB=rpb\n"
              f"RESULTS='{w['results']}'\nTREE='{w['tree']}'\nSCRATCH='{w['scratch']}'\nEXEC=('{w['bin']}/fake_exec')\n"
              f"IMG_TREE_MD5=120\n{caps}\nNOW=$(date +%s)\nSTAGE_END=$(( NOW + {stage_end_in} ))\nHARD_END=$(( STAGE_END + 120 ))\n"
              f"echo \"STAGE_END=$STAGE_END\"\n"
              + cut_section() + "\n" + call_site() + 'echo "AFTER_MEM $(date +%s)"\n')
    t0 = time.time()
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, "PATH": f"{w['bin']}:{os.environ['PATH']}", "LOGDIR": str(w["log"]), **env})
    out = p.stdout + p.stderr
    after = [ln for ln in out.splitlines() if ln.startswith("AFTER_MEM ")]
    se = int(next(ln for ln in out.splitlines() if ln.startswith("STAGE_END="))[10:])
    return {"rc": p.returncode, "out": out, "after": int(after[0].split()[1]) if after else None, "secs": time.time() - t0,
            "mem_end": se - 180}


def calls(w, name):
    p = w["log"] / name
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def not_run(w):
    p = w["results"] / "60_memory/not_run"
    return p.read_text().strip() if p.exists() else None


def main() -> int:
    check("S0 the section and the call site are cut from the launcher: s3_run's `S3_RAN=1` is followed by the extension's call "
          "(v26), then `mem_part || true`",
          s3_after_ran() == [EXT_CALL, "mem_part || true"]
          and call_site().splitlines()[0] == "  S3_RAN=1" and call_site().splitlines()[1].split("#")[0].strip() == "mem_part || true"
          and "mem_part() {" in cut_section() and "mem_arm() {" in cut_section() and "mem_trees() {" in cut_section())
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        inv0 = inventory(w)
        r = run_section(w, 1000, {})
        a = calls(w, "arm_calls.txt")
        dm = w["results"] / "60_memory"
        st, vc = w["tree"] / "mem/stock/python/sglang", w["tree"] / "mem/v2c/python/sglang"
        ok = (r["rc"] == 0 and r["after"] is not None and not_run(w) is None and [x["arm"] for x in a] == ["stock", "v2c", "v2d"]
              and [x["PYTHONPATH"] for x in a] == [f"{w['tree']}/mem/stock/python", f"{w['tree']}/mem/v2c/python", f"{w['tree']}/python"]
              and all(x["RP_SCRATCH"] == f"{w['scratch']}/mem" and x["scratch_has"] == ["L1.r0.gate_up_proj.bin"] for x in a)
              and [(dm / x / "exitcode").read_text().strip() for x in ("stock", "v2c", "v2d")] == ["0", "0", "0"]
              and all((dm / x / "run" / f"mem_{x}.json").exists() for x in ("stock", "v2c", "v2d"))
              and not (w["scratch"] / "mem").exists() and (dm / "fetch/fetch_state.json").exists()
              and (st / "a.py").read_text() == BASE["python/sglang/a.py"] and not (st / "new.py").exists()
              and (vc / "a.py").read_text() == V2C["python/sglang/a.py"] and (vc / "new.py").read_text() == V2C["python/sglang/new.py"]
              and (w["tree"] / "python/sglang/a.py").read_text() == V2D["python/sglang/a.py"]
              and "mem_end_epoch=" in (w["results"] / "batch_env.txt").read_text())
        fc = calls(w, "fetch_calls.txt")
        own = (len(fc) == 1 and fc[0][fc[0].index("--scratch") + 1] == f"{w['scratch']}/mem"
               and fc[0][fc[0].index("--state-dir") + 1] == str(dm / "fetch") and fc[0][fc[0].index("--plan") + 1] == "pkt/manifest/fetch_plan_mem.json")
        check("T1 clean run: trees verified (stock = patch reversed, v2c = stock + v2c's patch), one fetch into $SCRATCH/mem with "
              "its own state dir and plan, arms stock -> v2c -> v2d on their own trees, $SCRATCH/mem removed, the caller goes on",
              ok and own, {"rc": r["rc"], "not_run": not_run(w), "arms": a, "fetch": fc, "out": r["out"][-600:]})
        check("T1b nothing outside 60_memory/, $SCRATCH/mem and $TREE/mem changed (stage 3's fetch state and weight file, the "
              "patched tree)", inventory(w) == inv0, sorted(set(inventory(w).items()) ^ set(inv0.items()))[:4])
    for name, kw, want in (("T2 v2c's tree md5s do not match", {"v2c_md5_bad": True}, "tree did not verify"),
                           ("T2b the stock tree's md5s do not match 297e54fd's", {"base_md5_bad": True}, "tree did not verify")):
        with tempfile.TemporaryDirectory() as td:
            w = make_world(Path(td), **kw)
            r = run_section(w, 1000, {})
            check(f"{name}: not run, no fetch, no arm; the caller goes on", r["rc"] == 0 and r["after"] is not None
                  and want in (not_run(w) or "") and not calls(w, "fetch_calls.txt") and not calls(w, "arm_calls.txt"),
                  {"rc": r["rc"], "not_run": not_run(w), "out": r["out"][-400:]})
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 1000, {"FAKE_FETCH": "fail"})
        check("T3 the fetch exits 3: not run (exit 3 named), no arm; the caller goes on", r["rc"] == 0 and r["after"] is not None
              and "memory fetch did not complete (exit 3" in (not_run(w) or "") and not calls(w, "arm_calls.txt"), (not_run(w), r["out"][-300:]))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 1000, {"FAKE_FETCH": "hang"}, caps="MEM_FETCH=5 MEM_TREE=60 MEM_STOCK=150 MEM_V2C=180 MEM_V2D=180")
        check("T4 the fetch hangs: KILLed at its 5-s cap (timeout's exit 124), not run, no arm", r["rc"] == 0 and r["after"] is not None
              and "(exit 124" in (not_run(w) or "") and not calls(w, "arm_calls.txt") and r["secs"] < 20, (not_run(w), round(r["secs"], 1)))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 1000, {"FAKE_ARM_stock": "hang"}, caps="MEM_FETCH=120 MEM_TREE=60 MEM_STOCK=4 MEM_V2C=180 MEM_V2D=180")
        dm = w["results"] / "60_memory"
        ex = [(dm / x / "exitcode").read_text().strip() if (dm / x / "exitcode").exists() else None for x in ("stock", "v2c", "v2d")]
        pk = [ln for ln in (w["log"] / "exec_calls.txt").read_text().splitlines() if ln.startswith("pkill")]
        check("T5 the stock arm hangs: TERM at its 4-s cap (exit 124), the build-child pkill sent into the container, v2c and "
              "v2d still run (exit 0)", r["rc"] == 0 and r["after"] is not None and ex == ["124", "0", "0"] and r["secs"] < 25
              and pk == ["pkill -9 -f wgs_build_child"], (ex, pk, round(r["secs"], 1)))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 1000, {"FAKE_ARM_v2c": "hang_noterm"}, caps="MEM_FETCH=120 MEM_TREE=60 MEM_STOCK=150 MEM_V2C=4 MEM_V2D=180")
        dm = w["results"] / "60_memory"
        ex = [(dm / x / "exitcode").read_text().strip() if (dm / x / "exitcode").exists() else None for x in ("stock", "v2c", "v2d")]
        check("T5b the v2c arm ignores TERM: KILLed 15 s after its 4-s cap (exit 137), v2d still runs", r["rc"] == 0
              and r["after"] is not None and ex == ["0", "137", "0"] and 18 < r["secs"] < 40, (ex, round(r["secs"], 1)))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 180 + 80, {})
        check("T6 MEM_END 80 s away: no time for the fetch (cap under 60 s): not run, no fetch, no arm", r["rc"] == 0
              and r["after"] is not None and "no time left for the memory fetch" in (not_run(w) or "")
              and not calls(w, "fetch_calls.txt") and not calls(w, "arm_calls.txt"), (not_run(w), r["out"][-300:]))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 180 + 92, {"FAKE_FETCH": "slow"})
        dm = w["results"] / "60_memory"
        sk = [(dm / x / "skipped").exists() and not (dm / x / "exitcode").exists() for x in ("stock", "v2c", "v2d")]
        check("T6b MEM_END 92 s away and a 3-s fetch: each arm recorded as skipped, none started", r["rc"] == 0
              and r["after"] is not None and sk == [True] * 3 and not calls(w, "arm_calls.txt"), (sk, r["out"][-300:]))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 180 + 95, {"FAKE_ARM_stock": "hang_noterm"})
        dm = w["results"] / "60_memory"
        ex = (dm / "stock/exitcode").read_text().strip() if (dm / "stock/exitcode").exists() else None
        sk = [(dm / x / "skipped").exists() for x in ("v2c", "v2d")]
        check("T7 the real caps, MEM_END 95 s away, the stock arm ignoring TERM: its cap is clipped to MEM_END - 30, the KILL "
              "follows 15 s later, v2c and v2d are skipped, and the section returns by MEM_END", r["rc"] == 0
              and r["after"] is not None and r["after"] <= r["mem_end"] and ex == "137" and sk == [True, True],
              {"ex": ex, "skipped": sk, "after": r["after"], "mem_end": r["mem_end"], "secs": round(r["secs"], 1)})
    # ---- final_verdicts: the exit code is verdicts.py's
    fv = final_verdicts_fn()
    outs = []
    for mr, vrc, with_dir in (("0", 21, True), ("1", 0, True), ("3", 1, True), ("crash", 0, True), ("hang", 7, True), ("1", 20, False)):
        with tempfile.TemporaryDirectory() as td:
            w = make_world(Path(td))
            if with_dir:
                (w["results"] / "60_memory").mkdir()
            script = (f"set -euo pipefail\nsource '{RPLIB}'\nREPO='{w['root']}'\ncd \"$REPO\"\nM0E=pkt\nRESULTS='{w['results']}'\n"
                      f"START=$(date +%s)\nHARD_END=$(( START + 12 ))\nS3_RAN=1\nCLEANUP_VERIFIED=1\n" + fv + "final_verdicts\necho NOT_REACHED\n")
            t0 = time.time()
            p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                               env={**os.environ, "LOGDIR": str(w["log"]), "FAKE_VRC": str(vrc), "FAKE_MR": mr})
            rec = w["results"] / "60_memory/report_exitcode"
            outs.append((mr, vrc, with_dir, p.returncode, rec.read_text().strip() if rec.exists() else None,
                         (w["log"] / "mem_report_ran").exists(), round(time.time() - t0, 1), "NOT_REACHED" in p.stdout))
    want = [("0", 21, True, 21, "0", True), ("1", 0, True, 0, "1", True), ("3", 1, True, 1, "3", True),
            ("crash", 0, True, 0, "1", True), ("hang", 7, True, 7, "124", True), ("1", 20, False, 20, None, False)]
    check("V1 final_verdicts: the job exits with verdicts.py's code whatever the memory report returns (0, 1, 3, a crash, a "
          "hang KILLed at its clipped cap); the report's code is recorded in 60_memory/report_exitcode",
          [o[:6] for o in outs[:5]] == want[:5] and not any(o[7] for o in outs), outs)
    check("V2 without 60_memory/ (stage 3 or the memory part never started), the report is not run and the exit is verdicts.py's",
          outs[5][:6] == want[5], outs[5])
    check("V3 the hanging report is bounded by HARD_END (clipped below its 30-s cap)", outs[4][6] < 20, outs[4])
    n = sum(RESULTS_)
    print(f"M0E_MEM_SECTION_TESTS {n}/{len(RESULTS_)} OK")
    return 0 if n == len(RESULTS_) else 1


if __name__ == "__main__":
    sys.exit(main())
