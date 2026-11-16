#!/usr/bin/env python3
"""The v26 launcher's extension section (box/run_m0e.sh, "4x.", PREREG_m0e.md section 0.X) and its lines in final_verdicts,
run for real in bash under the launcher's own `set -euo pipefail`, with the pinned rp_lib.sh and stubs: a fake packet (a
three-file base tree, a fake patch and its manifests), a fake fetcher, a fake probe, a logging stand-in for `docker exec`,
a fake nvidia-smi (the P4 logger), a fake nsys, and stand-ins for the scorers. No Docker, no GPU, no network. The section
and the call site (s3_run's `S3_RAN=1`, `ext_part "$wrc" || true`) are cut from the launcher; nothing of them is rewritten.
  T1 a clean run: the stock tree verifies (the patch reversed); one fetch into $SCRATCH/ext with its own plan and state dir;
     the stages in the order stock (stock tree), num, time_b1 / b2 / b3 (orders L,G,L2 / G,L2,L / L2,L,G), nsys (under the
     nsys prefix), each with its tree as PYTHONPATH, RP_SCRATCH, RP_EXT_SCRATCH and V2E_WORK; a P4 log per timing block,
     open exactly while its block runs; nsys stats after; $SCRATCH/ext removed; nothing outside 50_v2e/, $SCRATCH/ext and
     $TREE/ext changed; the caller goes on
  T2 the warm-up was not clean: not run, no fetch, no stage;  T3 the stock tree does not verify: not run
  T4 the fetch exits 3: not run;  T4b the fetch hangs: KILLed at its cap, not run
  T5 the num stage hangs: TERM at its cap (124), the later stages still run
  T6 EXT_END close: the later stages are recorded as skipped, none started, the section returns by EXT_END
  v28: the stages begin with jit (the stock tree, --kind stock) and jit_forced (the patched tree, --kind forced), and every
     stage gets SGLANG_JIT_CACHE_DIR=/tmp/v2e_jit;  T7 the jit stage hangs: TERM at its cap (124), every later stage still runs
  v29: a third warm-up, jit_fast (the patched tree, --kind fast), follows jit_forced; every stage also gets
     TRITON_CACHE_DIR=/tmp/v2e_triton; the timing blocks run the five arms in the orders L,G,H,G2,D / H,G2,D,L,G / D,L,G,H,G2
     (box/v2e_score.py BLOCKS);  T8 the jit_fast stage hangs: TERM at its cap (124), every later stage still runs
  V1-V3 final_verdicts: v2e_score.py runs when 50_v2e/ exists and stage 3 ran, and its exit code reaches verdicts.py as
     --ext-exit; without 50_v2e/ verdicts.py gets --ext-exit none; the job's exit code is verdicts.py's
  python3 -I -B serving/m0e_20261116_v30/tests/test_ext_section.py"""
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
SEC0 = "# ------------------------------------------------------------------------------------------ 4x."
SEC1 = "# ------------------------------------------------------------------------------------------ 4m."
RESULTS_ = []
N9 = ("jit", "jit_forced", "jit_fast", "stock", "num", "time_b1", "time_b2", "time_b3", "nsys")   # v29: the stages that write an exitcode, in order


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
    return "\n".join(lines[k:k + 2]) + "\n"


def final_verdicts_fn() -> str:
    i = SH.index("\nfinal_verdicts() {")
    return SH[i + 1:SH.index("\n}\n", i) + 3]


def gitdiff(path, old, new) -> str:
    a = [] if old is None else old.splitlines(keepends=True)
    head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n" if old is None else "")
    return head + "".join(difflib.unified_diff(a, new.splitlines(keepends=True), "/dev/null" if old is None else f"a/{path}", f"b/{path}", n=3))


BASE = {"python/sglang/a.py": "x = 1\ny = 2\nz = 3\n", "python/sglang/b.py": "b = 1\n"}
PATCHED = {"python/sglang/a.py": "x = 1\ny = 20\nz = 3\n", "python/sglang/new.py": "n = 1\n"}
FAKE_FETCH = r'''import os, sys, time, json
a = sys.argv[1:]
def arg(k): return a[a.index(k) + 1]
mode = os.environ.get("FAKE_FETCH", "ok")
open(os.path.join(os.environ["LOGDIR"], "fetch_calls.txt"), "a").write(json.dumps(a) + "\n")
if mode == "hang":
    time.sleep(1000)
if mode == "fail":
    sys.exit(3)
open(os.path.join(arg("--scratch"), "L59.r0.gate_up_proj.bin"), "wb").write(b"\0" * 16)
open(os.path.join(arg("--state-dir"), "fetch_state.json"), "w").write('{"status": "complete"}')
print("FETCH complete rc=0 (fake)")
'''
FAKE_PROBE = r'''import os, sys, time, json
a = sys.argv[1:]
stage = a[0]
def arg(k): return a[a.index(k) + 1] if k in a else None
mode = os.environ.get("FAKE_STAGE_" + stage + (arg("--order") or "").replace(",", "") + (arg("--kind") or ""), "ok")
open(os.path.join(os.environ["LOGDIR"], "stage_calls.txt"), "a").write(json.dumps(
    {"stage": stage, "order": arg("--order"), "out": arg("--out"), "budget": arg("--budget-s"), "PYTHONPATH": os.environ.get("PYTHONPATH"),
     "RP_SCRATCH": os.environ.get("RP_SCRATCH"), "RP_EXT_SCRATCH": os.environ.get("RP_EXT_SCRATCH"), "V2E_WORK": os.environ.get("V2E_WORK"),
     "kind": arg("--kind"), "JIT": os.environ.get("SGLANG_JIT_CACHE_DIR"), "TRITON": os.environ.get("TRITON_CACHE_DIR"), "nsys": os.environ.get("UNDER_NSYS"), "t": time.time()}) + "\n")
if mode == "hang":
    time.sleep(1000)
os.makedirs(arg("--out"), exist_ok=True)
open(os.path.join(arg("--out"), f"stage_{stage}.json"), "w").write(json.dumps({"verdict": "DONE"}))
print(f"V2E_PROBE {stage} done (fake)")
'''
FAKE_PY = {
    "m0e_score.py": "import sys; print('M0E VERDICT PASS (fake)'); sys.exit(0)\n",
    "v2e_score.py": ("import os, sys\nopen(os.path.join(os.environ['LOGDIR'], 'v2e_score_ran'), 'w').write(' '.join(sys.argv[1:]))\n"
                     "print('V2E EXTENSION (fake)'); sys.exit(int(os.environ.get('FAKE_XRC', '0')))\n"),
    "verdicts.py": ("import os, sys\nopen(os.path.join(os.environ['LOGDIR'], 'verdicts_argv'), 'w').write(' '.join(sys.argv[1:]))\n"
                    "sys.exit(int(os.environ['FAKE_VRC']))\n"),
    "mem_report.py": "import sys; sys.exit(0)\n",
}


def make_world(td: Path, base_md5_bad=False) -> dict:
    root = td / "root"
    pkt, rpb, logd, bin_ = root / "pkt", root / "rpb", td / "log", td / "bin"
    for d in (pkt / "box", pkt / "manifest", rpb / "box", rpb / "manifest", logd, bin_):
        d.mkdir(parents=True)
    (pkt / "patch.diff").write_text("".join(gitdiff(p, BASE.get(p), t) for p, t in sorted(PATCHED.items())))
    (pkt / "manifest/297e54fd_files.txt").write_text("".join(f"{p}\n" for p in sorted(BASE, key=str.encode)))
    (pkt / "manifest/base_297e54fd.md5").write_text("".join(f"{md5(t.encode()) if not (base_md5_bad and p.endswith('b.py')) else '0' * 32}  {p}\n"
                                                            for p, t in sorted(BASE.items())))
    (pkt / "box/v2e_probe.py").write_text(FAKE_PROBE)
    for n, t in FAKE_PY.items():
        (pkt / "box" / n).write_text(t)
    (rpb / "box/hfrange.py").write_text(FAKE_FETCH)
    (rpb / "manifest/PINNED_MANIFEST.json").write_text("{}")
    (bin_ / "fake_exec").write_text(f'#!/usr/bin/env bash\necho "$*" >> "{logd}/exec_calls.txt"\n[[ "$1" == pkill ]] && exit 0\nexec "$@"\n')
    (bin_ / "nvidia-smi").write_text(f'#!/usr/bin/env bash\necho "nvidia-smi $*" >> "{logd}/smi_calls.txt"\n'
                                     'if [[ " $* " == *" -lms "* ]]; then while true; do echo "2026/11/14 00:00:00.000, 1830 MHz, 3201 MHz, 0x0000000000000000, 50 %, 300.00 W"; sleep 0.1; done; fi\n'
                                     'echo "0x0000000000000000"\n')
    (bin_ / "nsys").write_text(f'#!/usr/bin/env bash\necho "nsys $*" >> "{logd}/nsys_calls.txt"\n'
                               'if [[ "$1" == profile ]]; then shift; o=""; while [[ "$1" != python3 ]]; do [[ "$1" == -o ]] && o="$2"; shift; done\n'
                               '  mkdir -p "$(dirname "$o")"; echo rep > "$o.nsys-rep"; UNDER_NSYS=1 exec "$@"; fi\n'
                               'if [[ "$1" == stats ]]; then o=""; for x in "$@"; do [[ "$prev" == -o ]] && o="$x"; prev="$x"; done; echo k > "${o}_cuda_gpu_kern_sum.csv"; fi\n')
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
    (scratch / "L17.r0.down_proj.bin").write_bytes(b"\1" * 8)
    return {"root": root, "pkt": pkt, "log": logd, "bin": bin_, "tree": tree, "scratch": scratch, "results": results}


def inventory(w) -> dict:
    out = {}
    for base in (w["results"], w["scratch"], w["tree"]):
        for p in sorted(base.rglob("*")):
            rel = str(p.relative_to(w["root"].parent))
            if p.is_file() and "/50_v2e/" not in f"/{rel}/" and "/ext/" not in f"/{rel}/" and not rel.endswith("batch_env.txt"):
                out[rel] = md5(p.read_bytes())
    return out


def caps_line() -> str:
    """v28: the launcher's own caps line (its values are the sealed ones)."""
    return next(ln for ln in cut_section().splitlines() if ln.startswith("EXT_FETCH="))


def with_cap(**kw) -> str:
    line = caps_line()
    for k, v in kw.items():
        old = next(x for x in line.split() if x.startswith(f"{k}="))
        line = line.replace(old, f"{k}={v}")
    return line


def run_section(w, stage_end_in, env, wrc="0", caps=None, timeout=300):
    sec = cut_section()
    if caps:
        sec = sec.replace(caps_line(), caps)
    script = (f"set -euo pipefail\nsource '{RPLIB}'\nREPO='{w['root']}'\ncd \"$REPO\"\nM0E=pkt\nRPB=rpb\nRESULTS='{w['results']}'\n"
              f"TREE='{w['tree']}'\nSCRATCH='{w['scratch']}'\nEXEC=('{w['bin']}/fake_exec')\nIMG_TREE_MD5=120\nwrc={wrc}\n"
              f"NOW=$(date +%s)\nSTAGE_END=$(( NOW + {stage_end_in} ))\nHARD_END=$(( STAGE_END + 120 ))\necho \"STAGE_END=$STAGE_END\"\n"
              + sec + "\n" + call_site() + 'echo "AFTER_EXT $(date +%s)"\n')
    script = script.replace("  mem_part || true", "  :")
    t0 = time.time()
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, "PATH": f"{w['bin']}:{os.environ['PATH']}", "LOGDIR": str(w["log"]), **env})
    out = p.stdout + p.stderr
    after = [ln for ln in out.splitlines() if ln.startswith("AFTER_EXT ")]
    se = int(next(ln for ln in out.splitlines() if ln.startswith("STAGE_END="))[10:])
    return {"rc": p.returncode, "out": out, "after": int(after[0].split()[1]) if after else None, "secs": time.time() - t0, "ext_end": se - 180}


def calls(w, name):
    p = w["log"] / name
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def not_run(w):
    p = w["results"] / "50_v2e/not_run"
    return p.read_text().strip() if p.exists() else None


def main() -> int:
    cs = call_site().splitlines()
    check("S0 the section and the call site are cut from the launcher: s3_run's `S3_RAN=1` is followed by `ext_part \"$wrc\" || true`",
          cs[0] == "  S3_RAN=1" and cs[1].split("#")[0].strip() == 'ext_part "$wrc" || true' and "ext_part() {" in cut_section()
          and "ext_stage() {" in cut_section() and "ext_tree() {" in cut_section())
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        inv0 = inventory(w)
        r = run_section(w, 2000, {})
        st = calls(w, "stage_calls.txt")
        dx = w["results"] / "50_v2e"
        order = [(c["stage"], c["order"] or c["kind"]) for c in st]
        want = [("jit", "stock"), ("jit", "forced"), ("jit", "fast"), ("stock", None), ("num", None), ("time", "L,G,H,G2,D"),
                ("time", "H,G2,D,L,G"), ("time", "D,L,G,H,G2"), ("nsys", None)]
        trees = [c["PYTHONPATH"] for c in st]
        envs_ok = all(c["RP_SCRATCH"] == str(w["scratch"]) and c["RP_EXT_SCRATCH"] == f"{w['scratch']}/ext" and c["V2E_WORK"] == "/tmp/v2e_work"
                      and c["JIT"] == "/tmp/v2e_jit" and c["TRITON"] == "/tmp/v2e_triton" for c in st)
        fc = calls(w, "fetch_calls.txt")
        own = (len(fc) == 1 and fc[0][fc[0].index("--scratch") + 1] == f"{w['scratch']}/ext" and fc[0][fc[0].index("--state-dir") + 1] == str(dx / "fetch")
               and fc[0][fc[0].index("--plan") + 1] == "pkt/manifest/fetch_plan_ext.json")
        clk = [dx / f"time_{b}/clk.csv" for b in ("b1", "b2", "b3")]
        stock = w["tree"] / "ext/stock/python/sglang"
        ok = (r["rc"] == 0 and r["after"] is not None and not_run(w) is None and order == want
              and trees == [f"{w['tree']}/ext/stock/python", f"{w['tree']}/python", f"{w['tree']}/python", f"{w['tree']}/ext/stock/python"]
              + [f"{w['tree']}/python"] * 5
              and envs_ok and own
              and all(p.exists() and p.read_text().count("MHz") >= 2 for p in clk) and st[-1]["nsys"] == "1"
              and (dx / "nsys/run/v2e.nsys-rep").exists() and (dx / "nsys/stats_cuda_gpu_kern_sum.csv").exists()
              and not (w["scratch"] / "ext").exists() and (stock / "a.py").read_text() == BASE["python/sglang/a.py"] and not (stock / "new.py").exists()
              and all((dx / n / "exitcode").read_text().strip() == "0" for n in ("jit", "jit_forced", "jit_fast", "stock", "num", "time_b1", "time_b2", "time_b3", "nsys")))
        check("T1 clean run: stock tree (patch reversed), one fetch with its own plan, scratch and state dir, the stages in order with "
              "their trees and environment, a P4 log per timing block, nsys and its stats, $SCRATCH/ext removed, the caller goes on",
              ok, {"rc": r["rc"], "not_run": not_run(w), "order": order, "trees": trees, "fetch": fc, "out": r["out"][-500:]})
        check("T1b nothing outside 50_v2e/, $SCRATCH/ext and $TREE/ext changed", inventory(w) == inv0,
              sorted(set(inventory(w).items()) ^ set(inv0.items()))[:4])
        smi = (w["log"] / "smi_calls.txt").read_text().splitlines()
        check("T1c the P4 logger is stopped after each block (no nvidia-smi left running)",
              sum(" -lms 100" in s for s in smi) == 3 and subprocess.run(["pgrep", "-f", f"{w['bin']}/nvidia-smi"], capture_output=True).returncode != 0, smi[:4])
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 2000, {}, wrc="3")
        check("T2 the warm-up was not clean (scorer exit 3): not run, no fetch, no stage; the caller goes on", r["rc"] == 0 and r["after"] is not None
              and "warm-up was not clean" in (not_run(w) or "") and not calls(w, "fetch_calls.txt") and not calls(w, "stage_calls.txt"), (not_run(w), r["out"][-300:]))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td), base_md5_bad=True)
        r = run_section(w, 2000, {})
        check("T3 the stock tree does not verify: not run, no fetch, no stage", r["rc"] == 0 and r["after"] is not None
              and "stock tree did not verify" in (not_run(w) or "") and not calls(w, "fetch_calls.txt") and not calls(w, "stage_calls.txt"), not_run(w))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 2000, {"FAKE_FETCH": "fail"})
        check("T4 the fetch exits 3: not run (exit 3 named), no stage", r["rc"] == 0 and r["after"] is not None
              and "fetch did not complete (exit 3" in (not_run(w) or "") and not calls(w, "stage_calls.txt"), not_run(w))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 2000, {"FAKE_FETCH": "hang"}, caps=with_cap(EXT_FETCH=5))
        check("T4b the fetch hangs: KILLed at its 5-s cap (timeout's 124), not run, no stage", r["rc"] == 0 and r["after"] is not None
              and "(exit 124" in (not_run(w) or "") and not calls(w, "stage_calls.txt") and r["secs"] < 30, (not_run(w), round(r["secs"], 1)))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 2000, {"FAKE_STAGE_num": "hang"}, caps=with_cap(EXT_NUM=4))
        dx = w["results"] / "50_v2e"
        ex = [(dx / n / "exitcode").read_text().strip() if (dx / n / "exitcode").exists() else None
              for n in ("jit", "jit_forced", "jit_fast", "stock", "num", "time_b1", "time_b2", "time_b3", "nsys")]
        check("T5 the num stage hangs: TERM at its 4-s cap (124), the timing blocks and nsys still run", r["rc"] == 0 and r["after"] is not None
              and ex == ["0", "0", "0", "0", "124", "0", "0", "0", "0"], (ex, round(r["secs"], 1)))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 2000, {"FAKE_STAGE_jitstock": "hang"}, caps=with_cap(EXT_JIT=4))
        dx = w["results"] / "50_v2e"
        ex = [(dx / n / "exitcode").read_text().strip() if (dx / n / "exitcode").exists() else None
              for n in ("jit", "jit_forced", "jit_fast", "stock", "num", "time_b1", "time_b2", "time_b3", "nsys")]
        check("T7 v28: the jit stage hangs: TERM at its 4-s cap (124); jit_forced, jit_fast, stock, num, the timing blocks and nsys "
              "still run (the jit record is report only)", r["rc"] == 0 and r["after"] is not None
              and ex == ["124", "0", "0", "0", "0", "0", "0", "0", "0"], (ex, round(r["secs"], 1)))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 2000, {"FAKE_STAGE_jitfast": "hang"}, caps=with_cap(EXT_JIT_FAST=4))
        dx = w["results"] / "50_v2e"
        ex = [(dx / n / "exitcode").read_text().strip() if (dx / n / "exitcode").exists() else None for n in N9]
        check("T8 v29: the jit_fast stage hangs: TERM at its 4-s cap (124); stock, num, the timing blocks and nsys still run "
              "(the jit record is report only)", r["rc"] == 0 and r["after"] is not None
              and ex == ["0", "0", "124", "0", "0", "0", "0", "0", "0"], (ex, round(r["secs"], 1)))
    with tempfile.TemporaryDirectory() as td:
        w = make_world(Path(td))
        r = run_section(w, 180 + 100, {"FAKE_STAGE_stock": "hang"})
        dx = w["results"] / "50_v2e"
        sk = [(dx / n / "skipped").exists() for n in ("num", "time_b1", "time_b2", "time_b3", "nsys")]
        ex = (dx / "stock/exitcode").read_text().strip() if (dx / "stock/exitcode").exists() else None
        check("T6 EXT_END 100 s away and a hanging stock stage: its cap is clipped to EXT_END - 30 and it is TERMed (124); every later "
              "stage is recorded as skipped and none starts; the section returns by EXT_END", r["rc"] == 0 and r["after"] is not None
              and r["after"] <= r["ext_end"] and ex == "124" and sk == [True] * 5 and [c["stage"] for c in calls(w, "stage_calls.txt")] == ["jit", "jit", "jit", "stock"],
              {"ex": ex, "skipped": sk, "after": r["after"], "ext_end": r["ext_end"]})
    # ---- final_verdicts
    fv = final_verdicts_fn()
    outs = []
    for with_dir, xrc, s3ran in ((True, "1", 1), (True, "0", 1), (False, "0", 1), (True, "0", 0)):
        with tempfile.TemporaryDirectory() as td:
            w = make_world(Path(td))
            if with_dir:
                (w["results"] / "50_v2e").mkdir()
            script = (f"set -euo pipefail\nsource '{RPLIB}'\nREPO='{w['root']}'\ncd \"$REPO\"\nM0E=pkt\nRESULTS='{w['results']}'\n"
                      f"START=$(date +%s)\nHARD_END=$(( START + 200 ))\nS3_RAN={s3ran}\nCLEANUP_VERIFIED=1\n" + fv + "final_verdicts\n")
            p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                               env={**os.environ, "LOGDIR": str(w["log"]), "FAKE_VRC": "5", "FAKE_XRC": xrc})
            va = (w["log"] / "verdicts_argv").read_text() if (w["log"] / "verdicts_argv").exists() else ""
            outs.append((p.returncode, va.split("--ext-exit ")[-1] if "--ext-exit" in va else None, (w["log"] / "v2e_score_ran").exists()))
    check("V1 with 50_v2e/ and stage 3 run: v2e_score.py runs and its exit (1) reaches verdicts.py as --ext-exit; the job exit is verdicts.py's",
          outs[0] == (5, "1", True), outs[0])
    check("V2 the same with exit 0: --ext-exit 0", outs[1] == (5, "0", True), outs[1])
    check("V3 without 50_v2e/ (the extension never started), or stage 3 not run: v2e_score.py does not run and verdicts.py gets --ext-exit none",
          outs[2] == (5, "none", False) and outs[3] == (5, "none", False), outs[2:])
    n = sum(RESULTS_)
    print(f"M0E_EXT_SECTION_TESTS {n}/{len(RESULTS_)} OK")
    return 0 if n == len(RESULTS_) else 1


if __name__ == "__main__":
    sys.exit(main())
