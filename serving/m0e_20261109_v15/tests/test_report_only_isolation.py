#!/usr/bin/env python3
"""v15: Sol's re-check of v14 (REVIEW_v14_sol.md, FIX FIRST) as fail-first fixtures. CPU only, stubs, no GPU or container.
Run against any packet (--packet DIR, default this one); on v14 the D and R cases with a fault must FAIL, on v15 all pass.

Part D, finding 1 (decode rows): the production chain, as Sol's ART/independent_decode.py, with CPU stand-ins for the
numerical work and the CUDA state (the packet's own fixtures supply the pre-decode qualification records). Part B runs in
its own subprocess (the real run_items -> item_meter -> part_b_item); then, where the packet has it, the decode stage runs in
another subprocess (the real stage_decode), as run_m0e.sh runs them. The faults are injected into the decode launches only
(runner.run, which nothing else calls here):
  D0 control: an ordinary exception, caught by decode_rows;
  D1 a crash (the process aborts in the launch);   D2 a hang (the launch never returns; the stage's timeout kills it);
  D3 a sticky CUDA error (the launch fails and every later synchronize fails too).
  Required (the owner's rule): all 20 Part B items saved and PASS; Part B's records byte-identical before and after the
  decode stage; summary.json byte-identical to the control's; the fault reported as a report-only finding (v15).

Part R, finding 2 (the reserve): Sol's ART/snapshot_reserve.sh extended to the enclosing flow. The pinned rp_lib.sh, the
packet's report-only functions and the packet's production cleanup() run under bash with a file clock and a fake docker;
the report-only work before the cleanup is made slow to its caps (v14: the companion snapshot's copy and hash; v15: the
decode step, whose process "hangs" to its cap). Then the cleanup, the three real scorers on a full passing fixture
(02b_tiny + stage 3; only the receipt's private scratch path is normalized, as Sol did), and, in R3, the companion step
with a slow tree build.
  R1 Sol's numbers: HARD_END 1000, STAGE_END 880, stage 3 ends at 850.   R2 stage 3 ends at 300 (ample time).
  R3 stage 3 ends at 780, then the companion with its tree copy slow to its cap.
  Required: cleanup verified with the scratch removed, PASS / PASS / exit 0, the report-only work ended by its deadline
  (v15: HARD_END - 360 for the decode step; HARD_END - 90 for the companion body), and a report-only finding.
  python3 -I -B serving/m0e_20261109_v15/tests/test_report_only_isolation.py [--packet DIR]"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail else ""), flush=True)


# ------------------------------------------------------------------------------------------------ part D
DRIVER = r'''
import importlib.util, sys, os, json, copy, types, time, contextlib, io
from pathlib import Path
pkt, root, scenario, phase = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
F = load("fixtures", pkt / "tests/fixtures_scorer.py"); P = load("probe", pkt / "box/m0e_probe.py")
wr, ar, br = F.warm_record(), F.part_a_items(), F.part_b_items()
poison = [False]; current = [None]
def synchronize():
    if poison[0]:
        raise RuntimeError("simulated sticky CUDA error from a report-only decode launch")
cuda = types.SimpleNamespace(reset_peak_memory_stats=synchronize, synchronize=synchronize, max_memory_allocated=lambda: 0,
                             max_memory_reserved=lambda: 0, memory_allocated=lambda: 0, empty_cache=lambda: None, is_available=lambda: False)
sys.modules["torch"] = types.SimpleNamespace(cuda=cuda, set_grad_enabled=lambda b: None, cat=lambda xs: xs, arange=lambda *a, **k: None)
def run(*a, **k):
    if scenario == "crash":
        os.abort()
    if scenario == "hang":
        time.sleep(3600)
    if scenario == "cuda":
        poison[0] = True
        raise RuntimeError("CUDA error: an illegal memory access was encountered (simulated)")
    raise RuntimeError("ordinary caught report-only exception")
adm = types.SimpleNamespace(runner=types.SimpleNamespace(run=run))
rp = types.SimpleNamespace(publish_judge=lambda: wr["server"], official_configs=lambda: (None, None), quant_config=lambda q: None,
                           SMALL=[], BIG=[], real_layer=lambda *a: None)
P.modules = lambda: (rp, None, adm, None)
P.Scratch = lambda: types.SimpleNamespace(wait=lambda *a: True)
def item_tensors(*args):
    current[0] = f"L{args[2]}.r{args[3]}"; P.PHASES["inverse_s"].append(0.01); P.PHASES["reference_s"].append(0.01); return None, None
P.item_tensors = item_tensors
fast = types.SimpleNamespace(defines=("-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"), device="fake")
P.admit = lambda *a: (fast, copy.deepcopy(br[current[0]]["admission"]))
P.build_fast = lambda adm_, layer: (fast, True)
class FakeTensor:
    shape = (1024, 4096)
    device = "fake"
    def __getitem__(self, idx):
        return self
P.iso_inputs = lambda *a: (FakeTensor(), FakeTensor(), FakeTensor())
P.reference = lambda *a: FakeTensor()
P.path_record = lambda *a: (copy.deepcopy(br[current[0]]["path"]), {"t32": "t32", "main": "main"})
P.block_rec = lambda adm_, b, ref: copy.deepcopy(br[current[0]]["clean"][b])
P.plant = lambda *a: [copy.deepcopy(d) for d in br[current[0]]["defects"] if d["build"] == a[4]]
P.mixed_rec = lambda *a: copy.deepcopy(br[current[0]]["mixed"])
P.hook_rec = lambda *a: copy.deepcopy(br[F.B[0]]["hook"])
P.HOOK_DONE.clear()
if hasattr(P, "PART_B_END"):
    P.PART_B_END[:] = []
if phase == "partb":
    out = root / "20_part_b/run"
    res = {"stage": "part_b", "started_utc": P.now()}
    with contextlib.redirect_stdout(io.StringIO()):
        res = P.run_items(types.SimpleNamespace(budget_s=300, stage="part_b"), out, res, "B", P.part_b_item)
    res["ended_utc"] = P.now()
    P.write_json(out / "stage_part_b.json", res)
else:
    out = root / "25_decode/run"
    out.mkdir(parents=True, exist_ok=True)
    res = {"stage": "decode", "started_utc": P.now()}
    a = types.SimpleNamespace(budget_s=60, stage="decode", part_b=str(root / "20_part_b/run"))
    try:
        res = P.stage_decode(a, out, res)
        res["ended_utc"] = P.now()
        P.write_json(out / "stage_decode.json", res)
    except BaseException as exc:
        res.update(verdict="CRASH", error=f"{type(exc).__name__}: {exc}", ended_utc=P.now())
        P.write_json(out / "stage_decode.json", res)
        sys.exit(4)
'''


def md5_tree(d: Path) -> dict:
    return {str(p.relative_to(d)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()} if d.exists() else {}


def strip_times(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ("seconds", "utc")}


def load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def part_d(pkt: Path, td: Path):
    F = load("fx_d", pkt / "tests/fixtures_scorer.py")
    S = F.S
    driver = td / "driver.py"
    driver.write_text(DRIVER)
    has_decode = "def stage_decode" in (pkt / "box/m0e_probe.py").read_text()
    out = {}
    for sc in ("control", "crash", "hang", "cuda"):
        root = td / f"D_{sc}"
        F.write(root, F.warm_record(), F.part_a_items(), F.part_b_items())
        shutil.rmtree(root / "25_decode", ignore_errors=True)            # the decode step writes it below
        for f in (root / "20_part_b/run/items").glob("*.json"):           # Part B rewrites every item, so a lost write shows
            f.unlink()
        (root / "20_part_b/run/stage_part_b.json").unlink()
        (root / "20_part_b/exitcode").unlink()
        try:
            r = subprocess.run([sys.executable, "-I", "-B", str(driver), str(pkt), str(root), sc, "partb"], capture_output=True,
                               text=True, timeout=20)
            rc = r.returncode if r.returncode >= 0 else 128 - r.returncode
        except subprocess.TimeoutExpired:
            rc = 124
        (root / "20_part_b/exitcode").write_text(f"{rc}\n")      # as run_m0e.sh m0e_stage writes it
        before = md5_tree(root / "20_part_b")
        drc = None
        if has_decode:
            try:
                r = subprocess.run([sys.executable, "-I", "-B", str(driver), str(pkt), str(root), sc, "decode"], capture_output=True,
                                   text=True, timeout=5)
                drc = r.returncode if r.returncode >= 0 else 128 - r.returncode
            except subprocess.TimeoutExpired:
                drc = 124
            dd = root / "25_decode"   # the launcher's receipts (decode_report_only)
            dd.mkdir(exist_ok=True)
            (dd / "exitcode").write_text(f"{drc}\n")
            (dd / "cap").write_text("5\n")
            (dd / "seconds").write_text("5\n")
            (dd / "verdict_inputs.txt").write_text(("unchanged" if md5_tree(root / "20_part_b") == before else "CHANGED") + "\n")
        after = md5_tree(root / "20_part_b")
        with open(os.devnull, "w") as dn:
            import contextlib
            with contextlib.redirect_stdout(dn):
                code = S.final(root)
        items = {p.stem: strip_times(json.loads(p.read_text())) for p in (root / "20_part_b/run/items").glob("*.json")}
        rep = json.loads((root / "report_only.json").read_text()) if (root / "report_only.json").exists() else {}
        out[sc] = {"partb_rc": rc, "decode_rc": drc, "code": code, "summary": (root / "summary.json").read_text(),
                   "items": items, "unchanged": before == after, "findings": rep.get("findings", [])}
    c = out["control"]
    check(f"D0 control (an ordinary caught exception in a decode launch): 20 Part B items saved, PASS ({pkt.name})",
          c["code"] == 0 and len(c["items"]) == 20 and c["partb_rc"] == 0, (c["code"], len(c["items"]), c["partb_rc"]))
    want = {"crash": "decode step ended abnormally", "hang": "decode step TIMED OUT", "cuda": "CUDA error"}
    for i, sc in enumerate(("crash", "hang", "cuda"), 1):
        o = out[sc]
        check(f"D{i} a decode-row {sc}: Part B's process exits 0 with all 20 items saved; verdict PASS; item records (times aside) "
              f"and summary.json equal to the control's; Part B's files untouched by the decode stage; the fault is a report-only "
              f"finding ({pkt.name})",
              o["partb_rc"] == 0 and len(o["items"]) == 20 and o["code"] == 0 and o["summary"] == c["summary"]
              and o["items"] == c["items"] and o["unchanged"] and any(want[sc] in f for f in o["findings"]),
              {"partb_rc": o["partb_rc"], "decode_rc": o["decode_rc"], "items": len(o["items"]), "code": o["code"],
               "same_summary": o["summary"] == c["summary"], "unchanged": o["unchanged"], "findings": o["findings"][:3]})


# ------------------------------------------------------------------------------------------------ part R
CLOCK_SH = r'''
set -euo pipefail
cd "$REPO_DIR"
M0E="$PKT_REL"; REPO="$PWD"; RESULTS="$RES"; IMAGE=fake/image
source serving/m0_20261104_realprobe/box/rp_lib.sh
if [[ -f "$M0E/box/report_only.sh" ]]; then source "$M0E/box/report_only.sh"; else source "$M0E/box/companion.sh"; fi
source <(sed -n '/^cleanup() {/,/^on_signal()/p' "$M0E/box/run_m0e.sh" | sed '$d')
TREE=$(mktemp -d "$TMPDIR/tree.XXXXXX"); cp -a "$TREE_SRC/python" "$TREE/"
SCRATCH=$(mktemp -d "$TMPDIR/weights.XXXXXX"); S2B="$SCRATCH/stage2b"; echo data > "$SCRATCH/w.bin"
C2B=m0e2b_100_200; CNAME=m0e_100_201; KEEP=0; NVML_PID=''; S3_RAN=1; CLEANUP_VERIFIED=0
CLOCK="$RES.clock"; echo "$ENTRY" > "$CLOCK"; HARD_END=1000; STAGE_END=880
rp_now() { cat "$CLOCK"; }
stop_fetcher() { :; }
fake_docker() { return 0; }
DOCKER=(fake_docker)
fake_exec() { return 0; }
EXEC=(fake_exec)
advance() { echo $(( $(cat "$CLOCK") + $1 )) > "$CLOCK"; }
timeout() {   # the file clock: the report-only work runs slow to its cap (Sol's model); everything else costs 1 s
  local cap
  while [[ "$1" == --* ]]; do shift; done
  cap="${1%s}"; shift
  case "$1" in
    cp|md5sum) advance $(( cap - 1 )); echo "$1 cap=$cap now=$(cat "$CLOCK")" >> "$RES.clock.log"; "$@" ;;
    fake_exec) if [[ "${2:-}" == timeout ]]; then advance "$cap"; echo "decode cap=$cap now=$(cat "$CLOCK")" >> "$RES.clock.log"; return 124; fi
               advance 1; return 0 ;;
    bash) if [[ "${2:-}" == *companion_tree.sh ]]; then advance "$cap"; echo "tree cap=$cap now=$(cat "$CLOCK")" >> "$RES.clock.log"; return 124; fi
          advance 1; "$@" ;;
    *) advance 1; "$@" ;;
  esac
}
python3() { if [[ "$*" == *idle_guard.py* ]]; then return 0; fi; command python3 "$@"; }
# the report-only work before the cleanup, as the packet's flow runs it
if declare -F decode_report_only >/dev/null; then decode_report_only; fi
if declare -F companion_snapshot >/dev/null; then companion_snapshot; fi
echo "report_only_end=$(cat "$CLOCK")"
cleanup
echo "cleanup_end=$(cat "$CLOCK") cleanup_verified=$CLEANUP_VERIFIED scratch_exists=$([[ -e "$SCRATCH" ]] && echo yes || echo no)"
# the scorers on the passing fixture, with only the receipt's private scratch path normalized (as Sol did)
command python3 -I -B -c "import json,sys; p=sys.argv[1]; r=json.load(open(p)); r['scratch']='/var/tmp/m0e_weights_Ab12Cd'; open(p,'w').write(json.dumps(r))" "$RESULTS/cleanup_receipt.json"
command python3 -I -B "$M0E/box/stage2b_score.py" final --results "$RESULTS" >/dev/null 2>&1 || true
set +e
command python3 -I -B "$M0E/box/m0e_score.py" final --results "$RESULTS" >/dev/null 2>&1; s3=$?
command python3 -I -B "$M0E/box/verdicts.py" --results "$RESULTS" --stage3-exit "$s3" >/dev/null 2>&1; vrc=$?
set -e
echo "verdicts vrc=$vrc"
if [[ "${RUN_COMPANION:-0}" == 1 ]] && declare -F companion_report_only >/dev/null; then
  companion_report_only "$vrc"
  echo "companion_end=$(cat "$CLOCK")"
fi
/bin/rm -rf "$TREE" "$SCRATCH" "${CTREE:-}"
'''


def part_r(pkt: Path, td: Path):
    F3 = load("fx_r3", pkt / "tests/fixtures_scorer.py")
    F2 = load("fx_r2", pkt / "tests/fixtures_stage2b.py")
    tree_src = td / "tree_src"
    tree_src.mkdir()
    mk = subprocess.run(["bash", str(pkt / "tests/make_tree.sh"), str(tree_src)], capture_output=True, text=True)
    check(f"R0 the patched tree for the launcher's TREE (make_tree.sh, {pkt.name})", mk.returncode == 0, mk.stderr[-200:])
    script = td / "clock.sh"
    script.write_text(CLOCK_SH)
    v15 = (pkt / "box/report_only.sh").exists()
    for name, entry, companion in (("R1", 850, False), ("R2", 300, False), ("R3", 780, True)):
        res = td / f"{name}_results"
        d, w = F2.build(res)
        F2.write(d, w)
        F3.write(res, F3.warm_record(), F3.part_a_items(), F3.part_b_items())
        shutil.rmtree(res / "25_decode", ignore_errors=True)
        env = {**os.environ, "REPO_DIR": str(REPO), "PKT_REL": str(pkt.relative_to(REPO)), "RES": str(res), "ENTRY": str(entry),
               "TREE_SRC": str(tree_src), "RUN_COMPANION": "1" if companion else "0", "TMPDIR": str(td)}
        r = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=300)
        o = r.stdout
        kv = dict(x.split("=", 1) for line in o.splitlines() for x in line.split() if "=" in x)
        clock = (Path(str(res) + ".clock.log").read_text() if Path(str(res) + ".clock.log").exists() else "").strip()
        v = json.loads((res / "verdicts.json").read_text()) if (res / "verdicts.json").exists() else {}
        rep = json.loads((res / "report_only.json").read_text()) if (res / "report_only.json").exists() else {}
        comp = json.loads((res / "40_companion/companion.json").read_text()) if (res / "40_companion/companion.json").exists() else {}
        ok = (r.returncode == 0 and kv.get("cleanup_verified") == "1" and kv.get("scratch_exists") == "no"
              and int(kv.get("cleanup_end", 10**9)) <= 1000 and kv.get("vrc") == "0" and v.get("stage3") == "PASS")
        detail = {"rc": r.returncode, "report_only_end": kv.get("report_only_end"), "cleanup_end": kv.get("cleanup_end"),
                  "verified": kv.get("cleanup_verified"), "scratch": kv.get("scratch_exists"), "vrc": kv.get("vrc"),
                  "stage3": v.get("stage3"), "clock": clock[-200:], "stderr": r.stderr[-200:]}
        if v15:
            ok = ok and int(kv.get("report_only_end", 10**9)) <= 1000 - 360 + 1 or (ok and entry > 1000 - 360)
            fs = rep.get("findings", [])
            want = "decode rows NOT RUN" if entry + 205 > 640 else "decode step TIMED OUT"
            ok = ok and any(want in f for f in fs)
            detail["findings"] = fs[:2]
        if companion and v15:
            ok = ok and int(kv.get("companion_end", 10**9)) <= 1000 and bool(comp.get("findings"))
            detail["companion"] = (kv.get("companion_end"), comp.get("not_run"), comp.get("findings"))
        check(f"{name} stage 3 ends at {entry} (HARD_END 1000), the report-only work slow to its caps{', then the companion' if companion else ''}: "
              f"cleanup verified with the scratch removed, PASS / exit 0, the report-only work inside its deadline with a "
              f"finding ({pkt.name})", ok, detail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", default=str(HERE.parent))
    a = ap.parse_args()
    pkt = Path(a.packet).resolve()
    with tempfile.TemporaryDirectory() as td:
        part_d(pkt, Path(td))
        part_r(pkt, Path(td))
    n = sum(RESULTS)
    print(f"M0E_REPORT_ONLY_ISOLATION {n}/{len(RESULTS)} OK ({pkt.name})")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
