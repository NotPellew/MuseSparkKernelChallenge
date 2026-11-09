#!/usr/bin/env python3
"""CPU dry run of the companion job's control flow (no VM, no GPU, no container). v16's tests/dryrun_flow.py, with its stage
2b / stage 3 parts replaced by the companion's one step (Yannic's decision G).
  1. The real box/flow.sh under bash with stub steps that log their calls: comp_run, then final_cleanup, then
     final_verdicts; a comp_run that fails under set -e ends the flow (in the launcher its EXIT trap then cleans up).
  2. Source checks (labelled): every companion command in box/run_m0e.sh is inside comp_run / comp_stage; no stage 2b or
     stage 3 command is left anywhere; the launcher's only top-level action is flow_main; the operator session treats any
     launcher exit code as the end of the run and then stops the VM.
  python3 -I -B serving/m0e_companion_20261109_v2/tests/dryrun_flow.py   -> tests/out/dryrun_flow.log"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
RESULTS = []
STUBS = r'''
set -euo pipefail
source "$FLOW"
log() { echo "$*" >> "$LOG"; }
comp_run() { log comp_run; return "${COMP_RC:-0}"; }
final_cleanup() { log final_cleanup; }
final_verdicts() { log final_verdicts; }
flow_main
'''


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def flow(td: Path, **env):
    log = td / f"calls_{len(list(td.glob('calls_*')))}.txt"
    script = td / "stubs.sh"
    script.write_text(STUBS)
    r = subprocess.run(["bash", str(script)], env={"PATH": "/usr/bin:/bin", "FLOW": str(M0E / "box/flow.sh"), "LOG": str(log),
                                                   **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True, timeout=30)
    return r.returncode, (log.read_text().splitlines() if log.exists() else [])


def fn_body(sh: list, name: str) -> tuple:
    i0 = sh.index(f"{name}() {{" if f"{name}() {{" in sh else next(ln for ln in sh if ln.startswith(f"{name}() {{")))
    i1 = next(i for i in range(i0 + 1, len(sh)) if sh[i] == "}")
    return i0, i1


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        rc, calls = flow(Path(td))
        check("F1 clean path: comp_run, final_cleanup, final_verdicts, in that order, once each",
              rc == 0 and calls == ["comp_run", "final_cleanup", "final_verdicts"], (rc, calls))
        rc, calls = flow(Path(td), COMP_RC=2)
        check("F2 comp_run fails under set -e: the flow ends there (the launcher's EXIT trap runs the cleanup; "
              "tests/dryrun_launcher.py E4 / E6 run that path for real)", rc == 2 and calls == ["comp_run"], (rc, calls))
    fl = (M0E / "box/flow.sh").read_text()
    body = fl[fl.index("flow_main() {"):]
    check("F3 flow.sh (source check): flow_main calls exactly comp_run, final_cleanup, final_verdicts; nothing of stage 2b or 3",
          re.findall(r"^\s+([a-z_0-9]+)", body, re.M) == ["comp_run", "final_cleanup", "final_verdicts"]
          and not re.search(r"s2b_|s3_|STAGE2B", fl), re.findall(r"^\s+([a-z_0-9]+)", body, re.M))
    # ---- source checks on the launcher
    sh = (M0E / "box/run_m0e.sh").read_text().splitlines()
    a0, a1 = fn_body(sh, "comp_run")
    b0, b1 = fn_body(sh, "comp_stage")
    inside = "\n".join(sh[a0:a1 + 1] + sh[b0:b1 + 1])
    outside = "\n".join(sh[:a0] + sh[a1 + 1:b0] + sh[b1 + 1:])
    cmds = ['--name "$CNAME" --gpus all', "python3 -m pytest", "comp_stage gpu", "comp_stage cpu", "--junitxml=",
            "timeout --signal=TERM --kill-after=15s", "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9",
            "sgl_muse_wgs_moe_*", "pkill -9 -f wgs_build_child"]
    check("S1 run_m0e.sh (source check): every companion command is inside comp_run / comp_stage and nowhere else",
          all(c in inside for c in cmds) and not any(c in outside for c in cmds),
          [c for c in cmds if c not in inside or c in outside])
    gone = ["s2b_", "s3_", "STAGE2B", "S2B_", "hfrange.py", "m0e_probe.py", "m0e_score.py", "verdicts.py", "stage2b_",
            "make_overlay_m0e", "tiny_muse", "-lms 500", "01_warm", "20_part_b", "fetch_plan.json", "items.json", "S3_RAN"]
    text = "\n".join(sh)
    check("S1b run_m0e.sh (source check): no stage 2b or stage 3 step, fetcher, NVML sampler, scorer or summary is left",
          not [g for g in gone if g in text], [g for g in gone if g in text])
    top = [ln for ln in sh if ln.startswith(("comp_", "flow_main", "final_")) and not re.match(r"^[a-z0-9_]+\(\) \{", ln)]
    check("S2 run_m0e.sh (source check): its only top-level stage action is the last line, flow_main; flow.sh is sourced",
          top == ["flow_main"] and sh[-1] == "flow_main" and 'source "$M0E/box/flow.sh"' in text, top)
    gpu = next(ln for ln in sh[a0:a1] if "comp_stage gpu" in ln) + next(ln for ln in sh[a0:a1] if "gpu_companion.xml" in ln)
    cpu = next(ln for ln in sh[a0:a1] if "comp_stage cpu" in ln) + next(ln for ln in sh[a0:a1] if "cpu_companion.xml" in ln)
    check("S3 run_m0e.sh (source check): GPU_RUN.md's two commands: CUDA_VISIBLE_DEVICES=0 / empty, pytest -v -p "
          "no:cacheprovider --junitxml, the GPU file / the two CPU paths; the GPU file runs first",
          "env CUDA_VISIBLE_DEVICES=0 python3 -m pytest -v -p no:cacheprovider" in gpu and '"$COMP_GPU_TEST"' in gpu
          and "env CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider" in cpu and "$COMP_CPU_TESTS" in cpu
          and inside.index("comp_stage gpu") < inside.index("comp_stage cpu")
          and 'COMP_GPU_TEST="test/registered/kernels/ops/moe/test_muse_spark_wgs.py"' in text
          and 'COMP_CPU_TESTS="test/registered/unit/layers/moe/muse_spark_wgs test/registered/unit/layers/quantization/'
              'test_muse_spark_nvfp4_moe_fast_moe.py"' in text, (gpu, cpu))
    ses = (M0E / "box/operator/session.py").read_text()
    check("S4 session.py (source check): any launcher exit code ends the poll ('RC <n>'), then fetch, then the stop sequence",
          "rc_match=re.search(r'^RC (\\d+)$',txt,re.M);done=bool(rc_match)" in ses and "if done:break" in ses
          and "SP.stop_sequence(" in ses and ses.index("fetch_all(True)") < ses.index("SP.stop_sequence("))
    n = sum(RESULTS)
    print(f"M0E_FLOW_DRYRUN {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
