#!/usr/bin/env python3
"""box/flow.sh with stub steps (bash, no Docker, no GPU): the order of the parts and what runs when a step fails.
REPORT ONLY (decision F): Part 2 runs whatever Part 1 found; only the handoff check (the companion container verified gone,
the GPU idle) can keep Part 2 from starting; the cleanup and the verdicts always run, in that order.
  python3 -I -B serving/m0e_20261112_ev3/tests/dryrun_flow_ev1.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLOW = HERE.parent / "box/flow.sh"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def run(fail: str = "") -> list:
    """Every step a stub that logs its name; the steps named in FAIL (space-separated) return 1."""
    steps = ["comp_setup", "comp_run", "comp_not_run", "comp_teardown", "mem_handoff_ok", "mem_run", "mem_not_run",
             "final_cleanup", "final_verdicts"]
    stubs = "".join(f'{s}() {{ echo "{s} $*"; [[ " $FAIL " == *" {s} "* ]] && return 1; return 0; }}\n' for s in steps)
    script = f'set -euo pipefail\nFAIL="{fail}"\nsource "{FLOW}"\n{stubs}flow_main\necho END\n'
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    return [ln.strip() for ln in r.stdout.splitlines()] + ([f"RC {r.returncode}"] if r.returncode else [])


def main() -> int:
    seq = run()
    check("D1 all steps pass: companion setup, cpu, gpu, nc, teardown, handoff, memory, cleanup, verdicts",
          seq == ["comp_setup", "comp_run cpu", "comp_run gpu", "comp_run nc", "comp_teardown", "mem_handoff_ok", "mem_run",
                  "final_cleanup", "final_verdicts", "END"], seq)
    seq = run("comp_setup")
    check("D2 the companion container or its identity fails: no pytest run, not_run recorded, teardown, then Part 2 still runs",
          seq == ["comp_setup", "comp_not_run", "comp_teardown", "mem_handoff_ok", "mem_run", "final_cleanup", "final_verdicts", "END"], seq)
    seq = run("comp_run")
    check("D3 every pytest run returns 1 (a FAIL is a result, not a stop): all three still run, Part 2 still runs",
          seq == ["comp_setup", "comp_run cpu", "comp_run gpu", "comp_run nc", "comp_teardown", "mem_handoff_ok", "mem_run",
                  "final_cleanup", "final_verdicts", "END"], seq)
    seq = run("mem_handoff_ok")
    check("D4 the handoff refuses (companion container not verified gone or GPU busy): no memory container, not_run recorded",
          seq == ["comp_setup", "comp_run cpu", "comp_run gpu", "comp_run nc", "comp_teardown", "mem_handoff_ok", "mem_not_run",
                  "final_cleanup", "final_verdicts", "END"], seq)
    seq = run("comp_setup mem_handoff_ok")
    check("D5 both fail: nothing runs in either container; cleanup and verdicts still run",
          seq == ["comp_setup", "comp_not_run", "comp_teardown", "mem_handoff_ok", "mem_not_run", "final_cleanup", "final_verdicts", "END"], seq)
    text = FLOW.read_text()
    check("D6 source: flow.sh names no gate between the parts (no PASS / verdict variable read before mem_run)",
          "PASS" not in text.split("flow_main()")[1] and "STAGE2B" not in text, None)
    n = sum(RESULTS)
    print(f"EV1_FLOW_DRYRUN {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
