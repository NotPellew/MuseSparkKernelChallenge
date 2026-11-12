#!/usr/bin/env python3
"""End-to-end local run of box/run_ev1.sh's OWN TEXT on this PC (real Docker, the pinned judge image, this PC's GPU: an
RTX 5070 Ti, sm_120, so the WGS cases skip). What runs is the launcher's: its create gate, names, helpers, cleanup() and
traps; section 2a (the image's package -> stock / patched / NC trees, the companion tests, every md5); the batch_env /
identity records; the host NVML samplers; Part 1's comp_setup / comp_run x 3 / comp_teardown exactly as defined there;
final_cleanup and final_verdicts. Replaced: the pin and H200 checks of sections 0-1 (this is not an H200) and the GPU lock.
ev4: there is no memory part (removed, Yannic 2026-11-12 ~12:05 UTC).
Expected, and checked: the companion container's identity records hold (cuda b3a158ce, NC c7966bbe, the package paths);
cpu PASS 72; gpu and nc INCOMPLETE with every case skipped (K); summary exit 3; cleanup VERIFIED (the receipt, the
marker, the container gone, the scratch gone); three container starts (two helpers, the companion), each resolved.
  dev/gpurun python3 -I -B serving/m0e_20261112_ev4/tests/launcher_parts_local.py --out NEW_DIR     (after the seal: the
  launcher copies PINS_ev1.md5 into the results)"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
REPO = EV1.parents[1]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def script(td: Path) -> str:
    sh = (EV1 / "box/run_ev1.sh").read_text()
    gate = sh[sh.index("# >>> create gate"):sh.index("# <<< create gate")]
    head = [ln for ln in sh.splitlines() if ln.startswith(("IMAGE=", "IMAGE_INDEX=", "IMAGE_CONFIG=", "IMAGE_SRC=", "CUDA_SHA=",
                                                           "NC_CUDA_SHA=", "IMG_INSPECT=", "COMP_SECTION=",
                                                           "WEIGHT_FREE_GB=", "LAUNCH_WINDOW="))]
    body = sh[sh.index('C2B="m0e2b_'):sh.index("exec 9>>")]                          # names .. section 2a .. batch_env
    samplers = sh[sh.index('timeout --signal=TERM "$(( HARD_END - $(date +%s) ))" nvidia-smi --query-gpu'):sh.index("# ----", sh.index("APPS_PID=$!"))]
    parts = sh[sh.index("# ------------------------------------------------------------------------------------------ 3. Part 1"):sh.rindex("flow_main")]
    rel = EV1.relative_to(REPO)
    return ("set -euo pipefail\n" f'cd "{REPO}"\nM0E="{rel}"\nRPB="serving/m0_20261104_realprobe"\nREPO="{REPO}"\nFIX=0\nKEEP=0\nOP=""\n'
            'source "$RPB/box/rp_lib.sh"\nsource "$M0E/box/flow.sh"\nsource "$M0E/box/companion_args.sh"\n' + gate + "\n"
            + "\n".join(head) + "\n"
            "START=$(date +%s); HARD_END=$(( START + 1800 )); STAGE_END=$(( HARD_END - 120 )); COMP_END=$(( START + 960 ))\n"
            f'WD_STATE="{td}/wd_state"; : > "$WD_STATE"\necho "CREATE_STATE=none" >> "$WD_STATE"; CREATE_SEQ="none "\n'
            "WD_PID=0; WD_START=0\nstop_watchdog() { :; }\n"
            'DOCKER=(docker)\necho "DOCKER=${DOCKER[*]}" >> "$WD_STATE"\nGPU="local e2e: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"\n'
            f'STAMP=e2e; RESULTS="{td}/res"; TROOT="{td}/troot"; SCRATCH="{td}/scratch"\n'
            'mkdir -p "$RESULTS" "$TROOT" "$SCRATCH"\nTREE_STOCK="$TROOT/stock"; TREE="$TROOT/patched"; TREE_NC="$TROOT/nc"\n'
            "printf 'RESULTS=%s\\nSCRATCH=%s\\nKEEP=%s\\nTREE=%s\\n' \"$RESULTS\" \"$SCRATCH\" \"$KEEP\" \"$TROOT\" >> \"$WD_STATE\"\n"
            'mkdir -p "$TREE_STOCK/python" "$RESULTS/fetch" "$RESULTS/40_companion" "$RESULTS/00_image"\n'
            + body + samplers + parts
            + "if comp_setup; then for n in $COMP_RUNS; do comp_run \"$n\" || true; done; else comp_not_run; fi\n"
            "comp_teardown\nfinal_cleanup\nfinal_verdicts\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    td = Path(a.out).resolve()
    td.mkdir(parents=True, exist_ok=False)
    (td / "script.sh").write_text(script(td))
    r = subprocess.run(["bash", str(td / "script.sh")], capture_output=True, text=True, timeout=1800, cwd=REPO)
    (td / "launcher.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    res = td / "res"
    spec = importlib.util.spec_from_file_location("ev1_companion", EV1 / "box/ev1_companion.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    comp = C.judge(res)
    rec = json.loads((res / "cleanup_receipt.json").read_text()) if (res / "cleanup_receipt.json").exists() else {}
    names = [(res / "batch_env.txt").read_text().split("container_2b=")[1].split()[0]] if (res / "batch_env.txt").exists() else []
    env = dict(x.split("=", 1) for x in (res / "batch_env.txt").read_text().splitlines() if "=" in x) if names else {}
    names += [env["container"]] if "container" in env else []
    left = [n for n in names if subprocess.run(["docker", "ps", "-a", "-q", "--filter", f"name=^{n}$"], capture_output=True,
                                               text=True).stdout.strip()]
    check("E1 the launcher's text ran to its verdicts: exit 3 (a part INCOMPLETE off the H200), not 6 (cleanup) or 2",
          r.returncode == 3, (r.returncode, r.stderr.strip().splitlines()[-3:]))
    check("E2 job identity and the companion container's evidence hold (no ID: / C: reason)", C.identity(res) == [], C.identity(res))
    check("E3 the identity records the launcher wrote: cuda b3a158ce, NC c7966bbe, patch 75f5bab8",
          (res / "cuda_sha256.txt").read_text().strip() == C.CUDA_SHA256 and (res / "nc_cuda_sha256.txt").read_text().strip() == C.NC_CUDA_SHA256
          and (res / "patch_md5.txt").read_text().strip() == C.PATCH_MD5)
    st = {k: v["status"] for k, v in comp["runs"].items()}
    check("E4 cpu PASS 72 (the real CPU companion through comp_run); gpu and nc INCOMPLETE, every case skipped (sm_120)",
          st == {"cpu": "PASS", "gpu": "INCOMPLETE", "nc": "INCOMPLETE"} and comp["runs"]["cpu"]["headline"] == "cpu: PASS, 72 passed"
          and all(any(x.startswith("K: ") for x in comp["runs"][k]["reasons"]) for k in ("gpu", "nc"))
          and len(comp["runs"]["gpu"]["reasons"]) == 1 and len(comp["runs"]["nc"]["reasons"]) == 1, (st, comp["runs"]["gpu"]["reasons"]))
    summ = json.loads((res / "summary.json").read_text()) if (res / "summary.json").exists() else {}
    check("E5 no memory part ran or was scored (ev4): no 50_memory, no memory score; the summary states it out of scope",
          not (res / "50_memory").exists() and not (res / "memory_score.json").exists()
          and str(summ.get("memory", "")).startswith("out of scope for ev4"), summ.get("memory"))
    check("E6 cleanup VERIFIED: receipt true, marker, the companion container gone, scratch gone, the trees gone",
          rec.get("verified") is True and (res / ".cleanup_done").exists() and not left and not (td / "scratch").exists()
          and not (td / "troot").exists() and (res / "40_companion/container_final.txt").read_text() == "absent\n",
          (rec, left))
    check("E7 the create records: none, 2 helpers, the companion container, each pending then resolved",
          [ln.split(" ")[0] + ("/" + ln.split(" ")[2] if len(ln.split(" ")) > 2 else "") for ln in (res / "create_state.txt").read_text().splitlines()]
          == ["none/session"] + [f"{s}/{w}" for w in ("helper", "helper", "companion") for s in ("pending", "resolved")])
    n = sum(RESULTS)
    print(f"EV1_LAUNCHER_PARTS_LOCAL {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
