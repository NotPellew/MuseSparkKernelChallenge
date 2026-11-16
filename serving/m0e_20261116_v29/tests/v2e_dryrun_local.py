#!/usr/bin/env python3
"""Local dry run of the v26 extension (v29 layout: five arms L / G / H / G2 / D, sets U / S / Z / R) (box/v2e_probe.py, then box/v2e_score.py): PLUMBING, not the fast path, not a
numerics or speed result. Every probe stage runs as its own container of the judge image on this PC's GPU (sm_120), as
on the box: the stock stage on the 297e54fd tree, the others on the patched tree; SGLang's real imports, the real
experts class and quantization hook, real stock Marlin, SGLang's real BreakableCUDAGraphCapture, CUDA graphs, nsys and
the P4 clock log. Stand-ins (tests/standin_v2e.py, loaded through --config, which the box never passes): the sm_90a
WGS kernel and admission's FP64 self-test and device facts; the v2e code is the real patched tree's. Inputs: synthetic real-shaped slices for two items (L59.r0 from the
extension's plan, L6.r3 from stage 3's) and a smaller configuration (below).

  env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun python3 -I -B serving/m0e_20261116_v29/tests/v2e_dryrun_local.py \\
      --base <dir with python/sglang at 297e54fd> --tree <patched tree> --out <empty dir>

v28: the two jit stages run first (the stock tree, then the patched tree's forced-stock layer), with one JIT cache shared
by every stage's container (SGLANG_JIT_CACHE_DIR=<out>/jit, as /tmp/v2e_jit in the box's one stage 3 container); every
container is pinned to CPUs 6,7,14,15 with a low CPU share (Yannic's CPU rule, 2026-11-14). The summary prints each jit
stage's builds and forwards, and the stock stage's per-item phases.
v29: a third warm-up, jit_fast (v2f's Triton decoder and GEMMs), with a shared Triton cache (TRITON_CACHE_DIR=<out>/triton);
the stand-in also sets v2f's GEMM configs to tests/standin_v2e.py LOCAL_CONFIG (this PC's shared memory) and neutralises
admission's decode-once statistic. The patched tree used here is v2f's unfrozen patch 8c6df265 (v2e lacks H and D).

Pass (MEASURED by this script): every stage exits 0 with verdict DONE, and the scorer reports no INCOMPLETE and no
INVALID finding other than the clock-state, A/A and block-consistency gates (this PC's clocks are not locked). Rule outcomes (N1-N5 FAIL with the
stand-in kernel against real Marlin, for one) are printed, not judged.
"""
import argparse
import json
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
REPO = PKT.parents[1]
IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
ITEMS = [{"tag": "L59.r0", "layer": 59, "rank": 0, "source": "ext"}, {"tag": "L6.r3", "layer": 6, "rank": 3, "source": "stage3"}]
CFG = {"shapes": [4096, 8192], "rule_shapes": [8192], "sets": ["U", "S", "Z", "R"], "num_sets": ["U", "S", "Z"], "warm": 1, "reps": 2,
       "b_replays": 6, "b_shapes": [8192], "b_set": "S", "k1": [[8192, 10]], "k2_T": 8192, "m1_T": 8192, "z_routes": 2048,
       "crossover_T": 8192, "crossover_routes": [512, 2048], "nsys_shapes": [8192], "nsys_sets": ["S"], "nsys_reps": 1, "items": ITEMS}
BLOCKS = [("time_b1", "L,G,H,G2,D"), ("time_b2", "H,G2,D,L,G"), ("time_b3", "D,L,G,H,G2")]   # v29: box/v2e_score.py BLOCKS
SCALE_TABLE = bytes((i % 63) + 0x40 for i in range(256))   # SC6 block-scale bytes 0x40..0x7E


def synth(plan_items, wanted, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(7)
    for it in plan_items:
        if it["id"] not in wanted:
            continue
        n = it["end"] - it["start"]
        name = it["id"].split(".", 2)[-1] if it["id"].count(".") >= 2 and ".r" in it["id"] else it["id"].split(".", 1)[1]
        if it["dtype"] == "U8":
            b = os.urandom(n)
        elif it["dtype"] == "F8_E4M3":
            b = os.urandom(n).translate(SCALE_TABLE)
        elif it["dtype"] == "BF16":
            b = bytes(n)
        elif name.endswith("weight_scale_2"):   # v29: gate/up and down differ (as on real weights), else gs2_gate_up is a no-op
            b = struct.pack("<f", 2.0**-9 if "gate_up" in name else 2.0**-8) * (n // 4)
        elif name.endswith("input_scale") or name.endswith("e_score_correction_bias"):
            b = struct.pack("<f", 1.0 if name.endswith("input_scale") else 0.0) * (n // 4)
        elif name == "gate.weight":
            b = struct.pack(f"<{n // 4}f", *(rnd.gauss(0.0, 0.02) for _ in range(n // 4)))
        else:
            raise SystemExit(f"no synthetic rule for {it['id']} {it['dtype']}")
        (d / f"{it['id']}.bin").write_bytes(b)


def docker(out, base, tree, stage_tree, args, log, nsys=None):
    cmd = ["docker", "run", "--rm", "--gpus", "all", "--network", "none", "--pull=never", "--user", f"{os.getuid()}:{os.getgid()}",
           "--cpuset-cpus=6,7,14,15", "--cpu-shares=2", "-e", f"SGLANG_JIT_CACHE_DIR={out}/jit", "-e", f"TRITON_CACHE_DIR={out}/triton",
           "-e", "HOME=/tmp", "-e", f"PYTHONPATH={stage_tree}/python", "-e", f"RP_SCRATCH={out}/scratch", "-e", f"RP_EXT_SCRATCH={out}/ext",
           "-e", f"V2E_WORK={out}/work", "-v", f"{REPO}:{REPO}:ro", "-v", f"{out}:{out}", "-v", f"{base}:{base}:ro", "-v", f"{tree}:{tree}:ro",
           "-w", str(REPO), IMAGE]
    probe = ["python3", "-u", str(PKT / "box/v2e_probe.py")] + args + ["--config", str(out / "config.json")]
    cmd += (nsys + probe) if nsys else probe
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=1800).returncode
    return rc, round(time.time() - t0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, base, tree = Path(a.out).resolve(), Path(a.base).resolve(), Path(a.tree).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print("want an empty --out")
        return 2
    s3 = json.loads((PKT / "manifest/fetch_plan.json").read_text())["items"]
    ext = json.loads((PKT / "manifest/fetch_plan_ext.json").read_text())["items"]
    small = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2", "gate_up_proj_input_scale", "down_proj_input_scale")
    big = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
    want = set()
    for it in ITEMS:
        want |= {f"L{it['layer']}.{s}" for s in small} | {f"L{it['layer']}.r{it['rank']}.{s}" for s in big}
        want |= {f"L{it['layer']}.gate.weight", f"L{it['layer']}.gate.e_score_correction_bias"}
    synth(s3, want, out / "scratch")
    synth(ext, want, out / "ext")
    (out / "work").mkdir()
    (out / "jit").mkdir()
    (out / "triton").mkdir()
    cfg = dict(CFG, standin=str(HERE / "standin_v2e.py"))
    (out / "config.json").write_text(json.dumps(cfg))
    res = out / "results"
    rcs = {}
    for name, stage_tree, args in [("jit", base, ["jit", "--kind", "stock"]), ("jit_forced", tree, ["jit", "--kind", "forced"]),
                                   ("jit_fast", tree, ["jit", "--kind", "fast"]),
                                   ("stock", base, ["stock"]), ("num", tree, ["num"])] + \
            [(b, tree, ["time", "--order", o]) for b, o in BLOCKS] + [("nsys", tree, ["nsys"])]:
        d = res / "50_v2e" / name
        (d / "run").mkdir(parents=True)
        argv = [args[0], "--out", str(d / "run"), "--budget-s", "1500"] + args[1:]
        clk = None
        if name.startswith("time"):
            clk = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu,power.draw",
                                    "--format=csv,noheader", "-lms", "100"], stdout=open(d / "clk.csv", "w"), stderr=subprocess.DEVNULL)
        nsys = None
        if name == "nsys":
            nsys = ["nsys", "profile", "-t", "cuda,nvtx", "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "-o", str(d / "run/v2e")]
        rcs[name] = docker(out, base, tree, stage_tree, argv, d / f"{name}.log", nsys)
        if clk:
            clk.terminate()
            clk.wait()
        print(f"{name}: rc {rcs[name][0]} in {rcs[name][1]} s", flush=True)
    rep = res / "50_v2e" / "nsys" / "run" / "v2e.nsys-rep"
    if rep.exists():
        subprocess.run(["docker", "run", "--rm", "--network", "none", "--pull=never", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                        "-v", f"{out}:{out}", IMAGE, "nsys", "stats", "--report", "cuda_gpu_kern_sum,nvtx_sum", "--format", "csv",
                        "-o", str(res / "50_v2e" / "nsys" / "stats"), str(rep)], capture_output=True, timeout=600)
    sc = subprocess.run([sys.executable, "-I", "-B", str(PKT / "box/v2e_score.py"), "--results", str(res), "--config", str(out / "config.json")],
                        capture_output=True, text=True)
    print(sc.stdout.strip())
    r = json.loads((res / "50_v2e" / "v2e_report.json").read_text())
    stages_ok = all(rc == 0 for rc, _ in rcs.values()) and all(
        (json.loads((res / "50_v2e" / n / "run" / f"stage_{n.split('_')[0]}.json").read_text()).get("verdict") == "DONE") for n in rcs)
    bad = [f"extension {k}: {x}" for k in ("INVALID", "INCOMPLETE") for x in r["extension"]["findings"][k]]
    bad += [f"speed {k}: {x}" for k in ("INVALID", "INCOMPLETE") for x in r["speed"]["findings"][k]
            if not (k == "INVALID" and (": the clock state is " in x or x.startswith("A/A") or "under COMMON THROTTLE" in x))]   # v29 wording
    summary = {"stages": rcs, "extension": r["extension"]["status"], "extension_fail": r["extension"]["findings"]["FAIL"][:8],
               "speed": r["speed"]["status"], "speed_findings": r["speed"]["findings"], "s": r["speed"]["s"], "unexpected": bad[:20],
               "nsys_tables": sorted(p.name for p in (res / "50_v2e" / "nsys").glob("stats*.csv"))}
    for n in ("jit", "jit_forced", "jit_fast"):   # v28 / v29: what each warm-up built and how long its forwards took
        j = json.loads((res / "50_v2e" / n / "run" / "stage_jit.json").read_text())
        summary[n] = {"calls": j.get("calls"), "jit": [(x["args"][0] if x["args"] else "", x["seconds"]) for x in j.get("jit", [])],
                      "timed_load_jit": j.get("timed_load_jit"), "hook_s": (j.get("layer") or {}).get("hook_s")}
    st = json.loads((res / "50_v2e" / "stock" / "run" / "stage_stock.json").read_text())
    summary["stock_items"] = {t: {"seconds": it.get("seconds"), "phase_s": it.get("phase_s")} for t, it in st.get("items", {}).items()}
    (out / "v2e_dryrun_local.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1)[:5000])
    ok = stages_ok and not bad
    print(f"V2E_DRYRUN_LOCAL {'OK' if ok else 'FAIL'}: stages {sum(rc == 0 for rc, _ in rcs.values())}/{len(rcs)} exit 0, unexpected "
          f"INVALID / INCOMPLETE findings {len(bad)}; extension {r['extension']['status']}, speed {r['speed']['status']} (plumbing only: "
          "stand-in kernel)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
