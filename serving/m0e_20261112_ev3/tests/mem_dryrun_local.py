#!/usr/bin/env python3
"""Local dry run of box/ev1_mem.py on this PC's GPU (RTX 5070 Ti, sm_120), in the judge image, both arms, exactly as
box/run_ev1.sh mem_arm runs them (one fresh process per arm, PYTHONPATH = the arm's tree, the scratch and fetch dir
mounted), on SYNTHETIC slices with the real shapes and dtypes for a few layers (codes random bytes; block scales SC6
bytes 0x40..0x47; global scales 2^-9; input scales 1). Not a measurement of the patch: on sm_120 the fast path cannot
run (admission needs SM90), so both arms take stock Marlin; it proves the probe's plumbing (publish, real layers, the
hooks, capture into one pool, replays, records) and the scorer's reading of real records.
  dev/gpurun python3 -I serving/m0e_20261112_ev3/tests/mem_dryrun_local.py --stock-tree T0 --patched-tree T1 --out DIR
     [--layers 1-2] [--prefill 1024,256,16] [--decode 256,64,8]
Exit 0 when both arms wrote complete records and the scorer reads them (INCOMPLETE only for the dry run's own sizes)."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
REPO = EV1.parents[1]
IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"


def synth(plan: dict, layers: list, scratch: Path, fetch: Path) -> dict:
    import random

    rnd = random.Random(7)
    ids = {f"L{L}.{s}" for L in layers for s in ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2",
                                                 "gate_up_proj_input_scale", "down_proj_input_scale")}
    ids |= {f"L{L}.r0.{s}" for L in layers for s in ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")}
    items = [it for it in plan["items"] if it["id"] in ids]
    assert len(items) == len(ids), (len(items), len(ids))
    import struct

    for it in items:
        n = it["end"] - it["start"]
        p = scratch / f"{it['id']}.bin"
        if it["dtype"] == "U8":
            data = os.urandom(n)
        elif it["dtype"] == "F8_E4M3":
            data = bytes(rnd.randrange(0x40, 0x48) for _ in range(min(n, 1 << 16)))
            data = (data * (n // len(data) + 1))[:n]
        elif it["dtype"] == "F32":
            v = 2.0 ** -9 if "weight_scale_2" in it["id"] else 1.0
            data = struct.pack("<f", v) * (n // 4)
        elif it["dtype"] == "BF16":
            data = struct.pack("<e", 0.0)[:0] + b"".join(struct.pack("<H", 0x3C00 if i % 7 else 0x0000) for i in range(n // 2))
        else:
            raise SystemExit(f"dtype {it['dtype']}")
        p.write_bytes(data)
    (fetch / "fetch_state.json").write_text(json.dumps({"status": "complete"}))
    sub = dict(plan, items=items)
    return sub


def main() -> int:
    if "--synth-only" in sys.argv:   # tests/launcher_parts_local.py: only the synthetic slices and a complete fetch state
        sp = argparse.ArgumentParser()
        sp.add_argument("--synth-only", action="store_true")
        for k in ("--plan", "--layers", "--scratch", "--fetch"):
            sp.add_argument(k, required=True)
        o = sp.parse_args()
        lo_, hi_ = (int(x) for x in o.layers.split("-"))
        synth(json.loads(Path(o.plan).read_text()), list(range(lo_, hi_ + 1)), Path(o.scratch), Path(o.fetch))
        print(f"SYNTH layers {o.layers} into {o.scratch}")
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-tree", required=True)
    ap.add_argument("--patched-tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="1-2")
    ap.add_argument("--prefill", default="1024,256,16")
    ap.add_argument("--decode", default="256,64,8")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    lo, hi = (int(x) for x in a.layers.split("-"))
    layers = list(range(lo, hi + 1))
    scratch, fetch = out / "scratch", out / "fetch"
    scratch.mkdir()
    fetch.mkdir()
    plan = json.loads((EV1 / "manifest/fetch_plan_ev1.json").read_text())
    sub = synth(plan, layers, scratch, fetch)
    (out / "plan_sub.json").write_text(json.dumps(sub))
    os.chmod(out, 0o777)
    rc_all = 0
    for arm, tree in (("stock", a.stock_tree), ("patched", a.patched_tree)):
        d = out / "50_memory" / arm
        (d / "run").mkdir(parents=True)
        os.chmod(d / "run", 0o777)
        mnt = out / "trees" / arm   # the box's layout: <root>/stock, <root>/patched (the scorer checks the path)
        cmd = ["timeout", "-s", "KILL", "900", "docker", "run", "--rm", "--pull=never", "--network", "none", "--gpus", "all",
               "--memory", "8g", "--memory-swap", "8g", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
               "-v", f"{REPO}:{REPO}:ro", "-v", f"{tree}:{mnt}:ro", "-v", f"{out}:{out}", "-w", str(REPO),
               "-e", f"RP_SCRATCH={scratch}", "-e", f"RP_FETCH_DIR={fetch}", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "-e", f"PYTHONPATH={mnt}/python", "-e", f"TORCH_EXTENSIONS_DIR=/tmp/ev1_ext_mem_{arm}", IMAGE,
               "python3", "-u", str(EV1 / "box/ev1_mem.py"), "--arm", arm, "--out", str(d / "run"), "--budget-s", "600",
               "--layers", a.layers, "--plan", str(out / "plan_sub.json"), "--prefill-tokens", a.prefill,
               "--decode-tokens", a.decode]
        r = subprocess.run(cmd, capture_output=True, text=True)
        (d / f"{arm}.log").write_text(r.stdout + r.stderr)
        (d / "exitcode").write_text(f"{r.returncode}\n")
        rec = json.loads((d / "run" / f"mem_{arm}.json").read_text()) if (d / "run" / f"mem_{arm}.json").exists() else {}
        ph = rec.get("phases", {})
        print(f"{arm}: rc={r.returncode} complete={rec.get('complete')} stopped={rec.get('stopped')} error={str(rec.get('error'))[:200]} "
              f"fast_layers={rec.get('fast_layers')} sglang={rec.get('sglang_file')} meter={rec.get('meter_source')}")
        for k in ("P0", "P1", "P2", "P2e", "P3", "P4"):
            v = ph.get(k) or {}
            print(f"  {k}: alloc {v.get('allocated', 0) / 1e9:.3f} res {v.get('reserved', 0) / 1e9:.3f} "
                  f"max_alloc {v.get('max_allocated', 0) / 1e9:.3f} nvml_max {v.get('nvml_max', 0) / 1e9:.3f} procs {v.get('nvml_procs_max')}")
        print(f"  natives {rec.get('natives_bytes')} after_P2 {rec.get('layers_bytes_after_P2')} scratch {rec.get('shared_scratch_bytes')} "
              f"captured {len(rec.get('captured') or [])} finite {rec.get('finite')}")
        if r.returncode != 0 or rec.get("complete") is not True:
            rc_all = 1
            print("\n".join((r.stdout + r.stderr).strip().splitlines()[-25:]))
    so = out.parent / (out.name + "_score")   # outside the results, as the scorer requires
    sc = subprocess.run([sys.executable, "-I", str(EV1 / "box/ev1_mem_score.py"), "--results", str(out), "--out", str(so)],
                        capture_output=True, text=True)
    print(sc.stdout.strip()[:3000])
    reasons = json.loads((so / "memory_score.json").read_text())["reasons"]
    # the dry run's own sizes and device: 2 layers, 3 + 3 capture sizes, an sm_120 GPU (ev2: the scorer checks all of them)
    own = [r for r in reasons if not any(k in r for k in ("layers_planned", "layers_loaded", "prefill_tokens", "decode_tokens",
                                                            "layers prepared", "captures are not", "natives_per_layer",
                                                            "finite record", "device record", "samples 0)", "not reconciled"))]   # a 50-ms sampler sees no sample in the dry run's short P4
    print(f"DRYRUN_LOCAL rc={rc_all} scorer_exit={sc.returncode} reasons_beyond_dry_run_sizes={own}")
    return 0 if rc_all == 0 and not own else 1


if __name__ == "__main__":
    sys.exit(main())
