#!/usr/bin/env python3
"""Local GPU dry run of the v24 memory part's probe (box/mem_probe.py, REPORT ONLY; PREREG_m0e.md section 0.M): PLUMBING,
not the fast path (this PC's GPU is sm_120; the WGS kernel needs sm_90a).
  env -u CUDA_VISIBLE_DEVICES OKC_MEM=6G dev/gpurun .venv-judge/bin/python -I -B \
      serving/m0e_20261113_v25/tests/mem_dryrun_local.py --base <297e54fd tree> --v2c-tree <v2c tree> --v2d-tree <v2d tree> --out <empty dir>
What is real: mem_probe.py's own code (its main(), run(), snapshot(), tree_files(), Scratch.load, the budget checks and the
JSON record), one fresh process per arm in the box's order (stock, v2c, v2d), each importing its own tree (sglang's
package, sglang.srt.environ for the switch, the 14 patch-touched files' md5s), PyTorch's CUDA caching allocator on this
GPU, cuBLAS's workspace, and box/mem_report.py on the records in the box's layout (60_memory/<arm>/run/mem_<arm>.json).
What is stubbed: realprobe (load_rp returns a stand-in: no judge publication, no quant config, no real experts layer)
and the hook (process_weights_after_loading of a stand-in layer that copies its tensors in an arm-shaped order; it is not
the patch's code), sglang/__init__.py (a namespace package with the tree's __file__; this venv lacks the server's
dependencies) and sglang.srt.runtime_context (ep_rank's target). The checkpoint slices are synthetic: 12 layers x 4
tensors of 2 MiB.
The stand-in v2c layers carry the SC6 define, v2d's fifth layer does not (so the fast / stock / SC6 counts, Opus N2, are
read back from the real layer attribute path: layer.fast_moe.defines).
v25: the report gets this run's synthetic plan (report(..., plan=)), so its raw-snapshot consistency checks, the
residency bound included, run on REAL CUDA readings of this GPU (Sol's v24 QA, B1).
Checks: every arm exits 0 and its record is usable by mem_report (all reasons empty: the trees, layers, snapshots,
switch, cuBLAS, fast flags); P1 - P0 allocated equals the slices' bytes exactly in every arm (the snapshot reads the
allocator); the report states three lines; a fourth run with --budget-s 0 records the stop and is not usable."""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
N_LAYERS, BIG_BYTES = 12, 2 << 20
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2", "gate_up_proj_input_scale",
         "down_proj_input_scale")
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")


def write_plan(d: Path) -> Path:
    items = []
    d.mkdir(parents=True, exist_ok=True)
    for L in range(1, N_LAYERS + 1):
        for s in SMALL:
            n = 4096 * 2 if s == "post_expert_norm.weight" else 256 * 4
            items.append({"id": f"L{L}.{s}", "dtype": "BF16" if s == "post_expert_norm.weight" else "F32",
                          "shape": [4096] if s == "post_expert_norm.weight" else [256], "start": 0, "end": n})
        for s in BIG:
            items.append({"id": f"L{L}.r0.{s}", "dtype": "U8", "shape": [32, BIG_BYTES // 32], "start": 0, "end": BIG_BYTES})
    for it in items:
        (d / f"{it['id']}.bin").write_bytes(os.urandom(it["end"] - it["start"]))
    p = d / "plan.json"
    p.write_text(json.dumps({"items": items}))
    return p


def stub_rp(arm: str):
    import torch

    rp = types.ModuleType("realprobe_stub")
    rp.SMALL = SMALL
    rp.publish_judge = lambda: {"stub": "no judge publication (dry run)"}
    rp.official_configs = lambda: ({"post_norm_eps": 1e-6}, {})
    rp.quant_config = lambda q: None
    rp.real_post_norm = lambda w, eps, L: None
    rp.rank_tensors = lambda S, L, r, small: {s: S.load(f"L{L}.r{r}.{s}") for s in BIG}

    class Hook:
        def process_weights_after_loading(self, layer):
            names = [n for n, _ in layer.named_parameters()]
            if arm == "v2d":
                torch.cuda.empty_cache()
                layer.scratch = torch.empty(3 << 20, dtype=torch.uint8, device="cuda")
            banks = {n: getattr(layer, n).detach().clone() for n in names}   # allocated while the natives live
            for n in names:
                delattr(layer, n)
            if arm == "stock":
                for n, b in banks.items():
                    layer.register_parameter(n, torch.nn.Parameter(b, requires_grad=False))
                return
            layer.banks = banks
            if arm == "v2c":
                layer.scratch = torch.empty(3 << 20, dtype=torch.uint8, device="cuda")
            else:
                torch.cuda.empty_cache()
            # v2c's stand-in prepares SC6 layers, v2d's one non-SC6 layer in twelve: the counts must show both
            sc6 = arm == "v2c" or layer.layer_id != 5
            layer.fast_moe = types.SimpleNamespace(defines=("-DWGS_PRMT_SCALES=1",) + (("-DWGS_SC6_SCALES=1",) if sc6 else ()))

    counter = {"n": 0}

    def real_layer(qc, lo, t, norm):
        m = torch.nn.Module()
        counter["n"] += 1
        m.layer_id = counter["n"]
        for k, v in t.items():
            m.register_parameter(k, torch.nn.Parameter(v.to("cuda"), requires_grad=False))
        m.quant_method = Hook()
        return m

    rp.real_layer = real_layer
    return rp


def child(a) -> int:
    root = Path(a.tree) / "python/sglang"
    for name, path in (("sglang", root), ("sglang.srt", root / "srt")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        if name == "sglang":
            m.__file__ = str(root / "__init__.py")
        sys.modules[name] = m
    rc = types.ModuleType("sglang.srt.runtime_context")
    rc.get_parallel = lambda: types.SimpleNamespace(moe_ep_size=8, moe_ep_rank=0)
    sys.modules["sglang.srt.runtime_context"] = rc
    spec = importlib.util.spec_from_file_location("mem_probe", PKT / "box/mem_probe.py")
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    mp.load_rp = lambda: stub_rp(a.arm)
    os.environ["RP_SCRATCH"] = a.scratch
    sys.argv = ["mem_probe.py", "--arm", a.arm, "--out", a.out, "--budget-s", a.budget_s, "--plan", a.plan,
                "--layers", f"1-{N_LAYERS}"]
    return mp.main()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--arm")
    ap.add_argument("--tree")
    ap.add_argument("--plan")
    ap.add_argument("--scratch")
    ap.add_argument("--budget-s", dest="budget_s")
    ap.add_argument("--base")
    ap.add_argument("--v2c-tree")
    ap.add_argument("--v2d-tree")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.child:
        return child(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print("want an empty --out")
        return 2
    plan = write_plan(out / "scratch")
    trees = {"stock": a.base, "v2c": a.v2c_tree, "v2d": a.v2d_tree}
    res, rcs = out / "results", {}

    def run_arm(arm, results, budget):
        d = results / "60_memory" / arm / "run"
        d.mkdir(parents=True, exist_ok=True)
        p = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", "--arm", arm, "--tree", trees[arm], "--plan", str(plan),
                            "--scratch", str(out / "scratch"), "--out", str(d), "--budget-s", budget], capture_output=True, text=True,
                           timeout=600)
        (d.parent / f"{arm}.log").write_text(p.stdout + p.stderr)
        return p.returncode

    for arm in ("stock", "v2c", "v2d"):
        rcs[arm] = run_arm(arm, res, "300")
    spec = importlib.util.spec_from_file_location("mem_report", PKT / "box/mem_report.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    rep = mr.report(res, plan=plan)
    recs = {arm: json.loads((res / "60_memory" / arm / "run" / f"mem_{arm}.json").read_text()) for arm in rcs}
    exact = {arm: r["snapshots"]["P1"]["allocated"] - r["snapshots"]["P0"]["allocated"] == N_LAYERS * len(BIG) * BIG_BYTES
             for arm, r in recs.items()}
    stop_rc = run_arm("v2d", out / "results_stop", "0")
    stop = json.loads((out / "results_stop/60_memory/v2d/run/mem_v2d.json").read_text())
    reasons = []
    stop_ok = (stop_rc == 0 and str(stop.get("stopped", "")).startswith("P1: budget passed")
               and mr.arm_values(out / "results_stop", "v2d", reasons, mr.load_plan(plan)) is None and reasons)
    summary = {"rcs": rcs, "status": rep["status"], "lines": rep["lines"], "reasons": rep["reasons"], "p1_minus_p0_exact": exact,
               "torch": recs["v2d"].get("torch_version"), "alloc_conf": recs["v2d"].get("pytorch_cuda_alloc_conf"),
               "device": recs["v2d"].get("device"), "stop_record": stop.get("stopped"),
               "counts": rep["counts"], "counts_line": rep["counts_line"],
               "values": {k: {x: v[x] for x in ("stranded", "sglang", "hook", "inactive_split_P2e")} for k, v in rep["arms"].items() if v}}
    (out / "mem_dryrun_local.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps(summary, indent=1, default=str)[:4000])
    ok = (rcs == {"stock": 0, "v2c": 0, "v2d": 0} and not rep["reasons"] and len(rep["lines"]) == 3
          and rep["status"] in ("PASS", "FAIL", "INCOMPLETE") and all(exact.values()) and stop_ok
          and all(r.get("cublas_prewarmed") is True for r in recs.values())
          and rep["counts"] == {"stock": {"fast": 0, "stock": 12, "sc6": 0, "other": 0}, "v2c": {"fast": 12, "stock": 0, "sc6": 12, "other": 0},
                                "v2d": {"fast": 12, "stock": 0, "sc6": 11, "other": 0}})
    print(f"MEM_DRYRUN_LOCAL {'OK' if ok else 'FAIL'}: arms {rcs}, all three records usable {not rep['reasons']}, report "
          f"status {rep['status']} (stand-in hook: no claim about the patch), counts {rep['counts_line'].split(': ', 1)[-1].split(' (a non')[0]}, P1-P0 exact {sum(exact.values())}/3, budget stop "
          f"recorded and refused {bool(stop_ok)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
