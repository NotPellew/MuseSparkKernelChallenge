#!/usr/bin/env python3
"""v24 memory part (REPORT ONLY; PREREG_m0e.md section 0.M; dev/research/memory_gap_v2c_20261113/DECISION_fable.md
section 7): one arm per fresh process, inside the judge image, in the stage 3 container, after Part B.

  python3 -u mem_probe.py --arm stock|v2c|v2d --out DIR --budget-s S [--rank 0] [--layers 1-12] [--plan PATH]

The arm's tree is its PYTHONPATH (box/run_m0e.sh mem_arm): stock = the 297e54fd base, v2c = base + v2c 75f5bab8 (the
positive control), v2d = base + v2d (this job's patch). The same code runs in every arm. It builds the REAL
MuseSpark1xFp4Experts of the planned consecutive NVFP4 experts layers of EP8 rank 0 (32 local experts of 256) from the
fetched checkpoint slices, as the model loader does, then runs every layer's quant_method.process_weights_after_loading
in layer order, as the server does after load_model. Phases (ev1's P0-P2e; no graph phase):
  pre  CUDA initialised; then cuBLAS's workspace created with one FP64 matmul (so no arm strands it: DECISION_fable.md)
  P0   after torch.cuda.empty_cache()
  P1   every planned layer's native tensors resident
  P2   after every layer's hook
  P2e  after torch.cuda.empty_cache()
Every snapshot is RAW readings only: torch memory_allocated, memory_reserved,
memory_stats()["inactive_split_bytes.all.current"], max_memory_allocated / max_memory_reserved (since the process
started), torch.cuda.mem_get_info() free and total, and one NVML read of the device's used memory and (v27) its own total
(both null if pynvml is missing). Per layer: the hook's seconds (perf_counter around process_weights_after_loading, after a synchronize on each
side), whether the fast path took it, and the fast path's kernel defines as the layer holds them
(layer.fast_moe.defines; "-DWGS_SC6_SCALES=1" there = the SC6 bank format; null on a stock layer). Also: torch.__version__, PYTORCH_CUDA_ALLOC_CONF as the process sees it, the
device, sglang's path, the md5 of each of the 14 files the patch touches as this process imported them (null if absent).
Nothing is derived here: box/mem_report.py derives every value from these readings.
Exit: 0 the JSON was written (whatever happened), 4 crash (JSON with the error).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
RP_PATH = HERE / "realprobe_297e54fd.py"
RP_MD5 = "7fc77198f37dc4e05bfd56ea1f7cc99b"   # v23's copy, byte-identical (m0e_probe.py's PINS)
N_LOCAL = 32


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, v) -> None:
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(v, default=str, indent=1))
    t.replace(p)


def load_rp():
    if hashlib.md5(RP_PATH.read_bytes()).hexdigest() != RP_MD5:
        raise SystemExit(f"PIN MISMATCH {RP_PATH}")
    spec = importlib.util.spec_from_file_location("realprobe", RP_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["realprobe"] = mod
    spec.loader.exec_module(mod)
    return mod


class Scratch:
    """The memory fetch's output (<RP_SCRATCH>/<id>.bin, complete before the arms start: box/run_m0e.sh mem_part)."""

    def __init__(self, plan: Path):
        self.dir = Path(os.environ.get("RP_SCRATCH", "/nonexistent"))
        self.items = {it["id"]: it for it in json.loads(plan.read_text())["items"]}

    def load(self, iid: str):
        import torch

        it = self.items[iid]
        p, n = self.dir / f"{iid}.bin", it["end"] - it["start"]
        if p.stat().st_size != n:
            raise RuntimeError(f"{iid}: {p.stat().st_size} B on disk != planned {n}")
        dt = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}[it["dtype"]]
        return torch.from_file(str(p), shared=False, size=n, dtype=torch.uint8).view(dt).reshape(it["shape"])


@contextlib.contextmanager
def ep_rank(rank: int, size: int = 8):
    """One GPU stands for one EP8 rank: get_parallel() reports EP `size`, rank `rank` (v23's m0e_probe.py)."""
    import sglang.srt.runtime_context as rc

    orig = rc.get_parallel
    rc.get_parallel = lambda: types.SimpleNamespace(moe_ep_size=size, moe_ep_rank=rank)
    try:
        yield
    finally:
        rc.get_parallel = orig


def nvml_mem():
    """One NVML read of the device's memory: (used, total), or (None, None) if pynvml is missing. v27 (Fable's v25 design
    call, section 7): NVML's own total is recorded too. Both are diagnostics: printed, never certified."""
    try:
        import pynvml
        import torch

        pynvml.nvmlInit()
        m = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device()))
        return int(m.used), int(m.total)
    except Exception:  # noqa: BLE001 - reported as null; nothing is judged on it
        return None, None


def snapshot(phase: str) -> dict:
    """RAW readings, nothing derived."""
    import torch

    torch.cuda.synchronize()
    st = torch.cuda.memory_stats()
    free, total = torch.cuda.mem_get_info()
    nv_used, nv_total = nvml_mem()
    return {"phase": phase, "utc": now(), "allocated": int(torch.cuda.memory_allocated()),
            "reserved": int(torch.cuda.memory_reserved()),
            "inactive_split_bytes": int(st.get("inactive_split_bytes.all.current", -1)),
            "max_allocated": int(torch.cuda.max_memory_allocated()), "max_reserved": int(torch.cuda.max_memory_reserved()),
            "free": int(free), "total": int(total), "nvml_used": nv_used, "nvml_total": nv_total}


def tree_files(root: Path) -> dict:
    """md5 of each file the patch touches (manifest/tree_m0e.md5's 14 paths, which start at python/), as imported."""
    out = {}
    for ln in (PKT / "manifest/tree_m0e.md5").read_text().splitlines():
        rel = ln.split("  ", 1)[1]
        p = root / rel
        out[rel] = hashlib.md5(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


def parse_layers(s: str) -> list:
    a, b = s.split("-", 1)
    return list(range(int(a), int(b) + 1))


def run(a, out: Path, res: dict) -> dict:
    import torch

    deadline = time.time() + a.budget_s
    planned = parse_layers(a.layers)
    res.update(arm=a.arm, rank=a.rank, layers_planned=planned, snapshots={}, per_layer=[], stopped=None,
               torch_version=torch.__version__, pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    torch.set_grad_enabled(False)
    torch.cuda.init()
    torch.empty(1, device="cuda")
    res["device"] = {"name": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability())}
    x = torch.ones((64, 64), dtype=torch.float64, device="cuda")   # cuBLAS's workspace, before P1, in every arm
    (x @ x).sum().item()
    del x
    res["cublas_prewarmed"] = True
    import sglang

    root = Path(sglang.__file__).resolve().parents[2]   # the tree: <tree>/python/sglang/__init__.py
    res["sglang_file"] = sglang.__file__
    res["tree_files"] = tree_files(root)
    rp = load_rp()
    res["server"] = rp.publish_judge()
    tc, q = rp.official_configs()
    qc = rp.quant_config(q)
    if a.arm != "stock":
        from sglang.srt.environ import envs

        res["switch_on"] = bool(envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get())
    S = Scratch(Path(a.plan))
    lo = N_LOCAL * a.rank
    torch.cuda.empty_cache()
    res["snapshots"]["P0"] = snapshot("P0")
    layers = []
    for L in planned:
        if time.time() > deadline:
            res["stopped"] = f"P1: budget passed before layer {L}"
            break
        small = {s: S.load(f"L{L}.{s}") for s in rp.SMALL}
        t = rp.rank_tensors(S, L, a.rank, small)
        norm = rp.real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
        layers.append((L, rp.real_layer(qc, lo, t, norm)))
        del t, small
    res["layers_loaded"] = [L for L, _ in layers]
    res["snapshots"]["P1"] = snapshot("P1")
    write_json(out / f"mem_{a.arm}.json", res)
    if res["stopped"] is None:
        with ep_rank(a.rank):
            for L, layer in layers:
                if time.time() > deadline:
                    res["stopped"] = f"P2: budget passed before layer {L}"
                    break
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                layer.quant_method.process_weights_after_loading(layer)
                torch.cuda.synchronize()
                fm = getattr(layer, "fast_moe", None)
                defs = getattr(fm, "defines", None) if fm is not None else None
                res["per_layer"].append({"layer": L, "hook_s": round(time.perf_counter() - t0, 4), "fast": fm is not None,
                                         "defines": [str(d) for d in defs] if isinstance(defs, (tuple, list)) else None})
    res["snapshots"]["P2"] = snapshot("P2")
    torch.cuda.empty_cache()
    res["snapshots"]["P2e"] = snapshot("P2e")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("stock", "v2c", "v2d"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layers", default="1-12")
    ap.add_argument("--plan", default=str(PKT / "manifest/fetch_plan_mem.json"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"stage": f"mem_{a.arm}", "started_utc": now(), "argv": sys.argv[1:]}
    try:
        res = run(a, out, res)
        res["ended_utc"] = now()
        write_json(out / f"mem_{a.arm}.json", res)
        print(f"M0E_MEM {a.arm} done: layers {len(res.get('per_layer', []))} stopped={res.get('stopped')}", flush=True)
        return 0
    except BaseException as exc:  # noqa: BLE001
        res.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:], ended_utc=now())
        write_json(out / f"mem_{a.arm}.json", res)
        traceback.print_exc()
        return 4


if __name__ == "__main__":
    sys.exit(main())
