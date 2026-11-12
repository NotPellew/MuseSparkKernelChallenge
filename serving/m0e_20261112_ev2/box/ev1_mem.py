#!/usr/bin/env python3
"""ev1 Part 2: matched memory accounting on ONE H200 for ONE EP8 rank (REPORT ONLY; PREREG_ev1.md section 3).

  python3 -u ev1_mem.py --arm stock|patched --out DIR --budget-s S [--rank 0] [--layers 1-60] [--plan PATH]
                        [--prefill-tokens LIST] [--decode-tokens LIST]

One arm per fresh process, inside the judge image, in the memory container (box/run_ev1.sh):
  stock    PYTHONPATH = the 297e54fd base tree (the image's package cut to 297e54fd's files, md5-checked)
  patched  PYTHONPATH = the same tree with the v2c patch (SGLANG_ENABLE_MUSE_SPARK_FAST_MOE unset: its default, on)
The same code runs in both; only the tree differs. It builds the REAL MuseSpark1xFp4Experts of every NVFP4 experts
layer (1..60) at EP rank R (32 local experts at offset 32 R of 256) from the fetched checkpoint slices, as the model
loader does, then follows the server's order (297e54fd: load_model, the quantization hooks, CUDA-graph capture, then the
KV pool is sized):
  P0 init      CUDA context, nothing else
  P1 load      all 60 layers' native expert tensors resident (the checkpoint layout)
  P2 prepare   every layer's quant_method.process_weights_after_loading, in layer order (stock: the Marlin repack;
               patched: admission = build, bank repack, self-test, or stock Marlin), one EP8 rank context
  P2e          after torch.cuda.empty_cache() (the KV sizing reads free memory after an empty_cache)
  P3 capture   the 60-layer MoE chain captured as CUDA graphs into ONE shared pool (SGLang's global graph pool), the
               prefill (breakable) token sizes first, then the decode / verify sizes, largest first in each
  P4 steady    every graph replayed, then one eager chain at the largest prefill size
Per phase: torch allocated / reserved now and torch's TRUE peaks over the phase (torch.cuda.max_memory_allocated /
max_memory_reserved, reset at the phase's start: the caching allocator's own high-water marks, so no torch allocation
is missed; P2's is the maximum over its per-layer resets, which cover the phase without a gap). NVML device memory used
now and its SAMPLED maximum and minimum over the phase (a 50 ms sampler thread; ev2, Sol's ev1 QA B2: these are sampled
values, never peaks: an allocation that lives between two samples is not seen, so they bound nothing; the sampler's
source, sample count, failed samples and the processes NVML lists are recorded, nothing is dropped silently).
Per layer in P1: the native bytes it holds; in P2: seconds, outcome, allocated after, the hook's torch peak, the bytes
held after. After P2: the shared scratch (patched). Identity: the md5 of each of the 14 files the patch touches as this
process imported them (absent: null), and the device.
Inputs per size: uniform random top-8 of 256 experts (seeded), random BF16 hidden states; values do not matter here
beyond being finite (recorded). No weight value is written anywhere: sizes and counts only.
Exit: 0 the JSON was written (whatever happened; the scorer judges completeness), 4 crash (JSON with the error).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import logging
import os
import sys
import threading
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
REPO = EV1.parents[1]
RP_PATH = HERE / "realprobe_297e54fd.py"
RP_MD5 = "7fc77198f37dc4e05bfd56ea1f7cc99b"   # v23's copy, byte-identical (its three V17-297 lines for 297e54fd)
# The prefill (breakable) graph sizes the judge image captured on 2026-11-12 (MEASURED: v23's stage 2b server log,
# h200/results/m0e_20261111T232344Z/raw_results/02b_tiny/patched/server.log, "Capture target prefill CUDA graph begin";
# up to --chunked-prefill-size 16384, which the judge also sets).
PREFILL_TOKENS = (4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320,
                  352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560,
                  2816, 3072, 3328, 3584, 3840, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192, 8704, 9216, 9728,
                  10240, 10752, 11264, 11776, 12288, 12800, 13312, 13824, 14336, 14848, 15360, 15872, 16384)
# Decode / verify sizes under the judge's flags (DFLASH, --speculative-num-draft-tokens 8, --cuda-graph-max-bs-decode 32):
# 8 tokens per request x 297e54fd's speculative batch-size list 1..8, 10..32 step 2 (arg_groups/cuda_graph_hook.py
# generate_decode_cuda_graph_batch_sizes; CLAIMED from source, no judge log): 20 sizes, 8..256.
DECODE_TOKENS = tuple(8 * b for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32))
HIDDEN, TOP_K, N_GLOBAL, N_LOCAL = 4096, 8, 256, 32
SAMPLE_S = 0.05   # the sampler's interval (ev1's; ev2 does not shorten it: a sampled maximum stays a sampled maximum)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, v) -> None:
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(v, default=str, indent=1))
    t.replace(p)


def progress(out: Path, s: str) -> None:
    t = out / "progress.tmp"
    t.write_text(f"{s}\n{now()}\n")
    t.replace(out / "progress.txt")


def load_rp():
    if hashlib.md5(RP_PATH.read_bytes()).hexdigest() != RP_MD5:
        raise SystemExit(f"PIN MISMATCH {RP_PATH}")
    spec = importlib.util.spec_from_file_location("realprobe", RP_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["realprobe"] = mod
    spec.loader.exec_module(mod)
    return mod


class Scratch:
    """The fetcher's output (<RP_SCRATCH>/<id>.bin, written atomically when complete), for this plan's ids."""

    def __init__(self, plan: Path):
        self.dir = Path(os.environ.get("RP_SCRATCH", "/nonexistent"))
        self.fetch = Path(os.environ.get("RP_FETCH_DIR", "/nonexistent"))
        self.items = {it["id"]: it for it in json.loads(plan.read_text())["items"]}

    def finished(self) -> bool:
        if (self.fetch / "FETCH_ABORT.json").exists() or (self.fetch / "fetcher.exitcode").exists():
            return True
        try:
            st = json.loads((self.fetch / "fetch_state.json").read_text()).get("status")
        except Exception:  # noqa: BLE001
            return False
        return st in ("complete", "stopped", "aborted", "refused")

    def wait(self, ids, deadline: float, out: Path, label: str) -> bool:
        while not all((self.dir / f"{i}.bin").exists() for i in ids):
            if self.finished() or time.time() > deadline:
                return all((self.dir / f"{i}.bin").exists() for i in ids)
            progress(out, f"wait:{label}")
            time.sleep(0.5)
        return True

    def load(self, iid: str):
        import torch

        it = self.items[iid]
        p, n = self.dir / f"{iid}.bin", it["end"] - it["start"]
        if p.stat().st_size != n:
            raise RuntimeError(f"{iid}: {p.stat().st_size} B on disk != planned {n}")
        dt = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}[it["dtype"]]
        return torch.from_file(str(p), shared=False, size=n, dtype=torch.uint8).view(dt).reshape(it["shape"])


class Meter:
    """Device memory over time (NVML, all processes; or torch.cuda.mem_get_info) with the current phase as its label."""

    def __init__(self):
        import torch

        self.torch = torch
        self.lock = threading.Lock()
        self.phase, self.stats, self.stop = "P0", {}, threading.Event()
        self.source = "nvml"
        try:
            import pynvml

            pynvml.nvmlInit()
            idx = torch.cuda.current_device()
            self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(idx)
            self.total = int(pynvml.nvmlDeviceGetMemoryInfo(self.h).total)
        except Exception as exc:  # noqa: BLE001
            self.source = f"torch.cuda.mem_get_info (pynvml unavailable: {type(exc).__name__})"
            self.nv = None
            self.total = int(torch.cuda.mem_get_info()[1])
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def used(self) -> tuple:
        if self.nv is not None:
            u = int(self.nv.nvmlDeviceGetMemoryInfo(self.h).used)
            try:
                n = len(self.nv.nvmlDeviceGetComputeRunningProcesses(self.h))
            except Exception:  # noqa: BLE001
                n = -1
            return u, n
        free, total = self.torch.cuda.mem_get_info()
        return int(total - free), -1

    def _new(self, u, n) -> dict:
        return {"max": u, "min": u, "samples": 0, "errors": 0, "procs_max": n}

    def _run(self):
        if self.nv is None:
            self.torch.cuda.set_device(self.torch.cuda.current_device())
        while not self.stop.wait(SAMPLE_S):
            try:
                u, n = self.used()
            except Exception:  # noqa: BLE001 - counted (ev2): a failed sample is recorded, never dropped silently
                with self.lock:
                    s = self.stats.setdefault(self.phase, self._new(0, -1))
                    s["errors"] += 1
                continue
            with self.lock:
                s = self.stats.setdefault(self.phase, self._new(u, n))
                s["max"], s["min"] = max(s["max"], u), min(s["min"], u)
                s["samples"] += 1
                s["procs_max"] = max(s["procs_max"], n)

    def begin(self, phase: str) -> None:
        self.torch.cuda.synchronize()
        u, n = self.used()
        with self.lock:
            self.phase = phase
            self.stats[phase] = self._new(u, n)
        self.torch.cuda.reset_peak_memory_stats()

    def snap(self, phase: str) -> dict:
        t = self.torch
        t.cuda.synchronize()
        u, n = self.used()
        free, total = t.cuda.mem_get_info()
        with self.lock:
            s = dict(self.stats.get(phase, {}))
        st = t.cuda.memory_stats()
        return {"phase": phase, "utc": now(), "allocated": int(t.cuda.memory_allocated()), "reserved": int(t.cuda.memory_reserved()),
                "max_allocated": int(t.cuda.max_memory_allocated()), "max_reserved": int(t.cuda.max_memory_reserved()),
                "nvml_used_now": u, "nvml_sampled_max": max(u, s.get("max", u)), "nvml_sampled_min": min(u, s.get("min", u)),
                "nvml_samples": s.get("samples", 0), "nvml_sample_errors": s.get("errors", 0),
                "nvml_procs_max": max(n, s.get("procs_max", n)),
                "mem_get_info_free": int(free), "mem_get_info_total": int(total),
                "alloc_retries": int(st.get("num_alloc_retries", 0)), "ooms": int(st.get("num_ooms", 0))}

    def done(self):
        self.stop.set()
        self.th.join(timeout=2)


@contextlib.contextmanager
def ep_rank(rank: int, size: int = 8):
    """One GPU stands for one EP8 rank: get_parallel() reports EP `size`, rank `rank` (as v23's m0e_probe.py)."""
    import sglang.srt.runtime_context as rc

    orig = rc.get_parallel
    rc.get_parallel = lambda: types.SimpleNamespace(moe_ep_size=size, moe_ep_rank=rank)
    try:
        yield
    finally:
        rc.get_parallel = orig


def held_bytes(mod) -> int:
    """Bytes of the unique storages behind a module's parameters and buffers (recursively)."""
    seen, total = set(), 0
    for t in list(mod.parameters()) + list(mod.buffers()):
        try:
            st = t.untyped_storage()
            key = (st.data_ptr(), st.nbytes())
        except Exception:  # noqa: BLE001
            continue
        if key not in seen and t.device.type == "cuda":
            seen.add(key)
            total += st.nbytes()
    return total


def shared_scratch_bytes() -> int:
    """Patched tree only: the fast path's shared per-device scratch (runner._SHARED), 0 in the stock tree."""
    try:
        from sglang.srt.layers.moe.muse_spark_wgs import runner
    except Exception:  # noqa: BLE001
        return 0
    seen, total = set(), 0
    for sh in runner._SHARED.values():
        for t in sh.get("scratch", []):
            st = t.untyped_storage()
            if st.data_ptr() not in seen:
                seen.add(st.data_ptr())
                total += st.nbytes()
    return total


def tree_files(root: Path) -> dict:
    """md5 of each file the v2c patch touches (manifest/tree_m0e.md5's 14 paths), as this process's package root holds it;
    null when absent (the stock tree has none of the 11 added files)."""
    out = {}
    for ln in (EV1 / "manifest/tree_m0e.md5").read_text().splitlines():
        rel = ln.split("  ", 1)[1]
        p = root.parent / rel   # tree_m0e.md5's paths start at python/
        out[rel] = hashlib.md5(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


def parse_layers(s: str) -> list:
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",") if x]


def run(a, out: Path, res: dict) -> dict:
    import torch

    t_start = time.time()
    deadline = t_start + a.budget_s
    prefill = sorted({int(x) for x in a.prefill_tokens.split(",")}, reverse=True)
    decode = sorted({int(x) for x in a.decode_tokens.split(",")}, reverse=True)
    layers_planned = parse_layers(a.layers)
    res.update(arm=a.arm, rank=a.rank, layers_planned=layers_planned, prefill_tokens=prefill, decode_tokens=decode,
               phases={}, complete=False, stopped=None)
    torch.set_grad_enabled(False)
    torch.cuda.init()
    torch.empty(1, device="cuda")
    meter = Meter()
    res["meter_source"] = meter.source
    res["sampler_interval_s"] = SAMPLE_S
    res["device"] = {"name": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
                     "total": meter.total}
    res["phases"]["P0"] = meter.snap("P0")
    import sglang

    res["sglang_file"] = sglang.__file__
    res["tree_files"] = tree_files(Path(sglang.__file__).resolve().parents[1])
    res["env"] = {k: os.environ.get(k) for k in ("PYTHONPATH", "SGLANG_ENABLE_MUSE_SPARK_FAST_MOE", "TORCH_EXTENSIONS_DIR",
                                                 "CUDA_VISIBLE_DEVICES")}
    rp = load_rp()
    res["server"] = rp.publish_judge()
    tc, q = rp.official_configs()
    qc = rp.quant_config(q)
    logs = []

    class Cap(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "[fast-moe]" in msg or "muse_spark" in record.name:
                logs.append(msg[:400])

    logging.getLogger("sglang").addHandler(Cap())
    logging.getLogger("sglang").setLevel(logging.INFO)
    if a.arm == "patched":
        from sglang.srt.environ import envs

        res["switch_on"] = bool(envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get())
    S = Scratch(Path(a.plan))
    lo = N_LOCAL * a.rank

    # ---- P1: every layer's native tensors resident, as the loader leaves them before the hooks
    meter.begin("P1")
    layers, loaded, natives = [], [], []
    for L in layers_planned:
        ids = [f"L{L}.{s}" for s in rp.SMALL] + [f"L{L}.r{a.rank}.{s}" for s in rp.BIG]
        if time.time() > deadline or not S.wait(ids, deadline, out, f"L{L}"):
            res["stopped"] = f"P1: layer {L}'s slices not ready before the budget (fetch {S.finished() and 'finished' or 'running'})"
            break
        progress(out, f"gpu:P1:L{L}")
        small = {s: S.load(f"L{L}.{s}") for s in rp.SMALL}
        t = rp.rank_tensors(S, L, a.rank, small)
        norm = rp.real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
        layer = rp.real_layer(qc, lo, t, norm)
        del t, small
        layers.append(layer)
        loaded.append(L)
        natives.append(held_bytes(layer))
    res["layers_loaded"] = loaded
    res["natives_per_layer"] = natives
    res["natives_bytes"] = int(sum(held_bytes(m) for m in layers))
    res["phases"]["P1"] = meter.snap("P1")
    write_json(out / f"mem_{a.arm}.json", res)

    # ---- P2: the quantization hooks, in layer order (the server runs process_weights_after_loading per module)
    per_layer = []
    meter.begin("P2")
    p2_peak_alloc = p2_peak_res = 0
    if res["stopped"] is None:
        with ep_rank(a.rank):
            for L, layer in zip(loaded, layers):
                if time.time() > deadline:
                    res["stopped"] = f"P2: budget passed before layer {L}"
                    break
                progress(out, f"gpu:P2:L{L}")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                layer.quant_method.process_weights_after_loading(layer)
                torch.cuda.synchronize()
                pa, pr = int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())
                p2_peak_alloc, p2_peak_res = max(p2_peak_alloc, pa), max(p2_peak_res, pr)
                per_layer.append({"layer": L, "seconds": round(time.perf_counter() - t0, 3),
                                  "fast": getattr(layer, "fast_moe", None) is not None,
                                  "allocated_after": int(torch.cuda.memory_allocated()), "peak_allocated": pa,
                                  "peak_reserved": pr, "held_bytes": held_bytes(layer)})
    res["per_layer"] = per_layer
    snap = meter.snap("P2")
    snap["max_allocated"], snap["max_reserved"] = max(snap["max_allocated"], p2_peak_alloc), max(snap["max_reserved"], p2_peak_res)
    res["phases"]["P2"] = snap
    res["layers_bytes_after_P2"] = int(sum(held_bytes(m) for m in layers))
    res["shared_scratch_bytes"] = shared_scratch_bytes()
    res["fast_layers"] = sum(1 for r in per_layer if r["fast"])
    if a.arm == "patched":
        try:
            from sglang.srt.layers.moe.muse_spark_wgs import admission as adm

            res["ledger"] = {"fast": adm._LEDGER["fast"], "stock": dict(adm._LEDGER["stock"]), "give_up": list(adm._GIVE_UP)}
            res["builds_loaded"] = [list(k) for k in adm.build._LOADED]
        except Exception as exc:  # noqa: BLE001
            res["ledger"] = f"unavailable: {type(exc).__name__}: {exc}"
    res["log"] = logs[-80:]
    torch.cuda.empty_cache()
    meter.begin("P2e")
    res["phases"]["P2e"] = meter.snap("P2e")
    write_json(out / f"mem_{a.arm}.json", res)

    # ---- P3: CUDA-graph capture of the MoE chain into one shared pool (prefill sizes, then decode sizes; largest first)
    meter.begin("P3")
    graphs, captured, finite = {}, [], {}
    if res["stopped"] is None and len(loaded) == len(layers_planned):
        gen = torch.Generator(device="cuda").manual_seed(1234)
        tmax = max(prefill + decode)
        x = (torch.randn((tmax, HIDDEN), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
        ids = torch.rand((tmax, N_GLOBAL), generator=gen, device="cuda").topk(TOP_K, dim=1).indices.to(torch.int32).contiguous()
        w = torch.rand((tmax, TOP_K), generator=gen, device="cuda") + 0.05
        tw = (w / w.sum(1, keepdim=True)).float().contiguous()
        res["inputs"] = {"tmax": tmax, "local_routes_mean": float(((ids >= lo) & (ids < lo + N_LOCAL)).sum(1).float().mean())}

        def chain(T):
            h = x[:T]
            for layer in layers:
                h = layer.forward(h, tw[:T], ids[:T], layer.post_expert_norm)
            return h

        pool = torch.cuda.graph_pool_handle()
        for phase, sizes in (("prefill", prefill), ("decode", decode)):
            for T in sizes:
                if time.time() > deadline:
                    res["stopped"] = f"P3: budget passed before {phase} T={T}"
                    break
                progress(out, f"gpu:P3:{phase}:{T}")
                warm = chain(T)
                torch.cuda.synchronize()
                finite[f"eager_{phase}_{T}"] = bool(torch.isfinite(warm.float()).all())   # ev2: per phase (T=8 is in both)
                del warm
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    y = chain(T)
                torch.cuda.synchronize()
                graphs[(phase, T)] = (g, y)
                captured.append({"phase": phase, "T": T, "allocated": int(torch.cuda.memory_allocated()),
                                 "reserved": int(torch.cuda.memory_reserved())})
            if res["stopped"] is not None:
                break
    else:
        res["stopped"] = res["stopped"] or "P3: not every planned layer was loaded"
    res["captured"] = captured
    res["phases"]["P3"] = meter.snap("P3")
    write_json(out / f"mem_{a.arm}.json", res)

    # ---- P4: steady state: every graph replayed, then one eager chain at the largest prefill size
    meter.begin("P4")
    if res["stopped"] is None and graphs:
        progress(out, "gpu:P4")
        for (phase, T), (g, y) in graphs.items():
            g.replay()
        torch.cuda.synchronize()
        for (phase, T), (g, y) in graphs.items():
            finite[f"graph_{phase}_{T}"] = bool(torch.isfinite(y.float()).all())
        y = chain(prefill[0])
        torch.cuda.synchronize()
        finite[f"eager_after_{prefill[0]}"] = bool(torch.isfinite(y.float()).all())
        del y
    res["finite"] = {"all": bool(finite) and all(finite.values()), "nonfinite": sorted(k for k, v in finite.items() if not v),
                     "checked": len(finite)}
    res["phases"]["P4"] = meter.snap("P4")
    res["complete"] = res["stopped"] is None and len(captured) == len(prefill) + len(decode) and len(per_layer) == len(layers_planned)
    res["seconds"] = round(time.time() - t_start, 1)
    meter.done()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("stock", "patched"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layers", default="1-60")
    ap.add_argument("--plan", default=str(EV1 / "manifest/fetch_plan_ev1.json"))
    ap.add_argument("--prefill-tokens", default=",".join(map(str, PREFILL_TOKENS)))
    ap.add_argument("--decode-tokens", default=",".join(map(str, DECODE_TOKENS)))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"stage": f"mem_{a.arm}", "started_utc": now(), "argv": sys.argv[1:]}
    try:
        res = run(a, out, res)
        res["ended_utc"] = now()
        write_json(out / f"mem_{a.arm}.json", res)
        progress(out, f"done:mem_{a.arm}")
        print(f"EV1_MEM {a.arm} done: complete={res.get('complete')} stopped={res.get('stopped')}", flush=True)
        return 0
    except BaseException as exc:  # noqa: BLE001
        res.update(complete=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:], ended_utc=now())
        write_json(out / f"mem_{a.arm}.json", res)
        traceback.print_exc()
        return 4


if __name__ == "__main__":
    sys.exit(main())
