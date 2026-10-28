"""Shared plumbing for the NewCUDA-2 "CLAIMED -> MEASURED" microbenchmarks (h200/spec/newcuda2b/).

One benchmark = one script that

  * defines named arms (e.g. {'off': 0, 'entry': 3}), each arm being a distinct kernel instantiation
    (template tag), so every arm is its own graph node with its own SASS;
  * captures every arm into its own CUDA graph;
  * replays all arms once per repetition, interleaved, in an order that is reversed on odd repetitions AND on
    odd blocks, each replay preceded by a cold-L2 flush (a read of a buffer larger than L2) and a ~300 us gate,
    event-timed exactly like the judge times a replay (h200/replica_core.py:Timer);
  * emits one A/B pair per "shape" so that dev/tools/abstat.py can give a noise-aware verdict;
  * emits an A/A control: the bench's base arm against a separately instantiated copy of the same kernel.

`--all --blocks N` runs N INDEPENDENT PROCESSES (each with its own CUDA context, its own prepare of both arms,
its own graph capture = one abstat "block"), then merges them into one result.json and runs abstat on it.

Nothing here is imported by a submission; no file outside h200/spec/newcuda2b/ is written.

usage (inside every bench script):
    python3 <bench>.py --all --blocks 5 [--reps 40] [--out DIR]     # the full experiment
    python3 <bench>.py --block 2 --reps 40 --out DIR               # one block (what --all spawns)
    python3 <bench>.py --merge --out DIR                           # merge + abstat only
    python3 <bench>.py --quick                                     # local smoke: 2 blocks, 8 reps
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def _repo() -> Path:
    p = Path(__file__).resolve().parent
    while p != p.parent:
        if (p / "dev" / "tools" / "abstat.py").exists():
            return p
        p = p.parent
    raise SystemExit("cannot find the repo root (dev/tools/abstat.py)")


REPO = _repo()
ABSTAT = REPO / "dev" / "tools" / "abstat.py"
sys.path.insert(0, str(REPO / "h200"))


# ----------------------------------------------------------------------------------------------- build helpers
def gpu_info() -> dict:
    import torch
    p = torch.cuda.get_device_properties(0)
    return {"name": torch.cuda.get_device_name(0), "cc": list(torch.cuda.get_device_capability()),
            "sms": p.multi_processor_count, "l2_mb": round(p.L2_cache_size / 2 ** 20, 1),
            "clock_mhz": getattr(p, "clock_rate", 0) // 1000, "torch": torch.__version__}


def arch() -> str:
    """gencode arch string for THIS gpu: sm_90a on the judge's H200, sm_120a locally."""
    import torch
    major, minor = torch.cuda.get_device_capability()
    return f"{major}{minor}" + ("a" if major >= 9 else "")


def build(name: str, cuda_src: str, decl: str, funcs: list, extra_cuda=()):
    """load_inline with the arch of the local GPU. `decl` = the cpp_sources signature block."""
    from torch.utils.cpp_extension import load_inline
    a = arch()
    return load_inline(
        name=f"okc_nb2b_{name}_{a}",
        cpp_sources=decl,
        cuda_sources=cuda_src,
        functions=funcs,
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{a},code=sm_{a}", *extra_cuda],
        verbose=os.environ.get("NB_VERBOSE") == "1",
    )


def timer(flush_mb: int = 512, gate_us: float = 300.0):
    """The judge's replay shape: gate -> cold-L2 read flush -> event -> replay -> event."""
    import replica_core as rc
    return rc.Timer(flush_mb=flush_mb, gate_us=gate_us, order="gate_flush", kind="read")


# ----------------------------------------------------------------------------------------------- the block runner
class Bench:
    """Subclass per benchmark.

    Required:
      name        short id, also the output file stem
      arms        {arm_name: int tag} -- the tag selects the kernel instantiation in CUDA
      base_arm    the "current code" arm; its A/A control is a second instantiation of the same kernel
      shapes()    {shape_name: (a_fn, b_fn)} where fn(per_rep_us: dict[str, float]) -> float.
                  One A/B pair per shape; ratio B/A < 1 means B is faster (abstat's convention).
      prepare()   build the extension, the tensors, and one CUDA graph per arm (+ the A/A copy)
      replay(g)   replay one graph (so the bench can decide what a "replay" is)
    """

    name = "bench"
    arms: dict = {}
    base_arm = ""
    base_copy_arm = ""          # name of the A/A duplicate arm (must also be in `arms`)
    racy_arms = ()              # arms expected to fail the integrity gate (measured, never a win)
    flush_mb = 512
    gate_us = 300.0
    weights: dict = {}

    def shapes(self) -> dict:
        raise NotImplementedError

    def aa_shapes(self) -> dict:
        """A/A control: the base arm vs a separately instantiated copy of the same kernel.

        Derived quantities are rebuilt with the same functions applied to the copy arms, so the control has the
        same arithmetic as the real shape.
        """
        return {f"AA/{self.base_arm}": (lambda t: t[self.base_arm], lambda t: t[self.base_copy_arm])}

    def prepare(self):
        raise NotImplementedError

    # --- integrity --------------------------------------------------------------------------------------
    def watch(self):
        """The tensor whose contents prove the work happened (None = skip the check)."""
        return None

    def verify(self) -> dict:
        """Replay every arm once and check it produces the same output as the base arm.

        A mechanism that "wins" by racing or by not doing the work is not a win. This is the integrity gate:
        one replay per arm, base arm first, same buffers, outputs compared bit-exactly.
        """
        import torch
        w = self.watch()
        if w is None:
            return {}
        res, ref = {}, None
        for n in [self.base_arm] + [a for a in self.arms if a != self.base_arm]:
            w.zero_()
            torch.cuda.synchronize()
            self.graphs[n].replay()
            torch.cuda.synchronize()
            v = w.detach().clone()
            if ref is None:
                ref, res[n] = v, True
            else:
                res[n] = bool(torch.equal(v, ref))
        return res

    # --- machinery -------------------------------------------------------------------------------------
    def __init__(self, out: Path, reps: int, block: int, blocks: int):
        self.out, self.reps, self.block, self.blocks = out, reps, block, blocks

    def run_block(self) -> dict:
        import torch
        t0 = time.time()
        self.prepare()
        torch.cuda.synchronize()
        self.checks = self.verify()
        bad = [k for k, v in self.checks.items() if not v and k not in self.racy_arms]
        if bad:
            raise SystemExit(f"INTEGRITY: arms that do not reproduce the base arm's output: {bad}")
        racy = [k for k, v in self.checks.items() if not v]
        if racy:
            print(f"[{self.name}] RACY (kept, weight 0, never a win): {racy}", flush=True)
        tm = timer(self.flush_mb, self.gate_us)
        ovd = tm.overhead(30)
        ov = ovd["overhead_ns"]
        names = list(self.arms)
        raw = {n: [] for n in names}
        # order reversed on odd reps and on odd blocks: arm-to-arm drift cancels instead of accumulating
        for r in range(self.reps):
            order = names if (r + self.block) % 2 == 0 else list(reversed(names))
            for n in order:
                raw[n].append((tm.time_graph(self.graphs[n]) - ov) / 1e3)   # us
        del tm
        torch.cuda.synchronize()
        shapes, aa = {}, {}
        for sname, (af, bf) in self.shapes().items():
            shapes[sname] = {"A": [af({n: raw[n][i] for n in names}) for i in range(self.reps)],
                             "B": [bf({n: raw[n][i] for n in names}) for i in range(self.reps)]}
        for sname, (af, bf) in self.aa_shapes().items():
            aa[sname] = {"A": [af({n: raw[n][i] for n in names}) for i in range(self.reps)],
                         "B": [bf({n: raw[n][i] for n in names}) for i in range(self.reps)]}
        doc = {"block": self.block, "blocks": self.blocks, "reps": self.reps, "arch": arch(),
               "gpu": gpu_info(), "overhead_ns": ov, "one_ns": ovd.get("one_ns"), "two_ns": ovd.get("two_ns"),
               "shapes": shapes, "aa": aa,
               "abs_us": {n: round(statistics.median(v), 3) for n, v in raw.items()},
               "abs_min_us": {n: round(min(v), 3) for n, v in raw.items()},
               "summary": self.summary({n: statistics.median(v) for n, v in raw.items()}),
               "raw_us": {n: [round(x, 3) for x in v] for n, v in raw.items()},
               "meta": self.meta(),
               "checks": getattr(self, "checks", {}),
               "seconds": round(time.time() - t0, 1)}
        return doc

    def meta(self) -> dict:
        return {}

    def summary(self, abs_us: dict) -> dict:
        """Post-hoc derived numbers (e.g. the realized size of a swept axis), reported next to abs_us."""
        return {}


def _spawn_blocks(script: Path, args, out: Path, blocks: int) -> int:
    files = []
    for b in range(blocks):
        f = out / f"block_{b:02d}.json"
        files.append(f)
        cmd = [sys.executable, str(script), "--block", str(b), "--blocks", str(blocks), "--out", str(out), *args]
        print(f"[{script.stem}] block {b}/{blocks}: {' '.join(cmd[1:])}", flush=True)
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-4000:] + "\n" + r.stderr[-4000:] + "\n")
            raise SystemExit(f"block {b} failed (rc={r.returncode})")
        tail = [ln for ln in r.stdout.splitlines() if ln.strip()][-6:]
        print("\n".join("    " + ln for ln in tail), flush=True)
        print(f"[{script.stem}] block {b} done in {time.time() - t:.0f}s", flush=True)
    return merge(files, out)


def merge(files, out: Path) -> int:
    """blocks/*.json -> result.json (abstat input) + verdict.txt (abstat output)."""
    blks = [json.loads(f.read_text()) for f in files]
    blks.sort(key=lambda d: d["block"])
    ref = blks[0]
    doc = {"experiment": ref.get("name", out.name),
           "what": ref.get("what", ""),
           "gpu": ref["gpu"], "arch": ref["arch"], "blocks_n": len(blks),
           "blocks": [b["shapes"] for b in blks],
           "aa": {"blocks": [b["aa"] for b in blks]},
           "weights": ref.get("weights", {}),
           "abs_us": {k: round(statistics.median([b["abs_us"][k] for b in blks]), 3) for k in ref["abs_us"]},
           "abs_min_us": {k: round(statistics.median([b["abs_min_us"][k] for b in blks]), 3) for k in ref["abs_min_us"]},
           "summary": ref.get("summary", {}),
           "checks": {k: all(b.get("checks", {}).get(k, True) for b in blks) for k in ref.get("checks", {})},
           "abs_us_per_block": {k: [b["abs_us"][k] for b in blks] for k in ref["abs_us"]},
           "reps": [b["reps"] for b in blks], "overhead_ns": [b["overhead_ns"] for b in blks],
           "seconds": sum(b["seconds"] for b in blks),
           "meta": ref.get("meta", {})}
    (out / "result.json").write_text(json.dumps(doc, indent=1))
    v = subprocess.run([sys.executable, str(ABSTAT), str(out / "result.json"), "--json", str(out / "verdict.json")],
                       capture_output=True, text=True)
    (out / "verdict.txt").write_text(v.stdout + v.stderr)
    print(v.stdout.strip() or v.stderr.strip(), flush=True)
    if v.returncode != 0:
        raise SystemExit(f"abstat rejected {out/'result.json'} (rc={v.returncode})")
    return 0


def main(bench_cls, argv=None) -> int:
    """CLI for a Bench subclass (the class, not an instance: it is built after the args are parsed)."""
    bench = bench_cls
    script = Path(sys.argv[0]).resolve()
    ap = argparse.ArgumentParser(description=bench_cls.__doc__)
    ap.add_argument("--out", default=str(script.parent / "results"))
    ap.add_argument("--blocks", type=int, default=5, help="independent processes (abstat needs >= 3)")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--block", type=int, default=-1, help="run exactly this one block (internal)")
    ap.add_argument("--all", action="store_true", help="spawn --blocks processes, then merge")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--quick", action="store_true", help="local smoke: 2 blocks, 8 reps")
    a, rest = ap.parse_known_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.quick:
        a.blocks, a.reps, a.all = 2, 8, True
    if a.merge:
        files = sorted(out.glob("block_*.json"))
        if not files:
            raise SystemExit(f"no block_*.json in {out}")
        return merge(files, out)
    if a.all:
        return _spawn_blocks(script, rest, out, a.blocks)
    if a.block < 0:
        # bare invocation: a single block, useful for a fast look
        a.block, a.blocks = 0, 1
    b = bench_cls(out, a.reps, a.block, a.blocks)
    doc = b.run_block()
    doc["name"] = bench_cls.name
    doc["what"] = (bench_cls.__doc__ or "").strip().splitlines()[0]
    doc["weights"] = bench_cls.weights
    f = out / f"block_{a.block:02d}.json"
    f.write_text(json.dumps(doc, indent=1))
    print(f"[{bench_cls.name}] block {a.block} -> {f}  abs_us={doc['abs_us']}", flush=True)
    return 0
