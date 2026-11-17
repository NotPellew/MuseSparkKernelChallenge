#!/usr/bin/env python3
"""Exercise the actual support predicate and pooler branch expression without CUDA.

The tensors/communicator here are metadata stand-ins. This checks routing and the
exact two-change scope, not eight-rank device execution.
"""
import argparse
import ast
import hashlib
import itertools
from pathlib import Path
from types import SimpleNamespace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, type=Path)
    ap.add_argument("--v2g-manifest", required=True, type=Path)
    args = ap.parse_args()
    tree = args.tree
    ms = "python/sglang/srt/models/muse_spark.py"
    ag = "python/sglang/kernels/ops/communication/muse_spark_all_gather.py"
    model = (tree / ms).read_text()
    gather = (tree / ag).read_text()
    old_model = "torch.cuda.get_device_capability(hidden_states.device) == (10, 3)"
    new_model = old_model.replace(" == (10, 3)", "\n                in ((9, 0), (10, 3))")
    old_ag = "torch.cuda.get_device_capability(x.device) == (10, 3)"
    new_ag = old_ag.replace("== (10, 3)", "in ((9, 0), (10, 3))")
    assert model.count(new_model) == gather.count(new_ag) == 1
    for ln in args.v2g_manifest.read_text().splitlines():
        expected, path = ln.split(maxsplit=1)
        content = (tree / path).read_bytes()
        if path == ms:
            content = content.replace(new_model.encode(), old_model.encode())
        assert hashlib.md5(content).hexdigest() == expected, path
    here = Path(__file__).resolve().parent.parent
    assert gather.replace(new_ag, old_ag) == (here / "evidence/source" / ag).read_text()
    print("L3_SCOPE: v2g-r1 plus exactly the two architecture comparisons")

    class Comm:
        disabled = False
        has_multicast = True
        world_size = 8
        max_push_size = 512 * 8192 * 2
        config = SimpleNamespace(num_push_blocks=24)

    class Tensor:
        dtype = "bf16"
        device = "cpu-metadata"

        def __init__(self, *shape):
            self.shape = shape

        def dim(self):
            return len(self.shape)

        def is_contiguous(self):
            return True

    cap = (9, 0)
    torch = SimpleNamespace(bfloat16="bf16", cuda=SimpleNamespace(get_device_capability=lambda _: cap))
    fn = next(n for n in ast.parse(gather).body if isinstance(n, ast.FunctionDef) and n.name == "gemm_ag_supported")
    # Resolve only the import to our communicator type. All executable predicate statements are retained.
    fn.body = [n for n in fn.body if not isinstance(n, ast.ImportFrom)]
    ns = {"CustomAllReduceV2": Comm, "torch": torch, "MAX_TOKENS": 512, "SMALL_PROJECTION_MAX_TOKENS": 8, "_VEC": 8}
    exec("from __future__ import annotations\n" + ast.unparse(fn), ns)
    supported = ns["gemm_ag_supported"]
    comm = Comm()
    tested = 0
    for cap, m, n, world in itertools.product(
        [(8, 0), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0)],
        [0, 1, 7, 8, 9, 16, 31, 32, 128, 256, 511, 512, 513],
        [2048, 4096, 8192, 8193], [1, 2, 4, 8, 16]
    ):
        comm.world_size = world
        x, weight = Tensor(m, 8192), Tensor(n, 8192)
        expected = (1 <= m <= 512 and world >= 2 and n % (world * 8) == 0
                    and (m <= 8 or (world in (4, 8) and n in (4096, 8192) and cap in [(9, 0), (10, 3)]))
                    and m * n * 2 <= comm.max_push_size)
        assert supported(comm, x, weight) == expected, (cap, m, n, world)
        tested += 1
    print(f"L3_GATE: {tested} metadata cases")
    cap = (9, 0)
    comm = Comm()
    x, weight = Tensor(32, 8192), Tensor(4096, 8192)
    assert supported(comm, x, weight)
    assert not supported(None, x, weight)
    assert not supported(object(), x, weight)
    for obj, attr, value in [(comm, "disabled", True), (comm, "has_multicast", False),
                             (comm, "max_push_size", 1), (comm.config, "num_push_blocks", 1),
                             (x, "dtype", "fp16"), (weight, "dtype", "fp32"),
                             (weight, "shape", (4096, 4096)),
                             (weight, "is_contiguous", lambda: False)]:
        previous = getattr(obj, attr)
        setattr(obj, attr, value)
        assert not supported(comm, x, weight), attr
        setattr(obj, attr, previous)
    assert not supported(comm, Tensor(2, 3, 8192), weight)
    print("L3_REFUSALS: every upstream resource/dtype/shape/contiguity guard retained")

    cls = next(n for n in ast.parse(model).body if isinstance(n, ast.ClassDef) and n.name == "MuseSpark1xMoE")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_experts")
    branch = next(n for n in ast.walk(fn) if isinstance(n, ast.If) and new_model.replace("\n                ", " ") in ast.unparse(n.test))
    expr = compile(ast.Expression(branch.test), "pooler_branch", "eval")
    for cap, sp, tp, m in itertools.product([(9, 0), (10, 3), (12, 0)], [False, True], [1, 2, 4, 8], [8, 9, 256, 512, 513]):
        comm.world_size = tp
        ns.update(self=SimpleNamespace(tp_size=tp, pre_expert_proj=SimpleNamespace(weight=weight)),
                  sp_active=sp, hidden_states=Tensor(m, 8192), comm=comm, gemm_ag_supported=supported)
        want = tp in (4, 8) and not sp and cap in [(9, 0), (10, 3)] and 1 <= m <= 512
        assert eval(expr, ns) == want, (cap, sp, tp, m)
    print("L3_POOLER: actual model branch expression exercised including SP and unsupported GPUs")
    # The gather+norm path stays disabled on SM90; projection output is fully gathered before its norm.
    norm = (here / "evidence/source/python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py").read_text()
    assert "torch.cuda.get_device_capability()[0] >= 10" in norm
    print("L3_GATES_CPU PASS")


if __name__ == "__main__":
    main()
