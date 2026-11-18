"""Real recursive device plan and pass finalize; real SM120 build of B's gather, WGS stand-in for the integrated forward."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import A, PKG, REPO
from standin import wgs_grouped_forward

sys.path.insert(0, str(REPO / "serving/m0e_v2g_20261116/tests"))
import regroup_cpu as prev
from standin_wgs import StandInExt


def cpu_map(ids, lo, max_rows=24576):
    """A's independent CPU recursion: only actual padded route counts cause a split."""
    ids = ids.cpu()
    m, k = ids.shape
    leaves = 1
    while k * ((m + leaves - 1) // leaves) + 32 * 63 > max_rows:
        leaves *= 2
    capacity = min(max_rows // 64, (ids.numel() + 32 * 63 + 63) // 64)
    owners = torch.full((leaves, capacity + 1), 32, dtype=torch.int32)
    owners[:, -1] = 0
    tokens = torch.zeros((leaves, capacity * 64), dtype=torch.int32)
    pos = torch.full_like(ids, -1, dtype=torch.int32)
    bounds = torch.zeros((leaves, 2), dtype=torch.int32)
    def walk(begin, end, leaf, span):
        local = ids[begin:end].long() - lo
        counts = torch.bincount(local[(local >= 0) & (local < 32)], minlength=32)
        padded = ((counts + 63) // 64) * 64
        if int(padded.sum()) > max_rows:
            assert span > 1, "leaf upper bound too small"
            mid = (begin + end) // 2
            walk(begin, mid, leaf, span // 2)
            walk(mid, end, leaf + span // 2, span // 2)
            return
        bounds[leaf] = torch.tensor([begin, end])
        cursor = 0
        for e, count in enumerate(counts.tolist()):
            if not count:
                continue
            indices = (local == e).nonzero()
            r, slots = begin + indices[:, 0], indices[:, 1]
            pos[r, slots] = torch.arange(cursor, cursor + count, dtype=torch.int32)
            following = cursor + int(padded[e])
            tokens[leaf, cursor:following] = begin
            tokens[leaf, cursor:cursor+count] = r.int()
            owners[leaf, cursor//64 : following//64] = e
            cursor = following
        owners[leaf, -1] = cursor // 64
    walk(0, m, 0, leaves)
    return owners, tokens, pos, bounds


def grab_gather(tree):
    # Build the unmodified production kernel body with a launch-only shim.
    # No additional context, allocation or synchronization in the shim.
    csrc = tree / PKG / "csrc/wgs_grouped.cu"
    text = csrc.read_text()
    a = text.index("__global__ void grouped_gather(")
    body = text[a:text.index("\n}\n", a) + 3]
    assert body.count("__global__ void grouped_gather") == 1
    scratch = Path(os.environ["DEV_JOB_SCRATCH"])
    src, so = scratch / "test_b_gather.cu", scratch / "test_b_gather.so"
    src.write_text('#include <cuda_runtime.h>\n#include <cstdint>\n' + body + """
extern "C" int run_gather(const int* rows, const int* live, const uint32_t* x, uint4* out, cudaStream_t stream) {
    grouped_gather<<<256, 256, 0, stream>>>(rows, live, x, out);
    return static_cast<int>(cudaGetLastError());
}
""")
    assert int(next(t for t in Path("/proc/meminfo").read_text().splitlines()
                    if t.startswith("MemAvailable:")).split()[1]) >= 10 * 1024**2
    assert os.environ.get("MAX_JOBS") == "1"
    subprocess.run(["/usr/local/cuda/bin/nvcc", "-O3", "-arch=sm_120", "--shared",
                    "-Xcompiler=-fPIC", "-o", str(so), str(src)], check=True)
    library = ctypes.CDLL(str(so))
    gather = library.run_gather
    gather.argtypes = [ctypes.c_void_p] * 5
    gather.restype = ctypes.c_int
    return gather


def gather_case(gather, views, rows, packing):
    owners, tokens = views
    used = int(owners[-1])
    # Arbitrary 16-bit payloads (including sign and NaN bit patterns).
    x = torch.randint(-32768, 32768, (rows, 4096), device="cuda", dtype=torch.int16)
    # Include a canary after the final live tile. The empty rank must leave
    # the entire destination untouched. Keep allocation proportional to work.
    out = torch.full((used + 1, 64, 4096), -17171, dtype=torch.int16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    rc = gather(tokens.data_ptr(), owners[-1:].data_ptr(), x.data_ptr(), out.data_ptr(), stream)
    assert rc == 0, rc
    if used:
        ks = packing._kperm_src().cuda()
        for j in range(0, used, 8):
            k = min(used, j + 8)
            gathered = x[tokens[j * 64 : k * 64].long()].view(-1, 8, 8, 16, 256)
            # The bank permutation is the independent authority for K order.
            tiled = gathered.index_select(-1, ks).view(-1, 8, 8, 16, 32, 8)
            expected = tiled.permute(0, 3, 1, 4, 2, 5).contiguous().view(-1, 64, 4096)
            assert torch.equal(expected, out[j:k]), (rows, used, j)
    assert bool((out[-1] == -17171).all())
    return used * 64 * 4096


def run(tree, out):
    r, _ = prev.load_runner(tree)
    from sglang.srt.layers.moe.muse_spark_wgs import packing, route_plan

    gather = grab_gather(tree)
    results = {"device": torch.cuda.get_device_name(), "maps": [], "forwards": []}
    torch.manual_seed(872)
    for m in (1, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1536, 2819, 2820, 2821, 3071, 3072, 3073, 4095, 4096, 4097, 8191, 8192, 8193, 16383, 16384, 16385, 24577):
        for ki, kind in enumerate(("empty", "one", "hot", "alllocal", "uniform", "skewed")):
            lo = 32 * ((m + ki) % 8)
            ids = prev.routing(kind, m, lo, 413 + m).cuda()
            ids[::11, :2] = -1
            want = cpu_map(ids, lo)
            got = route_plan.compatible_rows(ids, lo, 32, 64, 24576)
            assert len(got) == 4 and all(a.dtype == b.dtype and torch.equal(a, b.cpu())
                                         for a, b in zip(want, got)), (m, kind, lo)
            checked = 0
            if (m, kind) in [(1, "empty"), (63, "hot"), (65, "alllocal"), (257, "uniform"),
                              (4095, "one"), (4096, "alllocal")]:
                checked = sum(gather_case(gather, (got[0][j], got[1][j]), m, packing) for j in range(len(got[0])))
            results["maps"].append(dict(tokens=m, kind=kind, rank=lo // 32, tiles=want[0][:, -1].tolist(), bounds=want[3].tolist(),
                                       gather_words_checked=checked))
    # Device-only count plus scatter can be captured and replayed after all
    # experts disappear and after each rank-local route changes.
    ids = prev.routing("uniform", 8193, 64, 712).cuda()
    route_plan.compatible_rows(ids, 64, 32, 64, 24576)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        maps = route_plan.compatible_rows(ids, 64, 32, 64, 24576)
    for kind in ("empty", "alllocal", "one", "skewed", "uniform"):
        fresh = prev.routing(kind, 8193, 64, 313).cuda()
        ids.copy_(fresh)
        graph.replay()
        assert all(torch.equal(a.cpu(), b) for a, b in zip(maps, cpu_map(fresh, 64)))
    results["map_graph_replays"] = 5
    del maps, graph, got, want, fresh
    # B vs A, with independently materialized legacy runner under this tree's
    # unchanged legacy planner functions. Stronger check against raw ids/FP64
    # prevents agreement between two faulty implementations.
    legacy_path = Path(os.environ["DEV_JOB_SCRATCH"]) / "b_test_ancestor_runner.py"
    from pins import added_source, patch_parts
    legacy_path.write_bytes(added_source(patch_parts(A / "patch.diff")[PKG + "/runner.py"]))
    spec = importlib.util.spec_from_file_location("legacy_runner", legacy_path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    spec = importlib.util.spec_from_file_location("ancestor_forward", A / "tests/forward_gpu.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    class Grouped(StandInExt):
        pass
    Grouped.wgs_grouped_forward = wgs_grouped_forward
    for m, kind, dtype in [(33,"empty","i32"),(65,"hot","i32"),(1536,"uniform","strided"),
                           (4096,"alllocal","i32"),(4097,"one","i32"),(8193,"skewed","i32"),(8193,"alllocal","i32"),
                           (8193,"asymmetric","i32"),(257,"uniform","i64")]:
        lo, dev = 96, torch.device("cuda", 0)
        if kind == "asymmetric":
            # One half splits again and its sibling contains no rank-local route.
            ids = torch.cat((prev.routing("alllocal", m//2, lo, 9309),
                             prev.routing("empty", m-m//2, lo, 9310))).cuda()
        else:
            ids = prev.routing(kind, m, lo, 9309).cuda()
        if dtype == "strided":
            ids = ids.T.contiguous().T
        if dtype == "i64":
            ids = ids.long()
        x = torch.randn(m, 4096, dtype=torch.bfloat16, device=dev)
        scores = torch.rand(m, 8, device=dev)
        outputs = []
        peak = None
        for mod in (parent, r):
            ext = Grouped(prev.SW.csrc_constants(tree), lo=lo)
            norm = object()
            obj = mod.FastMoe(weights=[torch.zeros(1, device=dev)] * 5, local_start=lo,
                              defines=(), ext=ext, post_expert_norm=norm, device=dev)
            result = torch.full_like(x, float("nan"))
            mod.shared_state(dev)
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            obj.forward_regrouped(hidden_states=x, topk_ids=ids.contiguous() if mod is parent else ids,
                                  topk_weights=scores, post_expert_norm=norm, out=result)
            peak = torch.cuda.max_memory_allocated() - before
            outputs.append(result)
        baseline, actual = outputs
        group_launches = [ev for ev in ext.launches if ev.get("grouped")]
        expected = cpu_map(ids, lo)
        if dtype != "i64":
            assert [ev["tiles"] for ev in group_launches] == expected[0][:, -1].tolist(), (kind, m)
        else:
            assert not group_launches
        assert torch.equal(baseline, actual) and peak < 2_000_000_000, (m, kind, peak)
        max_err = 0.0
        for rr, target in ref.reference(x, ids, scores, lo):
            a = torch.linalg.vector_norm(actual[rr].double() - target, dim=1)
            b = torch.linalg.vector_norm(baseline[rr].double() - target, dim=1)
            assert torch.isfinite(a).all() and (a <= 1.25 * b).all()
            max_err = max(max_err, (a / torch.linalg.vector_norm(target,dim=1).clamp_min(1e-20)).max().item())
        results["forwards"].append(dict(tokens=m, kind=kind, dtype=dtype, grouped_launches=len(group_launches), bounds=expected[3].tolist(),
                                         incremental_peak_bytes=peak, max_rel_l2_fp64=max_err))
    out.write_text(json.dumps(results, indent=2) + "\n")
    print("B_GROUPED_GPU_PASS", len(results["maps"]), "maps", len(results["forwards"]), "forwards",
          sum(v["gather_words_checked"] for v in results["maps"]), "gather words", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.tree, args.out)
