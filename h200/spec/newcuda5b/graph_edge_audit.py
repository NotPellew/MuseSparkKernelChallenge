#!/usr/bin/env python3
"""NEWCUDA_5b job 1: audit the CUDA-graph EDGES the judge's capture produces for the submitted decode candidate.

The claim (dev/research/NEWCUDA_5_runtime_features_gemini_2026-10-28.md, candidate 2, CLAIMED):
  "under standard graph capture the graph executor still enforces (default) edge barriers between non-annotated
   nodes; explicit programmatic edges (cudaGraphDependencyTypeProgrammatic) are only obtained through
   cudaStreamUpdateCaptureDependencies."
Expected gain if true: +0.5% .. +1.2% on the decode chain.

What this measures:
  1. capture problems/decode_layer/rebase/cand_vj_np2b.py's kernel_fn the way the harness does
     (warm on a side stream, then torch.cuda.graph()); CUDAGraph(keep_graph=True) so the cudaGraph_t survives
     capture for inspection;
  2. cudaGraphDebugDotPrint(verbose) -> <out>/<shape>.dot (the graph exactly as the judge would replay it);
  3. per consecutive kernel pair: is there an edge, and is it a FULL dependency (from_port 0, type 0) or a
     PROGRAMMATIC one (type 1), read from cudaGraphGetEdges (authoritative) with the .dot as the human record;
  4. --selftest: a 2-kernel PDL probe that proves the detector works and settles the claim's mechanism
     independently of our candidate (does PDL-at-launch already give a programmatic edge? does
     cudaStreamUpdateCaptureDependencies alone give one?).

Nothing here touches the candidate, the harness or the timed path: it only inspects a captured graph.

usage (repo root, H200 dev box, exclusive lane):
  python3 h200/spec/newcuda5b/graph_edge_audit.py [--out h200/results/spec/newcuda5b/edges] [--no-selftest]
          [--shapes "batch 1, ...;batch 32, ..."] [--cand path.py] [--no-check]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEC = os.path.join(ROOT, "problems", "decode_layer")
sys.path.insert(0, DEC)

# The three loads the task asks for (NEWCUDA_5b item 1): one batch-1 decode step, the batch-32 decode step and the
# batch-32 verify step, each on both scored layers (the load's two shapes).
SHAPES = [
    ("decode 1 sliding", "batch 1, ctx 80000, layer sliding, page 1, dist soft"),
    ("decode 1 full", "batch 1, ctx 80000, layer full, page 1, dist soft"),
    ("decode 32 sliding", "batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft"),
    ("decode 32 full", "batch 32, ctx 80000, layer full, page 1, spread agentic, dist soft"),
    ("verify 32 sliding", "batch 32, ctx 80000, layer sliding, page 1, q_len 8, spread agentic, dist soft"),
    ("verify 32 full", "batch 32, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft"),
]

FULL, PROGRAMMATIC, LAUNCH_COMPLETION = 0, 1, 2


# ----------------------------------------------------------------------------------------------- runtime binding
class EdgeData(ctypes.Structure):
    """driver_types.h cudaGraphEdgeData: from_port, to_port, type, reserved[5]."""

    _fields_ = [("from_port", ctypes.c_ubyte), ("to_port", ctypes.c_ubyte),
                ("type", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte * 5)]


def _cudart():
    """dlopen the exact libcudart this process already uses, so handles from torch are valid here."""
    import torch  # noqa: F401  (loads libcudart into this process)

    path = None
    with open("/proc/self/maps") as f:
        for ln in f:
            m = re.search(r"(/\S*libcudart\.so[^\s]*)", ln)
            if m:
                path = m.group(1)
                break
    if path is None:
        raise RuntimeError("no libcudart in /proc/self/maps")
    lib = ctypes.CDLL(path)
    lib.cudaGraphGetNodes.restype = ctypes.c_int
    lib.cudaGraphGetEdges.restype = ctypes.c_int
    lib.cudaGraphNodeGetType.restype = ctypes.c_int
    lib.cudaGraphDebugDotPrint.restype = ctypes.c_int
    lib.cudaStreamGetCaptureInfo.restype = ctypes.c_int
    lib.cudaStreamUpdateCaptureDependencies.restype = ctypes.c_int
    return lib, path


def graph_edges(rt, handle):
    """[(from_idx, to_idx, from_port, to_port, type)] + the node handles, in cudaGraphGetNodes order."""
    gh = ctypes.c_void_p(handle)
    n = ctypes.c_size_t(0)
    rc = rt.cudaGraphGetNodes(gh, None, ctypes.byref(n))
    if rc != 0:
        raise RuntimeError(f"cudaGraphGetNodes rc={rc}")
    nodes = (ctypes.c_void_p * max(n.value, 1))()
    rt.cudaGraphGetNodes(gh, nodes, ctypes.byref(n))
    ne = ctypes.c_size_t(0)
    rc = rt.cudaGraphGetEdges(gh, None, None, None, ctypes.byref(ne))
    if rc != 0:
        raise RuntimeError(f"cudaGraphGetEdges(count) rc={rc}")
    frm = (ctypes.c_void_p * max(ne.value, 1))()
    to = (ctypes.c_void_p * max(ne.value, 1))()
    ed = (EdgeData * max(ne.value, 1))()
    rc = rt.cudaGraphGetEdges(gh, frm, to, ed, ctypes.byref(ne))
    if rc != 0:
        raise RuntimeError(f"cudaGraphGetEdges rc={rc}")
    idx = {int(nodes[i]): i for i in range(n.value)}
    out = []
    for i in range(ne.value):
        out.append((idx.get(int(frm[i]), -1), idx.get(int(to[i]), -1),
                    ed[i].from_port, ed[i].to_port, ed[i].type))
    return [int(x) for x in nodes[:n.value]], out


# ----------------------------------------------------------------------------------------------- dot dump parse
NODE_RE = re.compile(r'"(?P<key>[^"]+)"\[style="bold" shape="record" label="\{KERNEL\n'
                     r'\| \{ID \| (?P<id>\d+) \(topoId: (?P<topo>\d+)\) \| (?P<name>[^}]*)\}'
                     r'.*?\{cluster scheduling policy preference \| (?P<csp>\d+)\}', re.S)
EDGE_RE = re.compile(r'"(?P<a>[^"]+)" -> "(?P<b>[^"]+)"\s*\[headlabel=(?P<lbl>\d+)\]')


def parse_dot(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    nodes = {}
    for m in NODE_RE.finditer(txt):
        nodes[m.group("key")] = {"id": int(m.group("id")), "topo_id": int(m.group("topo")),
                                 "name": m.group("name").strip(),
                                 "cluster_sched_policy": int(m.group("csp"))}
    edges = [{"from": m.group("a"), "to": m.group("b"), "headlabel": int(m.group("lbl"))}
             for m in EDGE_RE.finditer(txt)]
    return nodes, edges


_CFILT = shutil.which("c++filt")


def short_name(name, limit=80):
    n = re.split(r"<<<|\\<\\<\\<", name)[0]
    if n.startswith("_Z") and _CFILT:
        try:
            n = subprocess.run([_CFILT, "-n", n], capture_output=True, text=True, timeout=10).stdout.strip() or n
        except Exception:  # noqa: BLE001
            pass
    n = re.sub(r"\(.*\)$", "", n)          # drop the parameter list: keep the template args
    n = re.sub(r"^\(anonymous namespace\)::", "", n)
    return n if len(n) <= limit else n[:limit - 3] + "..."


def edge_kind(t):
    return {FULL: "FULL", PROGRAMMATIC: "PROGRAMMATIC", LAUNCH_COMPLETION: "LAUNCH_COMPLETION"}.get(t, f"type{t}")


# ----------------------------------------------------------------------------------------------- capture + audit
def capture_graph(mod, state, data):
    """Exactly the harness's capture (replica_core.capture / local_check.graph_check), but keeping the cudaGraph_t."""
    import torch

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    return g, out


def dump_dot(rt, g, dot):
    """cudaGraphDebugDotPrint, verbose. torch's wrapper needs the cuda.bindings package; fall back to ctypes."""
    try:
        g.debug_dump(dot)
        return "CUDAGraph.debug_dump"
    except Exception as e:  # noqa: BLE001
        print(f"    (debug_dump unavailable: {type(e).__name__}: {str(e)[:120]} -> ctypes)", flush=True)
        rc = rt.cudaGraphDebugDotPrint(ctypes.c_void_p(g.raw_cuda_graph()), dot.encode("utf-8"), 0x1)
        if rc != 0:
            raise RuntimeError(f"cudaGraphDebugDotPrint rc={rc}")
        return "ctypes cudaGraphDebugDotPrint"


def audit_one(rt, mod, state, weights, data, label, outdir, do_check):
    import torch

    g, out = capture_graph(mod, state, data)
    dot = os.path.join(outdir, label.replace(" ", "_") + ".dot")
    dot_via = dump_dot(rt, g, dot)
    nodes_dot, edges_dot = parse_dot(dot)
    handles, edges = graph_edges(rt, g.raw_cuda_graph())

    # node identity: cudaGraphGetNodes order == the order the .dot numbers them (node_0, node_1, ...)
    by_id = {}
    for k, v in nodes_dot.items():
        m = re.search(r"_node_(\d+)$", k)
        if m:
            by_id[int(m.group(1))] = v
    names = [short_name(by_id[i]["name"]) if i in by_id else f"node{i}" for i in range(len(handles))]
    launch_order = sorted(range(len(handles)), key=lambda i: by_id.get(i, {}).get("id", i))

    pair = []
    for a, b in zip(launch_order, launch_order[1:]):
        hit = [e for e in edges if e[0] == a and e[1] == b]
        if not hit:
            pair.append({"from": a, "to": b, "kind": "NO-EDGE"})
        else:
            f = hit[0]
            pair.append({"from": a, "to": b, "kind": edge_kind(f[4]), "from_port": f[2], "to_port": f[3]})
    n_prog = sum(p["kind"] == "PROGRAMMATIC" for p in pair)
    n_full = sum(p["kind"] == "FULL" for p in pair)

    ok, msg = None, ""
    if do_check:
        try:
            import reference
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
        except Exception as e:  # noqa: BLE001
            ok, msg = None, f"{type(e).__name__}: {str(e)[:200]}"

    rec = {"label": label, "dot": dot, "dot_via": dot_via, "n_kernels": len(handles), "n_edges": len(edges),
           "n_dot_nodes": len(nodes_dot), "node_order_matches_dot": len(nodes_dot) == len(handles),
           "n_programmatic": n_prog, "n_full": n_full,
           "n_dot_edges": len(edges_dot), "dot_matches_rt": len(edges_dot) == len(edges),
           "cluster_sched_policy": sorted({v["cluster_sched_policy"] for v in nodes_dot.values()}),
           "pairs": pair, "names": names, "check_ok": ok, "check_msg": str(msg)[:200],
           "edges_all": [{"from": a, "to": b, "kind": edge_kind(t), "from_port": fp, "to_port": tp}
                         for (a, b, fp, tp, t) in edges]}
    del g
    torch.cuda.empty_cache()
    return rec


def print_rec(rec):
    print(f"\n=== {rec['label']}: {rec['n_kernels']} kernel nodes, {rec['n_edges']} edges "
          f"({rec['n_full']} full / {rec['n_programmatic']} programmatic), dot edges {rec['n_dot_edges']}"
          f"{' (dot==runtime)' if rec['dot_matches_rt'] else ' (DOT/RUNTIME MISMATCH)'}"
          f", cluster sched policy in dot {rec['cluster_sched_policy']}, via {rec.get('dot_via', '?')}", flush=True)
    if not rec["node_order_matches_dot"]:
        print(f"    WARNING: the .dot lists {rec['n_dot_nodes']} nodes, cudaGraphGetNodes returned "
              f"{rec['n_kernels']}: kernel names may not line up with the edge indices", flush=True)
    if rec["check_ok"] is not None:
        print(f"    replay+check {'PASS' if rec['check_ok'] else 'FAIL'} {rec['check_msg'][:120]}", flush=True)
    for i, p in enumerate(rec["pairs"]):
        a, b = rec["names"][p["from"]], rec["names"][p["to"]]
        print(f"    {p['from']:2d}->{p['to']:2d} {p['kind']:<13s} {a[:52]:<52s} -> {b[:52]}", flush=True)


# ----------------------------------------------------------------------------------------------- claim selftest
PDL_CPP = r"""
#include <cstdint>
void launch_prod(int64_t x, int64_t n, int64_t pdl, int64_t stream);
void launch_cons(int64_t x, int64_t n, int64_t pdl, int64_t stream);
"""

PDL_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>
// producer: signals the programmatic port as soon as its blocks have launched
__global__ void prod(float* x) { if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion(); x[blockIdx.x] += 1.f; }
// consumer: waits for the producer's signal instead of for its completion
__global__ void cons(float* x) { cudaGridDependencySynchronize(); x[blockIdx.x] += 2.f; }
void launch_prod(int64_t xp, int64_t n, int64_t pdl, int64_t stream) {
  cudaLaunchConfig_t c = {}; c.gridDim = dim3((unsigned)n); c.blockDim = dim3(64); c.stream = (cudaStream_t)stream;
  cudaLaunchAttribute a = {};
  if (pdl) { a.id = cudaLaunchAttributeProgrammaticStreamSerialization; a.val.programmaticStreamSerializationAllowed = 1;
             c.attrs = &a; c.numAttrs = 1; }
  cudaLaunchKernelEx(&c, prod, (float*)xp);
}
void launch_cons(int64_t xp, int64_t n, int64_t pdl, int64_t stream) {
  cudaLaunchConfig_t c = {}; c.gridDim = dim3((unsigned)n); c.blockDim = dim3(64); c.stream = (cudaStream_t)stream;
  cudaLaunchAttribute a = {};
  if (pdl) { a.id = cudaLaunchAttributeProgrammaticStreamSerialization; a.val.programmaticStreamSerializationAllowed = 1;
             c.attrs = &a; c.numAttrs = 1; }
  cudaLaunchKernelEx(&c, cons, (float*)xp);
}
"""


def selftest(rt, outdir):
    """Does capture itself create programmatic edges, and does cudaStreamUpdateCaptureDependencies need PDL?

    Four captures of the same prod -> cons chain: {pdl off,on} x {no capture-update, programmatic capture-update}.
    """
    import torch
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    m = load_inline(name=f"np5b_pdlprobe_{arch}", cpp_sources=PDL_CPP, cuda_sources=PDL_SRC,
                    functions=["launch_prod", "launch_cons"],
                    extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    rows = []
    for pdl in (0, 1):
        for upd in (0, 1):
            x = torch.zeros(8, device="cuda")
            xp = x.data_ptr()
            st = torch.cuda.current_stream().cuda_stream
            for _ in range(2):
                m.launch_prod(xp, 8, pdl, st)
                m.launch_cons(xp, 8, pdl, st)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(g):
                m.launch_prod(xp, 8, pdl, torch.cuda.current_stream().cuda_stream)
                if upd:  # ask for a programmatic edge on the stream's current dependency, as NEWCUDA_5 proposes
                    s = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
                    status, gid, graph = ctypes.c_int(0), ctypes.c_ulonglong(0), ctypes.c_void_p()
                    deps, ed = ctypes.POINTER(ctypes.c_void_p)(), ctypes.POINTER(EdgeData)()
                    nd = ctypes.c_size_t(0)
                    rt.cudaStreamGetCaptureInfo(s, ctypes.byref(status), ctypes.byref(gid), ctypes.byref(graph),
                                                ctypes.byref(deps), ctypes.byref(ed), ctypes.byref(nd))
                    new = EdgeData(1, 0, 1, (ctypes.c_ubyte * 5)(0, 0, 0, 0, 0))
                    rc = rt.cudaStreamUpdateCaptureDependencies(s, deps, ctypes.byref(new), 1, 0)
                    print(f"    selftest pdl={pdl} update rc={rc} on {nd.value} dep(s)", flush=True)
                m.launch_cons(xp, 8, pdl, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            _, edges = graph_edges(rt, g.raw_cuda_graph())
            kinds = [edge_kind(e[4]) for e in edges]
            rows.append({"pdl_at_launch": pdl, "capture_update": upd, "edges": kinds})
            print(f"    selftest pdl={pdl} capture_update={upd} -> {kinds}", flush=True)
            del g
    verdict = {
        "edges_without_pdl": [r["edges"] for r in rows if not r["pdl_at_launch"] and not r["capture_update"]],
        "edges_capture_update_only": [r["edges"] for r in rows if not r["pdl_at_launch"] and r["capture_update"]],
        "edges_pdl_only": [r["edges"] for r in rows if r["pdl_at_launch"] and not r["capture_update"]],
        "edges_pdl_and_capture_update": [r["edges"] for r in rows if r["pdl_at_launch"] and r["capture_update"]],
    }
    print("\nSELFTEST reading: " + json.dumps(verdict), flush=True)
    return {"rows": rows, "verdict": verdict}


CSP_CPP = r"""
#include <cstdint>
void launch_cluster(int64_t x, int64_t mode, int64_t stream);
"""

CSP_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>
__global__ void clk(float* x) { x[blockIdx.x] += 1.f; }
// mode 0: no cluster-scheduling attribute at all; 1: Spread; 2: LoadBalancing
void launch_cluster(int64_t xp, int64_t mode, int64_t stream) {
  cudaLaunchConfig_t c = {}; c.gridDim = dim3(8); c.blockDim = dim3(64); c.stream = (cudaStream_t)stream;
  cudaLaunchAttribute a[2] = {};
  a[0].id = cudaLaunchAttributeClusterDimension; a[0].val.clusterDim.x = 2; a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  c.numAttrs = 1;
  if (mode) {
    a[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    a[1].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)mode;
    c.numAttrs = 2;
  }
  c.attrs = a;
  cudaLaunchKernelEx(&c, clk, (float*)xp);
}
"""


def csp_selftest(rt, outdir):
    """What does the graph record for clusterSchedulingPolicyPreference: with no attribute, Spread, LoadBalancing?

    If "no attribute" already records 1 (= Spread), NEWCUDA_5 candidate 3's patch cannot change scheduling and the
    claimed +0.2..0.6% has no mechanism.
    """
    import torch
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    m = load_inline(name=f"np5b_csp_{arch}", cpp_sources=CSP_CPP, cuda_sources=CSP_SRC,
                    functions=["launch_cluster"],
                    extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    out = {}
    for mode, name in ((0, "no_attribute"), (1, "spread"), (2, "load_balancing")):
        x = torch.zeros(8, device="cuda")
        st = torch.cuda.current_stream().cuda_stream
        for _ in range(2):
            m.launch_cluster(x.data_ptr(), mode, st)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g):
            m.launch_cluster(x.data_ptr(), mode, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        dot = os.path.join(outdir, f"csp_{name}.dot")
        g.debug_dump(dot)
        nodes, _ = parse_dot(dot)
        vals = sorted({v["cluster_sched_policy"] for v in nodes.values()})
        cdim = [re.search(r"cluster dim \| \(([^)]*)\)", open(dot).read())]
        out[name] = {"dot": dot, "cluster_sched_policy": vals,
                     "cluster_dim": cdim[0].group(1) if cdim[0] else "?"}
        print(f"    csp {name:14s} -> cluster scheduling policy preference {vals}", flush=True)
        del g
    print("    csp reading: 1 = Spread, 2 = LoadBalancing, 0 = Default (driver's own choice)", flush=True)
    return out


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "h200/results/spec/newcuda5b/edges"))
    ap.add_argument("--cand", default=os.path.join(ROOT, "problems/decode_layer/rebase/cand_vj_np2b.py"))
    ap.add_argument("--shapes", default="")
    ap.add_argument("--no-selftest", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--budget-s", type=float, default=0.0, help="stop starting new shapes after this many seconds")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch
    import local_check as lc
    import reference

    rt, rt_path = _cudart()
    print(f"torch {torch.__version__} cuda {torch.version.cuda} | dev {torch.cuda.get_device_name(0)} "
          f"sm{torch.cuda.get_device_capability()} | cudart {rt_path}", flush=True)
    t0 = time.time()
    shapes = SHAPES
    if a.shapes:
        shapes = [(f"custom{i}", s.strip()) for i, s in enumerate(a.shapes.split(";")) if s.strip()]

    mod = lc.load_module(a.cand)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s", flush=True)

    report = {"candidate": a.cand, "torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(0), "doc": "dev/research/NEWCUDA_5_runtime_features_gemini_2026-10-28.md",
              "claim": "capture yields only full-dependency edges; programmatic edges need "
                       "cudaStreamUpdateCaptureDependencies (CLAIMED, +0.5..1.2%)",
              "shapes": {}}
    for i, (label, text) in enumerate(shapes):
        if a.budget_s and time.time() - t0 > a.budget_s:
            print(f"budget reached, stopping before {label}", flush=True)
            break
        case = lc.parse_case(text, 4242 + i)
        data = lc.make_data(case, weights)
        try:
            rec = audit_one(rt, mod, state, weights, data, label, a.out, not a.no_check)
        except Exception as e:  # noqa: BLE001
            print(f"=== {label}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            report["shapes"][label] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            torch.cuda.empty_cache()
            continue
        rec["text"] = text
        report["shapes"][label] = rec
        print_rec(rec)
        del data
        torch.cuda.empty_cache()

    if not a.no_selftest:
        print("\n=== SELFTEST: does capture itself make programmatic edges? (2-kernel PDL probe)", flush=True)
        try:
            report["selftest"] = selftest(rt, a.out)
        except Exception as e:  # noqa: BLE001
            report["selftest"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"selftest FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        print("\n=== SELFTEST: what does the graph record for the cluster scheduling policy? (cluster-2 kernel)", flush=True)
        try:
            report["csp_selftest"] = csp_selftest(rt, a.out)
        except Exception as e:  # noqa: BLE001
            report["csp_selftest"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"csp selftest FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)

    tot_p = sum(s.get("n_programmatic", 0) for s in report["shapes"].values())
    tot_f = sum(s.get("n_full", 0) for s in report["shapes"].values())
    report["summary"] = {"programmatic_pairs": tot_p, "full_pairs": tot_f}
    print(f"\nTOTALS over {len(report['shapes'])} shapes: {tot_p} programmatic pair(s), {tot_f} full pair(s)", flush=True)
    path = os.path.join(a.out, "edges.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {path}", flush=True)
    print(f"AUDIT DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
