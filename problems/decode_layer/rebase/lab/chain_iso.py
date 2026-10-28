"""In-chain vs isolated duration of EVERY kernel of a candidate's decode graph (orchestrator 2026-10-28 ~17:40 UTC,
item 1 of the T128/256 in-chain penalty task).

Per shape: the candidate's kernel_fn is captured as one CUDA graph (torch CUDAGraph(keep_graph=True)). Every kernel
node is cloned into its own one-node graph with the same function, grid, block, shared memory, arguments and node
attributes (cuGraphKernelNodeGetParams + cuGraphKernelNodeCopyAttributes: cluster dims, cooperative, ...). In the nsys
range, per node k and repetition r:
    flush (256 MB read) -> full graph replay   (the in-chain timing; it also recomputes every buffer)
    flush               -> node k alone        (the isolated timing: same inputs, cold L2, no dirty lines)
The parser (--parse) pairs the k-th kernel of each full replay with the isolated one: median durations and in-chain
minus isolated per kernel. PDL is off above T = 32, so there a kernel's in-chain duration is its execution time.
usage: nsys profile ... python3 chain_iso.py <cand.py> <out_prefix> [reps=10] [shape indices, default: T >= 128]
       python3 chain_iso.py --parse <out_prefix>"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))

CPP = r"""
#include <cuda.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include <string>
#include <map>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(r_, &s_); \
  TORCH_CHECK(false, #x " failed: ", s_ ? s_ : "?"); } } while (0)
static std::vector<CUgraphExec> g_execs;
// kernel nodes of the graph in topological order -> one-node executable graphs; returns their function names
std::vector<std::string> iso_build(int64_t graph) {
  CUgraph g = reinterpret_cast<CUgraph>(graph);
  size_t n = 0;
  CK(cuGraphGetNodes(g, nullptr, &n));
  std::vector<CUgraphNode> nodes(n);
  CK(cuGraphGetNodes(g, nodes.data(), &n));
  size_t ne = 0;
#if CUDA_VERSION >= 13000
#define NP_EDGES(f, t_, n_) cuGraphGetEdges(g, f, t_, nullptr, n_)
#else
#define NP_EDGES(f, t_, n_) cuGraphGetEdges(g, f, t_, n_)
#endif
  CK(NP_EDGES(nullptr, nullptr, &ne));
  std::vector<CUgraphNode> from(ne), to(ne);
  if (ne) CK(NP_EDGES(from.data(), to.data(), &ne));
  std::map<CUgraphNode, int> idx, indeg;
  for (size_t i = 0; i < n; ++i) { idx[nodes[i]] = (int)i; indeg[nodes[i]] = 0; }
  for (size_t e = 0; e < ne; ++e) indeg[to[e]]++;
  std::vector<CUgraphNode> order, q;
  for (auto nd : nodes) if (indeg[nd] == 0) q.push_back(nd);
  while (!q.empty()) {   // Kahn, ties broken by creation order (stable for a single-stream capture)
    size_t best = 0;
    for (size_t i = 1; i < q.size(); ++i) if (idx[q[i]] < idx[q[best]]) best = i;
    CUgraphNode nd = q[best]; q.erase(q.begin() + best); order.push_back(nd);
    for (size_t e = 0; e < ne; ++e) if (from[e] == nd && --indeg[to[e]] == 0) q.push_back(to[e]);
  }
  std::vector<std::string> names;
  for (auto ex : g_execs) cuGraphExecDestroy(ex);
  g_execs.clear();
  for (auto nd : order) {
    CUgraphNodeType t;
    CK(cuGraphNodeGetType(nd, &t));
    if (t != CU_GRAPH_NODE_TYPE_KERNEL) continue;
    CUDA_KERNEL_NODE_PARAMS p;
    CK(cuGraphKernelNodeGetParams(nd, &p));
    const char* nm = nullptr;
    if (p.func) cuFuncGetName(&nm, p.func);
    else if (p.kern) cuKernelGetName(&nm, p.kern);
    CUgraph gi; CUgraphNode ni; CUgraphExec ex;
    CK(cuGraphCreate(&gi, 0));
    CK(cuGraphAddKernelNode(&ni, gi, nullptr, 0, &p));
    CK(cuGraphKernelNodeCopyAttributes(ni, nd));
    CK(cuGraphInstantiate(&ex, gi, 0));
    g_execs.push_back(ex);
    names.push_back(nm ? std::string(nm) : std::string("?"));
  }
  return names;
}
void iso_launch(int64_t k) {
  CK(cuGraphLaunch(g_execs.at((size_t)k), at::cuda::getCurrentCUDAStream()));
}
"""


def load_ext():
    from torch.utils.cpp_extension import load_inline
    return load_inline("np_chain_iso", cpp_sources=CPP, functions=["iso_build", "iso_launch"], with_cuda=True,
                       extra_ldflags=["-lcuda"], extra_cflags=["-O2"], verbose=False)


def run(cand, prefix, reps, idxs):
    import torch
    from torch.utils.cpp_extension import load_inline
    sys.path.insert(0, LAYER)
    import local_check as lc  # noqa: E402
    import reference  # noqa: E402
    ext = load_ext()
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    mod = lc.load_module(cand)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    shapes = []
    for i, text in enumerate(lc.SCORED):
        case = lc.parse_case(text, 4242 + i)
        d = lc.make_data(case, weights)
        T = d["config"]["tokens"]
        if (idxs and i not in idxs) or (not idxs and T < 128):
            continue
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(d, state)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g):
            out = mod.kernel_fn(d, state)
        g.instantiate()
        g.replay()
        torch.cuda.synchronize()
        names = list(ext.iso_build(g.raw_cuda_graph()))
        shapes.append({"i": i, "text": text, "T": T, "g": g, "d": d, "out": out, "names": names})
        print(f"shape {i}: T={T} {len(names)} kernel nodes", flush=True)
    meta = [{"i": s["i"], "text": s["text"], "T": s["T"], "names": s["names"]} for s in shapes]
    json.dump({"cand": cand, "reps": reps, "shapes": meta}, open(prefix + ".chain.json", "w"), indent=1)
    torch.cuda.cudart().cudaProfilerStart()
    for s in shapes:
        ext.iso_build(s["g"].raw_cuda_graph())   # this shape's one-node graphs
        for k in range(len(s["names"])):
            for _ in range(reps):
                torch.sum(flush, dim=0, out=sink)
                s["g"].replay()
                torch.sum(flush, dim=0, out=sink)
                ext.iso_launch(k)
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print("CHAIN ISO DONE", flush=True)


def parse(prefix):
    import csv
    meta = json.load(open(prefix + ".chain.json"))
    rows = list(csv.DictReader(open(prefix + "_cuda_gpu_trace.csv")))
    segs, cur = [], None
    for r in rows:
        n = r["Name"]
        if "[CUDA" in n:   # memsets / memcpys: not kernel nodes
            continue
        if "reduce_kernel" in n:
            if cur is not None:
                segs.append(cur)
            cur = []
            continue
        if cur is not None:
            cur.append((n, float(r["Duration (ns)"]) / 1000.0, float(r["Start (ns)"]) / 1000.0))
    if cur:
        segs.append(cur)
    reps = meta["reps"]
    pos = 0
    out = []
    for s in meta["shapes"]:
        nk = len(s["names"])
        print(f"\n### {s['text']} (T={s['T']}): {nk} kernels, {reps} reps")
        print("| # | kernel | in-chain µs | isolated µs | chain − iso µs |")
        print("|---|---|---|---|---|")
        tot_c = tot_i = 0.0
        for k in range(nk):
            chain, iso = [], []
            for _ in range(reps):
                full, one = segs[pos], segs[pos + 1]
                pos += 2
                if len(full) == nk and len(one) == 1:
                    chain.append(full[k][1])
                    iso.append(one[0][1])
            if not chain:
                print(f"| {k} | {s['names'][k][:60]} | ? | ? | (segment mismatch) |")
                continue
            c, i = statistics.median(chain), statistics.median(iso)
            tot_c += c
            tot_i += i
            nm = s["names"][k].replace("_ZN", "")[:60]
            print(f"| {k} | `{nm}` | {c:.2f} | {i:.2f} | **{c - i:+.2f}** |")
        print(f"| | sum of kernel durations | {tot_c:.1f} | {tot_i:.1f} | **{tot_c - tot_i:+.1f}** |")
        out.append({"shape": s["text"], "chain": tot_c, "iso": tot_i})
    json.dump(out, open(prefix + ".chain_result.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "--parse":
        parse(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10,
            [int(a) for a in sys.argv[4:]])
