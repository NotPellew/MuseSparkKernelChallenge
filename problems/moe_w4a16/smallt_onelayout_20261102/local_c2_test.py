#!/usr/bin/env python3
"""C2 local tests (RTX 5070 Ti, sm_120; never a timing). Everything under test is cut VERBATIM from the generated
keell/cand_keell_p3_sow5.py MoE source and compiled for this GPU (the WGS kernel itself is sm_90a-only; these functions
are not):

  P1  early plan vs the real path: in one CTA per (routing, c), the 512 consumer threads run route() and warp 0 runs
      wgs_ranges (both verbatim), then the weight producer's first stages are taken from S.wgr / wgs_split / S.jE exactly as
      wgs_wproducer's loop does; another warp runs wgs_ei_plan (verbatim). Every field (n, gs0, gs1, ex0, ex1) must be
      equal: this is the condition under which wgs_wproducer's __trap() fires, so 0 mismatches = the trap is not reachable
      on these inputs. Also checked against an independent Python transcription of route() + wgs_ranges.
  P2  direct x tile vs the gather: route() + the jrow scan (verbatim from moe_fused) + wgs_gather (verbatim, one CTA
      gathers all rows) build xA; wgs_ei_xtile (verbatim) builds every (job, K stage) tile; real rows must equal the
      stage block the x producer copies from xA (bitwise), padding rows must be zero.
Routing classes (M = 1..16): uniform, empty (no local expert), all-local, one hot expert, two hot experts, fat (one
expert in 9..16 tokens), Zipf-skewed, random ids with repeats; decode-style local ids (-1 = other GPU, lo = 0) and global
ids with lo in {0, 32, 224, 5, 250}; grids G in {132, 1, 2, 3, 7, 64, 70, 131, 133}.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=6G dev/gpurun .venv-judge/bin/python \
      problems/moe_w4a16/smallt_onelayout_20261102/local_c2_test.py
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import local_sow_test as T  # noqa: E402  (CUDA_HOME / PATH / TORCH_EXTENSIONS_DIR for the slot-held nvcc)

torch = T.torch
from torch.utils.cpp_extension import load_inline  # noqa: E402

FILE = os.path.join(HERE, "..", "..", "decode_layer", "pubbase_20261102", "keell", "cand_keell_p3_sow5.py")
SRC = open(FILE).read()
I0 = SRC.index("// muse_moe_w4a16 v2: one persistent kernel")
MOE = SRC[I0:SRC.index('"""', I0)]   # the MoE CUDA source (one raw string)


def cut_fn(sig):
    assert MOE.count(sig) == 1, (sig, MOE.count(sig))
    i = MOE.index(sig)
    j = MOE.index("{", i)
    depth = 0
    for k in range(j, len(MOE)):
        if MOE[k] == "{":
            depth += 1
        elif MOE[k] == "}":
            depth -= 1
            if depth == 0:
                end = k + 1
                if MOE[end:end + 1] == ";":
                    end += 1
                return MOE[i:end] + "\n"
    raise SystemExit("unterminated " + sig)


def cut_line(prefix):
    lines = [l for l in MOE.split("\n") if l.startswith(prefix)]
    assert len(lines) == 1, (prefix, len(lines))
    return lines[0] + "\n"


def cut_block(start_line):
    """a block that starts with start_line (ending in '{') through its matching '}'"""
    assert MOE.count(start_line) == 1, start_line
    i = MOE.index(start_line)
    depth = 0
    for k in range(MOE.index("{", i), len(MOE)):
        if MOE[k] == "{":
            depth += 1
        elif MOE[k] == "}":
            depth -= 1
            if depth == 0:
                return MOE[i:k + 1] + "\n"
    raise SystemExit("unterminated block")


VERBATIM = "".join([
    cut_line("#define OKC_WGSA "), cut_line("#define OKC_WGSB "),
    cut_fn("constexpr unsigned long long wgs_pack8("),
    cut_line("constexpr int WGS_CA[8]"), cut_line("constexpr int WGS_CB[8]"),
    cut_line("constexpr unsigned long long WGS_PA"),
    cut_fn("__device__ __forceinline__ int wgs_cost(int pb, int cnt)"),
    cut_line("#define OKC_WGSREORD "), cut_line("#define OKC_GATHB "),
    cut_fn("__device__ __forceinline__ int wgs_split(int pb, int g0, int g1)"),
    cut_line("constexpr int WGS_EI_MAXM"), cut_line("constexpr int WGS_EI_NE"),
    cut_line("struct WgsEiPlan"),
    cut_fn("__device__ __forceinline__ void wgs_ei_xtile("),
    cut_line("#define OKC_WGSU "), cut_line("#define OKC_WGSUB "),
    cut_fn("__device__ __forceinline__ int wgs_unitc(int pb)"),
    cut_fn("__device__ __forceinline__ int wgs_stage_at("),
    cut_fn("__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S)"),
    cut_fn("__device__ __noinline__ WgsEiPlan wgs_ei_plan(const int* __restrict__ topk_ids, int M, int lo, int nloc, int c, int G, int* fcnt) {"),
    cut_fn("__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG)"),
    cut_fn("__device__ void route(const Params& p, Smem& S)"),
    cut_fn("__device__ void wgs_gather(const Params& p, Smem& S)"),
])
JROW = cut_block("  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)")

HARNESS_PRE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
// harness context for the verbatim cuts (values as in the decode file's WGS build: NW 16, MMAX 384, FT_T 64, SK_T 8)
#define OKC_RLOAD 1
#define OKC_WGS 1
#define OKC_SPLIT 0
constexpr int HD = 4096, NW = 16, NT = NW * 32, MMAX = 384, EMAX = MMAX * 8, SK_T = 8, FT_T = 64;
constexpr int JMAX = 32 + EMAX / FT_T + 8;
#define WARP_IDX(t) ((t) >> 5)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
struct Params { const int* topk_ids; int M, lo, nloc; const __nv_bfloat16* x; __nv_bfloat16* xA; int* xready; };
struct Smem {
  int wc[NW][32]; int cnt[64], off[64];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX]; int njF, njS;
  signed char eid[EMAX]; short ent[EMAX]; short pos[EMAX];
  int wcp[JMAX + 1], wcpB[JMAX + 1], jrow[JMAX + 1]; uint32_t wtot, wtotB; int wgr[4]; int fcnt[32];
};
__device__ void early_issue(const Params&, Smem&) {}  // (the WGS build returns at once)
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem&) { return p.xready; }
'''

HARNESS_POST = r'''
// P1: route() + wgs_ranges (verbatim, as the consumers / x producer run them) vs wgs_ei_plan (verbatim)
__global__ void __launch_bounds__(NT + 32, 1) kplan(Params p, int* out) {
  __shared__ Smem S;
  const int tid = threadIdx.x;
  if (tid < NT) {
    route(p, S);
    if (tid < 32) wgs_ranges(p, S);
  } else {
    const WgsEiPlan e = wgs_ei_plan(p.topk_ids, p.M, p.lo, p.nloc, blockIdx.x, gridDim.x, S.fcnt);
    if (tid == NT) { int* o = out + blockIdx.x * 16; o[0] = e.n; o[1] = e.gs0; o[2] = e.gs1; o[3] = e.ex0; o[4] = e.ex1; }
  }
  __syncthreads();
  if (tid == 0) {  // wgs_wproducer's loop, phase A: its first WGS_EI_NE stages and their experts
    const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
    int n = 0, gsv[2] = {0, 0}, exv[2] = {0, 0};
    for (int i = 0, gs = sp; i < g1 - g0 && n < WGS_EI_NE; ++i, ++gs) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, j = u >> 5;
      gsv[n] = gs; exv[n] = S.jE[j]; ++n;
    }
    int* o = out + blockIdx.x * 16;
    o[5] = n; o[6] = gsv[0]; o[7] = gsv[1]; o[8] = exv[0]; o[9] = exv[1];
    o[10] = g0; o[11] = g1; o[12] = S.njF; o[13] = S.njS;
  }
}
// P2: route() + jrow scan + wgs_gather (verbatim; one CTA gathers every row) vs wgs_ei_xtile (verbatim)
__global__ void __launch_bounds__(NT + 32, 1) kx(Params p, int* meta, uint4* tiles) {
  __shared__ Smem S;
  __shared__ __align__(128) uint4 tile[2 * 32 * 8];  // npad <= 16 at M <= 16
  const int tid = threadIdx.x;
  if (tid < NT) {
    route(p, S);
''' + "\n".join("    " + l for l in JROW.split("\n")) + r'''
    CTA_SYNC();
    wgs_gather(p, S);
  }
  __syncthreads();
  const int nj = S.njF + S.njS;
  if (tid == 0) {
    meta[0] = nj;
    for (int j = 0; j < nj; ++j) { meta[1 + 4 * j] = S.jrow[j]; meta[2 + 4 * j] = S.jC[j]; meta[3 + 4 * j] = S.jS[j]; meta[4 + 4 * j] = S.jE[j]; }
  }
  if (tid >= NT) {
    for (int j = 0; j < nj; ++j)
      for (int st = 0; st < 16; ++st) {
        for (int q = tid - NT; q < 2 * 32 * 8; q += 32) tile[q] = make_uint4(0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu);
        __syncwarp();
        wgs_ei_xtile(p, S, j, st, reinterpret_cast<unsigned char*>(tile));
        __syncwarp();
        for (int q = tid - NT; q < 2 * 32 * 8; q += 32) tiles[((size_t)j * 16 + st) * 512 + q] = tile[q];
        __syncwarp();
      }
  }
}
void run_plan(torch::Tensor ids, int64_t M, int64_t lo, int64_t nloc, int64_t G, torch::Tensor out) {
  Params p{(const int*)ids.data_ptr(), (int)M, (int)lo, (int)nloc, nullptr, nullptr, nullptr};
  kplan<<<(unsigned)G, NT + 32, 0, at::cuda::getCurrentCUDAStream()>>>(p, (int*)out.data_ptr());
}
void run_x(torch::Tensor ids, int64_t M, int64_t lo, int64_t nloc, torch::Tensor x, torch::Tensor xA, torch::Tensor xready,
           torch::Tensor meta, torch::Tensor tiles) {
  Params p{(const int*)ids.data_ptr(), (int)M, (int)lo, (int)nloc, (const __nv_bfloat16*)x.data_ptr(),
           (__nv_bfloat16*)xA.data_ptr(), (int*)xready.data_ptr()};
  kx<<<1, NT + 32, 0, at::cuda::getCurrentCUDAStream()>>>(p, (int*)meta.data_ptr(), (uint4*)tiles.data_ptr());
}
'''

CPP = ("void run_plan(torch::Tensor ids, int64_t M, int64_t lo, int64_t nloc, int64_t G, torch::Tensor out);\n"
       "void run_x(torch::Tensor ids, int64_t M, int64_t lo, int64_t nloc, torch::Tensor x, torch::Tensor xA, torch::Tensor xready,"
       " torch::Tensor meta, torch::Tensor tiles);\n")

# ------------------------------------------------------------------------------ independent Python transcription
CA = [112, 135, 140, 158, 173, 185, 200, 207]
U_A = 160


def py_plan(ids, lo, nloc, c, G):
    """route(): per local expert counts; fat jobs (tot > 8, chunks of 64) first, then skinny, expert order; wgs_ranges /
    wgs_stage_at (32-bit), wgs_split, wgs_wproducer order. Returns (n, gs0, gs1, ex0, ex1, g0, g1, njF, njS)."""
    cnt = [0] * 32
    for v in ids:
        d = v - lo
        if 0 <= d < nloc:
            cnt[d] += 1
    fat, skinny = [], []
    for x in range(32):
        tot = cnt[x] if x < nloc else 0
        if tot > 8:
            for q in range((tot + 63) // 64):
                fat.append((x, min(64, tot - q * 64)))
        elif tot > 0:
            skinny.append((x, tot))
    jobs = fat + skinny
    nj = len(jobs)
    if nj == 0:
        return (0, 0, 0, 0, 0, 0, 0, len(fat), len(skinny))
    cost = [CA[(jc + 7) // 8 - 1] for _, jc in jobs]
    pre, acc = [], 0
    for cs in cost:
        pre.append(acc)
        acc = (acc + ((cs * 16 + U_A) << 5)) & 0xFFFFFFFF
    tot = acc

    def stage_at(x):
        lo_ = max(j for j in range(nj) if pre[j] <= x)
        cs = cost[lo_]
        cu = 16 * cs + U_A
        r = x - pre[lo_]
        un, rem = r // cu, r % cu
        st = 0 if rem < U_A else min(15, (rem - U_A) // cs)
        return (lo_ << 9) + un * 16 + st
    g0 = stage_at(((tot * c) & 0xFFFFFFFF) // G)
    g1 = (nj << 9) if c == G - 1 else stage_at(((tot * (c + 1)) & 0xFFFFFFFF) // G)
    ue = ((g1 - 1) >> 4) << 4
    sp = ue if ((g1 & 15) != 0 and ue > g0) else g0
    seq, gs = [], sp
    for _ in range(g1 - g0):
        if gs == g1:
            gs = g0
        seq.append(gs)
        gs += 1
    n = min(2, g1 - g0)
    gs0 = seq[0] if n > 0 else 0
    gs1 = seq[1] if n > 1 else (seq[0] if n == 1 else 0)
    ex0 = jobs[gs0 >> 9][0] if n > 0 else 0
    ex1 = jobs[gs1 >> 9][0] if n > 1 else 0
    return (n, gs0, gs1, ex0, ex1, g0, g1, len(fat), len(skinny))


# ------------------------------------------------------------------------------ routings
def routing(M, cls, mode, rng):
    """ids [M][8] as int32 list: mode 'lids' (decode: local ids 0..31 or -1, lo 0) or 'global' (0..255)"""
    def local_pick(k, pool=32):
        return rng.sample(range(pool), k)
    rows = []
    hot = rng.randrange(32)
    hot2 = (hot + 1 + rng.randrange(31)) % 32
    for t in range(M):
        if cls == "uniform":
            g = rng.sample(range(256), 8)
        elif cls == "empty":
            g = rng.sample(range(32, 256), 8)
        elif cls == "alllocal":
            g = local_pick(8)
        elif cls == "hot1":
            g = [hot] + rng.sample([e for e in range(256) if e != hot], 7)
        elif cls == "hot2":
            g = [hot, hot2] + rng.sample([e for e in range(256) if e not in (hot, hot2)], 6)
        elif cls == "fat":  # one expert in every token (cnt = M: fat at M >= 9) plus local spread
            g = [hot] + rng.sample([e for e in range(32) if e != hot], 3) + rng.sample(range(32, 256), 4)
        elif cls == "zipf":
            w = [1.0 / (r + 1) ** 1.3 for r in range(256)]
            g = []
            while len(g) < 8:
                e = rng.choices(range(256), weights=w)[0]
                if e not in g:
                    g.append(e)
        elif cls == "repeat":  # not a legal top-8 (repeats), robustness only
            g = [rng.randrange(40) for _ in range(8)]
        else:
            raise ValueError(cls)
        rows.append(g)
    if mode == "lids":
        ls = 32 * rng.randrange(8) if cls not in ("alllocal", "fat", "hot1", "hot2", "empty") else 0
        out = []
        for g in rows:
            out.append([((e - ls) % 256) if ((e - ls) % 256) < 32 else -1 for e in g])
        return out, 0
    lo = rng.choice([0, 32, 224, 5, 250]) if cls not in ("alllocal", "fat", "hot1", "hot2", "empty") else 0
    return rows, lo


CLASSES = ("uniform", "empty", "alllocal", "hot1", "hot2", "fat", "zipf", "repeat")
GRIDS = (132, 1, 2, 3, 7, 64, 70, 131, 133)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "local", "local_c2_test.json"))
    args = ap.parse_args()
    t0 = time.time()
    code = HARNESS_PRE + VERBATIM + HARNESS_POST
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    with open(os.path.join(HERE, "local", "local_c2_test.cu"), "w") as f:
        f.write(code)
    tag = hashlib.sha1(code.encode()).hexdigest()[:10]
    ext = load_inline(name=f"c2_{tag}_sm{arch}", cpp_sources=CPP, cuda_sources=code, functions=["run_plan", "run_x"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    rng = random.Random(20261102)
    dev = "cuda"
    rep = {"file_md5": hashlib.md5(open(FILE, "rb").read()).hexdigest(), "gpu": torch.cuda.get_device_name(0),
           "evidence": "MEASURED local sm_120 (verbatim cuts; not the sm_90a kernel)"}
    # ---- P1
    n_cases = n_ctas = bad_dev = bad_py = 0
    by_n = {0: 0, 1: 0, 2: 0}
    fat_cases = 0
    fails = []
    for M in range(1, 17):
        for cls in CLASSES:
            for mode in ("lids", "global"):
                for s in range(args.seeds):
                    ids, lo = routing(M, cls, mode, rng)
                    flat = [v for r in ids for v in r]
                    ids_t = torch.tensor(flat, dtype=torch.int32, device=dev)
                    for G in GRIDS:
                        out = torch.full((G * 16,), -77, dtype=torch.int32, device=dev)
                        ext.run_plan(ids_t, M, lo, 32, G, out)
                        o = out.view(G, 16).cpu().tolist()
                        n_cases += 1
                        for c in range(G):
                            r = o[c]
                            n_ctas += 1
                            plan, ref = r[0:5], r[5:10]
                            if r[0] < 2:
                                plan = plan[:1 + 2 * 0] if False else plan
                            # compare only the fields that are used: n, and gs/ex for i < n
                            nn = ref[0]
                            used_ok = plan[0] == nn and all(plan[1 + i] == ref[1 + i] and plan[3 + i] == ref[3 + i] for i in range(nn))
                            if not used_ok:
                                bad_dev += 1
                                if len(fails) < 20:
                                    fails.append({"M": M, "cls": cls, "mode": mode, "G": G, "c": c, "plan": r[0:5], "ref": r[5:14]})
                            pyr = py_plan(flat, lo, 32, c, G)
                            if (pyr[0], pyr[5], pyr[6], pyr[7], pyr[8]) != (nn, r[10], r[11], r[12], r[13]) or \
                                    any(pyr[1 + i] != ref[1 + i] or pyr[3 + i] != ref[3 + i] for i in range(nn)):
                                bad_py += 1
                                if len(fails) < 20:
                                    fails.append({"py_mismatch": True, "M": M, "cls": cls, "mode": mode, "G": G, "c": c,
                                                  "dev_ref": r[5:14], "py": list(pyr)})
                            by_n[nn] = by_n.get(nn, 0) + 1
                            fat_cases += int(r[12] > 0)
    rep["P1"] = {"routings_x_grids": n_cases, "ctas": n_ctas, "trap_condition_hits (plan != route+ranges)": bad_dev,
                 "python_transcription_mismatches": bad_py, "ctas_by_n_early_stages": by_n,
                 "ctas_with_fat_jobs": fat_cases, "fails": fails}
    print(f"P1: {n_cases} routing x grid cases, {n_ctas} CTAs: plan != route+ranges {bad_dev}, python mismatches {bad_py}, "
          f"CTAs by n {by_n}, CTAs with fat jobs {fat_cases}", flush=True)
    ok = bad_dev == 0 and bad_py == 0 and fat_cases > 0 and by_n.get(0, 0) > 0 and by_n.get(2, 0) > 0
    # ---- P2
    tiles_checked = rows_checked = bad_tiles = bad_pad = 0
    x2fails = []
    for M in range(1, 17):
        for cls in CLASSES:
            for mode in ("lids", "global"):
                ids, lo = routing(M, cls, mode, rng)
                flat = [v for r in ids for v in r]
                ids_t = torch.tensor(flat, dtype=torch.int32, device=dev)
                x = (torch.randn(M, 4096, device=dev) * 3).to(torch.bfloat16)
                rows_cap = M * 8 + 8 * 88
                xA = torch.full((rows_cap * 4096,), float("nan"), device=dev).to(torch.bfloat16)
                xready = torch.zeros(1024, dtype=torch.int32, device=dev)
                meta = torch.zeros(1 + 4 * 88, dtype=torch.int32, device=dev)
                tiles = torch.zeros((88 * 16 * 512, 4), dtype=torch.int32, device=dev)
                ext.run_x(ids_t, M, lo, 32, x, xA, xready, meta, tiles)
                torch.cuda.synchronize()
                mt = meta.cpu().tolist()
                nj = mt[0]
                xa = xA.view(torch.int16).cpu()
                tl = tiles.view(-1).view(torch.int16).cpu()   # [j][st][512 uint4] -> int16 [.. * 8]
                for j in range(nj):
                    jrow, jc, js, je = mt[1 + 4 * j: 5 + 4 * j]
                    npad = ((jc + 7) >> 3) << 3
                    for st in range(16):
                        tiles_checked += 1
                        blk = xa[(jrow * 4096 + st * npad * 256):(jrow * 4096 + st * npad * 256 + npad * 256)].view(-1, 8)  # uint4 = 8 bf16
                        tt = tl[((j * 16 + st) * 512) * 8:((j * 16 + st) * 512 + npad * 32) * 8].view(-1, 8)
                        for q in range(npad * 32):  # uint4 index ((nt * 32 + G) * 8 + k), row = nt * 8 + k
                            nt, rem = divmod(q, 256)
                            k = rem % 8
                            r = nt * 8 + k
                            if r < jc:
                                rows_checked += 1
                                if not torch.equal(blk[q], tt[q]):
                                    bad_tiles += 1
                                    if len(x2fails) < 10:
                                        x2fails.append({"M": M, "cls": cls, "mode": mode, "j": j, "st": st, "q": q})
                            elif not bool((tt[q] == 0).all()):
                                bad_pad += 1
    rep["P2"] = {"tiles": tiles_checked, "real_row_chunks": rows_checked, "real_row_mismatches": bad_tiles,
                 "padding_not_zero": bad_pad, "fails": x2fails}
    print(f"P2: {tiles_checked} (job, stage) tiles, {rows_checked} real-row 16 B chunks: mismatches {bad_tiles}, "
          f"padding not zero {bad_pad}", flush=True)
    ok = ok and bad_tiles == 0 and bad_pad == 0 and rows_checked > 0
    rep["ok"] = bool(ok)
    rep["wall_s"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    print("ALL OK" if ok else "FAILURES", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
