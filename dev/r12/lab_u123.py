"""U1/U2/U3 paired probe. Does not edit cand_r12_a.py and does not install a route.

U2: qkv bucket 256 (m=160, 192, 256) through the repo _sk kernel.
  skG132/bm128  stream-K MODE 1, G=132, BN=64 BM=128 BK=256  (72 tiles, fills 132 SMs)
  skG132/bm64   stream-K MODE 1, G=132, BN=64 BM=64  BK=256
  skG132/bm32   stream-K MODE 1, G=132, BN=64 BM=32  BK=128  (local smem canary)
  sks2/bm128    split-K=2 MODE 0 in-place reduce, same 64/128/256 tile (144 CTAs)
U3: ('o', 128) and the bucket edge m=65 through _tma directly (no cublas fallback).
  tma128x64  (128, 64, 128, 1, 4, 4, 0, 0)  grid 128 CTAs at m=128
  tma64x128  (64, 128, 128, 1, 4, 4, 0, 0)  grid 128 CTAs at m=128
  tma64s2    (64, 64, 128, 1, 4, 2, 0, 0)   local smem canary, 256 CTAs at m=128
U1: one-shot W prologue, 132 CTAs. cp.async of each CTA's W rows, commit, wait,
  then the x dots. Unpooler m=1 and m=8 (N=1024, K=4096, 64 KB). o m=1 is optional
  and runs only when opt-in smem holds the 129 KB tile.

Keep rule: upper median of the two order-swapped cand/inc graph ratios <= 0.97 on
every timed m of that cfg, rel L2 within the freeze bar, poison replay clean.
A LABWIN line is printed only then. This file never writes the scored table.

Local:  OKC_MEM=10G dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/lab_u123.py --time --reps 3'
H200:   python3 dev/r12/lab_u123.py --time --reps 11
"""
import hashlib
import importlib.util
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
if not os.environ.get("CUDA_HOME") and os.path.isdir("/usr/local/cuda-13.4"):
    os.environ["CUDA_HOME"] = "/usr/local/cuda-13.4"

import torch
import triton

path = os.path.join(HERE, "cand_r12_a.py")
spec = importlib.util.spec_from_file_location("cand_r12_a_u123", path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import reference

SMS = base.NUM_SMS  # 132, the H200. The same grid is launched on every device.
KEEP = 0.97
REPS_DEFAULT = 11

# (name, cfg). cfg is the _sk tuple. The canary is the one that fits this 5070 Ti.
U2 = [
    ("skG132/bm128", (64, 128, 256, SMS, 4, 4, 1, 1, 1)),
    ("skG132/bm64", (64, 64, 256, SMS, 4, 4, 1, 1, 1)),
    ("skG132/bm32", (64, 32, 128, SMS, 4, 2, 1, 1, 1)),
    ("sks2/bm128", (64, 128, 256, 2, 4, 4, 1, 0, 0)),
]
U2_MS = (256, 192, 160)
# (name, cfg). cfg is the _tma tuple. atomic stays 0 so a non-router call is legal.
U3 = [
    ("tma128x64", (128, 64, 128, 1, 4, 4, 0, 0)),
    ("tma64x128", (64, 128, 128, 1, 4, 4, 0, 0)),
    ("tma64s2", (64, 64, 128, 1, 4, 2, 0, 0)),
]
U3_MS = (128, 65)

U1_CPP = r"""
#include <torch/extension.h>
int64_t u1_prepare(int64_t smem);
int64_t u1_launch(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t sms);
"""

U1_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

// Pytorch's extension build defines __CUDA_NO_BFLOAT16_CONVERSIONS__, so the
// conversion intrinsics are not available. These are the exact bf16 bit casts.
__device__ __forceinline__ float2 ld_bf162(const __nv_bfloat16* p) {
  unsigned u = *reinterpret_cast<const unsigned*>(p);
  float2 o;
  o.x = __uint_as_float((u & 0xffffu) << 16);
  o.y = __uint_as_float(u & 0xffff0000u);
  return o;
}

__device__ __forceinline__ __nv_bfloat16 st_bf16(float f) {
  unsigned u = __float_as_uint(f);
  unsigned lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  unsigned short h = (unsigned short)(u >> 16);
  __nv_bfloat16 out;
  *reinterpret_cast<unsigned short*>(&out) = h;
  return out;
}

// One CTA per launched block (132 of them). Prologue issues every W row of this
// CTA through cp.async, commits once, waits, then reads x. W is resident before
// any x load. M is 1 or 8; each warp owns one output row of the CTA's strip.
template <int M>
__global__ void __launch_bounds__(256, 1)
u1_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
          __nv_bfloat16* __restrict__ y, int N, int K, int sms) {
  const int pid = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int n0 = (int)(((long long)pid * N) / sms);
  const int n1 = (int)(((long long)(pid + 1) * N) / sms);
  const int rows = n1 - n0;
  extern __shared__ __align__(16) char smem_raw[];
  if (rows > 0) {
    const int n16 = (rows * K * (int)sizeof(__nv_bfloat16)) >> 4;
    const char* src = reinterpret_cast<const char*>(w + (long long)n0 * K);
    for (int i = tid; i < n16; i += 256) {
      unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_raw + (i << 4)));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src + (i << 4)) : "memory");
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if (rows <= 0) return;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const __nv_bfloat16* sm = reinterpret_cast<const __nv_bfloat16*>(smem_raw);
  for (int row0 = 0; row0 < rows; row0 += 8) {
    const int row = row0 + warp;
    if (row >= rows) continue;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    const __nv_bfloat16* wrow = sm + (long long)row * K;
    for (int k2 = lane; k2 < (K >> 1); k2 += 32) {
      float2 wf = ld_bf162(wrow + (k2 << 1));
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float2 xf = ld_bf162(x + ((long long)m * K + (k2 << 1)));
        acc[m] = fmaf(xf.x, wf.x, acc[m]);
        acc[m] = fmaf(xf.y, wf.y, acc[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
      if (lane == 0)
        y[(long long)m * N + (n0 + row)] = st_bf16(v);
    }
  }
}

static int g_armed1 = 0;
static int g_armed8 = 0;

template <int M>
int arm(int smem, int* armed) {
  if (smem <= *armed) return 0;
  cudaError_t st = cudaFuncSetAttribute(u1_kernel<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (st != cudaSuccess) return (int)st;
  *armed = smem;
  return 0;
}

int64_t u1_prepare(int64_t smem) {
  int a = arm<1>((int)smem, &g_armed1);
  int b = arm<8>((int)smem, &g_armed8);
  return (int64_t)(a ? a : b);
}

int64_t u1_launch(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t sms) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && y.is_cuda(), "u1: cuda");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous(), "u1: contiguous");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16, "u1: bf16");
  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)w.size(0);
  TORCH_CHECK(M == 1 || M == 8, "u1: M");
  TORCH_CHECK(K % 8 == 0 && w.size(1) == K && y.size(0) == M && y.size(1) == N, "u1: shape");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
              (reinterpret_cast<uintptr_t>(w.data_ptr()) % 16) == 0, "u1: align");
  int rows_max = 0;
  for (int pid = 0; pid < (int)sms; ++pid) {
    int n0 = (int)(((long long)pid * N) / (int)sms);
    int n1 = (int)(((long long)(pid + 1) * N) / (int)sms);
    rows_max = n1 - n0 > rows_max ? n1 - n0 : rows_max;
  }
  const int smem = rows_max * K * (int)sizeof(__nv_bfloat16);
  if (smem > (M == 1 ? g_armed1 : g_armed8)) return -4;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  if (M == 1)
    u1_kernel<1><<<(int)sms, 256, smem, stream>>>(xp, wp, yp, N, K, (int)sms);
  else
    u1_kernel<8><<<(int)sms, 256, smem, stream>>>(xp, wp, yp, N, K, (int)sms);
  return (int64_t)cudaGetLastError();
}
"""


def build_u1():
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    tag = hashlib.sha1(U1_CUDA.encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"okc_u1_{arch}_{tag}")
    os.makedirs(bdir, exist_ok=True)
    mod = load_inline(
        f"okc_u1_{tag}",
        U1_CPP,
        cuda_sources=U1_CUDA,
        functions=["u1_prepare", "u1_launch"],
        extra_cuda_cflags=["-O3", "-Xptxas=-v", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        build_directory=bdir,
        with_cuda=True,
        verbose=False,
    )
    print(f"LABU1 built sm_{arch} dir={bdir}", flush=True)
    return mod


def bucket_of(m):
    return next(b for b in base.M_BUCKETS if m <= b)


def ref_pack(layer, m, n, state):
    w = state[layer][:n].contiguous()
    gen = torch.Generator(device=w.device).manual_seed(4242 + m + (0 if layer != "o" else 17))
    x = base._synthetic_x(m, w.shape[1], gen, w.device)
    refb = (x.double() @ w.double().T).to(torch.bfloat16)
    rb = refb.double()
    eb = float((base.F.linear(x, w).double() - rb).norm() / rb.norm().clamp(min=1e-30))
    return x, w, refb, rb, eb


def judge(out, refb, rb, eb):
    return base._r12_ok(out, refb, rb, eb, False)


def rows_max(n, sms):
    mx = 0
    for pid in range(sms):
        n0 = pid * n // sms
        n1 = (pid + 1) * n // sms
        mx = max(mx, n1 - n0)
    return mx


def lower_stages(cfg, kind):
    """Drop num_stages (index 5) by one, down to 2. None once it cannot drop."""
    if cfg[5] <= 2:
        return None
    return cfg[:5] + (cfg[5] - 1,) + cfg[6:]


def resolve_sk(name, cfg, x, n, layer, state):
    cur = cfg
    while True:
        try:
            b = bucket_of(x.shape[0])
            if not base._sk_ok(x.shape[0], n, x.shape[1], cur, base._sk_slot(state, layer, b, cur)):
                return None, "not ok"
            y = base._sk(x, state[layer][:n], None, cur, state["sk_slots"][(layer, b, cur)], torch.bfloat16)
            torch.cuda.synchronize()
            return cur, y
        except triton.runtime.errors.OutOfResources:
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            nxt = lower_stages(cur, "sk")
            if nxt is None:
                return None, "oom"
            print(f"LABU2 {name} stages {cur[5]} -> {nxt[5]}", flush=True)
            cur = nxt
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            return None, f"{type(e).__name__}: {str(e)[:160]}"


def resolve_tma(name, cfg, x, n, layer, state):
    cur = cfg
    while True:
        try:
            if not (x.is_contiguous() and x.data_ptr() % 16 == 0 and base._tma_ok(x.shape[0], n, x.shape[1], cur, None)):
                return None, "not ok"
            if bool(cur[7]):
                return None, "atomic fallback guard"
            y = base._tma(x, layer, n, cur, state, None)
            torch.cuda.synchronize()
            return cur, y
        except triton.runtime.errors.OutOfResources:
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            nxt = lower_stages(cur, "tma")
            if nxt is None:
                return None, "oom"
            print(f"LABU3 {name} stages {cur[5]} -> {nxt[5]}", flush=True)
            cur = nxt
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            return None, f"{type(e).__name__}: {str(e)[:160]}"


def measure(fn, flush, reps, refb, rb, eb):
    """Two eager calls, then a graph: nan-fill replay twice, then cold-L2 timing."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        y2 = fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    ok2, why2 = judge(y2, refb, rb, eb)
    if not ok2:
        return None, False, f"eager {why2}", None
    hold = {}
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hold["y"] = fn()
    y = hold["y"]
    why = "ok"
    err = None
    for replay in (1, 2):
        y.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ok, why = judge(y, refb, rb, eb)
        if not ok:
            del g
            return None, False, f"poison{replay} {why}", None
        err = why
    if reps <= 0:
        del g
        return None, True, err, err
    ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(reps)]
    for a, b in ev:
        flush.sum()
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return ts[len(ts) // 2], True, err, err


def paired(cand, inc, flush, reps, refb, rb, eb):
    """Two orders. The reported ratio is the worse of the two (upper median of 2)."""
    tc1, okc, whyc, _ = measure(cand, flush, reps, refb, rb, eb)
    if not okc:
        return None, None, None, False, whyc
    ti1, oki, whyi, _ = measure(inc, flush, reps, refb, rb, eb)
    if not oki:
        return tc1, None, None, False, f"inc {whyi}"
    ti2, oki2, whyi2, _ = measure(inc, flush, reps, refb, rb, eb)
    tc2, okc2, whyc2, _ = measure(cand, flush, reps, refb, rb, eb)
    if not (oki2 and okc2):
        return tc1, ti1, None, False, f"swap {whyi2} {whyc2}"
    r1 = tc1 / ti1
    r2 = tc2 / ti2
    ratios = sorted((r1, r2))
    return tc1, ti1, ratios[len(ratios) // 2], True, f"{whyc} r={r1:.4f}/{r2:.4f}"


def ws_note(sl, mode):
    ws, cnt = sl
    cmax = int(cnt.abs().max().item()) if cnt.numel() else 0
    if mode != 1:
        return cmax == 0, f"cnt={cmax}"
    wmax = float(ws.abs().max().item()) if ws.numel() else 0.0
    return cmax == 0 and wmax == 0.0, f"cnt={cmax} ws={wmax:.1e}"


def inc_fn(layer, x, n, state):
    def fn():
        return base.kernel_fn({"x": x, "config": {"layer": layer, "n": n}}, state)
    return fn


def run_u2(state, flush, reps):
    rows = []
    layer = "qkv_gate"
    for name, cfg0 in U2:
        per_m = []
        cfg_use = cfg0
        for m in U2_MS:
            n = base._n_for(layer, m, state[layer].shape[0])
            x, w, refb, rb, eb = ref_pack(layer, m, n, state)
            try:
                cfg, y0 = resolve_sk(name, cfg_use, x, n, layer, state)
            except Exception as e:  # noqa: BLE001
                torch.cuda.synchronize()
                print(f"LABU2 {name} m={m} FAIL {type(e).__name__}: {str(e)[:160]}", flush=True)
                per_m.append(None)
                continue
            if cfg is None:
                print(f"LABU2 {name} m={m} FAIL {y0}", flush=True)
                per_m.append(None)
                continue
            cfg_use = cfg
            ok0, why0 = judge(y0, refb, rb, eb)
            if not ok0:
                print(f"LABU2 {name} m={m} NUM {why0} eb={eb:.3e}", flush=True)
                per_m.append(None)
                continue
            b = bucket_of(m)
            sl = state["sk_slots"][(layer, b, cfg)]
            # second eager call: MODE 1 must have re-zeroed the workspace
            y1 = base._sk(x, state[layer][:n], None, cfg, sl, torch.bfloat16)
            torch.cuda.synchronize()
            ok1, why1 = judge(y1, refb, rb, eb)
            clean, detail = ws_note(sl, cfg[7])
            if not ok1 or not clean:
                print(f"LABU2 {name} m={m} POISON {why1} {detail}", flush=True)
                per_m.append(None)
                continue
            nkb, ntn, tiles, g = base._sk_geom(m, n, x.shape[1], cfg)
            inc_choice = state["table"].get((layer, b))
            print(f"LABU2 {name} m={m} geom tiles={tiles} g={g} nkb={nkb} ntn={ntn} "
                  f"inc={base._fmt(inc_choice)} eager {why0} {detail}", flush=True)

            def cand(cfg=cfg, x=x, n=n, sl=sl):
                return base._sk(x, state[layer][:n], None, cfg, sl, torch.bfloat16)

            if reps <= 0:
                per_m.append({"m": m, "ratio": None, "ok": True})
                continue
            tc, ti, ratio, ok, why = paired(cand, inc_fn(layer, x, n, state), flush, reps, refb, rb, eb)
            if not ok:
                print(f"LABU2 {name} m={m} FAIL {why}", flush=True)
                per_m.append(None)
                continue
            print(f"LABU2 {name} m={m} {tc:.2f} {ratio:.4f} inc={ti:.2f} {why}", flush=True)
            per_m.append({"m": m, "ratio": ratio, "us": tc, "inc": ti, "ok": True})
        rows.append((name, per_m))
    return rows


def run_u3(state, flush, reps):
    rows = []
    layer = "o"
    for name, cfg0 in U3:
        per_m = []
        cfg_use = cfg0
        for m in U3_MS:
            n = base._n_for(layer, m, state[layer].shape[0])
            x, w, refb, rb, eb = ref_pack(layer, m, n, state)
            try:
                cfg, y0 = resolve_tma(name, cfg_use, x, n, layer, state)
            except Exception as e:  # noqa: BLE001
                torch.cuda.synchronize()
                print(f"LABU3 {name} m={m} FAIL {type(e).__name__}: {str(e)[:160]}", flush=True)
                per_m.append(None)
                continue
            if cfg is None:
                print(f"LABU3 {name} m={m} FAIL {y0}", flush=True)
                per_m.append(None)
                continue
            cfg_use = cfg
            ok0, why0 = judge(y0, refb, rb, eb)
            if not ok0:
                print(f"LABU3 {name} m={m} NUM {why0} eb={eb:.3e}", flush=True)
                per_m.append(None)
                continue
            y1 = base._tma(x, layer, n, cfg, state, None)
            torch.cuda.synchronize()
            ok1, why1 = judge(y1, refb, rb, eb)
            if not ok1:
                print(f"LABU3 {name} m={m} POISON {why1}", flush=True)
                per_m.append(None)
                continue
            bm, bn, bk, split = cfg[0], cfg[1], cfg[2], cfg[3]
            ctas = (n // bn) * split * ((m + bm - 1) // bm)
            b = bucket_of(m)
            print(f"LABU3 {name} m={m} ctas={ctas} cfg={cfg} inc={base._fmt(state['table'].get((layer, b)))} "
                  f"eager {why0}", flush=True)

            def cand(cfg=cfg, x=x, n=n):
                return base._tma(x, layer, n, cfg, state, None)

            if reps <= 0:
                per_m.append({"m": m, "ratio": None, "ok": True})
                continue
            tc, ti, ratio, ok, why = paired(cand, inc_fn(layer, x, n, state), flush, reps, refb, rb, eb)
            if not ok:
                print(f"LABU3 {name} m={m} FAIL {why}", flush=True)
                per_m.append(None)
                continue
            print(f"LABU3 {name} m={m} {tc:.2f} {ratio:.4f} inc={ti:.2f} {why}", flush=True)
            per_m.append({"m": m, "ratio": ratio, "us": tc, "inc": ti, "ok": True, "cfg": cfg})
        rows.append((name, per_m))
    return rows


def run_u1(mod, state, flush, reps, optin):
    rows = []
    shapes = [("unpooler", 1), ("unpooler", 8), ("o", 1)]
    for layer, m in shapes:
        n = base._n_for(layer, m, state[layer].shape[0])
        k = state[layer].shape[1]
        rmax = rows_max(n, SMS)
        smem = rmax * k * 2
        tag = f"{layer[:3]}{m}"
        if smem > optin:
            print(f"LABU1 {tag} SKIP smem={smem} optin={optin}", flush=True)
            rows.append((tag, None, "skip"))
            continue
        rc = int(mod.u1_prepare(smem))
        if rc != 0:
            print(f"LABU1 {tag} SKIP prepare rc={rc} smem={smem}", flush=True)
            rows.append((tag, None, "skip"))
            continue
        x, w, refb, rb, eb = ref_pack(layer, m, n, state)
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        y.fill_(float("nan"))

        def launch(x=x, w=w, y=y):
            rc_l = int(mod.u1_launch(x, w, y, SMS))
            if rc_l != 0 and not torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"u1 rc={rc_l}")
            return y

        try:
            launch()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            print(f"LABU1 {tag} FAIL {type(e).__name__}: {str(e)[:160]}", flush=True)
            rows.append((tag, None, "fail"))
            continue
        ok0, why0 = judge(y, refb, rb, eb)
        if not ok0:
            print(f"LABU1 {tag} NUM {why0} eb={eb:.3e} smem={smem}", flush=True)
            rows.append((tag, None, "fail"))
            continue
        y_a = y.clone()
        launch()
        torch.cuda.synchronize()
        ok1, why1 = judge(y, refb, rb, eb)
        if not ok1 or not torch.equal(y_a, y):
            print(f"LABU1 {tag} POISON {why1}", flush=True)
            rows.append((tag, None, "fail"))
            continue
        b = bucket_of(m)
        inc = state.get("table", {}).get((layer, b))
        print(f"LABU1 {tag} smem={smem} rows={rmax} ctas={SMS} inc={base._fmt(inc) if inc else 'none'} "
              f"eager {why0}", flush=True)
        if reps <= 0:
            rows.append((tag, {"ok": True, "ratio": None}, "ok"))
            continue
        tc, ti, ratio, ok, why = paired(launch, inc_fn(layer, x, n, state), flush, reps, refb, rb, eb)
        if not ok:
            print(f"LABU1 {tag} FAIL {why}", flush=True)
            rows.append((tag, None, "fail"))
            continue
        print(f"LABU1 {tag} {tc:.2f} {ratio:.4f} inc={ti:.2f} {why}", flush=True)
        rows.append((tag, {"m": m, "ratio": ratio, "us": tc, "inc": ti, "ok": True}, "ok"))
    return rows


def decide_group(title, rows, need_m):
    """One line. LABWIN only when every required m of one cfg is a real keep."""
    best = None
    for name, per_m in rows:
        got = {}
        bad = False
        for item in per_m:
            if not item or not item.get("ok") or item.get("ratio") is None:
                bad = True
                continue
            got[item["m"]] = item["ratio"]
        if bad or any(m not in got for m in need_m):
            text = " ".join(
                f"{need_m[i]}={'FAIL' if i >= len(per_m) or not per_m[i] or per_m[i].get('ratio') is None else format(per_m[i]['ratio'], '.4f')}"
                for i in range(len(need_m))
            )
            # per_m aligns with need_m only when we appended in order. Print stored m when present.
            bits = []
            for m in need_m:
                if m in got:
                    bits.append(f"{m}={got[m]:.4f}")
                else:
                    bits.append(f"{m}=FAIL")
            print(f"DECISION {title} {name} no-keep {' '.join(bits)}", flush=True)
            continue
        worst = max(got[m] for m in need_m)
        bits = " ".join(f"{m}={got[m]:.4f}" for m in need_m)
        keep = worst <= KEEP
        if keep and (best is None or worst < best[0]):
            best = (worst, name, bits)
        print(f"DECISION {title} {name} {'KEEP' if keep else 'no-keep'} worst={worst:.4f} {bits}", flush=True)
    if best is not None:
        print(f"LABWIN {title} {best[1]} {best[2]}", flush=True)
    return best


def decide_u1(rows):
    unp = {}
    o1 = None
    for tag, item, status in rows:
        if tag.startswith("unp"):
            if status != "ok" or item is None or item.get("ratio") is None:
                unp[tag] = None
            else:
                unp[tag] = item["ratio"]
        elif tag == "o1":
            o1 = status if item is None else item.get("ratio")
    bits = []
    keep = True
    for tag in ("unp1", "unp8"):
        r = unp.get(tag)
        if r is None:
            bits.append(f"{tag}=FAIL")
            keep = False
        else:
            bits.append(f"{tag}={r:.4f}")
            if r > KEEP:
                keep = False
    if o1 is None or o1 == "skip":
        bits.append("o1=skip")
    elif o1 == "fail":
        bits.append("o1=FAIL")
    else:
        bits.append(f"o1={o1:.4f}")
    # o m=1 is optional: it does not gate the unpooler keep, and a slow o1 does not erase it.
    print(f"DECISION U1 {'KEEP' if keep else 'no-keep'} {' '.join(bits)}", flush=True)
    if keep:
        print(f"LABWIN U1 {' '.join(bits)}", flush=True)
    return keep


def main():
    time_it = "--time" in sys.argv
    reps = REPS_DEFAULT
    if "--reps" in sys.argv:
        reps = int(sys.argv[sys.argv.index("--reps") + 1])
    if not time_it:
        reps = 0
    props = torch.cuda.get_device_properties(0)
    optin = int(getattr(props, "shared_memory_per_block_optin", 0))
    print(f"LABU device {props.name} sms={props.multi_processor_count} optin={optin} reps={reps}", flush=True)
    if "--u1-only" in sys.argv:
        # Correctness of the new prologue only. Skips the scored prepare so a
        # busy local GPU still finishes in seconds once it holds the lock.
        weights = reference.generate_weights(1234)
        state = {k: v.contiguous() for k, v in weights.items()}
        state["table"] = {}
        mod = build_u1()
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        u1 = run_u1(mod, state, flush, reps, optin)
        if reps > 0:
            decide_u1(u1)
        else:
            failed = [tag for tag, item, status in u1 if status == "fail"]
            print(f"DECISION U1 {'FAIL ' + ' '.join(failed) if failed else 'numerics-ok'}", flush=True)
        print("LABU U1ONLY", flush=True)
        return
    weights = reference.generate_weights(1234)
    state = base.prepare({k: v.clone() for k, v in weights.items()})
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
    try:
        mod = build_u1()
    except Exception as e:  # noqa: BLE001
        mod = None
        print(f"LABU1 BUILD FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
    u2 = run_u2(state, flush, reps)
    u3 = run_u3(state, flush, reps)
    u1 = run_u1(mod, state, flush, reps, optin) if mod is not None else [("unp1", None, "fail"), ("unp8", None, "fail")]
    print("LABU decisions", flush=True)
    if reps > 0:
        decide_group("U2", u2, U2_MS)
        decide_group("U3", u3, U3_MS)
        decide_u1(u1)
    else:
        print("DECISION U2 no-time", flush=True)
        print("DECISION U3 no-time", flush=True)
        print("DECISION U1 no-time", flush=True)
    print("LABU GREEN", flush=True)


if __name__ == "__main__":
    main()
