"""Local unit test of np2g's routing step (np2g_froute, copied verbatim from the candidate's MoE source) in a one-CTA
test kernel (NT = 256 / 512 consumer threads, Smem shim in global memory), against a torch reference of _route_split:
sc = sigmoid(logit * 0.1767766952966369), top-8 of sc + bias with the lowest index on ties (stable sort), weights
sc / (sum + 1e-15), local ids (id - ls + 256) % 256 < 32 else -1, rstd = rsqrt(xss / 4096 + 1e-5).
Cases: random logits, exact ties (duplicated logits, zero bias), M 1..32, local_start 0 / 96 / 224.
usage: python3 r2m_unit.py <cand_vj_np2g.py>"""
import re
import sys

import torch
from torch.utils.cpp_extension import load_inline

src = open(sys.argv[1]).read()
m = re.search(r"(__device__ __forceinline__ unsigned np2g_key.*?\n}\n__device__ __forceinline__ void np2g_froute.*?\n}\n)", src, re.S)
body = m.group(1)
cuda = r"""
#include <cuda_bf16.h>
namespace t%(NT)d {
constexpr int NT = %(NT)d;
struct Params { const float* fr_logits; const float* fr_bias; const int* fr_ls; const float* fr_xss; int* fr_ids; int M; };
struct Smem { signed char eid[256]; float frw[256]; float frs[32]; };
""" + body + r"""
__global__ void k(Params p, Smem* S) { np2g_froute(p, *S); }
}
"""
code = "#include <torch/extension.h>\n"
fns = []
for NT in (256, 512):
    code += (cuda % {"NT": NT})
    code += f"""
void run{NT}(torch::Tensor lg, torch::Tensor bias, torch::Tensor ls, torch::Tensor xss, torch::Tensor ids, torch::Tensor smem, int64_t M) {{
  t{NT}::Params p{{lg.data_ptr<float>(), bias.data_ptr<float>(), ls.data_ptr<int>(), xss.data_ptr<float>(), ids.data_ptr<int>(), (int)M}};
  t{NT}::k<<<1, {NT}>>>(p, reinterpret_cast<t{NT}::Smem*>(smem.data_ptr()));
}}
"""
    fns.append(f"run{NT}")
decl = "".join(f"void {f}(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t);\n" for f in fns)
ext = load_inline("r2m_unit_t3", cpp_sources=decl, cuda_sources=code, functions=fns, verbose=False,
                  extra_cuda_cflags=["-O3"])
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(11)
bad = 0
for NT in (256, 512):
    run = getattr(ext, f"run{NT}")
    for case in ("random", "ties"):
        for M in (1, 3, 8, 16, 17, 31, 32):
            for ls in (0, 96, 224):
                lg = torch.randn((M, 256), generator=g, device=dev) * 3.0
                bias = torch.randn((256,), generator=g, device=dev) * 0.05
                if case == "ties":
                    lg = torch.round(lg)                 # many exact duplicates
                    bias = torch.zeros_like(bias)
                xss = torch.zeros((M * 32,), device=dev)
                xss[::32] = torch.rand((M,), generator=g, device=dev) * 4096
                ids = torch.full((M * 8,), -7, dtype=torch.int32, device=dev)
                smem = torch.zeros((256 + 256 * 4 + 32 * 4,), dtype=torch.uint8, device=dev)
                run(lg, bias, torch.tensor([ls], dtype=torch.int32, device=dev), xss, ids, smem, M)
                torch.cuda.synchronize()
                eid = smem[:256].view(torch.int8)[: M * 8].int()
                frw = smem[256:256 + 1024].view(torch.float32)[: M * 8]
                frs = smem[1280:1280 + 128].view(torch.float32)[:M]
                sc = torch.sigmoid(lg * 0.1767766952966369)
                sel = sc + bias
                order = torch.sort(sel, dim=1, descending=True, stable=True).indices[:, :8]
                wv = sc.gather(1, order)
                wv = wv / (wv.sum(1, keepdim=True) + 1e-15)
                loc = (order - ls + 256) % 256
                lid = torch.where(loc < 32, loc, torch.full_like(loc, -1))
                rs = torch.rsqrt(xss[::32] / 4096 + 1e-5)
                ok_ids = torch.equal(ids.view(M, 8).long(), order)
                ok_lid = torch.equal(eid.view(M, 8).long(), lid)
                ew = float((frw.view(M, 8) - wv).abs().max())
                er = float(((frs - rs) / rs).abs().max())
                ok = ok_ids and ok_lid and ew < 1e-5 and er < 1e-5
                if not ok:
                    bad += 1
                    nmis = int((ids.view(M, 8).long() != order).any(1).sum())
                    print(f"BAD NT={NT} {case} M={M} ls={ls}: ids {ok_ids} ({nmis} tokens differ) lids {ok_lid} w {ew:.1e} rstd {er:.1e}")
print("R2M UNIT", "ALL OK" if bad == 0 else f"{bad} BAD")
