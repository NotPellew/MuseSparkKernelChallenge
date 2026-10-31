"""Local-only decomposition of _boundary1's per-launch time (CUDA graph of 100 back-to-back launches, T rows)."""
import torch, triton, triton.language as tl, importlib.util, sys
sys.path.insert(0, __file__.rsplit('/', 1)[0]); from onepass_b1 import b1_board

@triton.jit
def k_null(P, S: tl.constexpr, T, STREAM, A1, G, S1OUT, HOUT):
    pass
@triton.jit
def k_store(P, S: tl.constexpr, T, STREAM, A1, G, S1OUT, HOUT):
    t = tl.program_id(0); offs = tl.arange(0, 8192)
    tl.store(HOUT + t * 8192 + offs, tl.zeros([8192], dtype=tl.bfloat16))
@triton.jit
def k_copy(P, S: tl.constexpr, T, STREAM, A1, G, S1OUT, HOUT):
    t = tl.program_id(0); offs = tl.arange(0, 8192)
    a = tl.zeros([8192], dtype=tl.float32)
    for s in range(S):
        a += tl.load(P + (s * T + t) * 8192 + offs)
    tl.store(HOUT + t * 8192 + offs, a.to(tl.bfloat16))
@triton.jit
def k_onenorm(P, S: tl.constexpr, T, STREAM, A1, G, S1OUT, HOUT):
    t = tl.program_id(0); offs = tl.arange(0, 8192)
    a = tl.zeros([8192], dtype=tl.float32)
    for s in range(S):
        a += tl.load(P + (s * T + t) * 8192 + offs)
    n = a * tl.rsqrt(tl.sum(a * a, 0) / 8192.0 + 1e-8)
    tl.store(HOUT + t * 8192 + offs, n.to(tl.bfloat16))

def t_us(k, args, T, nw=16):
    k[(T,)](*args, num_warps=nw); torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(100): k[(T,)](*args, num_warps=nw)
    for _ in range(3): gr.replay()
    ts = []
    for _ in range(30):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); gr.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 10.0)
    ts.sort(); return ts[15]

for T, S in ((1, 1), (8, 1), (32, 2)):
    P = torch.randn(S * T * 8192, device="cuda"); ST = torch.randn(T * 8192, device="cuda")
    A1 = torch.randn(8192, device="cuda").bfloat16(); G = torch.randn(8192, device="cuda").bfloat16()
    s1 = torch.empty(T * 8192, device="cuda"); h = torch.empty(T * 8192, device="cuda", dtype=torch.bfloat16)
    a = (P, S, T, ST, A1, G, s1, h)
    r = {n: t_us(k, a, T) for n, k in (("null", k_null), ("store", k_store), ("copy", k_copy), ("onenorm", k_onenorm), ("board", b1_board))}
    print(f"T={T:2d} S={S}: " + "  ".join(f"{n} {v:.2f}" for n, v in r.items()) + "  (local us/launch, back-to-back graph)")
