# CPU emulation: P = 2^y codes. FA3-like: e4m3 RN of exact 2^y. Schraudolph (wst ZH_SCH=1): code = rint(8y+56) clamped,
# e4m3 bits = code (exponent = floor(y)+7, mantissa = 8 frac(y), rounded by the f16 RN at ulp 1).
import torch
torch.manual_seed(0)
y = torch.rand(2_000_000, dtype=torch.float64) * 8.75 - 6.0   # y in [-6, 2.75] -> P in ~[2^-6, 2^2.75] (normal e4m3 range)
exact = torch.exp2(y)
rn = exact.to(torch.float32).to(torch.float8_e4m3fn).to(torch.float64)
t = torch.round(8.0 * y.to(torch.float16).to(torch.float64) + 56.0)   # f16 ulp 1 in [1024, 2048): integer code
code = t.clamp(0, 126).to(torch.uint8)
sch = code.view(torch.float8_e4m3fn).to(torch.float64)
for name, v in (("FA3-like e4m3 RN(2^y)", rn), ("Schraudolph code", sch)):
    r = v / exact - 1.0
    print(f"{name:24s} rel err: mean {r.mean().item()*100:+.2f}%  mean|.| {r.abs().mean().item()*100:.2f}%  "
          f"max {r.max().item()*100:+.2f}%  min {r.min().item()*100:+.2f}%  rms {r.pow(2).mean().sqrt().item()*100:.2f}%")
# row-level effect: softmax weights from N keys with spread logits; error of the normalized weights vs exact
N = 4096
for trial in range(3):
    yy = torch.randn(N, dtype=torch.float64) * 1.5 + 0.0
    yy = yy - yy.max() + 2.5
    ex = torch.exp2(yy); ex /= ex.sum()
    a = torch.exp2(yy).to(torch.float32).to(torch.float8_e4m3fn).to(torch.float64); a /= a.sum()
    tt = torch.round(8.0 * yy.to(torch.float16).to(torch.float64) + 56.0).clamp(0, 126).to(torch.uint8)
    b = tt.view(torch.float8_e4m3fn).to(torch.float64); b /= b.sum()
    print(f"row {trial}: rel-L2 of normalized P vs exact: e4m3 RN {((a-ex).norm()/ex.norm()).item()*100:.2f}%  "
          f"Schraudolph {((b-ex).norm()/ex.norm()).item()*100:.2f}%")
