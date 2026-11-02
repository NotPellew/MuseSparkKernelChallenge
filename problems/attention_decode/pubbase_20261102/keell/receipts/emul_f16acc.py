# CPU emulation of the score error from an f16 Q.K^T accumulator (wst / vp2: wgmma .f16.e4m3.e4m3, two k32 steps for D=64)
# vs fp32 (FA3). q, k: RMS-normalized (|x| = 8), keys sharing a direction (as TASK.md says), cast to e4m3.
import torch
torch.manual_seed(1)
D, N = 64, 200000
d = torch.randn(D); d /= d.norm()
q = torch.randn(D); q = 0.8 * d * 8 + 0.6 * q / q.norm() * 8      # query aligned with the key direction
k = torch.randn(N, D) * 0.7 + d * 8 * 0.7                          # keys share a direction
k = k / k.pow(2).mean(-1, keepdim=True).sqrt()
q = q / q.pow(2).mean().sqrt()
q8 = q.to(torch.float8_e4m3fn).float(); k8 = k.to(torch.float8_e4m3fn).float()
prod = k8 * q8
s32 = prod.double().sum(-1)                                          # fp32-accurate score
acc = torch.zeros(N, dtype=torch.float16)
for c in range(0, D, 32):                                            # per k32 step: chunk sum, then f16 accumulator rounding
    acc = (acc.float() + prod[:, c:c + 32].sum(-1)).to(torch.float16)
s16 = acc.double()
c2 = 5.473 / 8 * 1.4426950408889634                                  # softmax log2 scale (qk factor * sm_scale * log2 e)
dy = (s16 - s32) * c2
print(f"score range {s32.min():.1f}..{s32.max():.1f}; |ds| mean {(s16-s32).abs().mean():.4f} max {(s16-s32).abs().max():.4f}")
print(f"P rel err from f16 scores: rms {((2**dy)-1).pow(2).mean().sqrt()*100:.2f}%  max {((2**dy)-1).abs().max()*100:.2f}%")
