"""CPU-only: which effective post-expert-norm gains does the module's exactness guard accept (stock path vs fast path)?"""
import torch, json
torch.set_default_dtype(torch.bfloat16)
import sglang.srt.layers.moe.muse_spark_fast_moe as M
from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
def probe(vals):
    n = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                         post_norm_gain_center_type="one", residual_id=2)
    with torch.no_grad(): n.weight.copy_(vals.to(torch.bfloat16))
    n.precompute_effective_weight()
    ok = M._kernel_norm_weight(n) is not None
    eff = n._get_effective_weight()
    return ok, eff.dtype, float(eff.min()), float(eff.max())
g = torch.Generator().manual_seed(0)
cases = {
  "w in [-0.4, 3.0] linspace (eff 0.6..4.0)": torch.linspace(-0.4, 3.0, 4096),
  "w ~ N(0.5, 0.1) (eff~1.5)": torch.randn(4096, generator=g) * 0.1 + 0.5,
  "w ~ N(0, 0.3) (eff around 1; some eff < 0.5 possible)": torch.randn(4096, generator=g) * 0.3,
  "w = -0.9 one element (eff = 0.1)": torch.cat([torch.zeros(4095), torch.tensor([-0.9])]),
  "w = -0.5 one element (eff = 0.5)": torch.cat([torch.zeros(4095), torch.tensor([-0.5])]),
  "w = -0.75 one element (eff = 0.25)": torch.cat([torch.zeros(4095), torch.tensor([-0.75])]),
  "w = -0.8125 one element (eff = 0.1875 = 3*2^-4, on the 2^-8 grid)": torch.cat([torch.zeros(4095), torch.tensor([-0.8125])]),
  "w = -0.97 one element (eff ~ 0.03)": torch.cat([torch.zeros(4095), torch.tensor([-0.97])]),
}
for k, v in cases.items():
    print(k, "->", probe(v))
