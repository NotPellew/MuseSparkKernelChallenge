"""muse_moe: NVFP4 (W4A16) routed-experts kernels for Muse Spark's EP8 rank on Hopper (sm_90).

  from muse_moe import MoeWeights, MuseMoE
  w = MoeWeights.from_nvfp4(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w)   # repack once
  moe = MuseMoE(w, fallback=sglang_marlin_fallback)                                # JIT-builds the CUDA extension
  out = moe(hidden_states, topk_ids, topk_weights)

See README.md. The dispatch table is muse_moe/dispatch.py; the kernels are in ../csrc.
"""
from .dispatch import Entry, TABLE, bucket_of, choose  # noqa: F401
from .ops import MoeWeights, MuseMoE, Workspace  # noqa: F401
