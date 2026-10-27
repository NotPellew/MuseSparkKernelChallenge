"""muse_attn: gated paged-FP8 GQA attention kernels (decode and speculative-verify) for Muse Spark's TP8 layout on Hopper.

  from muse_attn import MuseAttention
  attn = MuseAttention()          # builds the CUDA extension (JIT), allocates per-device state
  out = attn(data)                # data: the problem's inputs dict; routes to c1 / sl / wv / wv9 or SGLang's FA3 path

See README.md. The routing table is muse_attn/routing.py (`choose_route`, pure python); the kernels are in ../csrc.
"""
from .ops import MuseAttention, route_label, decode_c1, sliding_sl, verify_wv9, verify_wv_b1  # noqa: F401
from .routing import choose_route, Caps  # noqa: F401
