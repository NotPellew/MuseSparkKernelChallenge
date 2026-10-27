"""Routing: which kernel serves a decode / verify step.

`choose_route(cfg, max_tok, caps)` is a pure function of the step's shape (the `config` dict of the problem's inputs and the
page table's capacity in tokens), so it can be read, unit-tested and printed without a GPU. Everything else in this
package only executes the route it returns.

Kernel families (csrc/):
  c1   decode kernel for FULL layers (L = 1):  CTA = (split, request), cp.async ring, mma.sync, last-arriver merge
  sl   one-launch cluster kernel for SLIDING windows (decode and verify) and full-layer decode at batch 1 (+ sl_merge)
  wv   WGMMA verify kernel for sliding layers at batch 1 (2 CTAs/SM, FUSE prologue)
  wv9  warp-specialised FP8 wgmma verify kernel (+ merge_t / merge_tu / wv_merge), the main verify kernel
  fa3  not ours: SGLang's existing FA3 path (muse_attn.fallback), used for everything the table does not cover

Provenance of every number below: README.md ("Routing") cites the judge job / lab that measured it. The scored shapes are
batch 1 / 16 / 32 at ctx 80,000 (page 1, tp8), decode (L = 1) and verify (L = 8), sliding (2048 window + RoPE) and full.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

NUM_SMS = 132  # H200 / H100-SXM; the split counts below are tuned for 132 SMs (one CTA per SM for wv9)

# The tuned table applies only when the attended span (page-table capacity, capped at the window) is within
# [0.8, 1.25] x the span it was tuned at (sliding: 2048; full: 83,000 = the scored 80K context with its +-7.5% spread).
TUNED_SPAN = {True: 2048, False: 83000}
SPAN_GUARD = (0.8, 1.25)


class C1(NamedTuple):
    chunk: int  # keys per split (rounded up to 32)
    gs: int     # splits merged by the first-level last-arriver (power of two)


class SL(NamedTuple):
    ns: int          # CTAs per cluster (one cluster per request and key-range slice)
    pad: int = 0     # dynamic-smem padding in bytes (caps CTAs per SM)
    nw: int = 8      # warps per CTA: 8, or 16 for the 1-CTA/SM verify variant
    ncl: int = 1     # clusters per request (> 1: full layers, partials merged by sl_merge)
    push: int = 0    # decode: push partials to the row owners (st.async + mbarrier) instead of barrier + pull


class WV(NamedTuple):
    nsplit: int  # CTAs per request (sliding verify, batch 1)


class WV9(NamedTuple):
    nsplit: int  # static: splits per request; TU (cfg 2): CTAs in total (G)
    cfg: int     # 0: BN64 ST6 OVL static | 1: BN128 ST4 SYNC static | 2: BN128 ST4 OVL token-uniform (TU)


class FA3(NamedTuple):
    pass


Route = (C1, SL, WV, WV9, FA3)


class Caps(NamedTuple):
    """What this process can run. `sl_geometry(cfg, max_tok, route) -> geometry | None` says whether an SL route's cluster
    can be co-scheduled (needs the built extension); `fa3` is True when SGLang's FA3 path is available."""
    ext: bool = True
    sl: bool = True
    fa3: bool = True
    sl_geometry: Optional[callable] = None


# ---- the table of tuned routes: (sliding, batch, q_len), page size 1, tp8 heads
TABLE = {
    # decode (q_len 1)
    (False, 1, 1): SL(2, 0, 8, NUM_SMS),    # full B1: 132 clusters of 2 CTAs + sl_merge
    (False, 16, 1): C1(5120, 32),           # full B16: 2 CTAs/SM waves of 5K-key chunks
    (False, 32, 1): C1(5120, 32),
    (True, 1, 1): SL(16, 0),                # sliding: one cluster per request (16 / 6 / 7 CTAs at B 1 / 16 / 32)
    (True, 16, 1): SL(6, 0, 8, 1, 1),
    (True, 32, 1): SL(7, 0, 8, 1, 1),
    # verify block (q_len 8)
    (False, 1, 8): WV9(NUM_SMS, 0),         # full B1: BN64 OVL, 132 splits, wv_merge
    (False, 16, 8): WV9(NUM_SMS, 2),        # full B16 / B32: token-uniform split over 132 CTAs + merge_tu
    (False, 32, 8): WV9(NUM_SMS, 2),
    (True, 1, 8): WV(33),                   # sliding B1: r4 wgmma kernel, 33 splits of the 2048-key window
    (True, 16, 8): WV9(8, 0),               # sliding B16 / B32: BN64 OVL, 128 // B splits + merge_t
    (True, 32, 8): WV9(4, 0),
}


def _tp8(cfg):
    return cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64


def _pow2(n):
    return n >= 1 and (n & (n - 1)) == 0


def heuristic_sl(batch, length):
    """Cluster size for sliding shapes outside the table (decode: 16 / 8 / 6 / 7 CTAs at batch <= 2 / 8 / 24 / more; verify:
    16 at batch <= 4, 8 up to 8, then the 16-warp variant). With 2 CTAs per SM only 30 clusters of 8, 32 of 7 and 39 of 6
    are co-resident on 132 SMs."""
    if batch <= 2:
        return SL(16, 0)
    if length == 1:
        return SL(8, 0) if batch <= 8 else (SL(6, 0) if batch <= 24 else SL(7, 0))
    if batch <= 8:
        return SL(16, 0) if batch <= 4 else SL(8, 0)
    return SL(6, 0, 16) if batch <= 16 else (SL(6, 0) if batch <= 24 else SL(7, 0))


def heuristic_c1(batch, window, span):
    """C1 chunk (keys per split) for decode outside the table (check ae957740's sweep).
    Sliding: about one CTA per SM. Full: the fewest waves of 2 CTAs per SM with ~5K-key chunks (5120 won at batch 16 and 32),
    sized from the longest span the page table holds so each request's partial last split still fits the wave (a wave that
    spills a few CTAs cost 13% at batch 32)."""
    unit, work = 128, batch * span
    if window:
        chunk = max(unit, -(-work // NUM_SMS))
    else:
        slots = 2 * NUM_SMS
        waves = max(1, round(work / (slots * 5120)))
        room = waves * slots - batch
        chunk = max(unit, -(-work // room)) if room > 0 else span
    return C1(-(-chunk // unit) * unit, 16)


def choose_route(cfg, max_tok, caps=Caps()):
    """The route for one step. cfg: the problem's config dict; max_tok: page_table.shape[1] * page_size."""
    batch, length, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    sliding = window > 0
    if not caps.ext or not _tp8(cfg) or not 1 <= length <= 8:
        return FA3()  # dp heads (128 / 16), q_len > 8, no build: SGLang's path
    span = min(max_tok, window) if sliding else max_tok
    pow2 = _pow2(page) and window <= 4096
    verify = length > 1

    route = None
    # 1. tuned table: exact (layer, batch, q_len) at page 1 and a span near the tuned one
    if page == 1 and SPAN_GUARD[0] <= span / TUNED_SPAN[sliding] <= SPAN_GUARD[1]:
        route = TABLE.get((sliding, batch, length))
    # 2. sliding verify with 16..40 requests: wv9 BN64 OVL, 128 // B splits (x1.05-1.08 at B16, x1.29 B32, x1.78 B40 vs SL)
    if route is None and sliding and verify and 16 <= batch <= 40 and pow2:
        route = WV9(128 // batch, 0)
    # 3. other sliding shapes: SL (decode at any batch, verify up to 40 requests)
    if route is None and sliding and pow2 and caps.sl and (not verify or batch <= 40):
        route = heuristic_sl(batch, length)
    # 4. full-layer verify: wv9 (B1: BN64 OVL 132 splits; B2-4: BN128 SYNC 128 // B splits; B5-32: TU), else FA3
    if route is None and not sliding and verify and pow2:
        if batch == 1:
            route = WV9(NUM_SMS, 0)
        elif batch <= 4:
            route = WV9(128 // batch, 1)
        elif batch <= 32:
            route = WV9(NUM_SMS, 2)
    if route is None and verify:
        return FA3()  # verify outside the table (B > 32 full, B > 40 or page not a power of two sliding, ...)
    # 5. decode outside the table: full layers on C1 (sliding decode that SL cannot take also lands here)
    if route is None:
        route = heuristic_c1(batch, window, span)

    # validity of the chosen route in this process
    if isinstance(route, SL) and (not caps.sl or not pow2 or (caps.sl_geometry and caps.sl_geometry(cfg, max_tok, route) is None)):
        return heuristic_c1(batch, window, span) if not verify else FA3()
    if isinstance(route, (WV, WV9)) and not pow2:
        return FA3()
    return route
