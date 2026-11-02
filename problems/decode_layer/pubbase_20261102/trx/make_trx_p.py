"""Generate cand_trx_p2.py (portable, v2 = G3 review fixes B1/B2) from cand_trx_orig.py (verbatim trxphxle decode file).

Team NotPellew, 2026-11-02. Pure text patcher: every anchor must occur exactly once; the source md5 is asserted.
Never imports or executes the candidate. Usage:  python3 -I make_trx_p.py
Stage 1 rebuilds cand_trx_p.py IN MEMORY (md5 asserted == P_MD5, the reviewed/BLOCKED file) and never writes it;
stage 2 applies V2_EDITS (empty-route WGS guards + global async-proxy fences) and writes cand_trx_p2.py only.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cand_trx_orig.py")
DST = os.path.join(HERE, "cand_trx_p2.py")
P_PATH = os.path.join(HERE, "cand_trx_p.py")   # read-only reference (never written)
P_MD5 = "fe8f62f2a77fd5fdcea1367f3ebad804"
SRC_MD5 = "340f93eb6d775a611de495f4cf06bf8b"

HEADER = """# okc: problem=muse_decode_layer
# ---- BEGIN NOTPELLEW MODIFICATION NOTICE (Apache-2.0 section 4(b)) ----
# Source: https://github.com/trxphxle/okc-2026-muse-kernels, commit 72db638fa2718bc0ea5645fdd5c52a5511594579
#   (pushed 2026-10-31 10:57 UTC), file kernels/decode_layer.py (sha256 053dbacc...c086, their ranked job
#   e332b777510d4174, 2.1756x). License: Apache-2.0 (repo LICENSE); upstream notices below are kept unchanged.
# Modified by team NotPellew (2026-11-02) for serving portability (SGLang TP8/EP8). Changes, all marked "NotPellew":
#   P1 (B3, one MoE weight layout per layer): _ma_prepare keeps only the WGS copy (KPERM3, as upstream) plus scalars,
#      the other agent slots are 16-byte placeholders the WGS build never reads; the final _moe(M, state) runs a WGS
#      build at every T (main; b4 at 16 < T <= 32 as upstream) instead of the tiny/tiny2/mid builds; the unused
#      w13q/w13s/w2q/w2s repack is no longer built; a layer whose scale bytes fail the PRMT check (no WGS build)
#      keeps SGLang's Marlin bank as its only layout (as our rnx6w marlin_only). NP_ONE_LAYOUT = False restores upstream.
#   P2 (N2b, no norm statistics from columns the TP all-gather fills): at T <= 8 the unpooler output is this GPU's
#      1024-column slice; the SL tile/cluster paths precompute boundary 2's next-norm sum over columns >= 1024 in
#      boundary 1 ("tail"), and the graft b2s kernel computes those columns before its wait, both assuming the
#      all-gather leaves zeros there (true only in the harness). Both are disabled; T <= 8 boundary 2 runs the
#      parametric _boundary2(NU) (all work after the wait; NU = 8192 once the all-gather is in). NP_AG_TAIL = True
#      restores upstream.
#   No other change: kernels, picks, tuners, precision and PDL chain are byte-identical otherwise.
# ---- END NOTPELLEW MODIFICATION NOTICE ----
"""

EDITS = [
    # ---- constants (module level, read at call time) ----
    ("consts",
     "PIN_PICK = {(1, \"un\"): \"bfp\", (8, \"un\"): \"bfp\", (8, \"o\"): \"bfp\", (32, \"o\"): \"bfp\", (32, \"pr\"): \"bfp\",\n"
     "            (128, \"qkv\"): True, (256, \"qkv\"): True}\n",
     "PIN_PICK = {(1, \"un\"): \"bfp\", (8, \"un\"): \"bfp\", (8, \"o\"): \"bfp\", (32, \"o\"): \"bfp\", (32, \"pr\"): \"bfp\",\n"
     "            (128, \"qkv\"): True, (256, \"qkv\"): True}\n"
     "# NotPellew P1 (B3): one MoE weight layout per layer (WGS copy only; Marlin bank only when PRMT is rejected).\n"
     "NP_ONE_LAYOUT = True\n"
     "# NotPellew P2 (N2b): False = no boundary-2 work on the T <= 8 columns that the TP all-gather fills in serving.\n"
     "NP_AG_TAIL = False\n"),
    # ---- P1: no unused w13q/w2q repack (a fifth expert layout nothing reads) ----
    ("p1_repack",
     "    st[\"w13q\"] = _repack_q(weights[\"w13\"].view(torch.uint8), True)\n"
     "    st[\"w13s\"] = _repack_s(weights[\"w13_sf\"].view(torch.uint8), True)\n"
     "    st[\"gs13\"] = weights[\"w13_gs\"].float().contiguous()\n"
     "    st[\"w2q\"] = _repack_q(weights[\"w2\"].view(torch.uint8), False)\n"
     "    st[\"w2s\"] = _repack_s(weights[\"w2_sf\"].view(torch.uint8), False)\n"
     "    st[\"gs2\"] = weights[\"w2_gs\"].float().contiguous()\n",
     "    if not NP_ONE_LAYOUT:   # NotPellew P1: unused repack (no consumer in this file); one layout keeps it out\n"
     "        st[\"w13q\"] = _repack_q(weights[\"w13\"].view(torch.uint8), True)\n"
     "        st[\"w13s\"] = _repack_s(weights[\"w13_sf\"].view(torch.uint8), True)\n"
     "    st[\"gs13\"] = weights[\"w13_gs\"].float().contiguous()\n"
     "    if not NP_ONE_LAYOUT:\n"
     "        st[\"w2q\"] = _repack_q(weights[\"w2\"].view(torch.uint8), False)\n"
     "        st[\"w2s\"] = _repack_s(weights[\"w2_sf\"].view(torch.uint8), False)\n"
     "    st[\"gs2\"] = weights[\"w2_gs\"].float().contiguous()\n"),
    # ---- P1: PRMT-rejected layer -> Marlin bank is its one layout ----
    ("p1_bank",
     "        st[\"bank\"] = None  # Native experts cover supported shapes; omit unused Marlin packing.\n"
     "    except Exception as ex:  # noqa: BLE001  (local GPUs without sgl_kernel: fall back to our own kernels)\n"
     "        print(\"fallback (no sgl_kernel/sglang):\", repr(ex)[:200])\n",
     "        st[\"bank\"] = None  # Native experts cover supported shapes; omit unused Marlin packing.\n"
     "    except Exception as ex:  # noqa: BLE001  (local GPUs without sgl_kernel: fall back to our own kernels)\n"
     "        print(\"fallback (no sgl_kernel/sglang):\", repr(ex)[:200])\n"
     "    if NP_ONE_LAYOUT and not st[\"ma_sfx\"]:\n"
     "        # NotPellew P1: scale bytes outside the PRMT range -> no WGS build (it needs the PRMT decode) and _ma_prepare\n"
     "        # built no agent layout; SGLang's Marlin bank is this layer's only expert layout (rnx6w marlin_only).\n"
     "        st[\"bank\"] = _marlin_bank(weights)\n"
     "        st[\"ma_ok\"] = False\n"),
    # ---- P1: _ma_prepare keeps one layout ----
    ("p1_ma_prepare",
     "    lut = (lut | (lut << 16)).to(torch.int32)\n"
     "    st[\"ma_w\"] = [torch.cat(wA), torch.cat(sA), weights[\"w13_gs\"].float().contiguous(),\n",
     "    lut = (lut | (lut << 16)).to(torch.int32)\n"
     "    if NP_ONE_LAYOUT:\n"
     "        # NotPellew P1 (B3): only what the WGS build reads (w[2], w[5], w[6], w[7], w[12], w[13]); the packed /\n"
     "        # fat-order / unit-order slots are placeholders. No agent layout at all when PRMT is rejected (Marlin bank).\n"
     "        ph = torch.zeros(16, dtype=torch.uint8, device=dev)\n"
     "        w = [ph] * 14\n"
     "        if st.get(\"ma_sfx\"):\n"
     "            w[2], w[5] = weights[\"w13_gs\"].float().contiguous(), weights[\"w2_gs\"].float().contiguous()\n"
     "            w[6], w[7] = lut.contiguous(), weights[\"post_expert_norm\"].contiguous()  # bf16; kernel forms 1 + w\n"
     "            w[12] = torch.cat([_wgs_copy(weights[\"w13\"][e].view(torch.uint8), weights[\"w13_sf\"][e], _kperm_rows(rowsA))\n"
     "                               for e in range(32)])\n"
     "            w[13] = torch.cat([_wgs_copy(weights[\"w2\"][e].view(torch.uint8), weights[\"w2_sf\"][e], rowsB)\n"
     "                               for e in range(32)])\n"
     "        st[\"ma_w\"] = w\n"
     "        st[\"ma_scratch\"] = [_guarded(t) for t in _ma_make_scratch(dev)]\n"
     "        return\n"
     "    st[\"ma_w\"] = [torch.cat(wA), torch.cat(sA), weights[\"w13_gs\"].float().contiguous(),\n"),
    ("p1_ma_prepare_pack",
     "    wA, sA, wB, sB = [], [], [], []\n"
     "    for e in range(32):\n"
     "        wA.append(_pack_codes(weights[\"w13\"][e].view(torch.uint8), rowsA))\n",
     "    wA, sA, wB, sB = [], [], [], []\n"
     "    for e in range(0 if NP_ONE_LAYOUT else 32):   # NotPellew P1: the packed copies are not kept\n"
     "        wA.append(_pack_codes(weights[\"w13\"][e].view(torch.uint8), rowsA))\n"),
    # ---- P1: WGS build at every T ----
    ("p1_moe",
     "    sfx = tuple(state[\"ma_sfx\"])\n"
     "    if M is not None and MOE_TINY_DEFINES and M <= MOE_TINY_MAX_M:\n"
     "        key, defines = \"tiny\", MOE_TINY_DEFINES\n"
     "    elif M is not None and MOE_TINY2_DEFINES and M <= MOE_TINY2_MAX_M and (sfx or \"-DOKC_WGS=1\" not in tuple(MOE_TINY2_DEFINES)):\n"
     "        key, defines = \"tiny2\", MOE_TINY2_DEFINES\n"
     "    elif M is not None and MOE_MID_DEFINES and M <= MOE_MID_MAX_M:\n",
     "    sfx = tuple(state[\"ma_sfx\"])\n"
     "    small = not (NP_ONE_LAYOUT and sfx)   # NotPellew P1: tiny/tiny2/mid read the unit-order layout; WGS only\n"
     "    if M is not None and small and MOE_TINY_DEFINES and M <= MOE_TINY_MAX_M:\n"
     "        key, defines = \"tiny\", MOE_TINY_DEFINES\n"
     "    elif M is not None and small and MOE_TINY2_DEFINES and M <= MOE_TINY2_MAX_M and (sfx or \"-DOKC_WGS=1\" not in tuple(MOE_TINY2_DEFINES)):\n"
     "        key, defines = \"tiny2\", MOE_TINY2_DEFINES\n"
     "    elif M is not None and small and MOE_MID_DEFINES and M <= MOE_MID_MAX_M:\n"),
    # ---- P2: no b2s (pre-wait work on the all-gather columns) ----
    ("p2_b2s",
     "        if post and width == 1024 and nu == 1024:\n"
     "            _graft_b2_module().b2s(",
     "        if NP_AG_TAIL and post and width == 1024 and nu == 1024:   # NotPellew P2: else _boundary2(NU)\n"
     "            _graft_b2_module().b2s("),
    # ---- P2: no SL cluster / SL tile paths (boundary-1 "tail" sum over the all-gather columns) ----
    ("p2_sl_cluster",
     "    if T in SL_CLUSTER_CONFIG and 'graft' in state and state.get('compose_graft_enabled', {}).get(T, True):\n"
     "        return _sl_cluster_after_attention(data,state,o_in,gate,T)\n",
     "    if NP_AG_TAIL and T in SL_CLUSTER_CONFIG and 'graft' in state and state.get('compose_graft_enabled', {}).get(T, True):  # NotPellew P2\n"
     "        return _sl_cluster_after_attention(data,state,o_in,gate,T)\n"),
    ("p2_sl_tile",
     "    if T in SL_TILE_CONFIG and 'graft' in state and state.get('compose_graft_enabled', {}).get(T, True):\n"
     "        return _sl_tile_after_attention(data,state,o_in,gate,T)\n",
     "    if NP_AG_TAIL and T in SL_TILE_CONFIG and 'graft' in state and state.get('compose_graft_enabled', {}).get(T, True):  # NotPellew P2\n"
     "        return _sl_tile_after_attention(data,state,o_in,gate,T)\n"),
]


# ---------------------------------------------------------------------------------------------------------------------
# v2 (G3 review REVIEW_sol.md, B1 + B2). Applied to the in-memory cand_trx_p.py text; anchors are multi-line (real newlines)
# so they cannot match the escaped one-line _MA_ALT_SRCS['moe_helper0'] string (a non-WGS source: OKC_WGS defaults to 0).
# ---------------------------------------------------------------------------------------------------------------------
FENCE = r'asm volatile("fence.proxy.async.global;\n" ::: "memory");'
V2_HEADER_OLD = "#   No other change: kernels, picks, tuners, precision and PDL chain are byte-identical otherwise.\n"
V2_HEADER_NEW = (
    "#   P3 (v2, G3 review B1+B2 of cand_trx_p.py fe8f62f2): (B1) WGS stage ranges for a layer with no local-expert job (nj == 0):\n"
    "#      wgs_ranges/wgs_range return empty ranges and zero totals before any stage search (no read of unwritten S.jC[0], no\n"
    "#      cost-table index of -1), wgs_split returns g0 for an empty range (no signed left shift of -1); all barriers/flags stay.\n"
    "#      (B2) fence.proxy.async.global: every xA writer (gather) and every xB writer (phase-A epilogue, direct and split-unit\n"
    "#      finish) before the release that publishes it; the x producer after its acquire, before the cp.async.bulk global read.\n"
    "#   No other change: kernels, picks, tuners, precision and PDL chain are byte-identical otherwise.\n")

V2_EDITS = [
    # ---- B1: wgs_split on an empty range ----
    ("v2_split",
     "__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {\n"
     "  const int ue = ((g1 - 1) >> 4) << 4;",
     "__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {\n"
     "  if (g1 <= g0) return g0;  // NotPellew v2 (B1): empty range (nj == 0 or an empty CTA share): no signed shift of g1 - 1 < 0\n"
     "  const int ue = ((g1 - 1) >> 4) << 4;"),
    # ---- B1: wgs_range / wgs_ranges on nj == 0 ----
    ("v2_range",
     "__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {\n"
     "  const uint32_t tot = pb ? S.wtotB : S.wtot;\n",
     "__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {\n"
     "  if (nj == 0) { g0 = g1 = 0; return; }  // NotPellew v2 (B1): no job: no stage_at search (it reads S.jC[0], never written)\n"
     "  const uint32_t tot = pb ? S.wtotB : S.wtot;\n"),
    ("v2_ranges",
     "  const int nj = S.njF + S.njS;\n"
     "  wgs_prefix(S, nj);\n"
     "  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);\n",
     "  const int nj = S.njF + S.njS;\n"
     "  if (nj == 0) {  // NotPellew v2 (B1): no local-expert job on this rank: empty ranges, zero totals (CTA-uniform)\n"
     "    S.wgr[0] = S.wgr[1] = S.wgr[2] = S.wgr[3] = 0;\n"
     "    S.wtot = S.wtotB = 0u;\n"
     "    S.wcp[0] = S.wcpB[0] = 0;\n"
     "    return;\n"
     "  }\n"
     "  wgs_prefix(S, nj);\n"
     "  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);\n"),
    # ---- B2: xA writers (gather): fence after the generic stores, before the CTA barrier + release ----
    ("v2_fence_gather",
     "      if (d[k]) *d[k] = v[k];\n"
     "  }\n"
     "  CTA_SYNC();\n"
     "  if (tid == 0) {  // count this CTA's rows per job",
     "      if (d[k]) *d[k] = v[k];\n"
     "  }\n"
     "  " + FENCE + "  // NotPellew v2 (B2): every xA writer: generic stores -> async-proxy reads (before barrier + xready release)\n"
     "  CTA_SYNC();\n"
     "  if (tid == 0) {  // count this CTA's rows per job"),
    # ---- B2: x producer, phase A: fence after the xready acquire (once per job), before the bulk read ----
    ("v2_fence_xprod_A",
     "        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered\n",
     "        if (!pb && !(OKC_WGSX & 8)) {  // every row gathered\n"
     "          while (ld_acquire(p.xready + j) < npad) __nanosleep(32);\n"
     "          " + FENCE + "  // NotPellew v2 (B2): acquired xA publication -> cp.async.bulk\n"
     "        }\n"),
    # ---- B2: x producer, phase B: fence after each doneAs acquire (one per stage), before the bulk read ----
    ("v2_fence_xprod_B",
     "      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\n",
     "      if (pb && !(OKC_WGSX & 8)) {\n"
     "        while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32);\n"
     "        " + FENCE + "  // NotPellew v2 (B2): acquired xB publication -> cp.async.bulk\n"
     "      }\n"),
    # ---- B2: xB writers, deferred whole-unit/direct path (kind 1): fence before the warpgroup barrier + doneAs release ----
    ("v2_fence_flush_k1",
     "  asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
     "  if (pd.kind == 1) {\n",
     "  if (!PB && pd.kind == 1) " + FENCE + "  // NotPellew v2 (B2): every xB writer (direct unit): before the barrier + release\n"
     "  asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
     "  if (pd.kind == 1) {\n"),
    # ---- B2: xB writers, split-unit completion (finisher / last arriver): fence before the barrier + doneAs release ----
    ("v2_fence_flush_fin",
     "  if (!PB) {\n"
     "    asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
     "    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(p.doneAs + j * 16 + (ub >> 1)), \"r\"(1) : \"memory\");\n"
     "  }\n",
     "  if (!PB) {\n"
     "    " + FENCE + "  // NotPellew v2 (B2): every xB writer (split-unit finish): before the barrier + release\n"
     "    asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
     "    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(p.doneAs + j * 16 + (ub >> 1)), \"r\"(1) : \"memory\");\n"
     "  }\n"),
]


def apply_edits(s, edits):
    for name, old, new in edits:
        n = s.count(old)
        assert n == 1, f"{name}: anchor occurs {n} times"
        s = s.replace(old, new, 1)
    return s


def build_p(raw):
    s = raw.decode("utf-8")
    first = "# okc: problem=muse_decode_layer\n"
    assert s.startswith(first), "first line"
    s = apply_edits(s, EDITS)
    return HEADER + s[len(first):]


def main():
    raw = open(SRC, "rb").read()
    md5 = hashlib.md5(raw).hexdigest()
    assert md5 == SRC_MD5, f"source md5 {md5} != {SRC_MD5}"
    p = build_p(raw)
    pm = hashlib.md5(p.encode("utf-8")).hexdigest()
    assert pm == P_MD5, f"in-memory cand_trx_p {pm} != {P_MD5}"
    if os.path.exists(P_PATH):  # read-only cross-check: the file on disk is untouched and equals the rebuild
        assert hashlib.md5(open(P_PATH, "rb").read()).hexdigest() == P_MD5, "cand_trx_p.py on disk changed"
    assert p.count(V2_HEADER_OLD) == 1, "header anchor"
    p2 = apply_edits(p.replace(V2_HEADER_OLD, V2_HEADER_NEW, 1), V2_EDITS)
    assert DST != P_PATH
    open(DST, "w", encoding="utf-8").write(p2)
    print("wrote", DST, hashlib.md5(p2.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
