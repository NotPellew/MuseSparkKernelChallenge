"""Generate cand_hard3_pf3.py from cand_hard3_pf2.py (team NotPellew, 2026-11-02). Sol REVIEW2_sol_pf2.md B1 / B2.

B1  Role-split CTA barrier (synccheck "Divergent thread(s) in block", hard3 attn_kernel<8,true,0>+0x153a0): in the
    warp-specialized flat kernels (Cfg::WS: attn_kernel<1,true,0> and <8,true,0>) producer and consumer warps run
    separately inlined segment() copies, and three CTA-wide __syncthreads() (bar.sync 0 = barrier.sync.aligned, which
    PTX requires to be one common instruction across the CTA) are reached from different instructions per role:
      segment start (both roles' copies), producer segment end, consumer segment end.
    They become the NON-aligned `barrier.sync 0` (same barrier, all-threads count, membar.cta ordering; PTX allows
    threads to execute different barrier.sync instructions). Only under Cfg::WS: the per-request kernels, where every
    thread runs one copy, keep __syncthreads (the consumer-end site is shared code, so it is split with if constexpr).
    Barrier audit (FIXES_pf3.md): no other CTA-wide barrier and no named barrier is reached from role-divergent copies
    (named barriers 1 = consumers, 2 = producers, 3+wg = one warpgroup; the 5 / 6 TURN pair is compiled out).
B2  G2 rewritten from the kernels' int32 index expressions (padded split endpoints, tile overshoot, cooperative
    numerator, flat prefix sums); see _fits.
Run:  python3 -I problems/attention_decode/finalpush_20261102/make_hard3_pf3.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "cand_hard3_pf2.py")
BASE_MD5 = "10435b1cf10c0b528166645dfe8b664e"
OUT = os.path.join(HERE, "cand_hard3_pf3.py")

HDR_ANCHOR = "#   load_inline name okc_attn_v298h3pf2.\n"
HDR = HDR_ANCHOR + '''# ---- hard3_pf3 (make_hard3_pf3.py from hard3_pf2 md5 10435b1c), Sol's pf2 review B1 / B2:
#   B1 the warp-specialized flat kernels' three role-split CTA barriers (segment start in both role copies, producer
#      end, consumer end) use the non-aligned `barrier.sync 0` instead of __syncthreads (bar.sync 0 is aligned: PTX
#      requires one common instruction across the CTA; the roles reach it from different inlined copies).
#   B2 _fits bounds every int32 key-space intermediate of the plans (padded split endpoints, tile overshoot,
#      cooperative numerator, flat prefix sums), not only the key total.
#   load_inline name okc_attn_v298h3pf3.
'''

EDITS = [
    (HDR_ANCHOR, HDR),
    ('        name=f"okc_attn_v298h3pf2{tag}_{arch}",\n',
     '        name=f"okc_attn_v298h3pf3{tag}_{arch}",\n'),
    # B1 helper, next to csync
    ("template <bool WS, int NT>\n__device__ __forceinline__ void csync() {\n",
     "// NotPellew pf3 B1: CTA-wide barrier 0 in the NON-aligned PTX form, for the warp-specialized flat kernels whose\n"
     "// producer and consumer warps reach one barrier generation from different inlined segment() copies. bar.sync\n"
     "// (__syncthreads) is barrier.sync.aligned: all threads of the CTA must execute the same instruction. barrier.sync\n"
     "// without .aligned allows different instructions per thread; same barrier 0, all-threads count, and the same\n"
     "// membar.cta-like memory ordering among the participating threads.\n"
     "__device__ __forceinline__ void cta_sync_nonaligned() { asm volatile(\"barrier.sync 0;\\n\" ::: \"memory\"); }\n"
     "template <bool WS, int NT>\n__device__ __forceinline__ void csync() {\n"),
    # B1 site 1: segment start (inside if constexpr (WS); compiled into both role copies)
    ("        mbar_fence_init();\n      }\n      __syncthreads();\n    }\n    if constexpr (ROLE == 1) {\n",
     "        mbar_fence_init();\n      }\n"
     "      cta_sync_nonaligned();   // NotPellew pf3 B1: both roles' copies of this barrier (was __syncthreads)\n"
     "    }\n    if constexpr (ROLE == 1) {\n"),
    # B1 site 2: producer segment end
    ("        cp_wait<0>();\n        __syncthreads();   // matches the consumers' end-of-segment barrier\n",
     "        cp_wait<0>();\n"
     "        cta_sync_nonaligned();   // matches the consumers' end-of-segment barrier (NotPellew pf3 B1: non-aligned)\n"),
    # B1 site 3: consumer segment end (shared with the per-request kernels: only the WS instantiation changes)
    ("  if constexpr (CONT) csync<WS, NT>();   // consumers' shared memory is reused by the next segment\n"
     "  else __syncthreads();                   // shared memory is reused by the next segment\n",
     "  if constexpr (CONT) csync<WS, NT>();   // consumers' shared memory is reused by the next segment\n"
     "  else if constexpr (WS) cta_sync_nonaligned();   // NotPellew pf3 B1: the producers' matching barrier is another instruction\n"
     "  else __syncthreads();                   // shared memory is reused by the next segment\n"),
    # B2: G2 rewritten
    ("    # NotPellew pf2 G2: the kernels index keys in int32 (flat prefix sums over all requests plus (B - 1) * SEGK\n"
     "    # virtual keys, SEGK <= 600; per-request seq + L and split * chunk). Bound the keys the page table can describe.\n"
     "    keys = cfg[\"batch\"] * (data[\"page_table\"].shape[1] * cfg[\"page_size\"] + cfg[\"q_len\"]) + (cfg[\"batch\"] - 1) * 600\n"
     "    return (data[\"qkv\"].numel() < (1 << 31) and data[\"page_table\"].numel() < (1 << 31) and out_elems < (1 << 31)\n"
     "            and keys < (1 << 31))\n",
     "    # NotPellew pf3 B2 (replaces pf2's G2): the kernels carry key positions in int32. With K = max_pages * P (every\n"
     "    # request's seq + L <= K) and N >= every plan's n_splits (2 * SMs; _TUNED's 252), the largest intermediates are:\n"
     "    #   per request (segment / split code): n_keys + 63, n_keys + n_splits - 1, ntl << 6 and the padded split\n"
     "    #   endpoint start + chunk <= K + 63 + 128 * N; tile positions start + y * 64 + row past the last tile\n"
     "    #   (issue_idx / ws_patch / segment, guarded loads) <= K + 64 * (2 * STAGES + 2) <= K + 1152; the cooperative\n"
     "    #   numerator n_keys + chunk - 1 <= 2 * K + 191 (chunk <= (K + 63) / n_splits + 128) -> 2 * K + 128 * N + 4096\n"
     "    #   flat (full layer, 1 < B <= 64): prefix sums cum[b], T = cum[B] + (B - 1) * SEGK (SEGK <= 600), the virtual\n"
     "    #   map cum[b] + b * SEGK and the int shares (c * T) / G <= T -> B * K + (B - 1) * 600 + 4096\n"
     "    K = data[\"page_table\"].shape[1] * cfg[\"page_size\"]\n"
     "    N = max(2 * _num_sms(data[\"qkv\"].device), 1024)\n"
     "    flat = not cfg[\"window\"] and cfg[\"batch\"] > 1\n"
     "    keys_ok = 2 * K + 128 * N + 4096 < (1 << 31) and (not flat or cfg[\"batch\"] * K + (cfg[\"batch\"] - 1) * 600 + 4096 < (1 << 31))\n"
     "    return (data[\"qkv\"].numel() < (1 << 31) and data[\"page_table\"].numel() < (1 << 31) and out_elems < (1 << 31)\n"
     "            and keys_ok)\n"),
]


def main():
    src = open(BASE, encoding="utf-8").read()
    md5 = hashlib.md5(src.encode("utf-8")).hexdigest()
    if md5 != BASE_MD5:
        sys.exit(f"base md5 {md5} != {BASE_MD5}")
    for old, new in EDITS:
        n = src.count(old)
        if n != 1:
            sys.exit(f"anchor count {n} != 1: {old[:80]!r}")
        src = src.replace(old, new, 1)
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; refusing to overwrite")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(src)
    print("wrote", OUT, hashlib.md5(src.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
