"""o10c: o10b + the attention track's F-c sliding route (problems/attention_decode/cand_r10_frozen_c.py, check
c1916cebcba54bb8 2.0150x, hash MATCH: sliding v32 25.99 -> 20.74 us): sliding verify B32 (T256s) on WV9 BN64 OVL s4
+ merge_t instead of SL v2 n7. Non-FUSE: the layer's _qkv_post_kernel writes q8 (RMSNorm + RoPE + E4M3) and the new
cache rows first, as for the full-layer WV9 routes; the WV9 main kernel handles the window (lo = seq + j - (window - 1))
and applies RoPE only in FUSE mode (not compiled here).
As in F-c, a sliding WV9 route needs merge_t (WV9 sliding with wv_merge is 0.69-0.70x of SL): _wv9_usable accepts a
window (<= 4096) only for a config carrying "t" with merge_t built; else the a9_s_fb route (the o9 SL v2 n7 route)
runs, and the a9 gate checks whichever route is taken.
usage: python make_o10c.py <cand_o10b_frozen.py> <out.py>"""
import sys

base_path, out_path = sys.argv[1:3]
s = open(base_path).read()


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


s = rep(s, '''    return (state.get("wv9") is not None and cfg["window"] == 0 and 1 <= cfg["q_len"] <= 8 and 1 <= ns <= 192''',
        '''    # o10c: sliding windows (<= 4096) only with merge_t ("t" + the combined build serving WV9), as attention F-c
    sld_ok = (cfg["window"] <= 4096 and len(wc) > 2 and wc[2] == "t" and _SWV["mod"] is not None
              and _WV9["mod"] is _SWV["mod"])
    return (state.get("wv9") is not None and (cfg["window"] == 0 or sld_ok) and 1 <= cfg["q_len"] <= 8 and 1 <= ns <= 192''')
old = "256: {'a9_f': ('wv9', (4, (128, 4, 2, 0, 0), 't'), 0)}}  # o10b: merge_t at T128f / T256f"
new = ("256: {'a9_f': ('wv9', (4, (128, 4, 2, 0, 0), 't'), 0), 'a9_s': ('wv9', (4, (64, 6, 2, 1, 0), 't'), 0), "
       "'a9_s_fb': ('sl2', (7, 0), 1)}}  # o10b: merge_t at T128f / T256f; o10c: T256s WV9 BN64 OVL s4 + merge_t")
s = rep(s, old, new)
open(out_path, "w").write(s)
print("wrote", out_path)
