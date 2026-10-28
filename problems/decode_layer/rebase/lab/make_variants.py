"""Dev-only decomposition variants of cand_vj_h1b.py (never submitted): which part of h1 costs time.
  v_nofence : K2 fences compiled out (MoE macro no-op, sk2 / attention fence lines removed), ext names np1nf_
  v_nocoop  : cooperative attribute off (moe sweep and attention self-test start at mode 0)
  v_tune    : NP_TUNE = True (vjeux's live tuner instead of the frozen picks)
"""
import pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
h1b = (HERE.parent / "cand_vj_h1b.py").read_text()

def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x {a[:70]!r}")
    return s.replace(a, b)

v = h1b
v = must(v, '#define NP_WAR_FENCE() asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory")', '#define NP_WAR_FENCE() do {} while (0)')
v = must(v, 'asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");   // NotPellew h1 K2', '/* nofence */   // NotPellew h1 K2', 4)
v = must(v, '          fence_proxy_async();   // NotPellew h1 K2: page-index', '          /* nofence */   // NotPellew h1 K2: page-index')
v = v.replace('name=f"np1_', 'name=f"np1nf_')
(HERE / "v_nofence.py").write_text(v)

v = h1b
v = must(v, "        for mode in (1, 2, 0):\n            ext.okc_set_coop(mode)", "        for mode in (0,):\n            ext.okc_set_coop(mode)")
v = must(v, "    for mode in (1, 2, 0):\n        NP_ATT_COOPL = mode", "    for mode in (0,):\n        NP_ATT_COOPL = mode")
v = must(v, "NP_MOE_COOP = 1 ", "NP_MOE_COOP = 0 ")
v = v.replace('name=f"np1_', 'name=f"np1nc_')
(HERE / "v_nocoop.py").write_text(v)

v = must(h1b, "NP_TUNE = False\n", "NP_TUNE = True\n")
(HERE / "v_tune.py").write_text(v)
print("ok")
