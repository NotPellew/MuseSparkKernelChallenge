"""lskc window-position guard: a matrix whose best window puts the placeholder exponent 2Q-127 outside [-100, 0] keeps
plain BF16 (both lzk and lskc); in range -> packs. usage: gpurun python guard_test.py <cand.py>"""
import importlib.util, os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
import mock_libs
mock_libs.install()
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
g = torch.Generator(device="cuda").manual_seed(3)
base = torch.randn((256, 1024), generator=g, device="cuda") / 32.0
fails = 0
for p2 in (-120, -100, -90, -60, -20, 0, 8, 20, 40, 60):
    w = (base * 2.0 ** p2).to(torch.bfloat16)
    lc, why = mod._lskc_pack(w)
    enc, whyz = mod._lzk_encode(w)
    q = None if lc is None else lc["q"]
    e = None if lc is None else 2 * q - 127
    want_ok = True
    # expected window: most exponents within ~[-12, +3] of 2^p2 / 32 -> placeholder ~ 2^(p2 - 5 - 14)
    print(f"scale 2^{p2:4d}: lskc {'packed q=%d 2q-127=%d' % (q, e) if lc is not None else 'PLAIN (' + why + ')'} | "
          f"lzk {'packed q=%d' % enc['q'] if enc is not None else 'PLAIN (' + whyz + ')'}")
    if lc is not None and not (-100 <= e <= 0):
        print("  FAIL: lskc packed outside the window guard"); fails += 1
    if (lc is None) != (enc is None):
        print("  NOTE: lskc / lzk disagree")
    if lc is None and why.startswith("window") is False and abs(p2) < 60:
        print("  FAIL: unexpected plain"); fails += 1
print("GUARD OK" if not fails else f"GUARD {fails} FAIL")
sys.exit(1 if fails else 0)
