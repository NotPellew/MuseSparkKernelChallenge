"""r11 freeze: cand_r10_frozen_fp.py (board, md5 ac1e5031) with its WV9 source replaced by the round-11 source
(r11/mk_wv9src.py: new consumer VAR bits; the board configs compile to IDENTICAL sm_90a SASS) compiled for the board
configs + the upgrades, and _run_wv9 mapping each board config to its upgrade when that config is compiled (else the
board config runs: same module, same code as the board). Routes, tables, merges, builds are otherwise unchanged.
usage: python r11/mk_r11frozen.py <board.py> <out.py> "<board cfg>=<new var>;..."   e.g. "128,4,2,1,32=928;64,6,2,1,0=896"
"""
import hashlib
import os
import subprocess
import sys

base_p, out_p, ups = sys.argv[1:4]
WIDE = 64 if "--wide64" in sys.argv else (40 if "--wide40" in sys.argv else 0)
here = os.path.dirname(os.path.abspath(__file__))
src = open(base_p).read()
assert hashlib.md5(src.encode()).hexdigest() == "ac1e5031f1d91b619799760d2c7c4988" or "--any-base" in sys.argv, "base changed"
up = {}
for item in ups.split(";"):
    a, v = item.split("=")
    c = tuple(int(x) for x in a.split(","))
    up[c] = c[:4] + (int(v),)
board_sm90 = [(64, 6, 2, 1, 0), (128, 4, 2, 0, 0), (128, 4, 2, 1, 32)]
board_emu = [(64, 3, 2, 1, 0), (128, 1, 2, 0, 0), (64, 3, 2, 1, 32)]


def emu(c):  # _cid9's local mapping
    bn, st, nld, mode, var = c
    if bn == 128:
        bn, st, mode = (128, 1, 0) if mode == 0 else (64, 3, mode)
    else:
        st = min(st, 3)
    return (bn, st, nld, mode, var)


sm90 = board_sm90 + [up[c] for c in board_sm90 if c in up]
emus = board_emu + [emu(up[c]) for c in board_sm90 if c in up]
fmt = lambda L: ";".join(", ".join(str(x) for x in c) for c in L)
head = "_WV9_CU = r'''"
assert src.count(head) == 1
i = src.index(head) + len(head)
j = src.index("'''", i)
open("/tmp/_r11_board_wv9.cu", "w").write(src[i:j])
subprocess.run([sys.executable, os.path.join(here, "mk_wv9src.py"), "/tmp/_r11_board_wv9.cu", "/tmp/_r11_wv9.cu",
                fmt(sm90) + "|" + fmt(emus)], check=True)
cu = open("/tmp/_r11_wv9.cu").read()
assert "'''" not in cu
src = src[:i] + cu + src[j:]


def rep(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)


src = rep(src, '''def _run_wv9(data, wc):
    ns, c = wc[0], wc[1]''', '''# r11 (r11/mk_r11frozen.py): consumer instruction cuts as WV9 VAR bits (r11/mk_wv9src.py), used in place of these
# board configs when compiled (else the board config itself runs: same module, identical SASS for the board configs)
_R11_UP = ''' + repr(up) + '''


def _r11_up(c, data):
    u = _R11_UP.get(tuple(c))
    if u is None or _WV9["mod"] is None:
        return c
    if u[4] & 4096 and not (data["k_cache"].numel() < 2**31 and data["v_cache"].numel() < 2**31):
        u = u[:4] + (u[4] & ~4096,)  # LD: 32-bit row offsets need both caches < 2^31 bytes (a shape property)
    if "cfgs" not in _WV9:
        _WV9["cfgs"] = set(int(x) for x in _WV9["mod"].wv9_cfgs())
    return u if _cid9(u) in _WV9["cfgs"] else c


def _run_wv9(data, wc):
    ns, c = wc[0], _r11_up(wc[1], data)''')
names = {64: "DR", 128: "LZ", 256: "TS", 512: "DS", 1024: "LZW", 2048: "TR", 4096: "LD", 8192: "TM"}
desc = ", ".join(f"{c} -> VAR {u[4]} ({'+'.join(n for b, n in names.items() if u[4] & b)})" for c, u in up.items())
src = rep(src, """TUNE (check runs only): at import, time candidate configs""",
          """r11 (r11/mk_r11frozen.py, labs R11-1 9e77d0a3 / R11-2 e1d4839b / R11-3 1433c34d): WV9 instruction cuts as config VAR bits, """ + desc + """.
TS = row sum on the tensor core (PV m64n72k32 against V^T + a constant ones row: l = O[:, 64], the sum of the E4M3 P
actually multiplied, rescaled with O); DS = wgmma descriptors from 16-byte unit addresses (identical descriptor bits);
TR = the V^T transposer's per-unit index math hoisted (identical addresses); LD = loader 32-bit row byte offsets
(identical addresses; only when both caches are < 2^31 bytes). Bits 64 / 128 / 1024 (DR / LZ / LZW: vote-based
deferred rescale / lazy max) measured 2-3% slower and are not compiled for any route; TM = tree max per row
(bit-identical, shorter dependency chain). Full-layer verify at 33..""" + str(WIDE) + """ requests now on WV9 static SYNC +
merge_t (was FA3 h128).

TUNE (check runs only): at import, time candidate configs""")
if WIDE:  # full-layer verify at 33..WIDE requests on WV9 static SYNC, 132 // B splits + merge_t
    src = rep(src, """             ("wv9", (132, (128, 4, 2, 1, 32), "t")) if (b <= 32 and _mt_ok()) else None)""",
              """             ("wv9", (132, (128, 4, 2, 1, 32), "t")) if (b <= 32 and _mt_ok()) else
             # r11: 33..""" + str(WIDE) + """ requests (TU scans <= 32): BN128 SYNC, 132 // B splits + merge_t (labs R11-2 e1d4839b /
             # R11-3 1433c34d vs h128: x1.30 B40 c50K, x1.72 B36 c80K, x1.30 B40 c80K, x1.58 B48 c50K, x1.37 B64 c20K);
             # larger batches keep h128
             ("wv9", (132 // b, (128, 4, 2, 0, 0), "t")) if (b <= """ + str(WIDE) + """ and _mt_ok()) else None)""")
src = rep(src, """try:
    _init()
except Exception as _e:  # noqa: BLE001
    print(f"[init] {type(_e).__name__}: {_e}", flush=True)
""", """try:
    _init()
except Exception as _e:  # noqa: BLE001
    print(f"[init] {type(_e).__name__}: {_e}", flush=True)
if torch.cuda.is_available() and _WV9["mod"] is not None:
    _WV9.setdefault("cfgs", set(int(x) for x in _WV9["mod"].wv9_cfgs()))
    print("[r11] WV9 upgrades: " + "; ".join(f"{c} -> {u[4]} {'ok' if _cid9(u) in _WV9['cfgs'] else 'MISSING'}"
                                             for c, u in _R11_UP.items()), flush=True)
""")
open(out_p, "w").write(src)
print("wrote", out_p, "md5", hashlib.md5(src.encode()).hexdigest(), "cfgs", fmt(sm90))
