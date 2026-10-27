
# ---- r20e lab (small-batch round, check only): cand_r20e_lab.py = cand_r20_fc.py + r20/r20d_post.py + this post.
# Timed = r19_fc's path (r20d's WS_TABLE = {}); the r20d lab machinery times FULL entries vs B (paired, graph replay,
# cold L2, 5 routings x 3 rounds x 2 orders) on the fc engine (consumer WAR fence + cooperative fused launch).
# Questions:
#   (1) Fh (KS1 KPS4 S4 NT32, bucket 128/256's winner, a bs32 tie in r20d) was never timed below bs32: bs 8 / 12 / 16 / 24,
#       and the rest of bucket 32 (bs 48 / 64);
#   (2) bigger stages at KS2 (bs32: KPS4 beat KPS2 by ~5 us): Fm = KS2 KPS4 S3, Fn = KS2 KPS4 S4 (229.5 KB fixed:
#       skipped where it does not fit), vs r20d's bs16 best FeE (KS2 KPS2 S6, EP 1);
#   (3) NT64 at the big buckets (an expert with > 32 tokens re-streams its weights once per 32-token chunk under NT32):
#       Fp = KS1 KPS2 S6 NT64, Fq = KS1 KPS4 S3 NT64, vs Fh at bs 128 / 181 / 256 / 362 (and H = r19_fc's hybrid).
LAB_WS.update({
    "Fm": ("F", (4, 2, 4, 3, 16, 1, 0, 2)),
    "Fn": ("F", (4, 2, 4, 4, 16, 1, 0, 2)),
    "Fp": ("F", (4, 1, 2, 6, 64, 1, 0, 2)),
    "Fq": ("F", (4, 1, 4, 3, 64, 1, 0, 2)),
})
#   (4) routing skew (nearby-route audit H8: bs256 dist=skewed was 1.019x on r18_fb's board path): bs 255 and 127 run the
#       reference generator's "skewed" routing (a few hot experts take most tokens; 255 / 127 stand in for 256 / 128 so
#       the normal-routing rows keep their sizes). Entries: B, H = r19_fc's hot / cold hybrid (hot experts on mkw W128,
#       designed for skew), Fh, Fq (NT64), HWh = Fh for the cold experts (<= 32 tokens) + mkw W128 for the hot ones.
LAB_WS["HWh"] = ("HW", 32, (4, 1, 4, 4, 32, 1, 0, 2), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1))
LAB_SKEW = (255, 127)
LAB_PROBE = {}
LAB_SIZES = (16, 32, 255, 256, 128, 127, 8, 12, 24, 181, 362, 48, 64)   # priority order: the deadline guard drops the tail
LAB_E = {16: ("B", "Fh", "FeE", "Fm", "Fn"),
         32: ("B", "Fh", "Fm", "Fn"),
         255: ("B", "H", "Fh", "Fq", "HWh"),
         127: ("B", "Fh", "Fq", "HWh"),
         256: ("B", "H", "Fh", "Fp", "Fq", "HWh"),
         128: ("B", "Fh", "Fp", "Fq"),
         8: ("B", "Fh", "Fm", "Fn"),
         12: ("B", "Fh", "Fm"),
         24: ("B", "Fh", "Fm"),
         181: ("B", "Fh", "Fp", "Fq"),
         362: ("B", "H", "Fh", "Fp", "Fq"),
         48: ("B", "Fh"),
         64: ("B", "Fh")}
LAB_P = {b: () for b in LAB_SIZES}
WSK_VARIANTS = sorted({_wsk_norm(LAB_WS[n][1]) for n in ("Fh", "FeE", "Fm", "Fn", "Fp", "Fq")})
LAB_DEADLINE_S = 262.0

_LAB_SKEW_ON = [False]
_synth_r20e = _synth


def _synth(bs, seed, dist="normal", device="cuda"):
    """r20e: inside the lab, the LAB_SKEW sizes draw the reference generator's skewed routing."""
    return _synth_r20e(bs, seed, "skewed" if (_LAB_SKEW_ON[0] and bs in LAB_SKEW) else dist, device)


_lab20_r20e = _lab20


def _lab20(state, weights):
    _LAB_SKEW_ON[0] = True
    try:
        return _lab20_r20e(state, weights)
    finally:
        _LAB_SKEW_ON[0] = False
