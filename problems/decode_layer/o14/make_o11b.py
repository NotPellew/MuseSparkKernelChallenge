"""o11b lab = cand_o11a_cz_frozen.py plus the D8 12-bit routes.

New CZ_PLAN rows, checked in _cz_setup and adopted only by the in-prepare paired A/B
(both scored layers <= 0.97, after the lossless and exception checks):

  o @ 1/8/16/32 and qkv, pooler, unpooler @ 32.

Configs are the H200 cz7 best launch among the five compiled variants
{102, 104, 108, 132, 138}. pooler@32 is the F3 row (108, 2, 0, 0). PDL is 0 or 2
(lskc mode 1 does not wait). No new CUDA variant, so the cz build stays the o11a build.
Shipped buckets 1/8/16 are not re-opened.

o at 8/16/32 is skinny_fused today. _cz_setup may still name it, and _o_stage then runs
the separate norm-gate kernel plus the compressed GEMM. The A/B is what keeps that swap.

PREP_EST["cz"] 22.5 -> 30.0 counts the extra pack and the replays:
  +4.0  pack `o` (16.8 MB) and the new exception lists / _cz_check calls
  +3.5  7 routes x 2 layers, 4 rounds x 21 reps
Admission if cz starts at the frozen check's 195 s, factor 1.35, warm extra 7:
  195 + 1.35 * (30 + 7) = 245 <= deadline 265. Failsafe stays 290.
A route past O11B_END_S (275) stays plain.

usage:
  python3 o14/make_o11b.py <cand_o11a_cz_frozen.py> <out.py>
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_MD5 = "464c8be1375ed23ce2ec7e7c95d58aae"
# (NB, RBW, D) of the compiled set. m must be <= LSK_MAX_ROWS * NB * 8, LSK_MAX_ROWS = 2.
VARS = {102: (1, 2, 2), 104: (2, 2, 2), 108: (4, 2, 1), 132: (1, 1, 2), 138: (2, 2, 1)}
# [N, K] of the decode projection this row multiplies. qkv's gate-side prefix is checked too.
SHAPES = {"o": (8192, 1024), "qkv": (2304, 8192), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
QKV_SIDE_N = 1024 + 2 * 2 * 64  # Q_SIZE + 2 * HKV * HD, checked when gate_side is on
BUCKETS = (1, 8, 16, 32)
# (var, S, evict, minsmem, pdl). Sources: H200 cand_cz7a / cand_cz7b logs, and the F3 table for pooler@32.
NEW = {
    1: {"o": (132, 1, 1, 0, 2)},          # B: C132:16x1d2e
    8: {"o": (102, 1, 1, 0, 2)},          # A: C102:32x1d2e
    16: {"o": (104, 1, 1, 0, 2)},         # A: C104:32x1d2e
    32: {"o": (108, 1, 0, 0, 2),          # A: C108:32x1d1
         "qkv": (108, 3, 1, 0, 2),        # B: C108:32x3d1e
         "pooler": (108, 2, 0, 0, 0),     # F3
         "unpooler": (108, 1, 0, 0, 0)},  # A/B: C108:32x1d1
}


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


def check_shapes():
    """The new rows are legal for the compiled variants before any GPU sees them."""
    for b, ent in NEW.items():
        i = BUCKETS.index(b)
        los = [1] if i == 0 else [BUCKETS[i - 1] + 1]
        for proj, cfg in ent.items():
            var, s, ev, mins, pdl = cfg
            assert var in VARS, cfg
            assert pdl in (0, 2), cfg  # mode 1 launches the PDL attribute and never waits
            assert mins == 0 and ev in (0, 1)
            nb, rbw, d = VARS[var]
            n, k = SHAPES[proj]
            assert n % (rbw * 16) == 0 and k % 64 == 0
            assert 1 <= s <= min(8, k // 64)
            for m in los + [b]:
                assert 1 <= m <= 2 * nb * 8, (proj, b, m, var)
            if proj == "qkv":
                assert QKV_SIDE_N % (rbw * 16) == 0


def main():
    check_shapes()
    args = sys.argv[1:]
    assert len(args) == 2 and not args[0].startswith("--"), "need <cand_o11a_cz_frozen.py> <out.py>"
    base_path, out_path = args
    raw = open(base_path, "rb").read()
    got = hashlib.md5(raw).hexdigest()
    assert got == BASE_MD5, got
    src = raw.decode()

    src = rep(src, '"""Muse Spark decoder layer:',
              '"""O11B LAB CHECK FILE (o14/make_o11b.py). Not a submit candidate.\nMuse Spark decoder layer:')
    src = rep(
        src,
        "beside the board configs. D8 (lskc on o, and qkv/unpooler at bucket 32) is not in the lab: the cut is about 1%\n"
        "of a layer and a cz rebuild would crowd the 300 s prepare cap.\n",
        "beside the board configs.\n\n"
        "Round o11b (o14/make_o11b.py): lab on cand_o11a_cz_frozen. 12-bit lskc for `o` at buckets\n"
        "1/8/16/32 and for qkv, pooler and unpooler at bucket 32. Configs are the H200 cz7 best legal\n"
        "variants in {102, 104, 108, 132, 138}; pooler@32 is the F3 row. Shipped 1/8/16 rows stay\n"
        "judge-adopted. A new route is packed and checked (FP64 rel < 5e-3, exception probes, cap) and\n"
        "adopted only when both scored layers replay at cand/base <= 0.97 with out/stream rel < 1e-2 and\n"
        "rdy 0. o at 8/16/32 replaces skinny_fused: the norm-gate kernel plus this GEMM. PDL is 0 or 2.\n"
        "PREP_EST cz is 30.0 (the o pack, the new checks, the paired replays). Deadline 265, failsafe 290.\n")

    src = rep(src, "PREP_DEADLINE_S = 250.0\n",
              "PREP_DEADLINE_S = 265.0  # o11b lab: cz pack + paired A/B; failsafe stays 290\n")
    src = rep(src, '"cz": 22.5, "a9": 0.8, "warm": 1.0, "mkw": 55.0}',
              '"cz": 30.0, "a9": 0.8, "warm": 1.0, "mkw": 55.0}  # o11b: 22.5 + 4.0 repack + 3.5 A/B')

    src = rep(
        src,
        """CZ_PLAN = {
    1: {"pooler": (132, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2)},
    8: {"pooler": (102, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2)},
    16: {"pooler": (138, 2, 1, 0, 0), "unpooler": (104, 1, 1, 0, 0), "qkv": (138, 4, 0, 0, 2)},
}
_CZ = {"mod": None, "err": None}
_CZ_W = {"qkv": "qkv_gate", "pooler": "pooler", "unpooler": "unpooler"}
""",
        """# o11b rows (CZ_O11B) are checked here and adopted only by _o11b_lab. Shipped rows stay unconditional.
CZ_O11B = {(1, "o"), (8, "o"), (16, "o"), (32, "o"), (32, "qkv"), (32, "pooler"), (32, "unpooler")}
CZ_PLAN = {
    1: {"pooler": (132, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2), "o": (132, 1, 1, 0, 2)},
    8: {"pooler": (102, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2), "o": (102, 1, 1, 0, 2)},
    16: {"pooler": (138, 2, 1, 0, 0), "unpooler": (104, 1, 1, 0, 0), "qkv": (138, 4, 0, 0, 2),
        "o": (104, 1, 1, 0, 2)},
    32: {"o": (108, 1, 0, 0, 2), "qkv": (108, 3, 1, 0, 2), "pooler": (108, 2, 0, 0, 0),
         "unpooler": (108, 1, 0, 0, 0)},
}
_CZ = {"mod": None, "err": None}
_CZ_W = {"qkv": "qkv_gate", "pooler": "pooler", "unpooler": "unpooler", "o": "o"}
""")

    src = rep(
        src,
        """            if why:
                msg.append(f"T{b} {proj} C{var}: kept plain ({why})")
                continue
            plan[proj] = ("lskc", tuple(cfg), plan[proj])
            state["cz"][state[_CZ_W[proj]].data_ptr()] = lc
            adopted.append(f"T{b}:{proj}=C{var}s{s}p{upd}")
""",
        """            if why:
                msg.append(f"T{b} {proj} C{var}: kept plain ({why})")
                continue
            if (b, proj) in CZ_O11B:
                state.setdefault("cz_o11b", []).append((b, proj, tuple(cfg), lc))
                msg.append(f"T{b} {proj} C{var}: checks passed, A/B pending")
                continue
            plan[proj] = ("lskc", tuple(cfg), plan[proj])
            state["cz"][state[_CZ_W[proj]].data_ptr()] = lc
            adopted.append(f"T{b}:{proj}=C{var}s{s}p{upd}")
""")

    src = rep(
        src,
        """            geo = {(CZ_LSKC_VARS[c[1][0]][1] * 16, c[1][1]) for p in state["plans"].values() for c in p.values()
                   if isinstance(c, tuple) and len(c) == 3 and c[0] == "lskc"}
            lc["exc"] = {g: e for g, e in lc["exc"].items() if g in geo}
""",
        """            geo = {(CZ_LSKC_VARS[c[1][0]][1] * 16, c[1][1]) for p in state["plans"].values() for c in p.values()
                   if isinstance(c, tuple) and len(c) == 3 and c[0] == "lskc"}
            geo |= {(CZ_LSKC_VARS[cfg[0]][1] * 16, cfg[1])
                    for _b, _p, cfg, plc in state.get("cz_o11b", ()) if plc is lc}
            lc["exc"] = {g: e for g, e in lc["exc"].items() if g in geo}
""")

    src = rep(
        src,
        """        _cz_setup(state)
        if state.get("cz") is not None:
            _warm_plans(state)  # the substituted plans vs SAFE_PLAN (judge) / compile + run (local)
""",
        """        _cz_setup(state)
        if state.get("cz_o11b"):
            try:
                _o11b_lab(state)
            except Exception as _o11b_e:  # noqa: BLE001
                print(f"[o11b] lab failed: {type(_o11b_e).__name__}: {_o11b_e}", flush=True)
                torch.cuda.synchronize()
            finally:
                if state.get("cz_o11b"):
                    _o11b_trim(state)
        if state.get("cz") is not None:
            _warm_plans(state)  # the substituted plans vs SAFE_PLAN (judge) / compile + run (local)
""")

    src = src.rstrip("\n") + "\n\n" + open(os.path.join(HERE, "lab_o11b.py")).read()
    assert src.count("def _o11b_lab(") == 1
    assert "O11_LAB = False" in src and "PREP_FAILSAFE_S = 290.0" in src
    assert '"mkw128"' not in src.split("O11_ADOPT = ", 1)[1].split("\n", 1)[0]
    assert src.count("def _cz_setup(") == 1
    open(out_path, "w").write(src)
    print("wrote", out_path, hashlib.md5(src.encode()).hexdigest())


if __name__ == "__main__":
    main()
