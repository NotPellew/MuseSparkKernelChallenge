#!/usr/bin/env python3
"""Generate cand_mp1.py: hard5 plus bs17-32 WGS NS4 and MID_MAX_M=15."""
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "rebase" / "cand_vj_hard5.py"
OUT = HERE / "cand_mp1.py"


def main():
    src = SRC.read_text()

    def sub(old, new):
        nonlocal src
        count = src.count(old)
        if count != 1:
            raise RuntimeError(f"anchor found {count}x (want 1): {old[:120]!r}")
        src = src.replace(old, new)

    sub("# okc: problem=muse_moe_w4a16\n",
        "# okc: problem=muse_moe_w4a16\n"
        "# MoE push MP1: hard5 plus bs17-32 WGS NS=4, FT_T=32, MMAX=384; MID_MAX_M=15.\n")
    sub("constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;",
        "#ifndef OKC_MMAX\n#define OKC_MMAX 384\n#endif\n"
        "constexpr int MMAX = OKC_MMAX, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;")
    sub("constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)",
        "#ifndef OKC_WGS_NS\n#define OKC_WGS_NS 3\n#endif\n"
        "constexpr int WGS_NS = OKC_WGS_NS;              // weight ring slots (36 KB; freed as soon as the codes are in registers)")
    sub("constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices",
        "constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = 2 * WGS_NS + WGS_NX;  // barrier indices")
    sub('MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")          # compile-time variant used by kernel_fn\n',
        'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")          # compile-time variant used by kernel_fn\n'
        'MP1_DEFINES = MAIN_DEFINES + ("-DOKC_FT_T=32", "-DOKC_MMAX=384", "-DOKC_WGS_NS=4", "-DOKC_WGSGS=1")\n')
    sub("MID_MAX_M = 16  # M 17..63 runs on the WGS MAIN build (v179: faster than the v122c MID kernel at bs32)",
        "MID_MAX_M = 15  # M 16 runs on the WGS MAIN build (0194 box win); M 17..63 keeps it too")
    sub('    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]\n',
        '    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]\n'
        '    if state["sfx"]:\n'
        '        mods.append(tuple(MP1_DEFINES) + state["sfx"])\n')
    sub('''    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfx)''',
        '''    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
    elif 17 <= M <= 32 and sfx:
        ext = _ext(tuple(MP1_DEFINES) + sfx)
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfx)''')
    OUT.write_text(src)
    print(f"wrote {OUT} md5={hashlib.md5(src.encode()).hexdigest()} base={SRC}")


if __name__ == "__main__":
    main()
