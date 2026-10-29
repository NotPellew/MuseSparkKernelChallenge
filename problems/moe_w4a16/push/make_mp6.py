#!/usr/bin/env python3
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "rebase" / "cand_vj_hard5.py"
MAIN = 'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")          # compile-time variant used by kernel_fn\n'


def sub(src, old, new):
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"anchor found {count}x (want 1): {old[:120]!r}")
    return src.replace(old, new)


def main():
    src = sub(SRC.read_text(), "float* red = reinterpret_cast<float*>(xbuf);", "#if OKC_WGSDFIN & 1\n    float* red = reinterpret_cast<float*>(S.xbuf_ptr);\n#else\n    float* red = reinterpret_cast<float*>(xbuf);\n#endif")
    src = sub(src, "# okc: problem=muse_moe_w4a16\n",
              "# okc: problem=muse_moe_w4a16\n# MoE push MP6: designated A-phase finisher for WGS M=17..64 only.\n")
    src = sub(src, MAIN, MAIN + 'MP6_DEFINES = MAIN_DEFINES + ("-DOKC_WGSDFIN=3",)\n')
    src = sub(src, '    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]\n',
              '    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]\n'
              '    if state["sfx"]:\n'
              '        mods.append(tuple(MP6_DEFINES) + state["sfx"])\n')
    src = sub(src, '''    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfx)''',
              '''    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
    elif 17 <= M <= 64 and sfx:
        ext = _ext(tuple(MP6_DEFINES) + sfx)
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfx)''')
    out = HERE / "cand_mp6.py"
    out.write_text(src)
    print(f"wrote {out} md5={hashlib.md5(src.encode()).hexdigest()} base={SRC}")

    alt = sub(SRC.read_text(), "float* red = reinterpret_cast<float*>(xbuf);", "#if OKC_WGSDFIN & 1\n    float* red = reinterpret_cast<float*>(S.xbuf_ptr);\n#else\n    float* red = reinterpret_cast<float*>(xbuf);\n#endif")
    alt = sub(alt, "# okc: problem=muse_moe_w4a16\n",
              "# okc: problem=muse_moe_w4a16\n# MP6 alternate-build preflight: OKC_WGSDFIN=3 on every WGS call. Lab only.\n")
    alt = sub(alt, MAIN,
              'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_WGSDFIN=3")  # MP6 alternate build\n')
    out = HERE / "cand_mp6_alt.py"
    out.write_text(alt)
    print(f"wrote {out} md5={hashlib.md5(alt.encode()).hexdigest()} base={SRC}")


if __name__ == "__main__":
    main()
