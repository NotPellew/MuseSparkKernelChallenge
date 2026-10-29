#!/usr/bin/env python3
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "rebase" / "cand_vj_hard5.py"
OUT = HERE / "cand_mp5_smid.py"


def main():
    src = SRC.read_text()

    def sub(old, new):
        nonlocal src
        count = src.count(old)
        if count != 1:
            raise RuntimeError(f"anchor found {count}x (want 1): {old[:120]!r}")
        src = src.replace(old, new)

    sub("# okc: problem=muse_moe_w4a16\n",
        "# okc: problem=muse_moe_w4a16\n# MoE push MP5: DEBUG phase probe with per-CTA SM id and host stage packs. Lab only.\n")
    sub("  DBG(0);\n",
        "  DBG(0);\n"
        "#if OKC_DEBUG\n"
        "  if (tid == 0 && p.dbg) {\n"
        "    uint32_t smid;\n"
        "    asm volatile(\"mov.u32 %0, %%smid;\" : \"=r\"(smid));\n"
        "    p.dbg[gridDim.x * 8 + blockIdx.x] = smid;\n"
        "  }\n"
        "#endif\n")
    sub('MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")          # compile-time variant used by kernel_fn\n',
        'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_DEBUG=1")  # lab phase probe\n')
    OUT.write_text(src)
    print(f"wrote {OUT} md5={hashlib.md5(src.encode()).hexdigest()} base={SRC}")


if __name__ == "__main__":
    main()
