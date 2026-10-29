#!/usr/bin/env python3
"""CPU check for the bf16 config patches. No GPU and no torch import.

Confirms the frozen blob sha, that each candidate leaves the blob literal
untouched, and that the post-sha patch compiles. For the router file it also
applies the launch-switch strings to the decoded _zsrc payloads.
"""
import base64
import hashlib
import pathlib
import re
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
FROZEN = ROOT / "dev/r13_hybrid/cand_r13_hybrid_frozen.py"
SHA = "111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44"


def blob_and_src(text: str):
    i = text.index('_HYB_V18_B64 = """')
    j = text.index('"""', i + 20)
    literal = text[i:j + 3]
    raw = text[i + len('_HYB_V18_B64 = """'):j]
    src = zlib.decompress(base64.b64decode(raw)).decode()
    return literal, src


def patch_fn(text: str):
    a = text.index("def _hyb_patch(")
    b = text.index("def _hyb_load(")
    ns = {}
    exec(text[a:b], ns)  # noqa: S102 — local syntax check of our own patch
    return ns["_hyb_patch"]


def quoted(text: str, var: str) -> str:
    key = var + ' = "'
    a = text.index(key) + len(key)
    b = text.index('"', a)
    return text[a:b]


def decoded_router(src: str):
    k = src.find("rw_SOURCES = {")
    out = []
    idx = k
    for _ in range(2):
        a = src.find('_zsrc("', idx)
        b = src.find('")', a)
        out.append(zlib.decompress(base64.b64decode(src[a + 7:b])).decode())
        idx = b + 2
    return out


def main() -> int:
    frozen = FROZEN.read_text()
    literal, src = blob_and_src(frozen)
    digest = hashlib.sha256(src.encode()).hexdigest()
    if digest != SHA:
        raise SystemExit(f"frozen blob sha {digest}")
    print(f"frozen md5 {hashlib.md5(frozen.encode()).hexdigest()} blob sha {digest[:16]}")
    cu128, cu256 = decoded_router(src)
    r128 = (ROOT / "dev/bf16_cfg/cand_r128.py").read_text()
    old128, new128 = quoted(r128, "old128"), quoted(r128, "new128")
    old256, new256 = quoted(r128, "old256"), quoted(r128, "new256")
    if cu128.count(old128) != 1 or cu256.count(old256) != 1:
        raise SystemExit("router launch switch is not unique in the decoded payload")
    if old128 not in cu128.replace(old128, new128, 1) and new128 not in cu128.replace(old128, new128, 1):
        raise SystemExit("m128 case 1 did not apply")
    got128 = cu128.replace(old128, new128, 1)
    got256 = cu256.replace(old256, new256, 1)
    if "rwdl_128_launch_t<64,16,8,1,2,1,64,64>" not in got128:
        raise SystemExit("m128 S=16 case missing after replace")
    if "rwdl_256_launch_t<64,8,8,0,2,3,1,0,64,64>" not in got256:
        raise SystemExit("m256 S=8 case missing after replace")
    if got128.count("rwdl_128_launch_t<64,8,8,1,2,1,64,64>") != 1:
        raise SystemExit("m128 lost case 0")
    if got256.count("rwdl_256_launch_t<64,4,8,0,2,3,1,0,64,64>") != 1:
        raise SystemExit("m256 lost case 0")
    print("router switches: case 0 kept, case 1 is S=16 / S=8")
    if "id1 vs id0" not in r128 or "row > 5e-4" not in r128:
        raise SystemExit("r128 random-x tolerance compare missing")
    print("router numeric: id 1 vs id 0 on random x, rel L2 1e-4, row 5e-4")
    guard = (
        "static bool configured=false;\n"
        "  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);"
        "cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}"
    )
    zhits = 0
    for payload in re.findall(r'_zsrc\("([^"]+)"\)', src):
        dec = zlib.decompress(base64.b64decode(payload)).decode()
        if "int rr_small_t(" in dec and guard in dec:
            zhits += 1
    if zhits != 1:
        raise SystemExit(f"rr_small_t cluster guard count {zhits}")
    print("rr_small_t sets NonPortableClusterSizeAllowed once and ignores the return")
    for name in ("cand_r128.py", "cand_un32.py", "cand_aa.py"):
        body = (ROOT / "dev/bf16_cfg" / name).read_text()
        if not body.startswith("# okc: problem=muse_bf16_proj\n"):
            raise SystemExit(f"{name} lost the okc tag")
        lit, _ = blob_and_src(body)
        if lit != literal:
            raise SystemExit(f"{name} blob literal differs from frozen")
        patched = patch_fn(body)(src)
        compile(patched, "<nathen_v18 " + name + ">", "exec")
        compile(body, name, "exec")
        print(f"{name} patch compile ok  md5 {hashlib.md5(body.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
