"""Local test twin of a frozen r20 candidate: the frozen text byte for byte + three module-level overrides at the very
end that shrink the compiled mkw / wsk rings so the judge-sized (H200, 227 KB shared memory) variants fit the local
RTX 5070 Ti (99 KB). The WS_TABLE / WSK_VARIANTS keys stay the same; only the compiled ring (S stages, KPS k64 steps per
stage) is shrunk, through _wsk_s / _wsk_key / the mkw equivalent.
usage: python r20/rev/mk_twin.py <frozen.py> <twin.py>      (the frozen file is never modified)"""
import os, sys

TAIL = '''

# ---- LOCAL TEST TWIN (r20/rev/mk_twin.py): NOT the frozen candidate. Appended after the frozen text, local tests only:
# they shrink the compiled mkw / wsk rings to fit sm_120 (99 KB shared memory); the table keys are unchanged.
MKW_LOCAL_S = 4
WSK_LOCAL_S = 3
WSK_LOCAL_KPS = 1
'''


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    if os.path.abspath(src) == os.path.abspath(dst):
        sys.exit("refusing to overwrite the frozen file with its twin")
    with open(src, "r", encoding="utf-8") as f:
        text = f.read()
    if "LOCAL TEST TWIN" in text:
        sys.exit(f"{src} already is a twin")
    if not text.endswith("\n"):
        text += "\n"
    with open(dst, "w", encoding="utf-8") as f:
        f.write(text + TAIL)
    print(f"twin written: {dst}  ({len(text.splitlines())} frozen lines + local overrides MKW_LOCAL_S=4 WSK_LOCAL_S=3 WSK_LOCAL_KPS=1)")


main()
