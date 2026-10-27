"""Assemble a byte-reproducible r21k candidate from r20_fc and ordered posts.

Usage: python problems/moe_w4a16/r21k/make_r21k.py <out.py> [post.py ...]
Paths may be repo-root relative or absolute. With no posts, zgc_post.py is used.
"""
from pathlib import Path
import hashlib
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "r20" / "cand_r20_fc.py"


def main():
    out = Path(sys.argv[1]).resolve()
    posts = [Path(p).resolve() for p in sys.argv[2:]] or [HERE / "zgc_post.py"]
    text = BASE.read_text().rstrip("\n") + "\n"
    for post in posts:
        text += "\n" + post.read_text().rstrip("\n") + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    data = out.read_bytes()
    print(f"wrote {out} bytes={len(data)} md5={hashlib.md5(data).hexdigest()}")


if __name__ == "__main__":
    main()
