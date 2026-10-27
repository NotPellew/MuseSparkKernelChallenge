"""Assemble an r19 file: cand_r18_fc.py (checked 72ff1b0bc36a4429, 1.896x) + r19/mkw_post.py + the given posts.
usage: python r19/make_r19.py <out.py> [<post> ...]   (from problems/moe_w4a16)"""
import sys
out, posts = sys.argv[1], sys.argv[2:]
s = open("cand_r18_fc.py").read().rstrip("\n") + "\n" + open("r19/mkw_post.py").read()
for p in posts:
    s += "\n" + open(p).read()
open(out, "w").write(s)
print("wrote", out, len(s))
