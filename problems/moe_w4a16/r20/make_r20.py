"""Assemble an r20 file: cand_r19_fc.py (checked 5b993804feaf4d88, 1.928x; unmodified) + r20/wsk_post.py + posts.
usage: python r20/make_r20.py <out.py> [<post> ...]   (from problems/moe_w4a16)"""
import sys
out, posts = sys.argv[1], sys.argv[2:]
s = open("cand_r19_fc.py").read().rstrip("\n") + "\n" + open("r20/wsk_post.py").read()
for p in posts:
    s += "\n" + open(p).read()
open(out, "w").write(s)
print("wrote", out, len(s))
