"""Freeze an r19 candidate: cand_r18_fc.py + r19/mkw_post.py + a table post (KW_TABLE + only the mkw variants it uses).
usage: python r19/freeze_r19.py <out.py> <table_post.py>"""
import sys
out, post = sys.argv[1], sys.argv[2]
tail = '''
MKW_VARIANTS = sorted({sp[1][:4] + (int(g), sp[1][4]) for e in KW_TABLE.values() for sp, g in _kw_specs(e) if sp[0] == "w"})
'''
s = open("cand_r18_fc.py").read().rstrip("\n") + "\n" + open("r19/mkw_post.py").read() + "\n" + open(post).read() + tail
open(out, "w").write(s)
print("wrote", out, len(s))
