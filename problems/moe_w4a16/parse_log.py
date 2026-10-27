"""Summarise a tuning log: per bs the FULL default vs best, K1/K2 headline, FUSE, W2pf, LAB lines."""
import sys, re
txt = open(sys.argv[1]).read()
for l in txt.splitlines():
    if l.startswith(("[build]", "[prepare]", "[tune]", "[cal]", "LAB", "[table]")) or " FULL " in l or " FUSE " in l or "W2pf" in l:
        print(l[:700])
    elif re.match(r"bs\d+ K[12] ", l):
        print(l[:420])
