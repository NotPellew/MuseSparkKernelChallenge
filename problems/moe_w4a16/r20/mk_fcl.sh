#!/bin/sh
# r20 fc coop-only lab: cand_r20fcl_lab.py = cand_r20_fc.py + r20/fcl_post.py (fcl_post.py = r20/fbl_post.py cut to C11 vs C10)
cd "$(dirname "$0")/.." && cat r20/cand_r20_fc.py r20/fcl_post.py > r20/cand_r20fcl_lab.py
