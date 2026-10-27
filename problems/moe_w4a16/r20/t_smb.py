import os
import sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness_local as hl
mod = hl.load_module(sys.argv[1])
mod._smb_lab(mb=int(sys.argv[2]) if len(sys.argv) > 2 else 256, rows_nst=512)
