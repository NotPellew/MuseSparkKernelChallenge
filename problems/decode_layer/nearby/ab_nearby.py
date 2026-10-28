import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rebase", "lab"))

from cases import CASES
import ab_block


ab_block.lc.SCORED = CASES

if __name__ == "__main__":
    ab_block.main()
