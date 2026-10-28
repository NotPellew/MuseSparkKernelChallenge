import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rebase", "lab"))

from cases import PROFILE_CASES
import fusion_driver


fusion_driver.lc.SCORED = PROFILE_CASES

if __name__ == "__main__":
    fusion_driver.main()
