"""Serial builds, each using at most localwarm.sh's three compiler jobs."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path[:0]=[str(HERE),str(HERE.parent/'fullq8')]
import bench
import phase0
bench._module()
for name in ('base','nocomp'):
    phase0.load(name)
    print('BUILD_OK',name,flush=True)
