#!/usr/bin/env python3
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import deep

deep.build(SimpleNamespace(only=None))
