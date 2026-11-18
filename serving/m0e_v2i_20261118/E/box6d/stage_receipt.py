"""Verify the complete pinned transfer inventory using only the small receipt."""
import json
import sys
from pathlib import Path
from fetch import record
from stage_weights import serialized
from setup import require

def validate(data):
    require(data==record(),"checkpoint fetch receipt differs from sealed ranges/support")

if __name__=="__main__":
    models,out=map(Path,sys.argv[1:])
    rec=json.loads((models/"stage.json").read_bytes())
    validate(rec)
    (out/"weights.json").write_bytes(serialized(rec))
