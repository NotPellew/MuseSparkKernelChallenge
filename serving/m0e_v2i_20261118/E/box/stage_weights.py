"""Optional off-GPU preparation on an operator-owned volume, before rental."""
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

from setup import box,require
from weights import check

def stage(root):
    inventory=json.loads((box/'weights.json').read_bytes())
    root.mkdir(parents=True,exist_ok=False)
    repos={'target':('unsloth/Muse-Spark-Open-816B-A42B-NVFP4','fc6908f53c6882d4ec48fca5ba144e41d21e1f92'),
           'draft':('RadixArk/Muse-Spark-Open-DFlash2',inventory['draft_revision'])}
    for side,(repo,revision) in repos.items():
        snapshot_download(repo_id=repo,revision=revision,allow_patterns=list(inventory[side]),
                          local_dir=root/side,token=False,max_workers=4)
    print('VERIFIED_BYTES',check(root,inventory))

if __name__=='__main__':stage(Path(sys.argv[1]))
