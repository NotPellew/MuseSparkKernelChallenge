"""CPU integration for concurrent cold setup, image identity and bounded worker failure."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from cold_evidence import IMAGE
from setup import box


def exercise(tmp):
    packet = tmp/"packet"
    packet.mkdir()
    for name in ("cold.py", "cold_evidence.py", "stage_weights.py", "setup.py", "instrument.py", "marks_template.py"):
        shutil.copy2(box/name, packet/name)
    # HTTP integrity is separately exercised by fetch_test with the real range client.
    (packet/"fetch.py").write_text("""import json, sys, time
from pathlib import Path
BOX=Path(__file__).parent
def read(n): return json.loads((BOX/n).read_bytes())
def record(): return {"fixture":True}
def inventory(*args): return {"example":(b"", [[0,64]], True)}
if __name__=="__main__":
    dest=Path(sys.argv[1]);dest.mkdir()
    (dest/"stage.json").write_text(json.dumps(record()))
    (dest/"network.json").write_text(json.dumps({"body_bytes":64}))
""")
    for name in ("objects.json","checkpoint.json"):
        (packet/name).write_text("{}")
    exe=tmp/"bin";exe.mkdir()
    docker=exe/"docker"
    docker.write_text("""#!/usr/bin/env python3
import json,sys
digest="sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
image="lmsysorg/sglang@"+digest
if sys.argv[1:] == ["pull",image]: sys.exit(0)
assert sys.argv[1:3]==["image","inspect"] and sys.argv[-1]==image
print(json.dumps([image])+"|"+digest+"|linux|amd64")
""")
    docker.chmod(0o755)
    cache=packet/"cache.tar.gz"
    with tarfile.open(cache, "w:gz") as fp:
        for name in ("extensions", "jit", "triton"):
            entry=tarfile.TarInfo(name+"/test"); entry.size=3
            fp.addfile(entry, io.BytesIO(b"ELF"))
    digest=hashlib.sha256(cache.read_bytes()).hexdigest()
    env=dict(os.environ, PATH=str(exe)+os.pathsep+os.environ["PATH"])
    for valid in (True,False):
        (packet/"cache-inventory.json").write_text(json.dumps({"archive_sha256":digest if valid else "0"*64}))
        trial=tmp/str(valid);out=trial/"raw";out.mkdir(parents=True)
        start=int(time.time())-1
        (trial/"image-start.epoch").write_text(str(start))
        (trial/"image-finish").write_text(f"0 {start+1}")
        (out/"release.json").write_text(json.dumps(dict(packet_md5="b"*32,start_request_epoch=start,body_end_epoch=start+60)))
        result=subprocess.run([sys.executable,"-B",packet/"cold.py",trial/"models",out],
                              env=env,start_new_session=True,capture_output=True,timeout=15)
        assert (result.returncode==0)==valid and (out/"cold.json").exists()==valid, result.stderr.decode(errors="replace")
        if valid:
            receipt=json.loads((out/"cold.json").read_bytes())
            assert receipt["image"]==IMAGE and receipt["cache_sha256"]==digest and set(receipt["phases"])=={"image","weights","cache"}
            assert (trial/"compile/jit/test").read_bytes()==b"ELF"
    print("COLD_BODY_OK three receipt phases and fresh cache unpack; digest failure cancelled the fetch and suppressed its receipt")

if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=os.environ["DEV_JOB_SCRATCH"]) as tmp:
        exercise(Path(tmp))

