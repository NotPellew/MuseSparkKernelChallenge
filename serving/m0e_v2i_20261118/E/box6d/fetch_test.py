"""Exercise the guest's cold fetch over HTTP with complete and discontiguous shards."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import threading
from unittest.mock import patch

import fetch
import hfrange
from stage_weights import INDEX, REV, serialized


def sha(data):
    return hashlib.sha256(data).hexdigest()


def shard(name, tensors):
    meta = {}
    data = b""
    for n, payload in tensors.items():
        meta[n] = dict(dtype="U8", shape=[len(payload)], data_offsets=[len(data), len(data) + len(payload)])
        data += payload
    header = json.dumps(meta).encode()
    header += b" " * (-len(header) % 8)
    base = 8 + len(header)
    blob = struct.pack("<Q", len(header)) + header + data
    mapping = {n: dict(file=name, start=base+m["data_offsets"][0], end=base+m["data_offsets"][1],
                       dtype=m["dtype"], shape=m["shape"]) for n,m in meta.items()}
    obj = dict(header_len=len(header), size=len(blob), lfs_oid=sha(blob), xet_hash=None, all_tensors=len(tensors))
    return blob, mapping, obj


def exercise(root):
    root = Path(root)
    tiny = root/"six-fetch-test"
    tiny.mkdir()
    support = tiny/"support"
    support.mkdir()
    fixtures = {"full.safetensors": {"a": b"abcd"}, "partial.safetensors": {"b": b"1234", "omit": b"xyz", "c": b"56"}}
    blobs = {}; selected = {}; objects = {}
    for name, entries in fixtures.items():
        blobs[name], mapping, objects[name] = shard(name, entries)
        selected.update({k:v for k,v in mapping.items() if k != "omit"})
    names = {k:n for n, entries in fixtures.items() for k in entries}
    (support/INDEX).write_bytes(serialized({"weight_map":names}))
    config = json.loads((fetch.BOX/"support/config.json").read_bytes())
    (support/"config.json").write_bytes(serialized(config))
    files = {p.name:dict(bytes=p.stat().st_size, sha256=sha(p.read_bytes()), git=None) for p in support.iterdir()}
    for n, blob in blobs.items():
        files[n] = dict(bytes=len(blob),sha256=sha(blob),git=None)
    plan = {"files":files, "tensors":selected}
    partial = {fetch.range_key(n,a,b):sha(blobs[n][a:b]) for n,a,b in fetch.keys(plan,objects)}
    for n, data in (("checkpoint.json", plan), ("objects.json", objects), ("ranges.json", partial)):
        (tiny/n).write_bytes(serialized(data))

    replies = []
    class HTTP(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_HEAD(self):
            name = self.path.rsplit("/",1)[1]
            self.send_response(302)
            self.send_header("X-Linked-Etag", objects[name]["lfs_oid"])
            self.send_header("X-Linked-Size", str(len(blobs[name])))
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/bytes/{name}")
            self.end_headers()
        def do_GET(self):
            name = self.path.split("/")[-1]
            start, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            replies.append((name, start, last+1))
            data = blobs[name][start:last+1]
            if self.server.corrupt and name=="partial.safetensors":
                data = bytes([data[0]^1])+data[1:]
            self.send_response(206)
            self.send_header("ETag", objects[name]["lfs_oid"])
            self.send_header("Content-Range", f"bytes {start}-{last}/{len(blobs[name])}")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), HTTP) as srv:
        srv.corrupt = False
        th = threading.Thread(target=srv.serve_forever)
        th.start()
        pins = {n:hfrange.Pin(n, len(blob), sha(blob)) for n,blob in blobs.items()}
        cl = hfrange.Client("test/model",REV,pins,hfrange.Budget(10000),test_base=f"http://127.0.0.1:{srv.server_port}")
        try:
            with patch.object(fetch,"BOX",tiny):
                dst = tiny/"model"
                fetch.stage(dst,cl)
                ranges = [(n,a,b) for n,(_,runs,_) in fetch.inventory(plan,objects).items() for a,b in runs]
                assert sorted(replies)==sorted(ranges) and len(ranges)==3
                assert json.loads((dst/"network.json").read_bytes())["body_bytes"] == sum(b-a for _,a,b in ranges)
                assert (dst/"target/six-full.safetensors").read_bytes()==blobs["full.safetensors"]
                buf=(dst/"target/six-partial.safetensors").read_bytes()
                hdr_len,=struct.unpack("<Q",buf[:8]);h=json.loads(buf[8:8+hdr_len])
                assert set(h)=={"__metadata__","b","c"} and buf[8+hdr_len:]==b"123456"
                model_cfg = json.loads((dst/"target/config.json").read_bytes())["text_config"]
                assert model_cfg["num_hidden_layers"] == 6
                assert json.loads((dst/"stage.json").read_bytes())==fetch.record()
                assert set(json.loads((dst/"target"/INDEX).read_bytes())["weight_map"])==set(selected)
                # Force several out-of-order-capable transport futures through a single logical checksum.
                mem=io.BytesIO()
                assert fetch.transfer(cl,"full.safetensors",0,17,mem,chunk_size=4)==sha(blobs["full.safetensors"][:17])
                assert mem.getvalue()==blobs["full.safetensors"][:17]
                srv.corrupt = True
                try:
                    fetch.stage(tiny/"bad",cl)
                except ValueError as err:
                    assert "range digest" in str(err) and not (tiny/"bad").exists()
                else:
                    raise AssertionError("corrupt range was accepted")
        finally:
            srv.shutdown()
            th.join()
    print("COLD_FETCH_OK complete shard, discontiguous selection, sorted transfer, trimmed config, atomic rejection")

if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=os.environ["DEV_JOB_SCRATCH"]) as tmp:
        exercise(tmp)

