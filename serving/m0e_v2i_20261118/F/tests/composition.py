"""Compose E, the six independent D changes and the pooled-row norm edit."""
from hashlib import md5, sha1
import argparse
import difflib
import os
from pathlib import Path
import re
import subprocess

PACKET = Path(__file__).resolve().parents[1]
MODEL = "python/sglang/srt/models/muse_spark.py"
ENV = "python/sglang/srt/environ.py"
BASE = Path(os.environ["DEV_JOB_SCRATCH"]) / "base"

def parent(name, checksum):
    data = (PACKET.parent / name / "patch.diff").read_bytes()
    assert md5(data).hexdigest() == checksum
    return data

def parts(data):
    pieces = [p for p in re.split(rb"(?=^diff --git )", data, flags=re.M) if p]
    result = {p.splitlines()[0].split(b" b/")[1].decode(): p for p in pieces}
    assert len(result) == len(pieces)
    return result

def apply(name, part):
    return subprocess.run(["patch", "--batch", "--silent", "--fuzz=0", "-o", "-", str(BASE / name)],
                          input=part, check=True, capture_output=True).stdout

def delta(name, old, new):
    def blob(v):
        return sha1(f"blob {len(v)}\0".encode() + v).hexdigest()[:7]
    a, b = f"a/{name}".encode(), f"b/{name}".encode()
    return (b"diff --git " + a + b" " + b + b"\n"
            + f"index {blob(old)}..{blob(new)} 100644\n".encode()
            + b"".join(difflib.diff_bytes(difflib.unified_diff, old.splitlines(True),
                                          new.splitlines(True), a, b)))

def edit(model):
    old = '''            expert_input = layernorm_sp.all_gather_token_rows(
                _row_shard_gemm(
                    layernorm_sp.shard_token_rows(hidden_states)
                    if total_rows is None
                    else hidden_states,
                    self.pre_expert_proj.weight,
                ),
                total_rows=num_tokens,
            )'''
    new = '''            pooled_rows = _row_shard_gemm(
                layernorm_sp.shard_token_rows(hidden_states)
                if total_rows is None
                else hidden_states,
                self.pre_expert_proj.weight,
            )
            if (
                total_rows is not None
                and pre_expert_norm is not None
                and self.nvfp4_checkpoint
                and self.experts.use_marlin
            ):
                # Each BF16 row is a complete projection. Marlin consumes the
                # ordinary row norm, so gather its result once for all ranks.
                pooled_rows = pre_expert_norm(pooled_rows)
                pre_expert_norm = None
            expert_input = layernorm_sp.all_gather_token_rows(
                pooled_rows, total_rows=num_tokens
            )'''
    start = model.index("    def _forward_experts(")
    end = model.index("    def _forward_sp_experts(", start)
    fn = model[start:end]
    edits = [
        ("        prepared_input = None", "        pre_expert_norm = self.pre_expert_norm\n        prepared_input = None"),
        (old, new),
        ("                pre_expert_norm=self.pre_expert_norm,", "                pre_expert_norm=pre_expert_norm,"),
    ]
    for a, b in edits:
        assert fn.count(a) == 1
        fn = fn.replace(a, b)
    return model[:start] + fn + model[end:]

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    b = parent("B", "8f97133774f5acf97cd6e2a034392291")
    d = parent("D", "10c0c08371b7ccd1962d38ffc9cd221b")
    e = parent("E", "01647ff42c954b2d7920e55e8841f314")
    assert d.startswith(b)
    six = parts(d[len(b):])
    f = parts(e)
    assert len(six) == 6 and not six.keys() & f.keys()
    old = apply(MODEL, f[MODEL])
    new = edit(old.decode()).encode()
    f[MODEL] = delta(MODEL, (BASE / MODEL).read_bytes(), new)
    bparts = parts(b)
    outputs = {
        "patch.diff": b"".join(f.values()) + d[len(b):],
        "tests/norm.diff": delta(MODEL, old, new),
        "tests/boundaries.diff": delta(ENV, apply(ENV, bparts[ENV]), apply(ENV, f[ENV]))
                                 + delta(MODEL, apply(MODEL, bparts[MODEL]), new),
    }
    for name, data in outputs.items():
        path = PACKET / name
        if args.write:
            path.write_bytes(data)
        assert data == path.read_bytes()
        print(md5(data).hexdigest(), len(data), name)
    print("D file diffs byte-identical", *six, sep="\n")

if __name__ == "__main__":
    main()
