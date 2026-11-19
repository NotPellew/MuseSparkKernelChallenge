"""Extend the ancestor's structural checks to the two revised serving files.

The original v2g/v2e comparison runs after undoing exactly F's specified model
delta, with zero fuzz. All other invariants below read F directly. A malformed
delta fails the ancestry check; the structural checks still diagnose the fault.
"""
from pathlib import Path


def update(path: Path, edit, packet):
    h = (packet / "tests/boundaries.diff").read_bytes().split(b"diff --git a/python/sglang/srt/models/muse_spark.py")
    assert len(h) == 2
    model_delta = b"diff --git a/python/sglang/srt/models/muse_spark.py" + h[1]
    edit(path, "    reduced = strip_docstrings(red.visit(copy.deepcopy(v2g)))",
         f"""    import subprocess
    parent_model = subprocess.run(["patch", "--batch", "--silent", "--reverse", "--fuzz=0", "-o", "-", str(tree / MS)],
                                  input={model_delta!r}, capture_output=True)
    inherited = ast.parse(parent_model.stdout) if parent_model.returncode == 0 else v2g
    reduced = strip_docstrings(red.visit(copy.deepcopy(inherited)))""")
    edit(path, 'len(env_ref.splitlines()) + 3 and len(added) == 3',
         'len(env_ref.splitlines()) + 4 and len(added) == 4 and added[3].strip() == "SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_BOUNDARIES = EnvBool(True)"')
    edit(path, '                   "return layernorm_sp.all_gather_token_rows(output, total_rows=num_tokens)"]',
         '                   "if keep_local:\\n    return output",\n                   "return layernorm_sp.all_gather_token_rows(output, total_rows=num_tokens)"]')
    edit(path, "pool = [ast.unparse(n.body[0]) for n in ast.walk(experts) if isinstance(n, ast.If) and is_name(n.test, \"row_shard\")]",
         "pool = [ast.unparse(st) for n in ast.walk(experts) if isinstance(n, ast.If) and is_name(n.test, \"row_shard\") for st in n.body]")
    before = ('    want_pool = ["expert_input = layernorm_sp.all_gather_token_rows(_row_shard_gemm(layernorm_sp.shard_token_rows("\n'
              '                 "hidden_states), self.pre_expert_proj.weight), total_rows=hidden_states.shape[0])"]')
    want_pool = [
        "pooled_rows = _row_shard_gemm(layernorm_sp.shard_token_rows(hidden_states) if total_rows is None else hidden_states, self.pre_expert_proj.weight)",
        "if total_rows is not None and pre_expert_norm is not None and self.nvfp4_checkpoint and self.experts.use_marlin:\n"
        "    pooled_rows = pre_expert_norm(pooled_rows)\n    pre_expert_norm = None",
        "expert_input = layernorm_sp.all_gather_token_rows(pooled_rows, total_rows=num_tokens)",
    ]
    edit(path, before, f"    want_pool = {want_pool!r}")
