"""Extend the ancestor's structural checks to the two revised serving files.

The original v2g/v2e comparison runs after undoing exactly E's reviewed model
delta, with zero fuzz. All other invariants below read E directly. A malformed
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
    edit(path, '"hidden_states), self.pre_expert_proj.weight), total_rows=hidden_states.shape[0])"]',
         '"hidden_states) if total_rows is None else hidden_states, self.pre_expert_proj.weight), total_rows=num_tokens)"]')
