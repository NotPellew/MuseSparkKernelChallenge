"""Compose the two changed Python files with the selected, frozen serving patch."""
import difflib
import hashlib
import os
from pathlib import Path
import subprocess
import sys

packet = Path(__file__).resolve().parents[1]
scratch = Path(os.environ["DEV_JOB_SCRATCH"])
base = scratch / "base"
tree = scratch / "graph-cand"
arm = "B"
parent = packet.parent / arm
assert hashlib.md5((parent / "patch.diff").read_bytes()).hexdigest() == "8f97133774f5acf97cd6e2a034392291"
if not tree.exists():
    tree.mkdir()
    assert hashlib.sha256((scratch/"base.tgz").read_bytes()).hexdigest() == "585180253713ecc350880d30b8335bbfd8e203256121bfe571c9270f5a501591"
    subprocess.run(["tar","xzf",str(scratch/"base.tgz"),"--strip-components=1","-C",str(tree)],check=True)
    subprocess.run(["git","apply","--whitespace=error-all",str(parent/"patch.diff")],cwd=tree,check=True)

layer = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"
runner = "python/sglang/srt/layers/moe/muse_spark_wgs/runner.py"
parts = {b.splitlines()[0].split(" b/")[1]: "diff --git " + b for b in
         (parent / "patch.diff").read_text().split("diff --git ")[1:]}
def original(name):
    if name == runner:
        return "".join(l[1:] for l in parts[name].splitlines(keepends=True) if l.startswith("+") and not l.startswith("+++"))
    with (scratch / "parent-layer.py").open("wb") as f:
        subprocess.run(["patch","--fuzz=0","--silent","-o","-",str(base/name)],input=parts[name].encode(),stdout=f,check=True)
    return (scratch / "parent-layer.py").read_text()

def change(text, old, new):
    assert text.count(old)==1, old
    return text.replace(old,new)

r = original(runner)
start = r.index("    if ids.is_cuda and ids.dtype == torch.int32:",r.index("def run_regrouped("))
end = r.index("    _regroup_pass(",start)
r = r[:start] + """    if uses_device_grouped(ids):
        _run_device_grouped(fast, x, ids.contiguous(), tw, out)
        return
""" + r[end:]
r = change(r, "def _run_device_grouped(", """def uses_device_grouped(ids: torch.Tensor) -> bool:
    if not ids.is_cuda or ids.dtype != torch.int32:
        return False
    from sglang.srt.layers.moe.muse_spark_wgs import route_plan

    return (
        route_plan.compatible_leaves(
            ids.shape[0], LOCAL_EXPERTS, TOP_K, JOB_TOKENS, REGROUP_MAX_ROWS
        )
        <= 64
    )


def _run_device_grouped(""")
m = original(layer)
m = change(m, "from sglang.srt.layers.moe.muse_spark_wgs.runner import regroup_min_tokens",
           """from sglang.srt.layers.moe.muse_spark_wgs.runner import (
    REGROUP_FAILED,
    regroup_min_tokens,
    uses_device_grouped,
)""")
m = change(m, "Whether this call runs as one eager node of a breakable prefill graph (or eagerly), where the fast MoE",
           "Whether this call uses the large-call path, with one break per rank during graph capture. The fast MoE")
m = change(m, "During capture every node is a break that synchronizes all ranks, so this",
           "The capture barrier must match across ranks, so this")
m = change(m, "    eager_on_graph,", "    break_graph,\n    eager_on_graph,")
m = change(m, "            self._large_call_node(\n                hidden_states, topk_scores, topk_ids, post_expert_norm, output\n            )",
"""            if (
                is_in_breakable_cuda_graph()
                and self.fast_moe is not None
                and not REGROUP_FAILED
                and uses_device_grouped(topk_ids)
            ):
                # Every rank breaks here, including a rank using eager Marlin.
                # The device planner can record its work in the next segment.
                break_graph()
                self._large_call_impl(
                    hidden_states, topk_scores, topk_ids, post_expert_norm, output
                )
            else:
                self._large_call_node(
                    hidden_states, topk_scores, topk_ids, post_expert_norm, output
                )""")
for name, result in ((runner,r),(layer,m)):
    p = tree/name
    p.write_text(result)
    def blob(t):
        b=t.encode()
        return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()[:7]
    old = (base/name).read_text() if (base/name).is_file() else ""
    a = "a/"+name if old else "/dev/null"
    meta = f"index {blob(old)}..{blob(result)} 100644" if old else f"new file mode 100644\nindex 0000000..{blob(result)}"
    parts[name] = f"diff --git a/{name} b/{name}\n{meta}\n" + "".join(difflib.unified_diff(
        old.splitlines(True),result.splitlines(True),a,"b/"+name))
(scratch/"graph-experiment.diff").write_text("".join(parts.values()))
print(arm,hashlib.md5((scratch/"graph-experiment.diff").read_bytes()).hexdigest())
