#!/usr/bin/env python3
"""Build the v2g tree from a v2e tree in place (DECISION_fable.md 3.1): token-row sharded MoE pooler / unpooler in
prefill passes of 4,096 tokens or more. Exact single-occurrence replacements in three files; every other file of the
tree is checked byte-unchanged against the v2e tree's evidence (serving/m0e_v2e_20261114/evidence/tree_v2e.md5).

  python3 -I tools/v2g_edits.py <v2e tree> <main 48e35583 layernorm_sp.py> <v2e evidence/tree_v2e.md5>

The three row helpers are main 48e35583's python/sglang/srt/layers/layernorm_sp.py lines 136-190, byte for byte
(that file's md5 and the excerpt's md5 are checked).
"""
import hashlib
import sys
from pathlib import Path

MAIN_MD5 = "c43855454a2275357b9ea99381c622e0"
HELPERS_MD5 = "d075cb107f6f2ed79b35434edf3d6e17"  # lines 136-190 of main's file
LN_BASE_MD5 = "a34a0362bc05168f7d091141a2e67136"  # 297e54fd's layernorm_sp.py (v2e does not touch it)
LN = "python/sglang/srt/layers/layernorm_sp.py"
MS = "python/sglang/srt/models/muse_spark.py"
ENV = "python/sglang/srt/environ.py"


def replace_once(text: str, old: str, new: str, where: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{where}: {n} occurrences of {old[:80]!r}")
    return text.replace(old, new)


def helpers(main: Path) -> str:
    data = main.read_bytes()
    if hashlib.md5(data).hexdigest() != MAIN_MD5:
        raise SystemExit(f"{main}: not main 48e35583's layernorm_sp.py")
    lines = data.decode().splitlines(keepends=True)
    part = "".join(lines[135:190])
    if hashlib.md5(part.encode()).hexdigest() != HELPERS_MD5 or not part.startswith("def _group_size_rank("):
        raise SystemExit("main's lines 136-190 are not the three row helpers")
    return part


def edit_layernorm_sp(text: str, part: str) -> str:
    text = replace_once(text, "import torch\n\nfrom sglang.srt.runtime_context import (\n",
                        "import torch\nimport torch.distributed as dist\n\nfrom sglang.srt.runtime_context import (\n", LN)
    anchor = "    tp_group.all_gather_into_tensor(output, hidden_states)\n    return output[:num_tokens]\n\n\n"
    return replace_once(text, anchor, anchor + part + "\n\n", LN)


EDITS_MS = [
    ("from sglang.srt.model_executor.forward_batch_info import ForwardBatch\n",
     "from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode\n"),
    ("logger = logging.getLogger(__name__)\n\n",
     "logger = logging.getLogger(__name__)\n\n"
     "# Prefill passes of at least this many tokens run the MoE pooler and unpooler on token-row shards. Up to 2,048\n"
     "# tokens the expert reduction fits the custom all-reduce (16 MiB), which this must never replace; above, it is\n"
     "# NCCL already, and 4,096 leaves a margin for the two extra collective launches. One constant for every shape.\n"
     "_ROW_SHARD_MIN_TOKENS = 4096\n\n\n"
     "def _row_shard_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n"
     "    \"\"\"BF16 GEMM of one rank's token rows, with cuBLAS's reductions kept in FP32.\n\n"
     "    A shard has 1/tp_size of the rows. At some row counts cuBLAS then picks a split-K kernel that holds its\n"
     "    partial sums in BF16 (PyTorch allows that by default), which it does not pick for the replicated GEMM at\n"
     "    the full row count. Disallowing it here keeps the shard's reductions in FP32, as the replicated GEMM's\n"
     "    are. PyTorch reads the flag when the GEMM is issued, so a captured graph keeps the choice made at capture.\n"
     "    The policy has two fields, (reduced precision, split-K): both are restored exactly, and the caller's\n"
     "    split-K setting is kept while the GEMM runs (never loosened).\n"
     "    \"\"\"\n"
     "    matmul = torch.backends.cuda.matmul\n"
     "    allowed = (\n"
     "        matmul.allow_bf16_reduced_precision_reduction,\n"
     "        matmul.allow_bf16_reduced_precision_reduction_split_k,\n"
     "    )\n"
     "    matmul.allow_bf16_reduced_precision_reduction = (False, allowed[1])\n"
     "    try:\n"
     "        return bf16_gemm_dispatch(x, weight, None)\n"
     "    finally:\n"
     "        matmul.allow_bf16_reduced_precision_reduction = allowed\n\n\n"),
    ("class MuseSpark1xMoE(nn.Module):\n    def __init__(\n",
     "class MuseSpark1xMoE(nn.Module):\n"
     "    # Token counts that ran the row-sharded projections in this process (warm-up and capture; startup summary).\n"
     "    _row_shard_sizes: set = set()\n\n"
     "    def __init__(\n"),
    ("        self.unpool_gather_boundary: Optional[FusedPostNormResidualPreNorm] = None\n"
     "        self.side_stream = None\n",
     "        self.unpool_gather_boundary: Optional[FusedPostNormResidualPreNorm] = None\n"
     "        self.side_stream = None\n"
     "        # The same on every rank: configuration only.\n"
     "        self._row_shard_projections = (\n"
     "            envs.SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ.get()\n"
     "            and not _is_cpu\n"
     "            and self.pre_expert_proj is not None\n"
     "            and self.tp_size > 1\n"
     "            and self.moe_tp_size == 1\n"
     "        )\n"),
    ("            ar_workspace = None\n"
     "        output = self._forward_experts(\n"
     "            hidden_states,\n"
     "            router_input,\n"
     "            ar_workspace=ar_workspace,\n"
     "        )\n"
     "        return self._reduce_and_unpool(output, already_reduced=ar_workspace is not None)\n\n"
     "    def _reduce_and_unpool(\n"
     "        self, output: torch.Tensor, *, already_reduced: bool = False\n"
     "    ) -> torch.Tensor:\n",
     "            ar_workspace = None\n"
     "        row_shard = ar_workspace is None and self._runs_row_sharded(\n"
     "            hidden_states, forward_batch\n"
     "        )\n"
     "        if row_shard:\n"
     "            MuseSpark1xMoE._row_shard_sizes.add(hidden_states.shape[0])\n"
     "        output = self._forward_experts(\n"
     "            hidden_states,\n"
     "            router_input,\n"
     "            ar_workspace=ar_workspace,\n"
     "            row_shard=row_shard,\n"
     "        )\n"
     "        return self._reduce_and_unpool(\n"
     "            output, already_reduced=ar_workspace is not None, row_shard=row_shard\n"
     "        )\n\n"
     "    def _runs_row_sharded(self, hidden_states, forward_batch) -> bool:\n"
     "        \"\"\"Every TP rank must take the same branch (it issues collectives): read only what all ranks share.\"\"\"\n"
     "        return (\n"
     "            self._row_shard_projections\n"
     "            and forward_batch is not None\n"
     "            and forward_batch.forward_mode == ForwardMode.EXTEND\n"
     "            and hidden_states.shape[0] >= _ROW_SHARD_MIN_TOKENS\n"
     "            and hidden_states.dtype == torch.bfloat16\n"
     "            and not getattr(get_forward(), \"sp_active\", False)\n"
     "            and not torch.compiler.is_compiling()\n"
     "        )\n\n"
     "    def _reduce_and_unpool(\n"
     "        self,\n"
     "        output: torch.Tensor,\n"
     "        *,\n"
     "        already_reduced: bool = False,\n"
     "        row_shard: bool = False,\n"
     "    ) -> torch.Tensor:\n"
     "        if row_shard:\n"
     "            # The expert sum reduce-scattered by token rows; each rank unpools its rows, then all ranks gather.\n"
     "            num_tokens = output.shape[0]\n"
     "            output = layernorm_sp.reduce_scatter_token_rows(output)\n"
     "            output = _row_shard_gemm(output, self.post_expert_proj.weight)\n"
     "            return layernorm_sp.all_gather_token_rows(output, total_rows=num_tokens)\n"),
    ("        router_input: Optional[torch.Tensor] = None,\n"
     "        *,\n"
     "        ar_workspace=None,\n"
     "    ) -> torch.Tensor:\n"
     "        if hidden_states.shape[0] == 0:\n",
     "        router_input: Optional[torch.Tensor] = None,\n"
     "        *,\n"
     "        ar_workspace=None,\n"
     "        row_shard: bool = False,\n"
     "    ) -> torch.Tensor:\n"
     "        if hidden_states.shape[0] == 0:\n"),
    ("        elif _is_cpu:\n"
     "            expert_input, _ = self.pre_expert_proj(hidden_states)\n"
     "        else:\n"
     "            comm = get_parallel().tp_group.ca_comm if self.tp_size > 1 else None\n",
     "        elif _is_cpu:\n"
     "            expert_input, _ = self.pre_expert_proj(hidden_states)\n"
     "        elif row_shard:\n"
     "            # This rank pools its token rows; the gather gives every rank all of them, trimmed to T.\n"
     "            expert_input = layernorm_sp.all_gather_token_rows(\n"
     "                _row_shard_gemm(\n"
     "                    layernorm_sp.shard_token_rows(hidden_states),\n"
     "                    self.pre_expert_proj.weight,\n"
     "                ),\n"
     "                total_rows=hidden_states.shape[0],\n"
     "            )\n"
     "        else:\n"
     "            comm = get_parallel().tp_group.ca_comm if self.tp_size > 1 else None\n"),
    ("    def log_startup_summary(self) -> None:\n"
     "        \"\"\"The scheduler calls this after graph capture and KV sizing: repeat the fast MoE's per-rank layer\n"
     "        summary near the end of startup (its first line comes at weight loading). Nothing without the fast MoE.\"\"\"\n"
     "        experts = next(\n",
     "    def log_startup_summary(self) -> None:\n"
     "        \"\"\"The scheduler calls this after graph capture and KV sizing: repeat the fast MoE's per-rank layer\n"
     "        summary near the end of startup (its first line comes at weight loading). Nothing without the fast MoE.\n"
     "        Before it, on every rank, the row-sharded projections' line.\"\"\"\n"
     "        self._log_row_shard_summary()\n"
     "        experts = next(\n"),
    ("    def get_attention_sliding_window_size(self) -> Optional[int]:\n",
     "    def _log_row_shard_summary(self) -> None:\n"
     "        \"\"\"One line per rank: are the MoE projections row-sharded, and at which token counts did they run so\n"
     "        (the captured sizes: a replay runs no Python).\"\"\"\n"
     "        layers = [m for m in self.modules() if isinstance(m, MuseSpark1xMoE)]\n"
     "        sharded = [m for m in layers if m._row_shard_projections]\n"
     "        if sharded:\n"
     "            sizes = sorted(MuseSpark1xMoE._row_shard_sizes)\n"
     "            taken = (\n"
     "                f\"taken at {len(sizes)} sizes from {sizes[0]} to {sizes[-1]} tokens\"\n"
     "                if sizes\n"
     "                else \"not taken yet\"\n"
     "            )\n"
     "            state = f\"on ({len(sharded)} layers, TP{sharded[0].tp_size}, {taken})\"\n"
     "        elif not layers:\n"
     "            state = \"off (no MoE layer)\"\n"
     "        elif not envs.SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ.get():\n"
     "            state = \"off (SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ=0)\"\n"
     "        elif layers[0].tp_size == 1:\n"
     "            state = \"off (TP1)\"\n"
     "        elif _is_cpu:\n"
     "            state = \"off (CPU)\"\n"
     "        elif layers[0].moe_tp_size != 1:\n"
     "            state = \"off (expert TP)\"\n"
     "        else:\n"
     "            state = \"off (no pooler)\"\n"
     "        logger.info(\n"
     "            \"[row-shard] MoE pooler and unpooler on token-row shards for prefill passes of %d tokens or more: %s\",\n"
     "            _ROW_SHARD_MIN_TOKENS,\n"
     "            state,\n"
     "        )\n\n"
     "    def get_attention_sliding_window_size(self) -> Optional[int]:\n"),
]

EDIT_ENV = ("    SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)\n",
            "    SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)\n"
            "    # In TP prefill passes of 4096 tokens or more, run the MoE pooler and unpooler on token-row shards (all-gather\n"
            "    # after each; the expert all-reduce becomes a reduce-scatter) instead of on every rank. 0 keeps stock's path.\n"
            "    SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ = EnvBool(True)\n")


def main() -> int:
    tree, main_file, tree_md5 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    want = {}
    for line in tree_md5.read_text().splitlines():
        md5, rel = line.split(maxsplit=1)
        want[rel.removeprefix("./")] = md5
    for rel, md5 in want.items():
        if hashlib.md5((tree / rel).read_bytes()).hexdigest() != md5:
            raise SystemExit(f"{rel}: not v2e's bytes")
    part = helpers(main_file)
    p = tree / LN
    if hashlib.md5(p.read_bytes()).hexdigest() != LN_BASE_MD5:
        raise SystemExit(f"{LN}: not 297e54fd's bytes")
    p.write_text(edit_layernorm_sp(p.read_text(), part))
    p = tree / MS
    text = p.read_text()
    for old, new in EDITS_MS:
        text = replace_once(text, old, new, MS)
    p.write_text(text)
    p = tree / ENV
    p.write_text(replace_once(p.read_text(), *EDIT_ENV, ENV))
    changed = {LN, MS, ENV}
    for rel, md5 in want.items():
        same = hashlib.md5((tree / rel).read_bytes()).hexdigest() == md5
        if same == (rel in changed):
            raise SystemExit(f"{rel}: {'unchanged' if same else 'changed'} (unexpected)")
    print(f"V2G_EDITS_OK: {LN}, {MS} ({len(EDITS_MS)} edits), {ENV}; {len(want) - 2} other v2e files unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
