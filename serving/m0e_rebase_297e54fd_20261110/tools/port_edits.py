#!/usr/bin/env python3
"""Port M0e v4 (8c74d628, built on SGLang a55ab7d5) onto SGLang 297e54fd (v0.5.23), in place on one tree.

usage: python3 -I -B port_edits.py <tree>

<tree> must hold, unmodified:
- the three 297e54fd base files the patch touches (git archive 297e54fd of python/sglang/srt/environ.py,
  python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py, python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py);
- v4's package python/sglang/srt/layers/moe/muse_spark_wgs/ exactly as v4's patch.diff creates it.

Every edit is an exact string replacement that must match exactly once; any miss aborts with exit 1 and leaves the
tree as it was. The base-file hunks are v4's hunks, moved to the files' new paths; the package edits are the only
changes the new base forces (REPORT.md section 4). The CUDA sources under csrc/ are not touched.
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) / "python/sglang/srt"

EDITS = [
    # ---------------------------------------------------------------------------------- environ.py (v4 hunk 1)
    ("environ.py",
     "    # Fuse the unpooler all-gather into the FFN-boundary norm-residual kernel.\n"
     "    SGLANG_ENABLE_MUSE_SPARK_AG_NORM_FUSION = EnvBool(True)\n",
     "    # Fuse the unpooler all-gather into the FFN-boundary norm-residual kernel.\n"
     "    SGLANG_ENABLE_MUSE_SPARK_AG_NORM_FUSION = EnvBool(True)\n"
     "    # Run Muse Spark's NVFP4 routed experts on layers/moe/muse_spark_wgs (SM90, --moe-runner-backend marlin);\n"
     "    # a layer that fails its load-time checks keeps Marlin.\n"
     "    SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)\n"),
    # ------------------------------------------------------- layers/muse_spark/muse_spark_fp4_moe.py (v4 hunks)
    ("layers/muse_spark/muse_spark_fp4_moe.py",
     "    post-expert norm.\n    \"\"\"\n\n    def __init__(\n",
     "    post-expert norm.\n    \"\"\"\n\n"
     "    # Experts layers built with the Marlin backend in this process.\n"
     "    num_marlin_layers = 0\n\n"
     "    def __init__(\n"),
    ("layers/muse_spark/muse_spark_fp4_moe.py",
     "        self.dispatcher = _DirectDispatcher()\n",
     "        self.dispatcher = _DirectDispatcher()\n"
     "        # Set at load by MuseSparkNvFp4FusedMoEMethod when the fast MoE takes this layer.\n"
     "        self.fast_moe = None\n"),
    ("layers/muse_spark/muse_spark_fp4_moe.py",
     "        self.use_marlin = self.moe_runner_backend.is_marlin()\n",
     "        self.use_marlin = self.moe_runner_backend.is_marlin()\n"
     "        if self.use_marlin:\n"
     "            # The fast MoE logs its per-rank preparation summary once this many layers are prepared.\n"
     "            MuseSpark1xFp4Experts.num_marlin_layers += 1\n"),
    ("layers/muse_spark/muse_spark_fp4_moe.py",
     "        if pre_expert_norm is not None:\n"
     "            hidden_states = pre_expert_norm(hidden_states)\n"
     "        expert_outputs, local_topk_ids = self._marlin_expert_outputs(\n",
     "        if pre_expert_norm is not None:\n"
     "            hidden_states = pre_expert_norm(hidden_states)\n"
     "        if self.fast_moe is not None:\n"
     "            # Folds the post-expert norm and the top-k sum; the Marlin weights were never built.\n"
     "            return self.fast_moe.forward(\n"
     "                hidden_states=hidden_states,\n"
     "                topk_ids=topk_ids,\n"
     "                topk_weights=topk_scores,\n"
     "                post_expert_norm=post_expert_norm,\n"
     "            )\n"
     "        expert_outputs, local_topk_ids = self._marlin_expert_outputs(\n"),
    # ----------------------------------------------------- layers/muse_spark/muse_spark_nvfp4_moe.py (v4 hunks)
    ("layers/muse_spark/muse_spark_nvfp4_moe.py",
     "from __future__ import annotations\n\nfrom typing import cast\n\nimport torch\n\n"
     "from sglang.srt.layers.quantization.modelopt_quant import (\n",
     "from __future__ import annotations\n\nimport logging\nfrom typing import cast\n\nimport torch\n\n"
     "from sglang.srt.environ import envs\n"
     "from sglang.srt.layers.quantization.modelopt_quant import (\n"),
    ("layers/muse_spark/muse_spark_nvfp4_moe.py",
     "from sglang.srt.layers.utils import copy_or_rebind_param\n\n\n",
     "from sglang.srt.layers.utils import copy_or_rebind_param\n\n"
     "logger = logging.getLogger(__name__)\n\n\n"),
    ("layers/muse_spark/muse_spark_nvfp4_moe.py",
     "    def _process_weights_for_marlin(self, layer):\n",
     "    def _process_weights_for_marlin(self, layer):\n"
     "        if _fast_moe_may_run():\n"
     "            # Before local admission and on every layer, so all ranks refuse online updates alike.\n"
     "            layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR\n"
     "            # Must run before the Marlin repack: it reads the checkpoint layout.\n"
     "            fast_moe = _prepare_fast_moe(layer, group_size=self.quant_config.group_size)\n"
     "            if fast_moe is not None:\n"
     "                layer.fast_moe = fast_moe\n"
     "                # The layer owns the packed banks now; free the checkpoint layout.\n"
     "                for _, native in self._MARLIN_PARAM_ALIASES:\n"
     "                    del layer._parameters[native]\n"
     "                return None\n"),
    ("layers/muse_spark/muse_spark_nvfp4_moe.py",
     "        return result\n\n    def process_weights_after_loading(self, layer):\n",
     "        return result\n\n"
     "    def restore_weights_before_loading(self, layer):\n"
     "        if _fast_moe_may_run():\n"
     "            raise RuntimeError(_FAST_MOE_UPDATE_ERROR)\n"
     "        super().restore_weights_before_loading(layer)\n\n"
     "    def process_weights_after_loading(self, layer):\n"),
    ("layers/muse_spark/muse_spark_nvfp4_moe.py",
     "__all__ = [\n    \"MuseSparkNvFp4FusedMoEMethod\",\n    \"_align_fp4_moe_weights_for_flashinfer_trtllm\",\n]\n",
     "__all__ = [\n    \"MuseSparkNvFp4FusedMoEMethod\",\n    \"_align_fp4_moe_weights_for_flashinfer_trtllm\",\n]\n"
     "\n\n"
     "_FAST_MOE_UPDATE_ERROR = (\n"
     "    \"Online weight updates are not supported while SGLANG_ENABLE_MUSE_SPARK_FAST_MOE is on for \"\n"
     "    \"Marlin experts on SM90: fast-MoE banks are derived at load and not refreshed. Restart with \"\n"
     "    \"SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0 to allow online updates.\"\n"
     ")\n"
     "\n\n"
     "def _fast_moe_may_run() -> bool:\n"
     "    \"\"\"Startup facts every rank shares (the switch, one GPU type per node), never a local admission\n"
     "    result: whether any layer of this process could take the fast MoE.\"\"\"\n"
     "    return (\n"
     "        envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()\n"
     "        and torch.cuda.is_available()\n"
     "        and torch.cuda.get_device_capability() == (9, 0)\n"
     "    )\n"
     "\n\n"
     "def _prepare_fast_moe(layer, *, group_size: int):\n"
     "    \"\"\"The fast MoE state for this layer, or None to keep stock Marlin; only detected damage is raised.\"\"\"\n"
     "    try:\n"
     "        from sglang.srt.layers.moe.muse_spark_wgs import admission\n"
     "    except Exception:  # noqa: BLE001 - a broken optional backend must not stop stock serving\n"
     "        logger.warning(\"[fast-moe] import failed; stock Marlin\", exc_info=True)\n"
     "        return None\n"
     "    try:\n"
     "        return admission.prepare_layer(layer, group_size=group_size)\n"
     "    except admission.FastMoeIntegrityError:\n"
     "        raise\n"
     "    except Exception:  # noqa: BLE001 - same: any other preparation failure keeps stock\n"
     "        logger.warning(\"[fast-moe] preparation failed; stock Marlin\", exc_info=True)\n"
     "        return None\n"),
    # ------------------------------------------------ package edits the new base forces (REPORT.md section 4)
    # 297e54fd removed expert TP from the NVFP4 experts (no MuseSpark1xFp4Experts.expert_tp; models/muse_spark.py
    # refuses moe_tp_size != 1 for NVFP4). Reading the attribute would raise AttributeError and keep every layer stock.
    ("layers/moe/muse_spark_wgs/admission.py",
     "    if not layer.moe_runner_config.is_gated or layer.expert_tp:\n"
     "        return \"needs gated SwiGLU experts without expert TP\"\n",
     "    # Expert TP would split inter below the full 4096; the shape check below refuses that.\n"
     "    if not layer.moe_runner_config.is_gated:\n"
     "        return \"needs gated SwiGLU experts\"\n"),
    # 297e54fd moved layers/muse_spark_layers.py to layers/muse_spark/muse_spark_layers.py (content identical).
    ("layers/moe/muse_spark_wgs/admission.py",
     "    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale\n",
     "    from sglang.srt.layers.muse_spark.muse_spark_layers import (\n"
     "        MuseSpark1xRMSNormWithInputScale,\n"
     "    )\n"),
    # 297e54fd moved stock's finalize to kernels/ops/moe/muse_spark_post_expert_finalize_triton.py; with slot ids,
    # which stock Marlin always passes, it now runs its Triton kernel at every width (the torch path is gone for it).
    ("layers/moe/muse_spark_wgs/selftest.py",
     "    \"\"\"Stock's own finalize (the FP32 torch path below 32 tokens) on known rows vs this file's reference norm.\n",
     "    \"\"\"Stock's own finalize (its Triton kernel, as stock Marlin runs it) on known rows vs this file's reference norm.\n"),
    ("layers/moe/muse_spark_wgs/selftest.py",
     "    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (\n",
     "    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (\n"),
]


def main() -> int:
    texts = {}
    for rel, old, _ in EDITS:
        p = ROOT / rel
        texts.setdefault(rel, p.read_text())
    work = dict(texts)
    for i, (rel, old, new) in enumerate(EDITS):
        n = work[rel].count(old)
        if n != 1:
            print(f"edit {i} ({rel}): anchor found {n} times, want 1; nothing written", file=sys.stderr)
            return 1
        work[rel] = work[rel].replace(old, new, 1)
    for rel, text in work.items():
        (ROOT / rel).write_text(text)
    print(f"port_edits: {len(EDITS)} edits applied to {len(work)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
