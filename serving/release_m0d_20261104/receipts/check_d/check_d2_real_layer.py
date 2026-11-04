"""CPU-only: the REAL MuseSpark1xFp4Experts class (tp8/ep8, judge flags published) against the patched module's guards.

Only stand-ins: (1) torch.cuda.is_available / capability / SM count report an H200 (9,0 / 132 SMs); (2) the layer's
tensors are CPU tensors whose Python-level `is_cuda` reports True; (3) the extension build (_load_kernel) is replaced by a
sentinel that raises, so prepare_layer stops right where it would call nvcc. Nothing here runs a kernel.
"""
import logging, sys, types, json, os
import torch
OUT = {}
def show(k, v): OUT[k] = v; print(f"{k}: {v}")
show("env SGLANG_ENABLE_MUSE_SPARK_FAST_MOE", os.environ.get("SGLANG_ENABLE_MUSE_SPARK_FAST_MOE"))

from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.layers.moe.utils import initialize_moe_config
reset_context()
publish(ServerArgs(model_path="dummy", tp_size=8, ep_size=8, quantization="modelopt_fp4", moe_runner_backend="marlin"),
        role="test", ranks=SpawnRanks(world_rank=0, dp_rank=None))
initialize_moe_config()

torch.cuda.is_available = lambda: True
torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
torch.cuda.current_device = lambda: 0
torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(multi_processor_count=132, major=9, minor=0, name="NVIDIA H200 (stand-in)", total_memory=141*2**30)

import sglang.srt.layers.moe.muse_spark_fast_moe as M
from sglang.srt.layers.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.quantization.muse_spark_nvfp4_moe import MuseSparkNvFp4FusedMoEMethod

class CudaClaim(torch.nn.Parameter):
    is_cuda = property(lambda self: True)

records = []
class H(logging.Handler):
    def emit(self, r): records.append(r.getMessage())
M.logger.addHandler(H()); M.logger.setLevel(logging.DEBUG)

class Sentinel(RuntimeError): pass
def stub_load_kernel(defines, deadline): raise Sentinel("SENTINEL: the build would start here with defines " + " ".join(defines))
M._load_kernel = stub_load_kernel

torch.set_default_dtype(torch.bfloat16)
qc = ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, kv_cache_quant_algo=None, group_size=16,
                       exclude_modules=["layers.0.", "layers.61.", "self_attn", "lm_head"])
show("quant_config.group_size", qc.group_size)
res = {}
for rank in range(8):
    layer = MuseSpark1xFp4Experts(num_experts=256, num_local_experts=32, local_expert_offset=32 * rank, hidden_size=4096,
                                  intermediate_size=4096, top_k=8, quant_config=qc, params_dtype=torch.bfloat16)
    norm = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                            post_norm_gain_center_type="one", residual_id=2)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(-0.4, 3.0, 4096).to(torch.bfloat16))
    norm.precompute_effective_weight()
    layer.post_expert_norm = norm
    for name in list(layer._parameters):
        p = layer._parameters[name]
        if name.endswith("weight_scale"):
            data = torch.full(p.shape, 0x50, dtype=torch.uint8).view(torch.float8_e4m3fn)
        elif name.endswith("weight_scale_2"):
            data = torch.full(p.shape, 1e-5, dtype=torch.float32)
        else:
            data = p.data
        layer._parameters[name] = CudaClaim(data, requires_grad=False)
    row = {"use_marlin": layer.use_marlin, "expert_tp": layer.expert_tp, "num_local_experts": layer.num_local_experts,
           "local_expert_offset": int(layer.local_expert_offset), "global_num_experts": layer.global_num_experts,
           "params_dtype": str(layer.params_dtype), "fast_moe_attr_initial": layer.fast_moe}
    row["_check_ep"] = M._check_ep(layer)
    row["_check_norm"] = M._check_norm(layer)
    row["_check_shapes"] = M._check_shapes(layer, 16)
    row["_check_layer"] = M._check_layer(layer, 16)
    row["_check_serving_mode"] = M._check_serving_mode()
    row["_kernel_norm_weight_ok"] = M._kernel_norm_weight(norm) is not None
    records.clear(); M._GIVE_UP.clear()
    fm = layer.quant_method._process_weights_for_marlin if False else None
    got = M.prepare_layer(layer, group_size=16)
    row["prepare_layer_result"] = None if got is None else "FastMoe"
    row["prepare_layer_logs"] = [r[:260] for r in records]
    row["give_up_reason"] = list(M._GIVE_UP)
    res[rank] = row
    del layer
show("per-rank results", json.dumps(res, indent=1))
bad = [r for r, row in res.items() if row["_check_ep"] or row["_check_norm"] or row["_check_shapes"] or row["_check_layer"] or row["_check_serving_mode"] or not row["_kernel_norm_weight_ok"] or not any("SENTINEL" in l for l in row["prepare_layer_logs"])]
show("ranks where any guard fired before the build step", bad)
print("RESULT", "ALL 8 RANKS REACH THE BUILD STEP" if not bad else "GUARD FIRED")
