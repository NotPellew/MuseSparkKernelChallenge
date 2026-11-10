"""CPU-only probe inside the judge image: does SGLang 297e54fd's config and processor code accept the tiny model dir?

    docker run --rm -v <tiny>:/tiny:ro -v <repo>:/work:ro <image> python3 /work/.../cpu_probe.py /tiny

Prints versions, the parsed config, the HF processor class and the special-token ids the Muse processor resolves.
No GPU, no server; a load-time smoke check before a GPU run.
"""

import sys

import transformers

import sglang
from sglang.srt.configs.muse_spark import MuseSparkConfig  # noqa: F401  (registers the configs)

d = sys.argv[1]
print("transformers", transformers.__version__, "sglang", sglang.__version__, sglang.__file__)
cfg = transformers.AutoConfig.from_pretrained(d)
print("config", type(cfg).__name__, cfg.architectures, "text layers", cfg.text_config.num_hidden_layers,
      "experts", cfg.text_config.num_local_experts, "vision", cfg.vision_config.hidden_size, "audio", cfg.audio_config.hidden_sizes)
try:
    from transformers import AutoProcessor

    p = AutoProcessor.from_pretrained(d)
    print("AutoProcessor", type(p).__name__)
except Exception as exc:  # noqa: BLE001 - report, then try SGLang's own path
    print("AutoProcessor failed:", type(exc).__name__, str(exc)[:400])
from sglang.srt.utils.hf_transformers.processor import get_processor

p = get_processor(d, model_name=d)
tok = getattr(p, "tokenizer", p)
print("get_processor", type(p).__name__, "tokenizer", type(tok).__name__, "vocab", len(tok))
from sglang.srt.multimodal.processors.muse_spark_omni import _optional_token_id, _token_id

for name in ["<|image_start|>", "<|image_end|>", "<|patch|>", "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>",
             "<|video|>", "<|audio|>"]:
    print(" ", name, _token_id(tok, name))
print("  optional", _optional_token_id(tok, "<|soft_audio_start|>"), _optional_token_id(tok, "<|soft_audio_end|>"))
print("encode '<image>'", list(tok.encode("<image>", add_special_tokens=False)))
print("CPU_PROBE_OK")
