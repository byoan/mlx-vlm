import re

import mlx.nn as nn

from ..qwen3_5 import Model as Qwen3_5Model
from ..qwen3_5.qwen3_5 import sanitize_key
from ..switch_layers import (
    move_expert_projection,
    split_expert_projection,
    stack_expert_projection,
)
from .config import ModelConfig
from .fp8 import convert_qwen4_exp_fp8_weights
from .language import LanguageModel
from .vision import VisionModel

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?=\.)")


class Model(Qwen3_5Model):
    def apc_key_dependencies(self):
        return self.language_model.apc_key_dependencies()

    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config
        self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config, config)

    def sanitize(self, weights):
        # The MTP predictor is a separate speculative artifact and is not part
        # of the base conditional-generation model.
        weights = {
            key: value for key, value in weights.items() if not key.startswith("mtp.")
        }
        weights = convert_qwen4_exp_fp8_weights(weights, native_mxfp8=True)
        if self.config.text_config.ple_storage:
            weights = {
                key: value
                for key, value in weights.items()
                if ".ple.ple_embedding.ngram_embedding." not in key
            }

        if self.config.text_config.tie_word_embeddings:
            weights.pop("lm_head.weight", None)

        for layer_idx in range(self.config.text_config.num_hidden_layers):
            prefix = f"model.language_model.layers.{layer_idx}.mlp"
            for name in ("gate_proj", "up_proj", "down_proj"):
                stack_expert_projection(
                    weights,
                    f"{prefix}.experts",
                    name,
                    f"{prefix}.switch_mlp.{name}",
                    self.config.text_config.num_experts,
                )
            gate_up_key = f"{prefix}.experts.gate_up_proj"
            if gate_up_key in weights or f"{gate_up_key}.weight" in weights:
                for name in ("gate_up_proj", "down_proj"):
                    key = f"{prefix}.experts.{name}"
                    if f"{key}_scales" in weights:
                        weights[f"{key}.scales"] = weights.pop(f"{key}_scales")
                split_expert_projection(
                    weights,
                    gate_up_key,
                    [f"{prefix}.switch_mlp.gate_proj", f"{prefix}.switch_mlp.up_proj"],
                )
                move_expert_projection(
                    weights,
                    f"{prefix}.experts.down_proj",
                    f"{prefix}.switch_mlp.down_proj",
                )
                gate_up_scales_key = f"{prefix}.experts.gate_up_proj_scales"
                if gate_up_scales_key in weights:
                    gate_up_scales = weights.pop(gate_up_scales_key)
                    scales_midpoint = gate_up_scales.shape[-2] // 2
                    weights[f"{prefix}.switch_mlp.gate_proj.scales"] = gate_up_scales[
                        ..., :scales_midpoint, :
                    ]
                    weights[f"{prefix}.switch_mlp.up_proj.scales"] = gate_up_scales[
                        ..., scales_midpoint:, :
                    ]
                    weights[f"{prefix}.switch_mlp.down_proj.scales"] = weights.pop(
                        f"{prefix}.experts.down_proj_scales"
                    )

        sanitized = {}
        for key, value in weights.items():
            key = sanitize_key(key)
            key = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", key)
            if "conv1d.weight" in key and value.shape[-1] != 1:
                value = value.moveaxis(2, 1)
            sanitized[key] = value
        return sanitized

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
