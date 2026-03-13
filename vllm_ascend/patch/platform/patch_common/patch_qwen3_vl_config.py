#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Register Qwen3-VL config for transformers < 4.54.0.

Qwen3-VL (model_type: qwen3_vl) is not natively supported by
transformers < 4.54.0. This patch registers a custom config class
so AutoConfig.from_pretrained can load Qwen3-VL checkpoints.

Future Plan:
    Remove this patch once vllm-ascend bumps to transformers >= 4.54.0
    which includes native Qwen3-VL support.
"""

from transformers import AutoConfig, PretrainedConfig


class Qwen3VLVisionConfig(PretrainedConfig):
    model_type = "qwen3_vl"

    def __init__(
        self,
        depth=24,
        hidden_size=1024,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4096,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=2048,
        deepstack_visual_indexes=None,
        num_position_embeddings=2304,
        initializer_range=0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.deepstack_visual_indexes = deepstack_visual_indexes or []
        self.num_position_embeddings = num_position_embeddings
        self.initializer_range = initializer_range

        # Qwen3-VL uses deepstack_visual_indexes as fullatt_block_indexes
        # and doesn't have window_size / fullatt_block_indexes in config.
        # We derive fullatt_block_indexes from deepstack_visual_indexes
        # and set a default window_size for compatibility with the
        # Qwen2.5-VL vision transformer base class.
        self.fullatt_block_indexes = self.deepstack_visual_indexes
        self.window_size = spatial_merge_size * patch_size * 4  # default


class Qwen3VLConfig(PretrainedConfig):
    model_type = "qwen3_vl"

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
        tie_word_embeddings=True,
        **kwargs,
    ):
        if vision_config is not None and isinstance(vision_config, dict):
            vision_config = Qwen3VLVisionConfig(**vision_config)
        if vision_config is None:
            vision_config = Qwen3VLVisionConfig()

        self.vision_config = vision_config
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id

        # Build text_config as a PretrainedConfig so that model code
        # can access config.text_config.hidden_size, etc.
        if text_config is not None and isinstance(text_config, dict):
            self.text_config = PretrainedConfig(**text_config)
        elif text_config is None:
            self.text_config = PretrainedConfig(**kwargs)
        else:
            self.text_config = text_config

        # Flatten text_config attributes to top level for vllm compat
        # (e.g. hidden_size, num_hidden_layers, rope_scaling accessed
        # directly from config).
        for attr in [
                "hidden_size", "vocab_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "head_dim",
                "rms_norm_eps", "rope_scaling", "rope_theta",
                "intermediate_size", "max_position_embeddings", "hidden_act",
                "attention_bias", "attention_dropout",
        ]:
            val = getattr(self.text_config, attr, None)
            if val is not None:
                setattr(self, attr, val)

        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


# Register the config with AutoConfig
AutoConfig.register("qwen3_vl", Qwen3VLConfig)
