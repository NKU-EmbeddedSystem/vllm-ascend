# Qwen3-VL Adaptation for Ascend NPU

This document describes the technical details of adapting the Qwen3-VL vision-language model to run on Huawei Ascend NPUs via vllm-ascend, with specific focus on Atlas 300I (310P) series support.

## Architecture Overview

Qwen3-VL (`Qwen3VLForConditionalGeneration`) is a multimodal model combining a vision transformer encoder with a language model decoder. The vllm-ascend adaptation follows the same pattern as the existing Qwen2.5-VL adaptation: inheriting from vllm's base classes and overriding components that require NPU-specific optimizations.

### Key Differences from Qwen2.5-VL

| Feature | Qwen2.5-VL | Qwen3-VL |
|---------|-----------|---------|
| Config structure | Flat (all fields at top level) | Nested (`text_config`, `vision_config` sub-configs) |
| Visual feature integration | `fullatt_block_indexes` | `deepstack_visual_indexes` ([5, 11, 17]) |
| M-RoPE interleaved | `false` | `true` |
| M-RoPE sections | Model-dependent | `[24, 20, 20]` |
| Vision hidden size | 1280 (7B) | 1024 |
| Vision depth | 32 (7B) | 24 |
| Vision heads | 16 | 16 |
| Vision activation | `quick_gelu` | `gelu_pytorch_tanh` |
| Patch size | 14 | 16 |

### Nested Configuration Handling

Qwen3-VL uses a nested configuration structure where text and vision parameters are stored under `text_config` and `vision_config` sub-objects respectively. This differs from Qwen2.5-VL where parameters like `hidden_size`, `num_attention_heads`, etc. are at the top level of the config.

The adaptation must correctly access nested config fields:

```python
# Qwen2.5-VL (flat config)
config.hidden_size
config.num_attention_heads

# Qwen3-VL (nested config)
config.text_config.hidden_size
config.text_config.num_attention_heads
config.vision_config.hidden_size
config.vision_config.num_heads
```

## Model Implementation

The model implementation resides in `vllm_ascend/models/qwen3_vl.py` and follows Method 2 from the [Adding a New Model](adding_a_new_model.md) guide — customizing existing vLLM model classes. All vision encoder components inherit from the corresponding `Qwen2_5_Vision*` base classes in vllm, and the top-level model (`AscendQwen3VLForConditionalGeneration`) inherits from `Qwen2_5_VLForConditionalGeneration`. This reuse is possible because Qwen3-VL shares the same vision encoder architecture as Qwen2.5-VL with only configuration differences.

### Vision Encoder Adaptations

#### Vision Attention (`AscendQwen3VisionAttention`)

The vision attention module is adapted for NPU execution:

1. **QKV splitting**: Reshapes the fused QKV projection output into separate Q, K, V tensors with proper head dimensions.
2. **Rotary position embedding**: Uses `torch_npu.npu_rotary_mul` for efficient NPU rotary embedding application.
3. **Flash attention**: Uses `torch_npu._npu_flash_attention_unpad` for unpadded flash attention on NPU, avoiding the need for CUDA-specific flash attention kernels.
4. **Head dimension padding**: When the head dimension falls between 64 and 128, it is padded to 128 for optimal NPU kernel performance.

#### Vision Block (`AscendQwen3VisionBlock`)

Replaces the attention module with the NPU-adapted version while keeping the MLP and normalization unchanged.

#### Vision Patch Embedding (`AscendQwen3VisionPatchEmbed`)

Replaces the standard Conv3D-based patch embedding with an equivalent matrix multiplication:

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = x.matmul(
        self.proj.weight.data.view(self.hidden_size, -1).transpose(0, 1))
    return x
```

This avoids Conv3D operations that may not be optimally supported on NPU.

#### Vision Rotary Embedding (`AscendQwen3VisionRotaryEmbedding`)

Pre-computes `inv_freq` on CPU to avoid potential issues with NPU tensor creation during initialization.

#### Vision Transformer (`AscendQwen3VisionTransformer`)

The main vision transformer adapter handles:

1. **Rotary position embedding format**: Converts rotary embeddings to the format expected by `npu_rotary_mul` (cosine/sine pairs with proper dimensionality).
2. **Interleaved vs non-interleaved RoPE**: Supports both modes through the `interleaved` flag. Qwen3-VL uses interleaved mode, which interleaves cosine/sine values rather than concatenating them.
3. **Weight padding**: Pads QKV weights and biases when head dimensions require alignment (between 64-128 range), and correspondingly pads projection weights.
4. **Window attention**: Implements windowed attention with proper index management for the vision encoder's spatial windowing scheme.

### DeepStack Visual Indexes

Qwen3-VL introduces the `deepstack_visual_indexes` feature, where visual features from specific vision encoder layers (5, 11, 17) are injected into the language model at corresponding decoder layers. This enables deeper visual-language feature integration compared to Qwen2.5-VL's approach.

The implementation routes intermediate vision encoder outputs to the appropriate language model decoder layers during forward pass.

### M-RoPE Interleaved Mode

Qwen3-VL uses interleaved multi-dimensional rotary position embeddings with sections `[24, 20, 20]` for temporal, height, and width dimensions respectively. In interleaved mode, the cosine and sine values are interleaved:

```python
# Non-interleaved (Qwen2.5-VL)
cos_new = torch.cat((cos, cos), dim=-1)
sin_new = torch.cat((sin, sin), dim=-1)

# Interleaved (Qwen3-VL)
cos_new = rearrange(torch.stack((cos, cos), dim=-1),
                    "... d two -> ...(d two)", two=2)
sin_new = rearrange(torch.stack((sin, sin), dim=-1),
                    "... d two -> ...(d two)", two=2)
```

This matches the `npu_rotary_mul` operator's expected input format for interleaved rotary embeddings.

## Model Registration

The model is registered in `vllm_ascend/models/__init__.py`:

```python
ModelRegistry.register_model(
    "Qwen3VLForConditionalGeneration",
    "vllm_ascend.models.qwen3_vl:AscendQwen3VLForConditionalGeneration"
)
```

The architecture name `Qwen3VLForConditionalGeneration` must match the `architectures` field in the model's `config.json`.

## NPU Operator Adaptations

No new NPU operators were required for Qwen3-VL. The existing vllm-ascend operators (rotary embedding, activation, layer normalization) are sufficient. The `gelu_pytorch_tanh` activation used by Qwen3-VL's vision encoder is handled via vllm's `_ACTIVATION_REGISTRY`.

### Operators Used

| Operator | Purpose | NPU Implementation |
|----------|---------|-------------------|
| `torch_npu.npu_rotary_mul` | Rotary position embedding | Native NPU kernel via `+rotary_embedding` custom op |
| `torch_npu._npu_flash_attention_unpad` | Unpadded flash attention for vision encoder | Native NPU flash attention |
| `RMSNorm` | Layer normalization | Custom NPU op via `+rms_norm` |

### 310P-Specific Constraints

The Atlas 300I (310P) series has specific limitations:

1. **Eager mode only**: `enforce_eager=True` is required as graph capture/compilation is not supported.
2. **float16 only**: ATB operators on 310P do not support bf16. Always use `dtype="float16"`.
3. **Custom ops configuration**: Use `compilation_config={"custom_ops": ["none", "+rms_norm", "+rotary_embedding"]}` to enable high-performance kernels.
4. **Memory constraints**: ~21GB HBM limits model size. Qwen3-VL-2B and 4B fit on a single 310P NPU; 8B requires multi-NPU.

## Troubleshooting

### Common Issues on 310P

**1. `RuntimeError: bf16 not supported`**

Ensure `dtype="float16"` is set. The 310P series does not support bf16 operations.

**2. `ValueError: max seq len exceeds KV cache capacity`**

Reduce `max_model_len`. On 310P with ~21GB HBM:
- Qwen3-VL-2B: up to `max_model_len=8192`
- Qwen3-VL-4B: up to `max_model_len=4096`

**3. `Graph capture not supported`**

Ensure `enforce_eager=True` is set. The 310P does not support CUDA graph-like compilation.

**4. `ModuleNotFoundError: transformers.models.qwen3_vl`**

Upgrade transformers: `pip install transformers>=4.53.3`. Earlier versions do not include Qwen3-VL model definitions.

**5. Out of memory during vision encoding**

Reduce `limit_mm_per_prompt` to process fewer images per prompt, or reduce image resolution with `max_pixels`.

**6. Rotary embedding kernel fallback**

On 310P, the custom rotary embedding kernel may fall back to `npu_rotary_embedding`. This is expected behavior and is handled automatically by vllm-ascend. Performance impact is minimal.
