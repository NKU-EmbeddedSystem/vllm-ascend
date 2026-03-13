# Single NPU (Qwen3-VL on Atlas 300I Series)

```{note}
1. Qwen3-VL on Atlas 300I series (310P) is currently experimental. In future versions, there may be behavioral changes around model coverage and performance improvement.
2. The 310P series only supports eager mode and the data type is float16.
3. Qwen3-VL requires `transformers >= 4.53.3` with Qwen3-VL model support.
```

## Overview

Qwen3-VL is the next-generation multimodal vision-language model from the Qwen series. Compared to Qwen2.5-VL, it introduces several architectural changes:

- **Nested configuration**: Uses separate `text_config` and `vision_config` sub-configs instead of flat configuration fields.
- **DeepStack visual indexes**: Uses `deepstack_visual_indexes` (layers 5, 11, 17) for deeper visual feature integration.
- **Interleaved M-RoPE**: Uses `mrope_interleaved=true` with sections `[24, 20, 20]` for multi-dimensional rotary position embeddings.
- **Vision encoder**: 24-layer vision transformer with hidden size 1024, 16 attention heads, patch size 16, and `gelu_pytorch_tanh` activation.

Supported Qwen3-VL variants on 310P (single NPU, ~21GB HBM):

| Model | Parameters | Recommended `max_model_len` |
|-------|-----------|---------------------------|
| Qwen3-VL-2B-Instruct | 2B | 8192 |
| Qwen3-VL-4B-Instruct | 4B | 4096 |

```{note}
Qwen3-VL-8B models require more than 21GB HBM and may need multi-NPU tensor parallelism on 310P.
```

## Run Qwen3-VL on Single NPU (Atlas 300I)

### Docker Setup

Run docker container:

```{code-block} bash
   :substitutions:
# Update the vllm-ascend image
export IMAGE=quay.io/ascend/vllm-ascend:|vllm_ascend_version|-310p
docker run --rm \
--name vllm-ascend \
--device /dev/davinci0 \
--device /dev/davinci_manager \
--device /dev/devmm_svm \
--device /dev/hisi_hdc \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /root/.cache:/root/.cache \
-p 8000:8000 \
-it $IMAGE bash
```

Setup environment variables:

```bash
# Load model from ModelScope to speed up download
export VLLM_USE_MODELSCOPE=True

# Set `max_split_size_mb` to reduce memory fragmentation and avoid out of memory
export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256
```

:::{note}
`max_split_size_mb` prevents the native allocator from splitting blocks larger than this size (in MB). This can reduce fragmentation and may allow some borderline workloads to complete without running out of memory. You can find more details [<u>here</u>](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha003/apiref/envref/envref_07_0061.html).
:::

### Offline Inference on Single NPU

Install required dependencies:

```bash
pip install qwen_vl_utils --extra-index-url https://download.pytorch.org/whl/cpu/
```

Run the following script to execute offline inference on a single NPU:

```python
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

MODEL_PATH = "Qwen/Qwen3-VL-2B-Instruct"

llm = LLM(
    model=MODEL_PATH,
    max_model_len=8192,
    limit_mm_per_prompt={"image": 10},
    enforce_eager=True,  # Required for 310P series
    dtype="float16",  # Required for 310P series
    compilation_config={"custom_ops": ["none", "+rms_norm", "+rotary_embedding"]},
)

sampling_params = SamplingParams(
    max_tokens=512
)

image_messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "https://modelscope.oss-cn-beijing.aliyuncs.com/resource/qwen.png",
                "min_pixels": 224 * 224,
                "max_pixels": 1280 * 28 * 28,
            },
            {"type": "text", "text": "Please provide a detailed description of this image"},
        ],
    },
]

messages = image_messages

processor = AutoProcessor.from_pretrained(MODEL_PATH)
prompt = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

image_inputs, _, _ = process_vision_info(messages, return_video_kwargs=True)

mm_data = {}
if image_inputs is not None:
    mm_data["image"] = image_inputs

llm_inputs = {
    "prompt": prompt,
    "multi_modal_data": mm_data,
}

outputs = llm.generate([llm_inputs], sampling_params=sampling_params)
generated_text = outputs[0].outputs[0].text

print(generated_text)
```

### Online Serving on Single NPU

Run docker container to start the vLLM server on a single NPU:

```{code-block} bash
   :substitutions:

# Update the vllm-ascend image
export IMAGE=quay.io/ascend/vllm-ascend:|vllm_ascend_version|-310p
docker run --rm \
--name vllm-ascend \
--device /dev/davinci0 \
--device /dev/davinci_manager \
--device /dev/devmm_svm \
--device /dev/hisi_hdc \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /root/.cache:/root/.cache \
-p 8000:8000 \
-e VLLM_USE_MODELSCOPE=True \
-e PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256 \
-it $IMAGE \
vllm serve Qwen/Qwen3-VL-2B-Instruct \
--enforce-eager \
--dtype float16 \
--max-model-len 8192 \
--max-num-batched-tokens 8192 \
--compilation-config '{"custom_ops":["none", "+rms_norm", "+rotary_embedding"]}'
```

:::{note}
Add `--max-model-len` option to avoid ValueError that the model's max seq len is larger than the maximum number of tokens that can be stored in KV cache. This will differ with different NPU series based on the HBM size. Please modify the value according to a suitable value for your NPU series.
:::

If your service starts successfully, you can see the info shown below:

```bash
INFO:     Started server process [2736]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

Once your server is started, you can query the model with input prompts:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
    "model": "Qwen/Qwen3-VL-2B-Instruct",
    "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://modelscope.oss-cn-beijing.aliyuncs.com/resource/qwen.png"}},
        {"type": "text", "text": "What is the text in the illustration?"}
    ]}
    ]
    }'
```

## 310P-Specific Configuration

The following configuration is **required** for running on the Atlas 300I (310P) series:

| Parameter | Value | Reason |
|-----------|-------|--------|
| `enforce_eager` | `True` | Graph capture is not supported on 310P |
| `dtype` | `"float16"` | bf16 is not supported on 310P ATB operators |
| `compilation_config` | `{"custom_ops": ["none", "+rms_norm", "+rotary_embedding"]}` | Enables high-performance custom ops for 310P |

:::{note}
The custom `rotary_embedding` kernel falls back to `npu_rotary_embedding` on 310P. This is handled automatically by vllm-ascend.
:::
