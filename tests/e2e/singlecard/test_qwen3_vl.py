#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
# This file is a part of the vllm-ascend project.
"""E2E validation for Qwen3-VL on Ascend 310P.

Run `python tests/e2e/singlecard/test_qwen3_vl.py` for standalone validation,
or `pytest tests/e2e/singlecard/test_qwen3_vl.py` for pytest execution.
"""
import gc
import os

import pytest
import torch
import vllm  # noqa: F401
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import (destroy_distributed_environment,
                                              destroy_model_parallel)

import vllm_ascend  # noqa: F401

os.environ["PYTORCH_NPU_ALLOC_CONF"] = "max_split_size_mb:256"

MODEL_PATH = "/models/Qwen/Qwen3-VL-2B-Instruct"
COMMON_KWARGS = dict(
    tensor_parallel_size=1,
    enforce_eager=True,
    dtype="float16",
    max_model_len=4096,
    compilation_config={"custom_ops": ["none", "+rms_norm", "+rotary_embedding"]},
    trust_remote_code=True,
)


def clean_up():
    destroy_model_parallel()
    destroy_distributed_environment()
    gc.collect()
    torch.npu.empty_cache()


# ---------------------------------------------------------------------------
# Pytest-based tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", [MODEL_PATH])
@pytest.mark.parametrize("dtype", ["float16"])
@pytest.mark.parametrize("max_tokens", [5])
def test_qwen3_vl_text_only(model: str, dtype: str, max_tokens: int) -> None:
    """Test text-only offline inference with Qwen3-VL."""
    from tests.e2e.conftest import VllmRunner

    example_prompts = [
        "Hello, my name is",
        "The future of AI is",
    ]

    with VllmRunner(
        model,
        tensor_parallel_size=1,
        dtype=dtype,
        max_model_len=4096,
        enforce_eager=True,
        compilation_config={
            "custom_ops": ["none", "+rms_norm", "+rotary_embedding"]
        },
    ) as vllm_model:
        vllm_model.generate_greedy(example_prompts, max_tokens)


@pytest.mark.parametrize("model", [MODEL_PATH])
@pytest.mark.parametrize("dtype", ["float16"])
def test_qwen3_vl_sampling(model: str, dtype: str) -> None:
    """Test Qwen3-VL with non-greedy sampling parameters."""
    from tests.e2e.conftest import VllmRunner

    example_prompts = [
        "Hello, my name is",
        "The future of AI is",
    ]

    with VllmRunner(
        model,
        tensor_parallel_size=1,
        dtype=dtype,
        max_model_len=4096,
        enforce_eager=True,
        compilation_config={
            "custom_ops": ["none", "+rms_norm", "+rotary_embedding"]
        },
    ) as vllm_model:
        sampling_params = SamplingParams(
            max_tokens=50,
            top_p=0.95,
            top_k=50,
            temperature=0.6,
        )
        vllm_model.generate(example_prompts, sampling_params)


# ---------------------------------------------------------------------------
# Standalone runner (for manual validation outside pytest)
# ---------------------------------------------------------------------------

def run_standalone_validation():
    """Run standalone E2E validation for Qwen3-VL on 310P."""
    print("=" * 60)
    print("Qwen3-VL E2E Validation on Ascend 310P")
    print("=" * 60)

    # Test 1: Text-only offline inference
    print("\n--- Test 1: Text-only greedy inference ---")
    llm = LLM(model=MODEL_PATH, **COMMON_KWARGS)
    sampling_params = SamplingParams(max_tokens=50, temperature=0.0)
    outputs = llm.generate(["Hello, my name is"], sampling_params)
    text = outputs[0].outputs[0].text
    print(f"Prompt: 'Hello, my name is'")
    print(f"Output: {text}")
    assert len(text) > 0, "Model produced empty output!"
    del llm
    clean_up()

    # Test 2: Multiple prompts with sampling
    print("\n--- Test 2: Multi-prompt with sampling ---")
    llm = LLM(model=MODEL_PATH, **COMMON_KWARGS)
    prompts = [
        "Hello, my name is",
        "The future of AI is",
        "Once upon a time",
    ]
    sampling_params = SamplingParams(
        max_tokens=30, temperature=0.6, top_p=0.95, top_k=50
    )
    outputs = llm.generate(prompts, sampling_params)
    for i, output in enumerate(outputs):
        text = output.outputs[0].text
        print(f"Prompt {i+1}: '{prompts[i]}'")
        print(f"Output {i+1}: {text}")
        assert len(text) > 0, f"Model produced empty output for prompt {i+1}!"
    del llm
    clean_up()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_standalone_validation()
