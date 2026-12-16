# SPDX-License-Identifier: Apache-2.0
"""Platform validation of neuron_config.mixed_batching (CPU, no device)."""

from types import SimpleNamespace

import pytest

from vllm_neuron.vllm.platform import NeuronPlatform

validate = NeuronPlatform._validate_mixed_batching


def _config(neuron=None, **over):
    neuron_config = {
        "mixed_batching": True,
        "kv_segment_size_buckets": [1024],
        "num_seqs_buckets": [1, 2, 4, 8],
    }
    neuron_config.update(neuron or {})
    cfg = SimpleNamespace(
        additional_config={"neuron_config": neuron_config},
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            enable_expert_parallel=False,
            decode_context_parallel_size=1,
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
        model_config=SimpleNamespace(
            enable_prompt_embeds=False,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        ),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=32),
        scheduler_config=SimpleNamespace(
            long_prefill_token_threshold=512,
            max_num_seqs=8,
            max_num_batched_tokens=1024,
        ),
    )
    for path, value in over.items():
        obj = cfg
        *parents, leaf = path.split("__")
        for name in parents:
            obj = getattr(obj, name)
        setattr(obj, leaf, value)
    return cfg


def test_supported_config_passes():
    validate(_config(), use_v2_runner=True)


def test_flag_off_skips_every_check():
    # A config mixed mode would reject passes untouched with the flag off.
    cfg = _config(
        {"mixed_batching": False, "kv_segment_size_buckets": None},
        scheduler_config__long_prefill_token_threshold=0,
        speculative_config=object(),
    )
    validate(cfg, use_v2_runner=False)
    del cfg.additional_config["neuron_config"]["mixed_batching"]
    validate(cfg, use_v2_runner=False)


@pytest.mark.parametrize(
    "neuron, over, v2, match",
    [
        ({}, {}, False, "Model Runner V1"),
        ({}, {"parallel_config__data_parallel_size": 2}, True, "data parallel"),
        ({}, {"parallel_config__enable_expert_parallel": True}, True, "expert"),
        (
            {},
            {"parallel_config__decode_context_parallel_size": 2},
            True,
            "context parallel",
        ),
        ({"attention_dp_size": 2}, {}, True, "attention data"),
        ({}, {"speculative_config": object()}, True, "speculative"),
        ({"max_jump_forward_tokens": 4}, {}, True, "jump-forward"),
        ({"enable_structured_outputs": True}, {}, True, "structured"),
        ({}, {"lora_config": object()}, True, "LoRA"),
        ({}, {"kv_transfer_config": object()}, True, "KV connector"),
        ({}, {"model_config__enable_prompt_embeds": True}, True, "prompt embeds"),
        (
            {},
            {"model_config__hf_config__architectures": ["Qwen3ForCausalLM"]},
            True,
            "Llama only",
        ),
        ({}, {"cache_config__cache_dtype": "fp8"}, True, "BF16 only"),
        ({"mixed_batching": 1}, {}, True, "must be a bool"),
        (
            {},
            {"scheduler_config__long_prefill_token_threshold": 0},
            True,
            "long-prefill-token-threshold",
        ),
        (
            {},
            {"scheduler_config__long_prefill_token_threshold": 320},
            True,
            "multiple of 128",
        ),
        (
            {},
            {
                "cache_config__block_size": 256,
                "scheduler_config__long_prefill_token_threshold": 384,
            },
            True,
            "block_size",
        ),
        ({}, {"scheduler_config__max_num_batched_tokens": 511}, True, "C \\(512\\)"),
        (
            {},
            {
                "scheduler_config__max_num_batched_tokens": 132,
                "scheduler_config__long_prefill_token_threshold": 128,
            },
            True,
            "max_num_seqs",
        ),
        ({"kv_segment_size_buckets": None}, {}, True, "kv_segment_size_buckets"),
        ({"num_seqs_buckets": None}, {}, True, "num_seqs_buckets"),
    ],
)
def test_unsupported_configs_raise(neuron, over, v2, match):
    with pytest.raises(ValueError, match=match):
        validate(_config(neuron, **over), use_v2_runner=v2)


def test_unsupported_items_listed_together():
    cfg = _config({"attention_dp_size": 2}, lora_config=object())
    with pytest.raises(ValueError, match="attention data parallelism; LoRA"):
        validate(cfg, use_v2_runner=True)


def test_mixed_batching_never_falls_back_to_v1():
    from vllm_neuron.vllm.model_runner_v2_policy import _raise_if_v2_only

    cfg = _config()
    cfg.model_config.is_hybrid = False
    with pytest.raises(ValueError, match="VLLM_USE_V2_MODEL_RUNNER=0"):
        _raise_if_v2_only(cfg, None)
    policy = SimpleNamespace(unsupported_features=["pipeline parallelism"])
    with pytest.raises(ValueError, match="does not support pipeline"):
        _raise_if_v2_only(cfg, policy)
    # Flag off: the V1 fallback stays allowed.
    cfg.additional_config["neuron_config"]["mixed_batching"] = False
    _raise_if_v2_only(cfg, None)


def test_mixed_decode_row_buckets_subset():
    from vllm_neuron.utils.bucket_utils import mixed_decode_buckets

    seqs = [1, 2, 4, 8, 16, 32, 64, 128]
    assert mixed_decode_buckets(seqs, 2) == [2, 4, 8, 16, 32, 64, 128]
    assert mixed_decode_buckets(seqs, 2, allowed=[128, 8, 32]) == [8, 32, 128]
    # A bucket that is not mixed-eligible (odd at LNC2) is rejected.
    with pytest.raises(ValueError, match="not eligible"):
        mixed_decode_buckets(seqs, 2, allowed=[1, 128])
    # The largest eligible bucket must stay, or a full batch has no graph.
    with pytest.raises(ValueError, match="largest"):
        mixed_decode_buckets(seqs, 2, allowed=[8, 32])


def test_mixed_decode_row_buckets_needs_mixed_batching():
    from vllm_neuron.model.neuron_config import NeuronConfig

    with pytest.raises(ValueError, match="mixed_batching is off"):
        NeuronConfig.from_dict({"mixed_decode_row_buckets": [8, 128]})
    cfg = NeuronConfig.from_dict(
        {"mixed_batching": True, "mixed_decode_row_buckets": [8, 128]}
    )
    assert cfg.mixed_decode_row_buckets == [8, 128]
