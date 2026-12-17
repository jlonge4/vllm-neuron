# SPDX-License-Identifier: Apache-2.0
"""Prefix flash attention in the mixed continuation chunk: metadata, the
chunk's prior bucket and the mixed compile targets.

The forward adapter is loaded as in test_mixed_inputs.py, so these tests need
torch, numpy and vLLM only.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_mixed_inputs import _forward_adapter_module, _groups

C, B = 896, 4


def _meta(kv_segment_size, prefix_flash, cached=896):
    fa = _forward_adapter_module()
    return fa.build_mixed_attention_metadata(
        _groups(),
        num_chunk_tokens=C,
        chunk_block_tables=[torch.zeros(1, 128, dtype=torch.int32)],
        chunk_slot_mappings=[torch.zeros(C, dtype=torch.int64)],
        cached_seq_len=torch.tensor([[cached]], dtype=torch.int32),
        kv_segment_size=kv_segment_size,
        decode_block_tables=[torch.zeros(B, 64, dtype=torch.int32)],
        decode_slot_mappings=[torch.zeros(B, dtype=torch.int64)],
        prefix_flash=prefix_flash,
    )


def test_mixed_metadata_marks_the_chunk_for_prefix_flash():
    meta = _meta(896, True)
    for name in ("layers.0.self_attn", "layers.1.self_attn"):
        layer = meta[name]
        chunk = layer["mixed_chunk"][name]
        assert chunk["prefix_flash"] is True
        # The model takes the prefix flash branch on this pair.
        assert chunk["kv_segment_size"] == 896
        assert int(chunk["cached_seq_len"]) == 896
        assert "prefix_flash" not in layer["mixed_decode"][name]
        assert "prefix_flash" not in layer


def test_mixed_metadata_default_keeps_segmented():
    chunk = _meta(1024, False)["layers.0.self_attn"]["mixed_chunk"]
    assert "prefix_flash" not in chunk["layers.0.self_attn"]


def test_first_segment_never_marked():
    # A first segment has kv_segment_size 0: flash attention, no prior.
    chunk = _meta(0, True, cached=0)["layers.0.self_attn"]["mixed_chunk"]
    layer = chunk["layers.0.self_attn"]
    assert not layer.get("kv_segment_size") and "prefix_flash" not in layer


# ---------------------------------------------------------------------------
# Runner: the chunk's kv_segment_size and the step metadata
# ---------------------------------------------------------------------------


def _runner(prefix_flash, prior_buckets=None, segmented_variants=True,
            max_model_len=4096, mixed_chunks=(896,), runtime_prior=False,
            runtime_prior_max=None):
    from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2

    r = SimpleNamespace(
        neuron_config=SimpleNamespace(
            prefill_first_segment_flash=True,
            prefill_prefix_flash=prefix_flash,
            prefix_prior_buckets=prior_buckets,
            prefill_runtime_prior=runtime_prior,
            prefill_runtime_prior_max=runtime_prior_max,
            num_batched_tokens_buckets=[512, 1024],
            kv_segment_size_buckets=[1024],
            mixed_segmented_variants=segmented_variants,
        ),
        kv_segment_size=1024,
        max_model_len=max_model_len,
        mixed_chunk_buckets=list(mixed_chunks),
        mixed_decode_buckets=[4, 8],
        _dp_collectives_active=lambda: False,
    )
    for name in (
        "first_segment_flash_enabled",
        "prefix_flash_enabled",
        "prefix_prior_buckets",
        "runtime_prior_segment",
        "runtime_prior_bucket",
        "_runtime_prior_kernel_segment",
        "_static_prefix_prior_buckets",
        "prefix_prior_bucket",
        "prefill_segment_buckets",
        "_mixed_chunk_kv_segment_size",
    ):
        setattr(r, name, getattr(NeuronModelRunnerV2, name).__get__(r))
    return r


def test_prior_buckets_default_to_doubling_mixed_chunk():
    r = _runner(True)
    # 896 x 1, 2, 4, then the chunk multiple that holds 4095.
    assert r.prefix_prior_buckets() == [896, 1792, 3584, 4480]
    # Without mixed chunks the largest prefill bucket sets the step.
    assert _runner(True, mixed_chunks=()).prefix_prior_buckets() == [
        1024, 2048, 4096
    ]


@pytest.mark.parametrize(
    "prefix_flash, cached, segmented, expected",
    [
        (False, 0, None, 0),  # first segment -> flash
        (False, 896, None, 1024),  # stock: the segmented segment size
        (True, 0, None, 0),
        (True, 896, None, 896),  # the prior bucket that holds the prefix
        (True, 897, None, 1792),
        (True, 2688, None, 3584),  # doubling buckets: 896, 1792, 3584, 4480
        (True, 0, True, 896),  # warmup at prior 0: smallest prior bucket
        (True, 0, False, 0),
        (True, 0, 3584, 3584),  # warmup names a prior bucket
        (False, 0, True, 1024),
        (True, 0, np.bool_(True), 896),
    ],
)
def test_mixed_chunk_kv_segment_size(prefix_flash, cached, segmented, expected):
    r = _runner(prefix_flash)
    assert r._mixed_chunk_kv_segment_size(cached, segmented) == expected


def test_mixed_chunk_kv_segment_size_rejects_negative():
    with pytest.raises(ValueError):
        _runner(True)._mixed_chunk_kv_segment_size(0, -1)


def _mixed_model_input(kv_segment_size):
    return SimpleNamespace(
        mixed_num_chunk_tokens=C,
        mixed_chunk_block_tables=(torch.zeros(1, 128, dtype=torch.int32),),
        mixed_chunk_slot_mappings=(torch.zeros(C, dtype=torch.int64),),
        cached_seq_len=896 if kv_segment_size else 0,
        positions=torch.zeros(C + B, dtype=torch.int32),
        kv_segment_size=kv_segment_size,
        block_tables=[torch.zeros(B, 64, dtype=torch.int32)],
        mixed_decode_slot_mappings=(torch.zeros(B, dtype=torch.int64),),
        mixed_packed_seq_start=None,
    )


@pytest.mark.parametrize(
    "prefix_flash, kv_segment_size, marked",
    [(True, 896, True), (True, 0, False), (False, 1024, False)],
)
def test_step_metadata_of_a_mixed_step(prefix_flash, kv_segment_size, marked):
    from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2

    r = _runner(prefix_flash)
    r._kv_cache_config = SimpleNamespace(kv_cache_groups=_groups())
    meta = NeuronModelRunnerV2._build_step_attention_metadata(
        r, _mixed_model_input(kv_segment_size)
    )
    chunk = meta["layers.0.self_attn"]["mixed_chunk"]["layers.0.self_attn"]
    assert bool(chunk.get("prefix_flash")) is marked


# ---------------------------------------------------------------------------
# Worker: mixed compile targets
# ---------------------------------------------------------------------------


def _worker(runner):
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    w = SimpleNamespace(model_runner=runner)
    w._decode_compile_targets = lambda: [(4, 2048), (8, 2048)]
    return w, NeuronWorker


@pytest.mark.parametrize(
    "prefix_flash, segmented_variants, variants",
    [
        (False, True, [False, True]),
        (True, True, [False, 896, 1792, 3584, 4480]),
        (True, False, [False]),  # first-segment graphs only
    ],
)
def test_mixed_compile_targets(prefix_flash, segmented_variants, variants):
    w, worker_cls = _worker(
        _runner(prefix_flash, segmented_variants=segmented_variants)
    )
    targets = worker_cls._mixed_compile_targets(w)
    assert len(targets) == 2 * len(variants)
    for b in (4, 8):
        got = [s for c, bb, ctx, s in targets if bb == b]
        assert got == variants
        assert all(type(s) is type(v) for s, v in zip(got, variants))


def test_runtime_prior_collapses_to_one_prior_bucket():
    r = _runner(True, max_model_len=9216, mixed_chunks=(1024,), runtime_prior=True)
    assert r.runtime_prior_segment() == 1024
    assert r.prefix_prior_buckets() == [9216]
    # Every prior, 0 to 9184, takes the one bucket.
    for cached in (0, 32, 1000, 4096, 9184):
        assert r._mixed_chunk_kv_segment_size(cached, True) == 9216
    # Rounded up to the segment.
    r = _runner(True, max_model_len=9000, mixed_chunks=(1024,), runtime_prior=True)
    assert r.prefix_prior_buckets() == [9216]
    # Off: the doubling buckets; without prefix flash the flag does nothing.
    assert _runner(True, max_model_len=9216, mixed_chunks=(1024,)).prefix_prior_buckets() == [
        1024, 2048, 4096, 8192, 9216
    ]
    assert _runner(False, runtime_prior=True).runtime_prior_segment() == 0


def test_runtime_prior_cuts_mixed_graphs():
    on = _runner(True, max_model_len=9216, mixed_chunks=(1024,), runtime_prior=True)
    off = _runner(True, max_model_len=9216, mixed_chunks=(1024,))
    n_on = len(_worker(on)[1]._mixed_compile_targets(_worker(on)[0]))
    n_off = len(_worker(off)[1]._mixed_compile_targets(_worker(off)[0]))
    # Per decode target: first segment + 1 prior bucket instead of + 5.
    assert (n_on, n_off) == (2 * 2, 2 * 6)


@pytest.mark.parametrize("runtime_prior, expected", [(True, 1024), (False, None)])
def test_step_metadata_marks_runtime_prior(runtime_prior, expected):
    from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2

    r = _runner(True, runtime_prior=runtime_prior)
    r._kv_cache_config = SimpleNamespace(kv_cache_groups=_groups())
    meta = NeuronModelRunnerV2._build_step_attention_metadata(r, _mixed_model_input(4096))
    chunk = meta["layers.0.self_attn"]["mixed_chunk"]["layers.0.self_attn"]
    assert chunk.get("runtime_prior_segment") == expected


def test_runtime_prior_max_keeps_static_buckets_above_it():
    r = _runner(True, max_model_len=9216, mixed_chunks=(1024,), runtime_prior=True,
                runtime_prior_max=4000)
    # Runtime bucket 4096 (4000 rounded to the segment), then the static
    # doubling buckets above it.
    assert r.prefix_prior_buckets() == [4096, 8192, 9216]
    assert r.runtime_prior_bucket() == 4096
    for cached, bucket in ((0, 4096), (32, 4096), (4096, 4096), (4128, 8192), (9184, 9216)):
        assert r._mixed_chunk_kv_segment_size(cached, True) == bucket
    # Only the runtime bucket runs the runtime kernel.
    assert r.runtime_prior_segment(4096) == 1024
    assert r.runtime_prior_segment(8192) == 0
    assert r.runtime_prior_segment(9216) == 0
    # Explicit static buckets: the ones above the runtime bucket stay.
    r = _runner(True, prior_buckets=[2048, 4096, 9216], max_model_len=9216,
                mixed_chunks=(1024,), runtime_prior=True, runtime_prior_max=4096)
    assert r.prefix_prior_buckets() == [4096, 9216]
    # A cap at or above max_model_len gives the one runtime bucket.
    r = _runner(True, max_model_len=9216, mixed_chunks=(1024,), runtime_prior=True,
                runtime_prior_max=20000)
    assert r.prefix_prior_buckets() == [9216]
    assert r.runtime_prior_segment(9216) == 1024


def test_runtime_prior_max_mixed_graphs():
    on = _runner(True, max_model_len=9216, mixed_chunks=(1024,), runtime_prior=True,
                 runtime_prior_max=4096)
    # Per decode target: first segment + runtime 4096 + static 8192, 9216.
    assert len(_worker(on)[1]._mixed_compile_targets(_worker(on)[0])) == 2 * 4


def test_runtime_prior_config_validation():
    from vllm_neuron.model.neuron_config import NeuronConfig

    with pytest.raises(ValueError):
        NeuronConfig(prefill_runtime_prior=True)
    with pytest.raises(TypeError):
        NeuronConfig(prefill_prefix_flash=True, prefill_runtime_prior=1)
    assert NeuronConfig(prefill_prefix_flash=True, prefill_runtime_prior=True).prefill_runtime_prior
    with pytest.raises(ValueError):
        NeuronConfig(prefill_prefix_flash=True, prefill_runtime_prior_max=4096)
    with pytest.raises(ValueError):
        NeuronConfig(prefill_prefix_flash=True, prefill_runtime_prior=True,
                     prefill_runtime_prior_max=0)
    assert NeuronConfig(
        prefill_prefix_flash=True, prefill_runtime_prior=True, prefill_runtime_prior_max=4096
    ).prefill_runtime_prior_max == 4096


def test_mixed_compile_targets_with_explicit_prior_buckets():
    w, worker_cls = _worker(_runner(True, prior_buckets=[896, 1792]))
    targets = worker_cls._mixed_compile_targets(w)
    assert sorted({s for *_, s in targets}) == [0, 896, 1792]
