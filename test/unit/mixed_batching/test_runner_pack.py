# SPDX-License-Identifier: Apache-2.0
"""The V2 runner's packed mixed step inputs (mixed_pack_prompts > 1), on CPU.

A stub runner binds the real NeuronModelRunnerV2 methods that build a mixed
step: ``_prepare_mixed_model_input``, ``_assemble_mixed_model_input``,
``_build_mixed_synthetic_inputs`` and ``_build_step_attention_metadata``.
Uploads stay on the host. The checks: a packed step has one chunk bucket,
B + pack output rows, and ``packed_seq_start`` in the chunk metadata; every
first-segment graph of a packed config takes ``packed_seq_start`` (the warmup
input too, so the compiled graph has the input); a chunk after a cached
prefix and a pack of 1 take none.

Run with:
    pytest test/unit/mixed_batching/test_runner_pack.py -v
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_neuron.vllm.worker.neuron_request_state import NeuronRequestState

BLOCK_SIZE = 32
MAX_MODEL_LEN = 4096
CHUNKS = [1024, 4096]
DECODE_BUCKETS = [8, 32]


def _blocks(first, n):
    return list(range(first, first + -(-n // BLOCK_SIZE)))


def _groups():
    return [
        SimpleNamespace(
            layer_names=["layers.0.self_attn", "layers.1.self_attn"],
            kv_cache_spec=SimpleNamespace(block_size=BLOCK_SIZE),
        )
    ]


def _state():
    """Decodes d0 (count 70), d1 (count 130); prompts q1..q3 (40, 300, 650)."""
    rs = NeuronRequestState(
        max_num_reqs=16,
        max_model_len=MAX_MODEL_LEN,
        vocab_size=1000,
        device=torch.device("cpu"),
        block_sizes=[BLOCK_SIZE],
    )
    rs.add_request("d0", 64, list(range(10, 80)), 70, 100, (_blocks(1, 71),))
    rs.add_request("d1", 130, list(range(5, 135)), 130, 100, (_blocks(10, 131),))
    first = 20
    for rid, n in (("q1", 40), ("q2", 300), ("q3", 650)):
        rs.add_request(rid, n, list(range(1, n + 1)), 0, 10, (_blocks(first, n),))
        first += -(-n // BLOCK_SIZE)
    return rs


def _runner(pack):
    from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2

    rs = _state()
    r = SimpleNamespace(
        neuron_config=SimpleNamespace(
            prefill_first_segment_flash=True,
            prefill_prefix_flash=False,
            prefix_prior_buckets=None,
            num_batched_tokens_buckets=[4224],
            kv_segment_size_buckets=[1024],
            mixed_segmented_variants=True,
            decode_context_length_buckets=[2048],
        ),
        request_state=rs,
        device=torch.device("cpu"),
        kv_segment_size=1024,
        max_model_len=MAX_MODEL_LEN,
        max_num_reqs=16,
        mixed_chunk_buckets=list(CHUNKS),
        mixed_decode_buckets=list(DECODE_BUCKETS),
        mixed_pack=pack,
        mixed_packed_steps=0,
        block_sizes=[BLOCK_SIZE],
        _spec_width=0,
        _speculator=None,
        _stage_step=0,
        _kv_cache_config=SimpleNamespace(kv_cache_groups=_groups(), num_blocks=256),
        _dp_collectives_active=lambda: False,
        _decode_ctx_num_blocks=lambda group, ctx: None if ctx is None else ctx // BLOCK_SIZE,
        _primary_attention_group=lambda: 0,
        _upload_operand=lambda key, arr, device, stage: torch.as_tensor(np.asarray(arr)),
        _select_bucket=NeuronModelRunnerV2._select_bucket,
    )
    for name in (
        "first_segment_flash_enabled",
        "prefix_flash_enabled",
        "prefix_prior_buckets",
        "prefix_prior_bucket",
        "runtime_prior_segment",
        "runtime_prior_bucket",
        "_runtime_prior_kernel_segment",
        "prefill_segment_buckets",
        "_mixed_chunk_kv_segment_size",
        "_prepare_mixed_model_input",
        "_assemble_mixed_model_input",
        "_build_mixed_synthetic_inputs",
        "_build_step_attention_metadata",
        "_select_decode_ctx_bucket",
    ):
        setattr(r, name, getattr(NeuronModelRunnerV2, name).__get__(r))
    return r


def _packed_step(r, order, lens, padded):
    rs = r.request_state
    idx = rs.build_idx_mapping(order)
    num_computed = np.array([{"d0": 70, "d1": 130}.get(x, 0) for x in order])
    query_lens = np.array([lens.get(x, 1) for x in order])
    prefill_lens = rs.prefill_len[idx.astype(np.int64)].astype(np.int64)
    padded_counts = np.array([padded if x in lens else 1 for x in order])
    chunk_rows = tuple(i for i, x in enumerate(order) if x in lens)
    return r._prepare_mixed_model_input(
        SimpleNamespace(),
        idx_mapping_np=idx,
        num_computed=num_computed,
        query_lens=query_lens,
        prefill_lens_active=prefill_lens,
        padded_token_counts=padded_counts,
        chunk_row=chunk_rows if len(chunk_rows) > 1 else chunk_rows[0],
        num_forced=np.zeros(len(order), dtype=np.int64),
    )


def test_packed_step_model_input():
    r = _runner(pack=4)
    lens = {"q1": 40, "q2": 300, "q3": 650}
    order = ["q1", "q2", "q3", "d0", "d1"]
    mi = _packed_step(r, order, lens, 1024)
    assert mi.mixed_num_chunk_tokens == 1024
    assert mi.padded_num_reqs == 8
    assert mi.padded_sample_rows == 8 + 4
    assert mi.kv_segment_size == 0
    want = np.arange(1024, dtype=np.int32)
    want[:40], want[40:340], want[340:990] = 0, 40, 340
    np.testing.assert_array_equal(mi.mixed_packed_seq_start.numpy(), want)
    # Each prompt samples at its last token, the decodes at rows C and C + 1.
    np.testing.assert_array_equal(
        mi.sampling_positions.numpy()[:5], [39, 339, 989, 1024, 1025]
    )
    assert mi.valid_rows[:5] == (True,) * 5 and not any(mi.valid_rows[5:])
    assert r.mixed_packed_steps == 1
    meta = r._build_step_attention_metadata(mi)
    for name in _groups()[0].layer_names:
        chunk = meta[name]["mixed_chunk"][name]
        assert chunk["packed_seq_start"] is mi.mixed_packed_seq_start
        assert "packed_seq_start" not in meta[name]["mixed_decode"][name]


def test_single_prompt_of_a_packed_config_takes_zero_starts():
    """One first-segment prompt in a packed graph: starts all zero, pads own row."""
    r = _runner(pack=4)
    mi = _packed_step(r, ["q2", "d0", "d1"], {"q2": 300}, 1024)
    start = mi.mixed_packed_seq_start.numpy()
    assert (start[:300] == 0).all()
    np.testing.assert_array_equal(start[300:], np.arange(300, 1024))
    assert mi.padded_sample_rows == 8 + 4
    assert r.mixed_packed_steps == 0


def test_continuation_chunk_takes_no_seq_start():
    """A chunk after a cached prefix runs the segmented graph, no packed input."""
    r = _runner(pack=4)
    rs = r.request_state
    order = ["q3", "d0"]
    idx = rs.build_idx_mapping(order)
    mi = r._prepare_mixed_model_input(
        SimpleNamespace(),
        idx_mapping_np=idx,
        num_computed=np.array([512, 70]),
        query_lens=np.array([138, 1]),
        prefill_lens_active=rs.prefill_len[idx.astype(np.int64)].astype(np.int64),
        padded_token_counts=np.array([1024, 1]),
        chunk_row=0,
        num_forced=np.zeros(2, dtype=np.int64),
    )
    assert mi.kv_segment_size == 1024
    assert mi.mixed_packed_seq_start is None
    meta = r._build_step_attention_metadata(mi)
    assert "packed_seq_start" not in meta["layers.0.self_attn"]["mixed_chunk"][
        "layers.0.self_attn"
    ]


def test_pack_one_takes_no_seq_start():
    r = _runner(pack=1)
    mi = _packed_step(r, ["q2", "d0", "d1"], {"q2": 300}, 1024)
    assert mi.mixed_packed_seq_start is None
    assert mi.padded_sample_rows == 8 + 1
    with pytest.raises(RuntimeError, match="one prefill chunk"):
        from vllm_neuron.vllm.worker.neuron_input_build import split_mixed_chunk_rows

        split_mixed_chunk_rows([0, 0, 70], [40, 300, 70], [1024, 1024, 1], max_chunks=1)


def test_packed_rows_must_share_the_chunk_bucket():
    r = _runner(pack=4)
    rs = r.request_state
    order = ["q1", "q2", "d0"]
    idx = rs.build_idx_mapping(order)
    with pytest.raises(RuntimeError, match="different chunk buckets"):
        r._prepare_mixed_model_input(
            SimpleNamespace(),
            idx_mapping_np=idx,
            num_computed=np.array([0, 0, 70]),
            query_lens=np.array([40, 300, 1]),
            prefill_lens_active=rs.prefill_len[idx.astype(np.int64)].astype(np.int64),
            padded_token_counts=np.array([1024, 4096, 1]),
            chunk_row=(0, 1),
            num_forced=np.zeros(3, dtype=np.int64),
        )


@pytest.mark.parametrize("pack, has_start", [(1, False), (4, True)])
@pytest.mark.parametrize("segmented", [False, True])
def test_warmup_input_matches_serving(pack, has_start, segmented):
    """The synthetic warmup input of a first-segment graph of a packed config
    takes packed_seq_start (all zero: one prompt), so the graph has the input."""
    r = _runner(pack=pack)
    mi = r._build_mixed_synthetic_inputs(4096, 32, ctx_bucket=2048, segmented=segmented)
    assert mi.padded_sample_rows == 32 + pack
    if has_start and not segmented:
        assert (mi.mixed_packed_seq_start.numpy() == 0).all()
        assert mi.mixed_packed_seq_start.shape == (4096,)
    else:
        assert mi.mixed_packed_seq_start is None
