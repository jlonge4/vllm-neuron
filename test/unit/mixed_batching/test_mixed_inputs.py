# SPDX-License-Identifier: Apache-2.0
"""Host input building and the forward adapter of a mixed step, on CPU.

These tests need torch, numpy and vLLM only. The forward adapter imports one
torch-only helper from ``vllm_neuron.functional``, whose package init imports
the NKI kernels. Where those are not installed (a laptop), the test loads
that one helper module from its file instead; the code under test is the
same.

Run with:
    pytest test/unit/mixed_batching/test_mixed_inputs.py -v
"""

import importlib
import importlib.util
import pathlib
import sys
import types

import numpy as np
import pytest
import torch

from vllm_neuron.vllm.worker.neuron_input_build import (
    NULL_BLOCK_ID,
    PAD_SLOT_ID,
    build_kernel_block_rows,
    build_mixed_step_inputs,
    build_prefill_linear_idx,
    build_slot_mapping,
    gather_block_rows_raw,
    split_mixed_rows,
)
from vllm_neuron.vllm.worker.neuron_request_state import NeuronRequestState

BLOCK_SIZE = 32
MAX_MODEL_LEN = 4096
C = 512
B = 4


def _forward_adapter_module():
    """Import neuron_forward_adapter, without the NKI package init if needed."""
    try:
        import vllm_neuron.functional  # noqa: F401
    except ImportError:
        root = pathlib.Path(__file__).resolve().parents[3]
        package = types.ModuleType("vllm_neuron.functional")
        package.__path__ = [str(root / "vllm_neuron" / "functional")]
        sys.modules["vllm_neuron.functional"] = package
        name = "vllm_neuron.functional.combine_sampled_tokens"
        spec = importlib.util.spec_from_file_location(
            name, root / "vllm_neuron" / "functional" / "combine_sampled_tokens.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module("vllm_neuron.vllm.worker.neuron_forward_adapter")


def _blocks(first: int, num_tokens: int) -> list[int]:
    return list(range(first, first + -(-num_tokens // BLOCK_SIZE)))


@pytest.fixture
def state():
    """Three requests: two decode rows and one prompt mid-chunking.

    Slot 0: decode, 64 prompt tokens + 6 generated, count 70.
    Slot 1: prompt of 900 tokens, first chunk of 512 done, count 512.
    Slot 2: decode, 130 prompt tokens, count 130.
    """
    rs = NeuronRequestState(
        max_num_reqs=8,
        max_model_len=MAX_MODEL_LEN,
        vocab_size=1000,
        device=torch.device("cpu"),
        block_sizes=[BLOCK_SIZE],
    )
    rs.add_request("d0", 64, list(range(10, 80)), 70, 100, (_blocks(1, 71),))
    rs.add_request("p1", 900, list(range(100, 1000)), 512, 10, (_blocks(10, 900),))
    rs.add_request("d2", 130, list(range(5, 135)), 130, 100, (_blocks(50, 131),))
    return rs


def _step(rs, order):
    idx = rs.build_idx_mapping(order)
    counts = {"d0": 70, "p1": 512, "d2": 130}
    lens = {"d0": 1, "p1": 388, "d2": 1}
    num_computed = np.array([counts[r] for r in order], dtype=np.int64)
    query_lens = np.array([lens[r] for r in order], dtype=np.int64)
    prefill_lens = rs.prefill_len[idx.astype(np.int64)].astype(np.int64)
    return idx, num_computed, query_lens, prefill_lens


def test_split_mixed_rows():
    # [decode, chunk, decode] -> the chunk row.
    assert split_mixed_rows([70, 512, 130], [70, 900, 130], [1, 512, 1]) == 1
    # All prefill (a stock prefill step) and all decode: not mixed.
    assert split_mixed_rows([0], [900], [1024]) is None
    assert split_mixed_rows([70, 130], [70, 130], [1, 1]) is None
    # A last-token row (width 1) of a prompt is a decode-shaped row.
    assert split_mixed_rows([69, 512], [70, 900], [1, 512]) == 1
    with pytest.raises(RuntimeError, match="one prefill chunk"):
        split_mixed_rows([0, 0, 70], [600, 700, 70], [512, 512, 1])


@pytest.mark.parametrize("order", [["d0", "p1", "d2"], ["p1", "d2", "d0"]])
def test_mixed_inputs_layout(state, order):
    rs = state
    idx, num_computed, query_lens, prefill_lens = _step(rs, order)
    chunk_row = order.index("p1")
    host = build_mixed_step_inputs(
        rs,
        idx,
        num_computed,
        query_lens,
        prefill_lens,
        chunk_row=chunk_row,
        chunk_bucket=C,
        decode_bucket=B,
        decode_ctx_num_blocks=[2048 // BLOCK_SIZE],
        max_model_len=MAX_MODEL_LEN,
    )
    slot = {r: int(idx[i]) for i, r in enumerate(order)}
    decode_order = [r for r in order if r != "p1"]

    # Token rows: [chunk 388 real, 124 pad | decode 2 real, 2 pad].
    assert host.positions.shape == (C + B,)
    np.testing.assert_array_equal(host.positions[:388], np.arange(512, 900))
    assert not host.positions[388:C].any()
    np.testing.assert_array_equal(
        host.positions[C : C + 2], [70 if r == "d0" else 130 for r in decode_order]
    )
    assert not host.positions[C + 2 :].any()
    np.testing.assert_array_equal(
        host.input_valid_mask,
        np.r_[np.ones(388), np.zeros(124), np.ones(2), np.zeros(2)].astype(bool),
    )

    # The chunk part equals what a stock segmented prefill of p1 builds.
    p1 = np.array([slot["p1"]])
    want_linear, _ = build_prefill_linear_idx(
        p1, np.array([512]), np.array([388]), MAX_MODEL_LEN, C
    )
    np.testing.assert_array_equal(host.linear_idx, want_linear)
    assert host.cached_seq_len == 512 and host.cached_seq_len % BLOCK_SIZE == 0
    want_chunk_table = build_kernel_block_rows(rs, 0, p1, 1).numpy()
    np.testing.assert_array_equal(host.chunk_block_tables[0], want_chunk_table)
    assert host.chunk_block_tables[0].shape == (1, MAX_MODEL_LEN // BLOCK_SIZE)
    raw = gather_block_rows_raw(rs, 0, p1, 1)
    want_slots = build_slot_mapping(
        raw, np.arange(512, 900), np.zeros(388, dtype=np.int64), BLOCK_SIZE
    )
    np.testing.assert_array_equal(host.chunk_slot_mappings[0][:388], want_slots)
    assert (host.chunk_slot_mappings[0][388:] == NULL_BLOCK_ID).all()
    # Chunk slots are the request's own blocks: block 10 + position // 32.
    assert host.chunk_slot_mappings[0][0] == (10 + 512 // 32) * 32

    # The decode part equals what a stock decode of the two rows builds.
    decode_slots = np.array([slot[r] for r in decode_order])
    want_table = build_kernel_block_rows(rs, 0, decode_slots, B, width=64).numpy()
    np.testing.assert_array_equal(host.decode_block_tables[0], want_table)
    assert host.decode_block_tables[0].shape == (B, 64)
    assert (host.decode_block_tables[0][2:] == PAD_SLOT_ID).all()
    raw = gather_block_rows_raw(rs, 0, decode_slots, B)
    want = build_slot_mapping(
        raw[:2],
        np.array([70 if r == "d0" else 130 for r in decode_order]),
        np.arange(2),
        BLOCK_SIZE,
    )
    np.testing.assert_array_equal(host.decode_slot_mappings[0][:2], want)
    assert (host.decode_slot_mappings[0][2:] == NULL_BLOCK_ID).all()
    np.testing.assert_array_equal(
        host.decode_row_to_slot, list(decode_slots) + [rs.sink_slot] * 2
    )

    # Output rows keep the active order; B + 1 of them.
    assert host.sampling_positions.shape == (B + 1,)
    for row, req in enumerate(order):
        if req == "p1":
            assert host.sampling_positions[row] == 387
        else:
            assert host.sampling_positions[row] == C + decode_order.index(req)
    np.testing.assert_array_equal(host.row_to_slot[:3], [slot[r] for r in order])
    assert (host.row_to_slot[3:] == rs.sink_slot).all()
    # The chunk ends the prompt (512 + 388 = 900), so its row is valid.
    assert host.valid_rows == (True, True, True, False, False)
    assert host.sample_position_ids[chunk_row] == 899
    for row, req in enumerate(order):
        assert host.slot_active_row[slot[req]] == row
        assert host.query_len_by_slot[slot[req]] == (388 if req == "p1" else 1)
    assert host.slot_active_row[rs.sink_slot] == -1


def test_non_final_chunk_row_is_not_valid(state):
    rs = state
    order = ["d0", "p1", "d2"]
    idx, num_computed, query_lens, prefill_lens = _step(rs, order)
    query_lens[1] = 256  # tokens 512..767 of 900: not the last chunk
    host = build_mixed_step_inputs(
        rs,
        idx,
        num_computed,
        query_lens,
        prefill_lens,
        chunk_row=1,
        chunk_bucket=C,
        decode_bucket=2,
        decode_ctx_num_blocks=[None],
        max_model_len=MAX_MODEL_LEN,
    )
    assert host.valid_rows == (True, False, True)
    # Full-width decode tables without a context bucket.
    assert host.decode_block_tables[0].shape == (2, MAX_MODEL_LEN // BLOCK_SIZE)


def test_mixed_inputs_reject_bad_layouts(state):
    rs = state
    order = ["d0", "p1", "d2"]
    idx, num_computed, query_lens, prefill_lens = _step(rs, order)
    kwargs = {
        "chunk_row": 1,
        "decode_ctx_num_blocks": [None],
        "max_model_len": MAX_MODEL_LEN,
    }
    with pytest.raises(AssertionError, match="bucket"):
        build_mixed_step_inputs(
            rs,
            idx,
            num_computed,
            query_lens,
            prefill_lens,
            chunk_bucket=256,
            decode_bucket=B,
            **kwargs,
        )
    with pytest.raises(AssertionError, match="decode rows"):
        build_mixed_step_inputs(
            rs,
            idx,
            num_computed,
            query_lens,
            prefill_lens,
            chunk_bucket=C,
            decode_bucket=1,
            **kwargs,
        )
    query_lens[0] = 2
    with pytest.raises(AssertionError, match="one token"):
        build_mixed_step_inputs(
            rs,
            idx,
            num_computed,
            query_lens,
            prefill_lens,
            chunk_bucket=C,
            decode_bucket=B,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Forward adapter: mixed metadata, input ids and the state commit
# ---------------------------------------------------------------------------


def _groups(num_layers=2):
    spec = types.SimpleNamespace(block_size=BLOCK_SIZE)
    names = [f"layers.{i}.self_attn" for i in range(num_layers)]
    return [types.SimpleNamespace(layer_names=names, kv_cache_spec=spec)]


def test_mixed_attention_metadata():
    fa = _forward_adapter_module()
    chunk_table = torch.zeros(1, 128, dtype=torch.int32)
    decode_table = torch.zeros(B, 64, dtype=torch.int32)
    cached = torch.tensor([[512]], dtype=torch.int32)
    meta = fa.build_mixed_attention_metadata(
        _groups(),
        num_chunk_tokens=C,
        chunk_block_tables=[chunk_table],
        chunk_slot_mappings=[torch.zeros(C, dtype=torch.int64)],
        cached_seq_len=cached,
        kv_segment_size=1024,
        decode_block_tables=[decode_table],
        decode_slot_mappings=[torch.zeros(B, dtype=torch.int64)],
    )
    layer = meta["layers.1.self_attn"]
    assert layer is meta["layers.0.self_attn"]
    # Every prefill/decode test picks the replicated (decode) layout.
    assert layer["max_query_len"] == layer["decode_token_threshold"] == C + B
    assert layer["mixed_num_chunk_tokens"] == C
    chunk = layer["mixed_chunk"]["layers.1.self_attn"]
    assert chunk["block_table_tensor"] is chunk_table
    assert chunk["max_query_len"] == C and chunk["decode_token_threshold"] == 1
    assert chunk["cached_seq_len"] is cached and chunk["kv_segment_size"] == 1024
    decode = layer["mixed_decode"]["layers.1.self_attn"]
    assert decode["block_table_tensor"] is decode_table
    assert decode["max_query_len"] == decode["decode_token_threshold"] == 1
    assert decode["max_blocks_per_seq"] == 64
    assert "cached_seq_len" not in decode
    # A first segment (no cached prefix) runs flash attention: segment size 0.
    first = fa.build_mixed_attention_metadata(
        _groups(),
        num_chunk_tokens=C,
        chunk_block_tables=[chunk_table],
        chunk_slot_mappings=[torch.zeros(C, dtype=torch.int64)],
        cached_seq_len=torch.zeros(1, 1, dtype=torch.int32),
        kv_segment_size=0,
        decode_block_tables=[decode_table],
        decode_slot_mappings=[torch.zeros(B, dtype=torch.int64)],
    )
    first_chunk = first["layers.0.self_attn"]["mixed_chunk"]["layers.0.self_attn"]
    assert first_chunk["max_query_len"] == C
    assert not first_chunk.get("kv_segment_size")


class _RecordingModel(torch.nn.Module):
    """Fake model: records its inputs and samples ``100 + row``."""

    def forward(
        self,
        *,
        input_ids,
        positions,
        attn_metadata,
        sampling_positions,
        sampling_params,
        logit_mask,
        rank,
        **kwargs,
    ):
        self.seen = {"input_ids": input_ids.clone(), "positions": positions.clone()}
        rows = sampling_positions.shape[0]
        return (100 + torch.arange(rows, dtype=torch.int32), None)


def _adapter_operands(rs, host):
    t = torch.from_numpy
    return {
        "positions": t(host.positions),
        "attn_metadata": {},
        "sampling_positions": t(host.sampling_positions),
        "row_to_slot": t(host.row_to_slot),
        "input_valid_mask": t(host.input_valid_mask),
        "slot_active_row": t(host.slot_active_row),
        "query_len_by_slot": t(host.query_len_by_slot),
        "prefill_len": t(rs.prefill_len.astype(np.int32)),
        "token_store": rs.token_ids,
        "num_computed_tokens": rs.num_computed_tokens,
        "total_len": rs.total_len,
        "last_sampled_tokens": rs.last_sampled_tokens,
        "sampling_params": rs.sampling_params,
        "rank": torch.zeros(1, dtype=torch.int32),
        "next_token_by_slot": torch.zeros_like(rs.last_sampled_tokens),
        "linear_idx": t(host.linear_idx),
        "mixed_decode_row_to_slot": t(host.decode_row_to_slot),
    }


@pytest.mark.parametrize("chunk_len, final", [(388, True), (256, False)])
def test_forward_adapter_mixed_step(state, chunk_len, final):
    fa = _forward_adapter_module()
    rs = state
    order = ["d0", "p1", "d2"]
    idx, num_computed, query_lens, prefill_lens = _step(rs, order)
    query_lens[1] = chunk_len
    host = build_mixed_step_inputs(
        rs,
        idx,
        num_computed,
        query_lens,
        prefill_lens,
        chunk_row=1,
        chunk_bucket=C,
        decode_bucket=B,
        decode_ctx_num_blocks=[None],
        max_model_len=MAX_MODEL_LEN,
    )
    slot = {r: int(idx[i]) for i, r in enumerate(order)}
    # The device counts match the host counts; the decode rows carry a token.
    for req, count in (("d0", 70), ("p1", 512), ("d2", 130)):
        rs.num_computed_tokens[slot[req]] = count
    rs.total_len[slot["d0"]] = 70
    rs.total_len[slot["p1"]] = 900
    rs.total_len[slot["d2"]] = 130
    rs.last_sampled_tokens[slot["d0"], 0] = 41
    rs.last_sampled_tokens[slot["d2"], 0] = 42

    p1_last_before = int(rs.last_sampled_tokens[slot["p1"], 0])
    model = _RecordingModel()
    adapter = fa.NeuronForwardAdapter(model)
    sampled, bundle, _ = adapter(**_adapter_operands(rs, host))

    ids = model.seen["input_ids"]
    assert ids.shape == (C + B,)
    # Chunk tokens come from the token history: p1's token j is 100 + j.
    np.testing.assert_array_equal(
        ids[:chunk_len].numpy(), 100 + np.arange(512, 512 + chunk_len)
    )
    assert not ids[chunk_len:C].any()
    # Decode rows read the sampled-token store, in decode row order.
    assert ids[C:].tolist() == [41, 42, 0, 0]

    np.testing.assert_array_equal(sampled.numpy(), 100 + np.arange(B + 1))
    tokens, counts, total, last = bundle
    assert int(counts[slot["d0"]]) == 71 and int(counts[slot["d2"]]) == 131
    assert int(counts[slot["p1"]]) == 512 + chunk_len
    # Decode rows commit their sampled token (output rows 0 and 2).
    assert int(last[slot["d0"], 0]) == 100 and int(last[slot["d2"], 0]) == 102
    assert int(tokens[slot["d0"], 70]) == 100 and int(total[slot["d0"]]) == 71
    # The chunk row commits only on its final chunk.
    assert int(total[slot["p1"]]) == (901 if final else 900)
    assert int(last[slot["p1"], 0]) == (101 if final else p1_last_before)


def test_forward_adapter_stock_decode_unchanged(state):
    """The decode prologue still reads the store as before the refactor."""
    fa = _forward_adapter_module()
    rs = state
    idx = rs.build_idx_mapping(["d0", "d2"]).astype(np.int64)
    rs.last_sampled_tokens[int(idx[0]), 0] = 7
    rs.last_sampled_tokens[int(idx[1]), 0] = 9
    rs.num_computed_tokens[int(idx[0])] = 70
    rs.num_computed_tokens[int(idx[1])] = 130
    slot_active_row = np.full(rs.num_state_rows, -1, dtype=np.int32)
    slot_active_row[idx] = [0, 1]
    ids = fa._decode_input_ids(
        rs.token_ids,
        rs.last_sampled_tokens,
        rs.num_computed_tokens,
        torch.from_numpy(rs.prefill_len.astype(np.int32)),
        torch.from_numpy(slot_active_row),
        torch.tensor(list(idx) + [rs.sink_slot]),
    )
    assert ids.tolist() == [7, 9, 0]
