# SPDX-License-Identifier: Apache-2.0
"""Per-row live KV decode (decode_live_kv_rows) equals the stock decode step.

The test makes a small random Llama checkpoint with the per-rank attention
shapes of Llama-3.1-8B at TP4 (8 Q heads, 2 KV heads, head_dim 128 per rank,
here at TP2) and runs the Neuron LlamaForCausalLM on 2 CPU ranks. The paged
KV cache of every layer is filled with the same random values in each arm.
One decode step then runs for rows of very different lengths in a 9216-token
context bucket: 40, 1000, 9000 and 3000 prior tokens, one row whose window
is full (9215 prior tokens, so the active token takes the last slot of the
bucket), and one padded row.

The reference arm is the stock decode step (pre-generated mask, whole bucket)
on the torch fallback.
The rows arm sets decode_live_kv_rows: the decode kernel masks from the
positions and each row stops at its own live context. Both arms run with and
without decode_pad_block_table. The logits of every live row and every
written KV row must match.

Run with (Linux x86_64, Neuron packages installed, no device needed):
    VLLM_NEURON_CPU_MODE=1 pytest \
        test/unit/mixed_batching/test_cpu_llama_decode_live_rows.py -v
The kernel itself is checked at these shapes by NKI simulation outside this
test (the multi-rank harness cannot run the simulator).
"""

import importlib.util
from functools import partial
from types import SimpleNamespace

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("libtorch_neuronx_lite") is None
        or importlib.util.find_spec("nkilib") is None,
        reason="needs the Neuron packages (libtorch-neuronx-lite, nkilib)",
    ),
]

WORLD_SIZE = 2
BLOCK_SIZE = 32
MAX_MODEL_LEN = 9216
WIDTH = MAX_MODEL_LEN // BLOCK_SIZE
NUM_LAYERS = 2
# Prior tokens of each decode row; None is a padded row. MAX_MODEL_LEN - 1 is a
# full window: its live context is the whole bucket.
PRIORS = [40, 1000, 9000, 3000, MAX_MODEL_LEN - 1, None]
# Decode row bucket: 16 rows x 8 Q heads per rank reach the 128 partitions at
# which the kernel shards the batch, where decode_live_kv_rows engages
# (NF.live_rows_pays, LNC2).
NUM_ROWS = 16


def _blocks():
    """Block rows of the live requests (block 0 is the null block)."""
    rows, nxt = [], 1
    for prior in PRIORS:
        if prior is None:
            rows.append([])
            continue
        n = prior // BLOCK_SIZE + 1
        rows.append(list(range(nxt, nxt + n)))
        nxt += n
    return rows, nxt


BLOCKS, NUM_BLOCKS = _blocks()


def _tiny_llama_config():
    from transformers import LlamaConfig as HFLlamaConfig

    return HFLlamaConfig(
        vocab_size=512,
        hidden_size=2048,
        intermediate_size=512,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=MAX_MODEL_LEN,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        tie_word_embeddings=False,
        architectures=["LlamaForCausalLM"],
    )


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    from transformers import LlamaForCausalLM as HFLlama

    torch.manual_seed(0)
    model = HFLlama(_tiny_llama_config()).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("layernorm.weight") or name == "model.norm.weight":
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.05 * torch.randn_like(p))
    path = str(tmp_path_factory.mktemp("tiny_llama_rows"))
    model.save_pretrained(path, safe_serialization=True)
    return path


class _Harness(torch.nn.Module):
    """One rank's Llama with KV caches filled from a fixed seed."""

    def __init__(self, checkpoint_path: str, rows: bool, pad: bool):
        super().__init__()
        from transformers import AutoConfig

        from vllm_neuron.model.llama3.model import LlamaForCausalLM
        from vllm_neuron.model.neuron_config import NeuronConfig

        hf_config = AutoConfig.from_pretrained(checkpoint_path)
        hf_config.torch_dtype = torch.bfloat16
        neuron_config = NeuronConfig(
            on_device_sampling_config=None,
            decode_live_kv_rows=rows,
            decode_pad_block_table=pad,
        )
        self.model = LlamaForCausalLM.from_configs(hf_config, neuron_config)
        self.model.load_weights(checkpoint_path, torch.device("cpu"), None)
        self.model = self.model.to(torch.bfloat16).eval()
        attn = self.model.model.layers[0].self_attn
        shape = (
            NUM_BLOCKS,
            attn.num_key_value_heads_per_rank,
            BLOCK_SIZE,
            attn.head_dim,
        )
        self.caches = {}
        for i in range(NUM_LAYERS):
            g = torch.Generator().manual_seed(1000 + i)
            self.caches[_layer(i)] = [
                (0.5 * torch.randn(shape, generator=g)).to(torch.bfloat16),
                (0.5 * torch.randn(shape, generator=g)).to(torch.bfloat16),
            ]
        self.model.bind_kv_cache(self.caches)

    def forward(self, op, *args):
        if op == "caches":
            return tuple(
                t.clone() for i in range(NUM_LAYERS) for t in self.caches[_layer(i)]
            )
        input_ids, positions, metadata, sampling_positions = args
        with torch.no_grad():
            return self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling_positions,
            )


def _layer(i: int) -> str:
    return f"layers.{i}.self_attn"


def _decode_inputs():
    from vllm_neuron.vllm.worker.neuron_forward_adapter import (
        build_attention_metadata,
    )

    spec = SimpleNamespace(block_size=BLOCK_SIZE)
    groups = [
        SimpleNamespace(
            layer_names=[_layer(i) for i in range(NUM_LAYERS)], kv_cache_spec=spec
        )
    ]
    table = torch.full((NUM_ROWS, WIDTH), -1, dtype=torch.int32)
    positions = torch.zeros(NUM_ROWS, dtype=torch.int32)
    slots = torch.zeros(NUM_ROWS, dtype=torch.int64)
    for row, (prior, blocks) in enumerate(zip(PRIORS, BLOCKS)):
        if prior is None:
            continue
        table[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
        positions[row] = prior
        slots[row] = blocks[prior // BLOCK_SIZE] * BLOCK_SIZE + prior % BLOCK_SIZE
    metadata = build_attention_metadata(
        groups, [table], slots, max_query_len=1, decode_token_threshold=1
    )
    g = torch.Generator().manual_seed(7)
    input_ids = torch.randint(1, 512, (NUM_ROWS,), generator=g, dtype=torch.int32)
    return input_ids, positions, metadata, torch.arange(NUM_ROWS)


def _run_arm(checkpoint, rows, pad, torch_reference=False):
    import os

    from vllm_neuron.utils.executor import MPExecutor

    # The reference arm always runs the torch fallback (the rank processes read
    # NKI_SIMULATOR when they start): it attends every live prior token plus the
    # active token by construction, so a kernel that dropped a prior slot of a
    # full window would not match it even if the stock kernel dropped it too.
    saved = os.environ.get("NKI_SIMULATOR")
    if torch_reference:
        os.environ["NKI_SIMULATOR"] = "0"
    try:
        executor = MPExecutor(
            world_size=WORLD_SIZE,
            model_load=partial(_Harness, checkpoint, rows, pad),
            device="cpu",
        )
    finally:
        if saved is None:
            os.environ.pop("NKI_SIMULATOR", None)
        else:
            os.environ["NKI_SIMULATOR"] = saved
    try:
        executor.dispatch("run", *_decode_inputs())
        logits = executor.collect(timeout=1800)
        executor.dispatch("caches")
        caches = executor.collect(timeout=900)
    finally:
        executor.shutdown()
    return logits, caches


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("pad", [False, True])
def test_decode_live_rows_equals_stock_decode(tiny_checkpoint, pad, monkeypatch):
    from vllm_neuron import envs
    import vllm_neuron.functional as NF

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.skip("runs the CPU fallback paths (VLLM_NEURON_CPU_MODE=1)")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")  # the rank processes inherit it
    assert NF.live_rows_pays(NUM_ROWS, 8)

    ref_logits, ref_caches = _run_arm(
        tiny_checkpoint, rows=False, pad=pad, torch_reference=True
    )
    got_logits, got_caches = _run_arm(tiny_checkpoint, rows=True, pad=pad)

    for rank in range(WORLD_SIZE):
        assert torch.equal(got_logits[rank], got_logits[0]), f"rank {rank} logits differ"
    for row, prior in enumerate(PRIORS):
        if prior is None:
            continue
        got, want = got_logits[0][row].float(), ref_logits[0][row].float()
        torch.testing.assert_close(
            got, want, atol=3e-2, rtol=3e-2, msg=lambda m, row=row: f"row {row}: {m}"
        )
        assert int(got.argmax()) == int(want.argmax()), f"row {row} greedy token"

    # Every KV row matches, the new decode tokens included. Block 0 is the
    # null block that padded rows write.
    for rank in range(WORLD_SIZE):
        for i, (ref, got) in enumerate(zip(ref_caches[rank], got_caches[rank])):
            torch.testing.assert_close(
                got[1:].float(),
                ref[1:].float(),
                atol=3e-2,
                rtol=3e-2,
                msg=lambda m, i=i, rank=rank: f"rank {rank} cache {i}: {m}",
            )


@pytest.mark.parametrize("B", [1, 2, 7, 8, 32, 128])
def test_live_rows_order(B):
    """The order is a permutation, ``dest`` inverts it, and each half of the
    reordered batch is in descending live length, rank by rank across the
    halves (row t of the first half is never shorter than row t of the second)."""
    import vllm_neuron.functional as NF

    g = torch.Generator().manual_seed(B)
    lens = torch.tensor([40, 1000, 9000, 3000])[torch.randint(0, 4, (B,), generator=g)]
    order, dest = NF.live_rows_order(lens)
    assert sorted(order.tolist()) == list(range(B))
    assert torch.equal(order.index_select(0, dest), torch.arange(B))
    s = lens.index_select(0, order)
    half = (B + 1) // 2
    first, second = s[:half], s[half:]
    assert torch.equal(first, first.sort(descending=True).values)
    assert torch.equal(second, second.sort(descending=True).values)
    assert bool((first[: second.shape[0]] >= second).all())
