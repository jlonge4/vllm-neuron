# SPDX-License-Identifier: Apache-2.0
"""A mixed Llama step equals a separate prefill step plus a decode step.

The test makes a tiny random Llama checkpoint and runs the Neuron
LlamaForCausalLM on 2 CPU ranks (TP2) through the CPU fallback paths of the
kernels. Two requests share the paged KV cache:

* request A, a decode row: its 40-token prompt is prefilled first;
* request B, a prompt prefilled in chunks.

Two cases. cached_prefix: B's first 128 tokens are prefilled first, and the
chunk is tokens 128..227, a stock segmented prefill. first_segment: the chunk
is B's tokens 0..99 with no cached prefix, a stock flash-attention prefill.
From that cache state the reference arm runs the chunk as a stock prefill
step, then A's next token as a stock decode step. The mixed arm runs both in
one mixed step: rows [chunk 128 | decode 2], one decode row padded. The
logits of the chunk's last token and of A's decode row, and every written
KV row, must match. Each case runs with the split mixed path, with
mixed_shared_projections (one qkv_proj, one K/V write and one o_proj for all
rows), and with mixed_sequence_parallel (norms and residual adds on the rank's
rows, attention and MLP gather and reduce-scatter, as a stock prefill does),
with both (shared_sp), and with both plus mixed_decode_live_kv (live: the
decode rows mask from their positions and stop at the longest live context),
and split_live (sp with mixed_decode_live_kv on the split path), and
rows / split_rows (shared_sp / sp with decode_live_kv_rows: each decode row
masks from its position and stops at its own live context).
The chunk_only shape pads both decode rows (no live decode row next to the
chunk); it checks the chunk logits and the cache only.

cached_prefix_flash is cached_prefix with prefill_prefix_flash: the mixed
chunk runs prefix_flash_attention over the gathered prefix at prior bucket
PRIOR_BUCKET, and the reference stays the stock segmented prefill step. It
runs with every variant; the shared variants pass the chunk's K/V from the
shared projection instead of reading them back.

Run with (Linux x86_64, Neuron packages installed, no device needed):
    VLLM_NEURON_CPU_MODE=1 pytest \
        test/unit/mixed_batching/test_cpu_llama_mixed_step.py -v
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
NUM_BLOCKS = 40
MAX_MODEL_LEN = 1024
KV_SEGMENT = 512
CHUNK = 128
NUM_LAYERS = 2
WIDTH = MAX_MODEL_LEN // BLOCK_SIZE

# Block rows of the two requests (block 0 is the null block).
BLOCKS_A = [1, 2]
BLOCKS_B = list(range(3, 13))
PROMPT_A = 40
PROMPT_B = 300
CHUNK2_LEN = 100  # tokens 128..227 of B, padded to CHUNK
PRIOR_BUCKET = 256  # prefix flash prior bucket of the 128-token prefix


def _tiny_llama_config():
    from transformers import LlamaConfig as HFLlamaConfig

    return HFLlamaConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=MAX_MODEL_LEN,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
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
    path = str(tmp_path_factory.mktemp("tiny_llama"))
    model.save_pretrained(path, safe_serialization=True)
    return path


class _Harness(torch.nn.Module):
    """One rank's Llama with its own KV caches and a cache snapshot."""

    def __init__(self, checkpoint_path: str, variant: str = "split"):
        super().__init__()
        from transformers import AutoConfig

        from vllm_neuron.model.llama3.model import LlamaForCausalLM
        from vllm_neuron.model.neuron_config import NeuronConfig

        hf_config = AutoConfig.from_pretrained(checkpoint_path)
        hf_config.torch_dtype = torch.bfloat16
        neuron_config = NeuronConfig(
            on_device_sampling_config=None,
            mixed_batching=variant not in ("split",),
            mixed_shared_projections=variant
            in ("shared", "shared_sp", "live", "rows", "ragged", "ragged_sp"),
            mixed_sequence_parallel=variant
            in ("sp", "shared_sp", "live", "split_live", "rows", "split_rows", "ragged_sp"),
            mixed_ragged_attention=variant in ("ragged", "ragged_sp"),
            mixed_decode_live_kv=variant in ("live", "split_live"),
            decode_live_kv_rows=variant in ("rows", "split_rows"),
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
        self.caches = {
            f"layers.{i}.self_attn": [
                torch.zeros(shape, dtype=torch.bfloat16),
                torch.zeros(shape, dtype=torch.bfloat16),
            ]
            for i in range(NUM_LAYERS)
        }
        self.model.bind_kv_cache(self.caches)
        self.saved = None

    def forward(self, op, *args):
        # MPExecutor returns one tensor or a tuple of tensors per rank.
        if op == "save":
            self.saved = {k: [t.clone() for t in v] for k, v in self.caches.items()}
            return torch.zeros(1)
        if op == "restore":
            for k, v in self.caches.items():
                for dst, src in zip(v, self.saved[k]):
                    dst.copy_(src)
            return torch.zeros(1)
        if op == "caches":
            # (k0, v0, k1, v1, ...) in layer order.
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


def _groups():
    spec = SimpleNamespace(block_size=BLOCK_SIZE)
    names = [f"layers.{i}.self_attn" for i in range(NUM_LAYERS)]
    return [SimpleNamespace(layer_names=names, kv_cache_spec=spec)]


def _table(blocks_per_row: list[list[int]]) -> torch.Tensor:
    table = torch.full((len(blocks_per_row), WIDTH), -1, dtype=torch.int32)
    for row, blocks in enumerate(blocks_per_row):
        if blocks:
            table[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _slots(blocks: list[int], positions: list[int]) -> list[int]:
    return [blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for p in positions]


def _prefill_step(tokens, blocks, start, length, padded, segmented):
    """Inputs of one stock prefill step of one request."""
    from vllm_neuron.vllm.worker.neuron_forward_adapter import (
        build_attention_metadata,
    )

    positions = torch.zeros(padded, dtype=torch.int32)
    positions[:length] = torch.arange(start, start + length, dtype=torch.int32)
    slot_mapping = torch.zeros(padded, dtype=torch.int64)
    slot_mapping[:length] = torch.tensor(
        _slots(blocks, list(range(start, start + length)))
    )
    input_ids = torch.zeros(padded, dtype=torch.int32)
    input_ids[:length] = tokens[start : start + length]
    metadata = build_attention_metadata(
        _groups(),
        [_table([blocks])],
        slot_mapping,
        max_query_len=padded,
        decode_token_threshold=1,
        cached_seq_len=torch.tensor([[start]], dtype=torch.int32),
        kv_segment_size=KV_SEGMENT if segmented else 0,
    )
    return input_ids, positions, metadata, torch.tensor([length - 1])


def _decode_step(token, blocks, position):
    from vllm_neuron.vllm.worker.neuron_forward_adapter import (
        build_attention_metadata,
    )

    metadata = build_attention_metadata(
        _groups(),
        [_table([blocks])],
        torch.tensor(_slots(blocks, [position]), dtype=torch.int64),
        max_query_len=1,
        decode_token_threshold=1,
    )
    return (
        torch.tensor([token], dtype=torch.int32),
        torch.tensor([position], dtype=torch.int32),
        metadata,
        torch.tensor([0]),
    )


def _mixed_step(
    tokens_b,
    token_a,
    start,
    length,
    kv_segment_size,
    with_decode=True,
    prefix_flash=False,
):
    """Inputs of a mixed step: one chunk of B and A's decode row (B=2 rows).

    ``with_decode`` False pads both decode rows (a chunk-only mixed step).

    ``start`` is the chunk's prior; ``kv_segment_size`` 0 runs the chunk as a
    first segment (flash attention), nonzero as segmented prefill, or with
    ``prefix_flash`` as prefix flash attention at prior bucket
    ``kv_segment_size``.
    """
    from vllm_neuron.vllm.worker.neuron_forward_adapter import (
        build_mixed_attention_metadata,
    )

    num_decode_rows = 2
    width = CHUNK + num_decode_rows
    positions = torch.zeros(width, dtype=torch.int32)
    positions[:length] = torch.arange(start, start + length)
    input_ids = torch.zeros(width, dtype=torch.int32)
    input_ids[:length] = tokens_b[start : start + length]
    if with_decode:
        positions[CHUNK] = PROMPT_A
        input_ids[CHUNK] = token_a
    chunk_slots = torch.zeros(CHUNK, dtype=torch.int64)
    chunk_slots[:length] = torch.tensor(
        _slots(BLOCKS_B, list(range(start, start + length)))
    )
    decode_slots = torch.zeros(num_decode_rows, dtype=torch.int64)
    if with_decode:
        decode_slots[0] = _slots(BLOCKS_A, [PROMPT_A])[0]
    metadata = build_mixed_attention_metadata(
        _groups(),
        num_chunk_tokens=CHUNK,
        chunk_block_tables=[_table([BLOCKS_B])],
        chunk_slot_mappings=[chunk_slots],
        cached_seq_len=torch.tensor([[start]], dtype=torch.int32),
        kv_segment_size=kv_segment_size,
        decode_block_tables=[_table([BLOCKS_A if with_decode else [], []])],
        decode_slot_mappings=[decode_slots],
        prefix_flash=prefix_flash,
    )
    sampling_positions = torch.tensor([length - 1, CHUNK, CHUNK + 1])
    return input_ids, positions, metadata, sampling_positions


def _run(executor, *args):
    executor.dispatch(*args)
    return executor.collect(timeout=900)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "variant",
    [
        "split", "shared", "sp", "shared_sp", "live", "split_live", "rows", "split_rows",
        "ragged", "ragged_sp",
    ],
)
@pytest.mark.parametrize("shape", ["chunk_and_decode", "chunk_only"])
@pytest.mark.parametrize(
    "case",
    [
        # B's second chunk after a 128-token cached prefix: segmented prefill.
        "cached_prefix",
        # B's first chunk (no cached prefix): flash attention, as a stock
        # prefill bucket runs it.
        "first_segment",
        # cached_prefix with the mixed chunk on prefix flash attention.
        "cached_prefix_flash",
    ],
)
def test_mixed_step_equals_prefill_plus_decode(tiny_checkpoint, case, variant, shape):
    from vllm_neuron import envs
    from vllm_neuron.utils.executor import MPExecutor

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.skip("runs the CPU fallback paths (VLLM_NEURON_CPU_MODE=1)")
    if variant.startswith("ragged") and case == "cached_prefix":
        pytest.skip("mixed_ragged_attention takes its prior bucket from prefill_prefix_flash")

    torch.manual_seed(1)
    tokens_a = torch.randint(1, 512, (PROMPT_A,), dtype=torch.int32)
    tokens_b = torch.randint(1, 512, (PROMPT_B,), dtype=torch.int32)
    token_a = 77  # A's sampled token, the input of its decode step
    if case in ("cached_prefix", "cached_prefix_flash"):
        start, length, segmented = CHUNK, CHUNK2_LEN, True
    else:
        start, length, segmented = 0, CHUNK2_LEN, False

    executor = MPExecutor(
        world_size=WORLD_SIZE,
        model_load=partial(_Harness, tiny_checkpoint, variant),
        device="cpu",
    )
    try:
        # Shared cache state: A fully prefilled (single-shot), and for the
        # cached-prefix case B's first chunk.
        _run(
            executor, "run", *_prefill_step(tokens_a, BLOCKS_A, 0, PROMPT_A, 128, False)
        )
        if segmented:
            _run(
                executor,
                "run",
                *_prefill_step(tokens_b, BLOCKS_B, 0, CHUNK, CHUNK, True),
            )
        _run(executor, "save")

        # Reference: a stock prefill step of B's chunk, then a decode step of A.
        ref_chunk = _run(
            executor,
            "run",
            *_prefill_step(tokens_b, BLOCKS_B, start, length, CHUNK, segmented),
        )
        with_decode = shape == "chunk_and_decode"
        if with_decode:
            ref_decode = _run(
                executor, "run", *_decode_step(token_a, BLOCKS_A, PROMPT_A)
            )
        ref_caches = _run(executor, "caches")

        # Mixed: both in one step, from the same cache state.
        _run(executor, "restore")
        prefix_flash = case == "cached_prefix_flash"
        if prefix_flash:
            kv_segment_size = PRIOR_BUCKET
        else:
            kv_segment_size = KV_SEGMENT if segmented else 0
        mixed = _run(
            executor,
            "run",
            *_mixed_step(
                tokens_b,
                token_a,
                start,
                length,
                kv_segment_size,
                with_decode,
                prefix_flash=prefix_flash,
            ),
        )
        mixed_caches = _run(executor, "caches")
    finally:
        executor.shutdown()

    for rank in range(WORLD_SIZE):
        assert torch.equal(mixed[rank], mixed[0]), f"rank {rank} logits differ"
    got_chunk = mixed[0][0].float()
    want_chunk = ref_chunk[0][0].float()
    # The two arms run the same math with different matmul shapes and a
    # different TP collective (all-reduce versus reduce-scatter), so BF16
    # rounding can differ slightly. The greedy token must not.
    torch.testing.assert_close(got_chunk, want_chunk, atol=3e-2, rtol=3e-2)
    assert int(got_chunk.argmax()) == int(want_chunk.argmax())
    if with_decode:
        got_decode, want_decode = mixed[0][1].float(), ref_decode[0][0].float()
        torch.testing.assert_close(got_decode, want_decode, atol=3e-2, rtol=3e-2)
        assert int(got_decode.argmax()) == int(want_decode.argmax())

    # Every written KV row matches. Block 0 is the null block that pads write.
    for rank in range(WORLD_SIZE):
        for i, (ref, mix) in enumerate(zip(ref_caches[rank], mixed_caches[rank])):
            torch.testing.assert_close(
                mix[1:].float(),
                ref[1:].float(),
                atol=3e-2,
                rtol=3e-2,
                msg=lambda m, i=i, rank=rank: f"rank {rank} cache {i}: {m}",
            )


# Packed first segments (mixed_pack_prompts > 1): three prompts share one
# 1024-token chunk next to two decode rows (A and E).
PACK_CHUNK = 1024
PACK_LENS = [40, 300, 650]
PACK_BLOCKS = [[3, 4], list(range(5, 15)), list(range(15, 36))]
BLOCKS_E = [36, 37, 38]
PROMPT_E = 64


def _packed_mixed_step(prompts, decodes, with_decode=True):
    """Inputs of a mixed step: [p0 | p1 | p2 | pad] (PACK_CHUNK) and 2 decode rows.

    Each prompt is a first segment at positions 0..n-1 with its own KV slots.
    ``packed_seq_start`` (each row's prompt start; pads their own row) makes
    the chunk attention block-diagonal causal. ``decodes`` is a list of
    ``(token, blocks, position)``; ``with_decode`` False pads both rows.
    """
    from vllm_neuron.vllm.worker.neuron_forward_adapter import (
        build_mixed_attention_metadata,
    )

    num_decode_rows = 2
    C = PACK_CHUNK
    positions = torch.zeros(C + num_decode_rows, dtype=torch.int32)
    input_ids = torch.zeros(C + num_decode_rows, dtype=torch.int32)
    chunk_slots = torch.zeros(C, dtype=torch.int64)
    seq_start = torch.arange(C, dtype=torch.int32)
    sampling = []
    off = 0
    for tokens, blocks in zip(prompts, PACK_BLOCKS):
        n = tokens.shape[0]
        positions[off : off + n] = torch.arange(n)
        input_ids[off : off + n] = tokens
        chunk_slots[off : off + n] = torch.tensor(_slots(blocks, list(range(n))))
        seq_start[off : off + n] = off
        sampling.append(off + n - 1)
        off += n
    decode_slots = torch.zeros(num_decode_rows, dtype=torch.int64)
    tables = [[], []]
    if with_decode:
        for d, (token, blocks, pos) in enumerate(decodes):
            positions[C + d] = pos
            input_ids[C + d] = token
            decode_slots[d] = _slots(blocks, [pos])[0]
            tables[d] = blocks
    metadata = build_mixed_attention_metadata(
        _groups(),
        num_chunk_tokens=C,
        chunk_block_tables=[_table([PACK_BLOCKS[0]])],
        chunk_slot_mappings=[chunk_slots],
        cached_seq_len=torch.tensor([[0]], dtype=torch.int32),
        kv_segment_size=0,
        decode_block_tables=[_table(tables)],
        decode_slot_mappings=[decode_slots],
        packed_seq_start=seq_start,
    )
    sampling_positions = torch.tensor(sampling + [C, C + 1])
    return input_ids, positions, metadata, sampling_positions


def _decode_rows_step(decodes):
    """Inputs of one stock decode step of several rows ``(token, blocks, pos)``."""
    from vllm_neuron.vllm.worker.neuron_forward_adapter import (
        build_attention_metadata,
    )

    metadata = build_attention_metadata(
        _groups(),
        [_table([blocks for _, blocks, _ in decodes])],
        torch.tensor(
            [_slots(blocks, [pos])[0] for _, blocks, pos in decodes], dtype=torch.int64
        ),
        max_query_len=1,
        decode_token_threshold=1,
    )
    return (
        torch.tensor([t for t, _, _ in decodes], dtype=torch.int32),
        torch.tensor([pos for _, _, pos in decodes], dtype=torch.int32),
        metadata,
        torch.arange(len(decodes)),
    )


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "variant", ["split", "shared", "sp", "shared_sp", "live", "split_live"]
)
@pytest.mark.parametrize("shape", ["chunk_and_decode", "chunk_only"])
def test_packed_mixed_step_equals_separate_prefills(tiny_checkpoint, variant, shape):
    """Three first-segment prompts packed in one chunk equal three stock prefills.

    Reference arm: each prompt as its own stock prefill step (flash attention),
    then one stock decode step of A and E. Packed arm: one mixed step with the
    three prompts (40, 300, 650 tokens) back to back in a 1024 chunk and the
    two decode rows. The logits at each prompt's last token, both decode rows'
    logits and every KV row match.
    """
    from vllm_neuron import envs
    from vllm_neuron.utils.executor import MPExecutor

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.skip("runs the CPU fallback paths (VLLM_NEURON_CPU_MODE=1)")

    torch.manual_seed(2)
    tokens_a = torch.randint(1, 512, (PROMPT_A,), dtype=torch.int32)
    tokens_e = torch.randint(1, 512, (PROMPT_E,), dtype=torch.int32)
    prompts = [torch.randint(1, 512, (n,), dtype=torch.int32) for n in PACK_LENS]
    decodes = [(77, BLOCKS_A, PROMPT_A), (91, BLOCKS_E, PROMPT_E)]
    with_decode = shape == "chunk_and_decode"
    executor = MPExecutor(
        world_size=WORLD_SIZE,
        model_load=partial(_Harness, tiny_checkpoint, variant),
        device="cpu",
    )
    try:
        _run(
            executor, "run", *_prefill_step(tokens_a, BLOCKS_A, 0, PROMPT_A, 128, False)
        )
        _run(
            executor, "run", *_prefill_step(tokens_e, BLOCKS_E, 0, PROMPT_E, 128, False)
        )
        _run(executor, "save")
        ref = []
        for tokens, blocks in zip(prompts, PACK_BLOCKS):
            n = tokens.shape[0]
            padded = -(-n // 128) * 128
            ref.append(
                _run(executor, "run", *_prefill_step(tokens, blocks, 0, n, padded, False))
            )
        if with_decode:
            ref_decode = _run(executor, "run", *_decode_rows_step(decodes))
        ref_caches = _run(executor, "caches")
        _run(executor, "restore")
        packed = _run(
            executor, "run", *_packed_mixed_step(prompts, decodes, with_decode)
        )
        packed_caches = _run(executor, "caches")
    finally:
        executor.shutdown()

    for rank in range(WORLD_SIZE):
        assert torch.equal(packed[rank], packed[0]), f"rank {rank} logits differ"
    for k in range(len(prompts)):
        got, want = packed[0][k].float(), ref[k][0][0].float()
        torch.testing.assert_close(got, want, atol=3e-2, rtol=3e-2)
        assert int(got.argmax()) == int(want.argmax()), f"prompt {k} greedy token"
    if with_decode:
        for d in range(len(decodes)):
            got = packed[0][len(prompts) + d].float()
            want = ref_decode[0][d].float()
            torch.testing.assert_close(got, want, atol=3e-2, rtol=3e-2)
            assert int(got.argmax()) == int(want.argmax()), f"decode row {d}"
    for rank in range(WORLD_SIZE):
        for i, (r, p) in enumerate(zip(ref_caches[rank], packed_caches[rank])):
            torch.testing.assert_close(
                p[1:].float(),
                r[1:].float(),
                atol=3e-2,
                rtol=3e-2,
                msg=lambda m, i=i, rank=rank: f"rank {rank} cache {i}: {m}",
            )


def test_packed_attention_reference_matches_separate_sequences():
    """The torch reference of the packed flash attention equals per-sequence attention."""
    from vllm_neuron.functional.attention.attention_cte import _torch_attention_impl

    torch.manual_seed(3)
    lens, T, H, D = [5, 9, 3], 20, 2, 8
    q = torch.randn(H, T, D)
    k = torch.randn(H, D, T)
    v = torch.randn(H, T, D)
    lo = torch.arange(T, dtype=torch.float32)
    hi = lo + 1
    off = 0
    for n in lens:
        lo[off : off + n], hi[off : off + n] = off, off + n
        off += n
    bmin = lo.view(1, T, 1).expand(H, T, 1)
    bmax = hi.view(1, T, 1).expand(H, T, 1)
    out = _torch_attention_impl(q, k, v, 0.3, bound_min=bmin, bound_max=bmax)
    off = 0
    for n in lens:
        sl = slice(off, off + n)
        want = _torch_attention_impl(q[:, sl], k[:, :, sl], v[:, sl], 0.3)
        torch.testing.assert_close(out[:, sl], want)
        off += n
