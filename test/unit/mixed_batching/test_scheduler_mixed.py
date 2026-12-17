# SPDX-License-Identifier: Apache-2.0
"""NeuronScheduler with mixed batching, driven by fake requests on CPU.

Each test builds a real ``NeuronScheduler`` (and ``NeuronAsyncScheduler``) over
a tiny Llama config and a fake KV cache, feeds it requests, and plays the model
runner: after every ``schedule()`` it returns one sampled token for each row
that finished its prefill or decodes.

Run with:
    pytest test/unit/mixed_batching/test_scheduler_mixed.py -v
"""

import importlib.util
import json
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

# The commit this branch starts from. The differential test loads the
# scheduler of this commit to check that mixed batching off is unchanged.
BASE_COMMIT = "31403d81b85662b7dcbb79de991d2730962c5889"
BLOCK_SIZE = 32
MAX_MODEL_LEN = 4096
CHUNK = 512


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_llama")
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 1000,
        "max_position_embeddings": 8192,
        "rms_norm_eps": 1e-5,
        "torch_dtype": "bfloat16",
    }
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def _make_scheduler(
    model_dir: str,
    *,
    mixed: bool,
    max_num_batched_tokens: int = 4096,
    long_prefill_token_threshold: int | None = None,
    neuron_config: dict | None = None,
    scheduler_cls=None,
    num_blocks: int = 4096,
    enable_prefix_caching: bool = False,
):
    from vllm.config import (
        CacheConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.structured_output import StructuredOutputManager

    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    if long_prefill_token_threshold is None:
        long_prefill_token_threshold = CHUNK if mixed else 0
    nc = {
        "num_batched_tokens_buckets": [512, 1024, 2048, 4096],
        "num_seqs_buckets": [1, 2, 4, 8],
        "kv_segment_size_buckets": [1024],
    }
    if mixed:
        nc.update({"mixed_batching": True, "mixed_chunk_buckets": [CHUNK]})
    nc.update(neuron_config or {})
    model_config = ModelConfig(
        model=model_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        seed=0,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=MAX_MODEL_LEN,
        long_prefill_token_threshold=long_prefill_token_threshold,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        additional_config={"neuron_config": nc},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    cls = scheduler_cls or NeuronScheduler
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
        log_stats=True,
    )


_HASH_READY = False


def _make_request(req_id: str, prompt_len: int, max_tokens: int):
    global _HASH_READY
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    if not _HASH_READY:
        init_none_hash(sha256)
        _HASH_READY = True
    params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    params.update_from_generation_config({}, 2)
    # Distinct token ids per request, so no two prompts share a block hash.
    base = 10 + 7 * int("".join(c for c in req_id if c.isdigit()) or 0)
    return Request(
        request_id=req_id,
        prompt_token_ids=[(base + i) % 900 + 10 for i in range(prompt_len)],
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def _step(scheduler):
    """Schedule one step, record its rows, and feed back fake model output.

    Returns:
        One ``(req_id, num_computed_before, num_tokens, padded, is_prefill)``
        tuple per scheduled row in scheduler order, and the scheduler output.
    """
    from vllm.v1.outputs import ModelRunnerOutput

    scheduler_output = scheduler.schedule()
    before = {
        new_req.req_id: new_req.num_computed_tokens
        for new_req in scheduler_output.scheduled_new_reqs
    }
    cached = scheduler_output.scheduled_cached_reqs
    for i, req_id in enumerate(cached.req_ids):
        before[req_id] = cached.num_computed_tokens[i]
    rows = []
    sampled = []
    req_ids = list(scheduler_output.num_scheduled_tokens)
    for req_id in req_ids:
        num_tokens = scheduler_output.num_scheduled_tokens[req_id]
        request = scheduler.requests[req_id]
        start = before[req_id]
        is_prefill = start < request.num_prompt_tokens
        padded = scheduler_output.num_scheduled_tokens_padded[req_id]
        rows.append((req_id, start, num_tokens, padded, is_prefill))
        # A non-final prefill chunk samples no token.
        sampled.append([5] if start + num_tokens >= request.num_prompt_tokens else [])
    output = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={r: i for i, r in enumerate(req_ids)},
        sampled_token_ids=sampled,
    )
    scheduler.update_from_output(scheduler_output, output)
    return rows, scheduler_output


def _run(scheduler, arrivals: dict[int, list[tuple[str, int, int]]], num_steps: int):
    """Run ``num_steps`` steps. ``arrivals[s]`` requests are added before step s."""
    trace = []
    for step in range(num_steps):
        for req_id, prompt_len, max_tokens in arrivals.get(step, []):
            scheduler.add_request(_make_request(req_id, prompt_len, max_tokens))
        rows, scheduler_output = _step(scheduler)
        trace.append(
            (
                rows,
                scheduler_output.total_num_scheduled_tokens,
                tuple(sorted(r.request_id for r in scheduler.running)),
                tuple(r.request_id for r in scheduler.waiting),
            )
        )
    return trace


def _scheduler_classes():
    from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler, NeuronScheduler

    return NeuronScheduler, NeuronAsyncScheduler


@pytest.fixture(params=["sync", "async"])
def scheduler_cls(request):
    sync_cls, async_cls = _scheduler_classes()
    return sync_cls if request.param == "sync" else async_cls


# Four short prompts that become decodes, then one long prompt that arrives
# while all four decode.
_DECODES = {
    0: [("d0", 96, 400)],
    1: [("d1", 64, 400)],
    3: [("d2", 200, 400)],
    5: [("d3", 128, 400)],
}
_LONG_AT = 8


def test_prompt_next_to_decodes_runs_in_mixed_steps(model_dir, scheduler_cls):
    """A prompt that arrives while decodes run gives [chunk <= C | all decodes]."""
    scheduler = _make_scheduler(model_dir, mixed=True, scheduler_cls=scheduler_cls)
    arrivals = dict(_DECODES)
    arrivals[_LONG_AT] = [("p9", 1500, 8)]
    trace = _run(scheduler, arrivals, num_steps=_LONG_AT + 6)

    long_steps = [
        t for t in trace[_LONG_AT:] if any(r[0] == "p9" and r[4] for r in t[0])
    ]
    # 1500 tokens in chunks of 512, 512, 476, one chunk per step.
    assert [next(r[2] for r in t[0] if r[0] == "p9") for t in long_steps] == [
        512,
        512,
        476,
    ]
    assert trace[_LONG_AT] is long_steps[0]
    for rows, total, _, _ in long_steps:
        prefill = [r for r in rows if r[4]]
        decode = [r for r in rows if not r[4]]
        assert len(prefill) == 1
        _, start, num_tokens, padded, _ = prefill[0]
        assert num_tokens <= CHUNK and padded == CHUNK
        assert start % BLOCK_SIZE == 0
        # Every running decode advances in the mixed step, one token each.
        assert sorted(r[0] for r in decode) == ["d0", "d1", "d2", "d3"]
        assert all(r[2] == 1 and r[3] == 1 for r in decode)
        assert total == num_tokens + len(decode)


def test_cached_prefix_chunk_falls_back_without_segmented_variants(
    model_dir, scheduler_cls
):
    """mixed_segmented_variants off: only a first chunk shares a step.

    The first chunk of p9 runs next to the decodes. Its later chunks have a
    cached prefix, so they run as stock chunked-prefill steps with the decodes
    held back, and the decodes resume after the prompt.
    """
    scheduler = _make_scheduler(
        model_dir,
        mixed=True,
        scheduler_cls=scheduler_cls,
        neuron_config={"mixed_segmented_variants": False},
    )
    arrivals = dict(_DECODES)
    arrivals[_LONG_AT] = [("p9", 1500, 8)]
    trace = _run(scheduler, arrivals, num_steps=_LONG_AT + 6)
    long_steps = [
        t for t in trace[_LONG_AT:] if any(r[0] == "p9" and r[4] for r in t[0])
    ]
    assert sum(next(r[2] for r in t[0] if r[0] == "p9") for t in long_steps) == 1500
    first, *rest = long_steps
    assert sorted(r[0] for r in first[0] if not r[4]) == ["d0", "d1", "d2", "d3"]
    assert rest, "the prompt took one step"
    for rows, _, _, _ in rest:
        assert [r[0] for r in rows] == ["p9"]
    # The decodes run again once the prompt is done.
    after = trace[_LONG_AT + len(long_steps)][0]
    assert {"d0", "d1", "d2", "d3"} <= {r[0] for r in after}


def test_mixed_cap_is_restored_after_the_call(model_dir):
    scheduler = _make_scheduler(model_dir, mixed=True)
    arrivals = {0: [("d0", 96, 400)], 2: [("p1", 900, 4)]}
    trace = _run(scheduler, arrivals, num_steps=4)
    rows = trace[2][0]
    assert {(r[0], r[2], r[3]) for r in rows} == {("d0", 1, 1), ("p1", 512, 512)}
    # The per-call cap is undone after the call; the next call sets it again.
    assert scheduler.max_num_scheduled_tokens == 4096
    # d0 and p1 both decode now.
    assert scheduler._mixed_token_cap() == CHUNK + 2


@pytest.mark.parametrize(
    "prompt_lens",
    [(1000, 777, 2049, 3500), (33, 545, 1024, 1500), (3999, 129, 640)],
)
def test_every_chunk_starts_on_a_block(model_dir, scheduler_cls, prompt_lens):
    """Chunk starts are multiples of 32, and a mixed chunk never exceeds C."""
    scheduler = _make_scheduler(model_dir, mixed=True, scheduler_cls=scheduler_cls)
    arrivals = {0: [("d0", 50, 600)], 1: [("d1", 70, 600)]}
    for i, prompt_len in enumerate(prompt_lens):
        arrivals[3 + 4 * i] = [(f"p{i + 2}", prompt_len, 40)]
    trace = _run(scheduler, arrivals, num_steps=60)
    prefill_rows = [(r, len(rows)) for rows, _, _, _ in trace for r in rows if r[4]]
    assert prefill_rows, "no prefill was scheduled"
    num_mixed = 0
    for (req_id, start, num_tokens, padded, _), num_rows in prefill_rows:
        assert start % BLOCK_SIZE == 0, (req_id, start)
        if num_rows > 1:
            num_mixed += 1
            assert num_tokens <= CHUNK and padded == CHUNK
    assert num_mixed > 0
    # Every prompt finished its prefill, and its chunks cover it exactly.
    for i, prompt_len in enumerate(prompt_lens):
        req_id = f"p{i + 2}"
        assert sum(r[2] for (r, _) in prefill_rows if r[0] == req_id) == prompt_len


def test_c992_needs_first_segment_only_chunks():
    """C = 992 (not a multiple of the 128 Q tile) is valid only without segmented variants."""
    from vllm_neuron.utils.bucket_utils import resolve_mixed_chunk_buckets

    assert resolve_mixed_chunk_buckets([992], 992, BLOCK_SIZE, segmented=False) == [992]
    with pytest.raises(ValueError, match="Q tile"):
        resolve_mixed_chunk_buckets([992], 992, BLOCK_SIZE, segmented=True)
    # Without segmented variants the KV block rule still holds: 1000 is not a
    # multiple of 32. (With them, 128 is a multiple of 32, so the Q tile rule
    # implies it.)
    with pytest.raises(ValueError, match="KV block"):
        resolve_mixed_chunk_buckets([1000], 1000, BLOCK_SIZE, segmented=False)


@pytest.mark.parametrize(
    "prompt_lens",
    [(1000, 777, 2049, 3500), (33, 545, 1024, 1500), (3999, 129, 640)],
)
def test_c992_chunks_never_start_inside_a_block(model_dir, scheduler_cls, prompt_lens):
    """With C = 992 and first-segment-only mixed graphs, every chunk starts on a block.

    992 is 31 blocks of 32. A mixed chunk is a first chunk of at most 992
    tokens; the later chunks of a long prompt run as stock chunked prefill.
    No chunk may start inside a KV block.
    """
    scheduler = _make_scheduler(
        model_dir,
        mixed=True,
        scheduler_cls=scheduler_cls,
        long_prefill_token_threshold=992,
        neuron_config={"mixed_chunk_buckets": [992], "mixed_segmented_variants": False},
    )
    arrivals = {0: [("d0", 50, 600)], 1: [("d1", 70, 600)]}
    for i, prompt_len in enumerate(prompt_lens):
        arrivals[3 + 4 * i] = [(f"p{i + 2}", prompt_len, 40)]
    trace = _run(scheduler, arrivals, num_steps=60)
    prefill_rows = [(r, len(rows)) for rows, _, _, _ in trace for r in rows if r[4]]
    assert prefill_rows, "no prefill was scheduled"
    num_mixed = 0
    for (req_id, start, num_tokens, padded, _), num_rows in prefill_rows:
        assert start % BLOCK_SIZE == 0, (req_id, start)
        if num_rows > 1 and padded == 992:
            num_mixed += 1
            assert start == 0 and num_tokens <= 992, (req_id, start, num_tokens)
    assert num_mixed > 0
    for i, prompt_len in enumerate(prompt_lens):
        req_id = f"p{i + 2}"
        assert sum(r[2] for (r, _) in prefill_rows if r[0] == req_id) == prompt_len


def test_lone_prompt_prefills_as_stock(model_dir, scheduler_cls):
    """With no decode running, a prompt takes one stock prefill step."""
    mixed = _make_scheduler(model_dir, mixed=True, scheduler_cls=scheduler_cls)
    stock = _make_scheduler(model_dir, mixed=False, scheduler_cls=scheduler_cls)
    arrivals = {0: [("p0", 3500, 3)]}
    trace_mixed = _run(mixed, arrivals, num_steps=4)
    trace_stock = _run(stock, arrivals, num_steps=4)
    assert trace_mixed == trace_stock
    assert trace_mixed[0][0] == [("p0", 0, 3500, 4096, True)]


def test_threshold_above_the_chunk_prefills_a_lone_prompt_whole(model_dir, scheduler_cls):
    """Threshold 4096 > C = 512: a lone prompt takes one step, a prompt next to decodes gets C chunks."""
    scheduler = _make_scheduler(
        model_dir,
        mixed=True,
        long_prefill_token_threshold=4096,
        scheduler_cls=scheduler_cls,
    )
    trace = _run(scheduler, {0: [("p0", 3500, 3)]}, num_steps=2)
    assert trace[0][0] == [("p0", 0, 3500, 4096, True)]

    scheduler = _make_scheduler(
        model_dir,
        mixed=True,
        long_prefill_token_threshold=4096,
        scheduler_cls=scheduler_cls,
    )
    arrivals = dict(_DECODES)
    arrivals[_LONG_AT] = [("p9", 1500, 8)]
    trace = _run(scheduler, arrivals, num_steps=_LONG_AT + 6)
    chunks = [
        next(r[2] for r in t[0] if r[0] == "p9")
        for t in trace[_LONG_AT:]
        if any(r[0] == "p9" and r[4] for r in t[0])
    ]
    assert chunks == [512, 512, 476]


def test_prefill_runs_alone_when_mixed_is_off(model_dir, scheduler_cls):
    """Flag off: a prompt that arrives during decodes still hides them."""
    scheduler = _make_scheduler(model_dir, mixed=False, scheduler_cls=scheduler_cls)
    arrivals = dict(_DECODES)
    arrivals[_LONG_AT] = [("p9", 1500, 8)]
    trace = _run(scheduler, arrivals, num_steps=_LONG_AT + 4)
    for rows, _, _, _ in trace:
        assert len({r[4] for r in rows}) <= 1, rows
    assert trace[_LONG_AT][0] == [("p9", 0, 1500, 2048, True)]


def _forged_output(new, cached, num_scheduled_tokens):
    return SimpleNamespace(
        num_scheduled_tokens=num_scheduled_tokens,
        scheduled_new_reqs=[
            SimpleNamespace(req_id=r, num_computed_tokens=n) for r, n in new
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[r for r, _ in cached],
            num_computed_tokens=[n for _, n in cached],
        ),
        kv_connector_metadata=None,
    )


def test_mixed_output_still_raises_when_off(model_dir):
    """Flag off: a SchedulerOutput with a prefill and a decode still raises."""
    scheduler = _make_scheduler(model_dir, mixed=False)
    for request in (_make_request("1", 600, 4), _make_request("2", 64, 4)):
        scheduler.requests[request.request_id] = request
    output = _forged_output([("1", 0)], [("2", 64)], {"1": 512, "2": 1})
    with pytest.raises(RuntimeError, match="Mixed prefill"):
        scheduler._apply_padding_and_log_stats(output)


def test_mixed_output_is_padded_when_on(model_dir):
    scheduler = _make_scheduler(model_dir, mixed=True)
    for request in (_make_request("1", 600, 4), _make_request("2", 64, 4)):
        scheduler.requests[request.request_id] = request
    output = _forged_output([("1", 512)], [("2", 64)], {"1": 88, "2": 1})
    scheduler._apply_padding_and_log_stats(output)
    assert output.num_scheduled_tokens_padded == {"1": 512, "2": 1}


def test_mixed_guard_rejects_a_chunk_inside_a_block(model_dir):
    scheduler = _make_scheduler(model_dir, mixed=True)
    for request in (_make_request("1", 600, 4), _make_request("2", 64, 4)):
        scheduler.requests[request.request_id] = request
    output = _forged_output([], [("1", 40), ("2", 64)], {"1": 500, "2": 1})
    with pytest.raises(RuntimeError, match="KV block"):
        scheduler._apply_padding_and_log_stats(output)


def test_mixed_config_validation(model_dir):
    with pytest.raises(ValueError, match="multiple of"):
        _make_scheduler(
            model_dir,
            mixed=True,
            long_prefill_token_threshold=500,
            neuron_config={"mixed_chunk_buckets": [500]},
        )
    with pytest.raises(ValueError, match="must not exceed"):
        _make_scheduler(
            model_dir, mixed=True, neuron_config={"mixed_chunk_buckets": [1024]}
        )
    with pytest.raises(ValueError, match="long-prefill-token-threshold"):
        _make_scheduler(model_dir, mixed=True, long_prefill_token_threshold=0)


# ---------------------------------------------------------------------------
# Differential check against the scheduler of the base commit
# ---------------------------------------------------------------------------


def _base_scheduler_module():
    """Load ``scheduler.py`` of the base commit as a separate module, or None."""
    repo = pathlib.Path(__file__).resolve().parents[3]
    try:
        source = subprocess.run(
            ["git", "show", f"{BASE_COMMIT}:vllm_neuron/vllm/core/scheduler.py"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    name = "_base_neuron_scheduler"
    if name not in sys.modules:
        spec = importlib.util.spec_from_loader(name, loader=None)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        code = compile(source, f"{BASE_COMMIT[:7]}:scheduler.py", "exec")
        exec(code, module.__dict__)  # noqa: S102 - the repo's own history
    return sys.modules[name]


@pytest.mark.parametrize("variant", ["sync", "async"])
@pytest.mark.parametrize("max_num_batched_tokens", [4096, 1024])
def test_flag_off_matches_base_commit(model_dir, variant, max_num_batched_tokens):
    """Flag off, the scheduler trace equals the base commit's, step by step."""
    base = _base_scheduler_module()
    if base is None:
        pytest.skip(f"git history with {BASE_COMMIT[:7]} is not available")
    sync_cls, async_cls = _scheduler_classes()
    new_cls = sync_cls if variant == "sync" else async_cls
    old_cls = base.NeuronScheduler if variant == "sync" else base.NeuronAsyncScheduler
    arrivals = dict(_DECODES)
    arrivals[_LONG_AT] = [("p9", 3000, 8)]
    arrivals[_LONG_AT + 2] = [("p10", 700, 30), ("p11", 1200, 5)]
    buckets = [b for b in (512, 1024, 2048, 4096) if b <= max_num_batched_tokens]
    traces = []
    for cls in (old_cls, new_cls):
        scheduler = _make_scheduler(
            model_dir,
            mixed=False,
            max_num_batched_tokens=max_num_batched_tokens,
            neuron_config={"num_batched_tokens_buckets": buckets},
            scheduler_cls=cls,
        )
        traces.append(_run(scheduler, arrivals, num_steps=40))
    assert traces[0] == traces[1]
    # The workload chunks a prompt and stalls decodes behind it.
    assert any(len(rows) == 1 and rows[0][4] for rows, _, _, _ in traces[1])


def test_mixed_decode_buckets_follow_the_lnc_degree(model_dir, monkeypatch):
    # The nkilib CTE MLP splits the C + B rows across the cores of a logical
    # core, so at LNC2 a mixed graph needs an even decode row bucket.
    from vllm_neuron.utils.bucket_utils import mixed_decode_buckets

    assert mixed_decode_buckets([1, 2, 4, 8], 1) == [1, 2, 4, 8]
    assert mixed_decode_buckets([1, 2, 4, 8], 2) == [2, 4, 8]
    with pytest.raises(ValueError, match="multiple of 2"):
        mixed_decode_buckets([1], 2)

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    scheduler = _make_scheduler(model_dir, mixed=True)
    assert scheduler.mixed_decode_buckets == [2, 4, 8]
    for request in (_make_request("1", 600, 4), _make_request("2", 64, 4)):
        scheduler.requests[request.request_id] = request
    output = _forged_output([("1", 512)], [("2", 64)], {"1": 88, "2": 1})
    scheduler._apply_padding_and_log_stats(output)
    # One decode row pads to the b2 graph; the per-request padding is unchanged.
    assert output.num_scheduled_tokens_padded == {"1": 512, "2": 1}
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    assert _make_scheduler(model_dir, mixed=True).mixed_decode_buckets == [1, 2, 4, 8]
    assert _make_scheduler(model_dir, mixed=False).mixed_decode_buckets == []


@pytest.mark.parametrize(
    "prompt_len, chunks",
    [
        # Size-matched buckets: a 1024 prompt is one C=1024 step, a 3500
        # prompt one C=4096 step, next to 4 decodes.
        (1024, [(1024, 1024)]),
        (3500, [(3500, 4096)]),
        # 4096 - 4 decodes leaves 4092; the cap rounds down to 3968 (a
        # multiple of 128), so the second chunk starts on a block.
        (4000, [(3968, 4096), (32, 1024)]),
    ],
)
def test_size_matched_chunk_buckets(model_dir, scheduler_cls, prompt_len, chunks):
    scheduler = _make_scheduler(
        model_dir,
        mixed=True,
        long_prefill_token_threshold=4096,
        neuron_config={"mixed_chunk_buckets": [1024, 4096]},
        scheduler_cls=scheduler_cls,
    )
    arrivals = dict(_DECODES)
    arrivals[_LONG_AT] = [("p9", prompt_len, 8)]
    trace = _run(scheduler, arrivals, num_steps=_LONG_AT + 4)
    long_steps = [
        t for t in trace[_LONG_AT:] if any(r[0] == "p9" and r[4] for r in t[0])
    ]
    got = []
    for rows, total, _, _ in long_steps:
        (_, start, num_tokens, padded, _) = next(r for r in rows if r[0] == "p9")
        assert start % BLOCK_SIZE == 0
        decode = [r for r in rows if not r[4]]
        assert sorted(r[0] for r in decode) == ["d0", "d1", "d2", "d3"]
        assert total == num_tokens + len(decode) <= 4096
        got.append((num_tokens, padded))
    assert got == chunks
    # The per-call threshold is restored after each call.
    assert scheduler.scheduler_config.long_prefill_token_threshold == 4096
