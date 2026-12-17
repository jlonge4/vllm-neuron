# SPDX-License-Identifier: Apache-2.0
"""NeuronScheduler with packed mixed steps (mixed_pack_prompts > 1), on CPU.

With decodes running and no prefill continuation in flight, one mixed step
admits up to K waiting prompts in queue order while each fits whole in the
chunk cap (first segments, nothing computed). Their total pads to the
smallest mixed chunk bucket. A first prompt that does not fit whole takes
today's single chunk path, and its continuation chunks run alone.

Run with:
    pytest test/unit/mixed_batching/test_scheduler_pack.py -v
"""

import pytest

from test_scheduler_mixed import (  # noqa: F401
    _make_scheduler,
    _run,
    model_dir,
    scheduler_cls,
)

_BUCKETS = [256, 512, 1024, 2048]


def _pack_scheduler(model_dir, scheduler_cls, pack=4, **kw):
    return _make_scheduler(
        model_dir,
        mixed=True,
        max_num_batched_tokens=4096,
        long_prefill_token_threshold=_BUCKETS[-1],
        scheduler_cls=scheduler_cls,
        neuron_config={
            "mixed_chunk_buckets": _BUCKETS,
            "mixed_pack_prompts": pack,
            **kw,
        },
    )


def _chunks(rows):
    """(req_id, start, tokens, padded) of each prefill row."""
    return [(r[0], r[1], r[2], r[3]) for r in rows if r[4]]


def _decodes(rows):
    return sorted(r[0] for r in rows if not r[4])


_DEC = {0: [("d0", 96, 400)], 1: [("d1", 64, 400)]}


def test_four_prompts_share_one_step(model_dir, scheduler_cls):
    """Four 300-token prompts: one step, 1200 tokens padded to 2048, both decodes."""
    s = _pack_scheduler(model_dir, scheduler_cls)
    arrivals = dict(_DEC)
    arrivals[4] = [(f"p{i}", 300, 8) for i in range(1, 6)]
    trace = _run(s, arrivals, num_steps=8)
    rows = trace[4][0]
    chunks = _chunks(rows)
    assert [c[0] for c in chunks] == ["p1", "p2", "p3", "p4"]
    assert all(c[1] == 0 and c[2] == 300 and c[3] == 2048 for c in chunks)
    assert _decodes(rows) == ["d0", "d1"]
    assert trace[4][1] == 1200 + 2
    # p5 runs in the next step next to the six decodes.
    nxt = trace[5][0]
    assert _chunks(nxt) == [("p5", 0, 300, 512)]
    assert _decodes(nxt) == ["d0", "d1", "p1", "p2", "p3", "p4"]


def test_a_prompt_that_does_not_fit_whole_waits(model_dir, scheduler_cls):
    """900 + 900 fit (1800); the third 900 would not fit whole, so it waits."""
    s = _pack_scheduler(model_dir, scheduler_cls)
    arrivals = dict(_DEC)
    arrivals[4] = [(f"p{i}", 900, 8) for i in range(1, 5)]
    trace = _run(s, arrivals, num_steps=8)
    assert _chunks(trace[4][0]) == [("p1", 0, 900, 2048), ("p2", 0, 900, 2048)]
    assert _chunks(trace[5][0]) == [("p3", 0, 900, 2048), ("p4", 0, 900, 2048)]
    assert _decodes(trace[5][0]) == ["d0", "d1", "p1", "p2"]


def test_a_long_first_prompt_takes_the_single_chunk_path(model_dir, scheduler_cls):
    """A 3000-token first waiter is chunked alone (2048 + 952), as with K = 1."""
    s = _pack_scheduler(model_dir, scheduler_cls)
    arrivals = dict(_DEC)
    arrivals[4] = [("p1", 3000, 8), ("p2", 100, 8), ("p3", 100, 8)]
    trace = _run(s, arrivals, num_steps=8)
    assert _chunks(trace[4][0]) == [("p1", 0, 2048, 2048)]
    # The continuation chunk runs alone: no new prompt joins it.
    assert _chunks(trace[5][0]) == [("p1", 2048, 952, 1024)]
    # Then the two short prompts pack.
    assert _chunks(trace[6][0]) == [("p2", 0, 100, 256), ("p3", 0, 100, 256)]


@pytest.mark.parametrize("pack", [1, 2, 3, 4])
def test_pack_limit(model_dir, scheduler_cls, pack):
    s = _pack_scheduler(model_dir, scheduler_cls, pack=pack)
    arrivals = dict(_DEC)
    arrivals[4] = [(f"p{i}", 100, 8) for i in range(1, 6)]
    trace = _run(s, arrivals, num_steps=6)
    chunks = _chunks(trace[4][0])
    assert len(chunks) == pack
    assert {c[3] for c in chunks} == {256 if pack * 100 <= 256 else 512}
    assert _decodes(trace[4][0]) == ["d0", "d1"]


def test_lone_prompts_prefill_one_at_a_time(model_dir, scheduler_cls):
    """With no decode running, the first prompt prefills alone (stock step)."""
    s = _pack_scheduler(model_dir, scheduler_cls)
    trace = _run(s, {0: [(f"p{i}", 300, 8) for i in range(1, 5)]}, num_steps=3)
    assert [c[0] for c in _chunks(trace[0][0])] == ["p1"]
    assert not _decodes(trace[0][0])
    # Then p1 decodes and the other three share a mixed step.
    assert [c[0] for c in _chunks(trace[1][0])] == ["p2", "p3", "p4"]
    assert _decodes(trace[1][0]) == ["p1"]


@pytest.mark.parametrize(
    "lens", [[1500, 700, 333], [64, 2000, 900, 50], [37, 41, 2047], [3000, 10, 20]]
)
def test_packed_chunks_are_whole_first_segments(model_dir, scheduler_cls, lens):
    s = _pack_scheduler(model_dir, scheduler_cls)
    arrivals = dict(_DEC)
    arrivals[4] = [(f"p{i}", n, 4) for i, n in enumerate(lens, start=1)]
    trace = _run(s, arrivals, num_steps=14)
    done = {}
    for rows, _, _, _ in trace:
        chunks = _chunks(rows)
        total = sum(c[2] for c in chunks)
        assert total <= _BUCKETS[-1]
        if chunks and _decodes(rows):
            # A mixed step pads to the smallest chunk bucket that holds the tokens.
            assert {c[3] for c in chunks} == {min(b for b in _BUCKETS if b >= total)}
        if len(chunks) > 1:
            for rid, start, n, _ in chunks:
                assert start == 0 and n == lens[int(rid[1:]) - 1], chunks
        for rid, start, n, _ in chunks:
            if rid.startswith("p"):
                done[rid] = start + n
    assert done == {f"p{i}": n for i, n in enumerate(lens, start=1)}


def test_pack_one_matches_the_default(model_dir, scheduler_cls):
    """mixed_pack_prompts = 1 schedules exactly as the option unset."""
    arrivals = dict(_DEC)
    arrivals[3] = [(f"p{i}", n, 6) for i, n in enumerate([300, 2500, 90, 700], 1)]
    traces = []
    for extra in ({}, {"mixed_pack_prompts": 1}):
        s = _make_scheduler(
            model_dir,
            mixed=True,
            max_num_batched_tokens=4096,
            long_prefill_token_threshold=_BUCKETS[-1],
            scheduler_cls=scheduler_cls,
            neuron_config={"mixed_chunk_buckets": _BUCKETS, **extra},
        )
        traces.append(_run(s, arrivals, num_steps=12))
    assert traces[0] == traces[1]
    assert all(len(_chunks(t[0])) <= 1 for t in traces[0])


def test_pack_respects_max_num_seqs(model_dir, scheduler_cls):
    """max_num_seqs = 8: six decodes leave room for two packed prompts."""
    s = _pack_scheduler(model_dir, scheduler_cls)
    arrivals = {0: [(f"d{i}", 40, 400) for i in range(6)]}
    arrivals[8] = [(f"p{i}", 50, 4) for i in range(1, 5)]
    trace = _run(s, arrivals, num_steps=10)
    assert [c[0] for c in _chunks(trace[8][0])] == ["p1", "p2"]
    assert len(trace[8][2]) == 8


def test_pack_config_validation():
    from vllm_neuron.model.neuron_config import NeuronConfig

    with pytest.raises(ValueError):
        NeuronConfig.from_dict({"mixed_pack_prompts": 2})
    with pytest.raises(ValueError):
        NeuronConfig.from_dict({"mixed_batching": True, "mixed_pack_prompts": 0})
    with pytest.raises(ValueError):
        NeuronConfig.from_dict({"mixed_batching": True, "mixed_pack_prompts": True})
    assert NeuronConfig.from_dict({}).mixed_pack_prompts == 1


def test_pack_refuses_prefix_caching(model_dir, scheduler_cls):
    """Packing needs first segments, so prefix caching on stops the server at start."""
    with pytest.raises(ValueError, match="prefix caching off"):
        _make_scheduler(
            model_dir,
            mixed=True,
            long_prefill_token_threshold=_BUCKETS[-1],
            scheduler_cls=scheduler_cls,
            neuron_config={"mixed_chunk_buckets": _BUCKETS, "mixed_pack_prompts": 4},
            enable_prefix_caching=True,
        )
    # Prefix caching with no packing starts as before.
    _make_scheduler(
        model_dir,
        mixed=True,
        long_prefill_token_threshold=_BUCKETS[-1],
        scheduler_cls=scheduler_cls,
        neuron_config={"mixed_chunk_buckets": _BUCKETS},
        enable_prefix_caching=True,
    )
