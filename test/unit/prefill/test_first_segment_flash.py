# SPDX-License-Identifier: Apache-2.0
"""First-segment prefill on the full-prefill (flash) graph: config flag, step
selection and compile targets."""

from types import SimpleNamespace

import pytest

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


def _runner(flag, kv_segment_size=1024, dp_collectives=False, prefix_flash=False,
            prior_buckets=None, max_model_len=4096):
    r = SimpleNamespace(
        neuron_config=SimpleNamespace(
            prefill_first_segment_flash=flag,
            prefill_prefix_flash=prefix_flash,
            prefix_prior_buckets=prior_buckets,
            num_batched_tokens_buckets=[512, 1024],
            kv_segment_size_buckets=[1024],
        ),
        kv_segment_size=kv_segment_size,
        max_model_len=max_model_len,
        _dp_collectives_active=lambda: dp_collectives,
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
    ):
        setattr(r, name, getattr(NeuronModelRunnerV2, name).__get__(r))
    return r


def test_flag_parses_and_defaults_off():
    assert NeuronConfig.from_dict({}).prefill_first_segment_flash is False
    on = NeuronConfig.from_dict({"prefill_first_segment_flash": True})
    assert on.prefill_first_segment_flash is True


def test_flag_must_be_bool():
    with pytest.raises(TypeError):
        NeuronConfig.from_dict({"prefill_first_segment_flash": "yes"})


@pytest.mark.parametrize(
    "flag, kv, dp, num_computed, expected",
    [
        (True, 1024, False, 0, 0),  # first segment -> flash
        (True, 1024, False, 1024, 1024),  # after a cached prefix -> segmented
        (False, 1024, False, 0, 1024),  # flag off -> stock behavior
        (True, 0, False, 0, 0),  # no segmented prefill at all
        (True, 1024, True, 0, 1024),  # cross-DP collectives -> stock behavior
    ],
)
def test_prefill_segment_size(flag, kv, dp, num_computed, expected):
    r = _runner(flag, kv, dp)
    assert NeuronModelRunnerV2.prefill_segment_size(r, num_computed) == expected


@pytest.mark.parametrize(
    "num_computed, expected",
    [
        ([0], 0),  # one first-segment row -> flash
        ([0, 0], 0),  # every row a first segment -> flash
        ([0, 512], 1024),  # mixed first segment and continuation -> segmented
        ([512, 0], 1024),
        ([512, 1024], 1024),  # all continuations -> segmented
    ],
)
def test_prefill_segment_size_multi_row(num_computed, expected):
    r = _runner(True)
    assert NeuronModelRunnerV2.prefill_segment_size(r, num_computed) == expected


def _worker(flag, prefix_flash=False):
    runner = _runner(flag, prefix_flash=prefix_flash)
    w = SimpleNamespace(model_runner=runner)
    w._prefill_buckets = lambda: NeuronWorker._prefill_buckets(w)
    return w


def test_compile_targets_add_full_prefill_graphs():
    assert NeuronWorker._prefill_compile_targets(_worker(False)) == [
        (512, 1024),
        (1024, 1024),
    ]
    assert NeuronWorker._prefill_compile_targets(_worker(True)) == [
        (512, 1024),
        (1024, 1024),
        (512, 0),
        (1024, 0),
    ]


def test_prefix_prior_buckets_default_to_doubling_chunk():
    r = _runner(True, prefix_flash=True)
    assert NeuronModelRunnerV2.prefix_prior_buckets(r) == [1024, 2048, 4096]
    # 9216: 5 buckets instead of 9 chunk multiples; every prefix fits one.
    r = _runner(True, prefix_flash=True, max_model_len=9216)
    buckets = NeuronModelRunnerV2.prefix_prior_buckets(r)
    assert buckets == [1024, 2048, 4096, 8192, 9216]
    assert all(
        NeuronModelRunnerV2.prefix_prior_bucket(r, cached) >= cached
        for cached in range(1, 9216, 32)
    )


@pytest.mark.parametrize(
    "num_computed, expected",
    [
        ([0], 0),  # first segment -> flash
        ([1], 1024),
        ([1024], 1024),  # a full chunk of prefix fits the first bucket
        ([1025], 2048),
        ([3000], 4096),  # doubling buckets: 1024, 2048, 4096
        ([0, 2100], 4096),  # mixed rows: the largest prefix picks the bucket
    ],
)
def test_prefix_flash_selects_prior_bucket(num_computed, expected):
    r = _runner(True, prefix_flash=True)
    assert NeuronModelRunnerV2.prefill_segment_size(r, num_computed) == expected


def test_prefix_flash_explicit_buckets_and_overflow():
    r = _runner(False, prefix_flash=True, prior_buckets=[896, 1792, 3584])
    assert NeuronModelRunnerV2.prefill_segment_size(r, [900]) == 1792
    with pytest.raises(RuntimeError):
        NeuronModelRunnerV2.prefill_segment_size(r, [3585])


def test_prefix_flash_off_with_dp_collectives():
    r = _runner(True, dp_collectives=True, prefix_flash=True)
    assert NeuronModelRunnerV2.prefill_segment_size(r, [2000]) == 1024


def test_compile_targets_with_prefix_flash():
    targets = NeuronWorker._prefill_compile_targets(_worker(True, prefix_flash=True))
    segs = sorted({kv for _, kv in targets})
    assert segs == [0, 1024, 2048, 4096]
    assert len(targets) == 2 * 4


def test_prior_buckets_config_validation():
    with pytest.raises(ValueError):
        NeuronConfig.from_dict({"prefix_prior_buckets": []})
    with pytest.raises(ValueError):
        NeuronConfig.from_dict({"prefix_prior_buckets": [896, -1]})
    c = NeuronConfig.from_dict({"prefill_prefix_flash": True, "prefix_prior_buckets": [1792, 896]})
    assert c.prefix_prior_buckets == [896, 1792]
