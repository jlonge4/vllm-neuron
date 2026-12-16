# SPDX-License-Identifier: Apache-2.0
"""First-segment prefill on the full-prefill (flash) graph: config flag, step
selection and compile targets."""

from types import SimpleNamespace

import pytest

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


def _runner(flag, kv_segment_size=1024, dp_collectives=False):
    r = SimpleNamespace(
        neuron_config=SimpleNamespace(prefill_first_segment_flash=flag),
        kv_segment_size=kv_segment_size,
        _dp_collectives_active=lambda: dp_collectives,
    )
    r.first_segment_flash_enabled = (
        lambda: NeuronModelRunnerV2.first_segment_flash_enabled(r)
    )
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


def _worker(flag):
    runner = _runner(flag)
    runner.neuron_config.num_batched_tokens_buckets = [512, 1024]
    runner.neuron_config.kv_segment_size_buckets = [1024]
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
