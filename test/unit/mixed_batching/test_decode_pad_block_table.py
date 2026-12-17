# SPDX-License-Identifier: Apache-2.0
"""padded_decode_context: pad only when the decode kernel would shrink KV blocks below 8."""

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("nkilib") is None, reason="needs nkilib"
)


def test_exported_from_functional():
    import vllm_neuron.functional as NF

    assert callable(NF.padded_decode_context)


@pytest.mark.parametrize(
    "s_ctx,live,bs,expect_padded",
    [(9216, False, 8, True), (9216, True, 8, True), (2048, False, 128, False)],
)
def test_pads_only_small_blocks(s_ctx, live, bs, expect_padded):
    import vllm_neuron.functional as NF

    out = NF.padded_decode_context(s_ctx, 32, live, bs, 8, 2)
    assert out >= s_ctx and out % 32 == 0
    assert (out > s_ctx) == expect_padded
    if live and out > 8192:
        assert out % 8192 == 0
