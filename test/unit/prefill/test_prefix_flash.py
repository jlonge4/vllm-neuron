# SPDX-License-Identifier: Apache-2.0
"""prefix_flash_attention (CPU path) against a dense fp32 reference built from
the token positions, and against the segmented attention torch fallback."""

import pytest
import torch

from vllm_neuron.functional.attention.attention_segmented_cte import (
    segmented_attention,
)
from vllm_neuron.functional.attention.prefix_flash import (
    gather_paged_prior,
    prefix_flash_attention,
)

NH, NKV, D, BS = 8, 2, 64, 32


def _setup(cached, tail, t_pad, prior_len, seed=0):
    g = torch.Generator().manual_seed(seed)
    num_blocks = 40
    k_cache = torch.randn(num_blocks, NKV, BS, D, generator=g)
    v_cache = torch.randn(num_blocks, NKV, BS, D, generator=g)
    # Stale blocks past the prefix hold inf: the gather must zero them.
    total = cached + tail
    perm = torch.randperm(num_blocks - 1, generator=g)[: (prior_len + t_pad) // BS + 2] + 1
    block_table = perm.view(1, -1).to(torch.int32)
    used_blocks = -(-total // BS)
    for b in perm[used_blocks:]:
        v_cache[b] = float("inf")
    slots = torch.tensor(
        [int(block_table[0, p // BS]) * BS + p % BS for p in range(cached, cached + t_pad)]
    )
    slots[tail:] = 0  # padded rows write slot 0 (block 0 is never in the table)
    q = torch.randn(NH, t_pad, D, generator=g)
    return q, k_cache, v_cache, block_table, slots


def _dense_reference(q, k_cache, v_cache, block_table, cached, tail):
    total = cached + tail
    pos = torch.arange(total)
    blk = block_table[0, pos // BS].long()
    k = k_cache[blk, :, pos % BS, :].permute(1, 0, 2).double()  # [NKV, total, D]
    v = v_cache[blk, :, pos % BS, :].permute(1, 0, 2).double()
    k = k.repeat_interleave(NH // NKV, dim=0)
    v = v.repeat_interleave(NH // NKV, dim=0)
    qq = q[:, :tail].double()
    s = qq @ k.transpose(1, 2) / D**0.5
    qpos = (cached + torch.arange(tail)).view(-1, 1)
    s = s.masked_fill(qpos < pos.view(1, -1), float("-inf"))
    return torch.softmax(s, -1) @ v  # [NH, tail, D]


@pytest.mark.parametrize(
    "cached, tail, t_pad, prior_len",
    [
        (70, 40, 64, 96),  # prefix ends inside a block, padded chunk
        (64, 64, 64, 64),  # block-aligned prefix exactly fills the bucket
        (0, 50, 64, 64),  # no prefix: every prior position masked
        (200, 64, 64, 256),  # several blocks of padding in the bucket
    ],
)
def test_prefix_flash_matches_dense(cached, tail, t_pad, prior_len):
    q, kc, vc, bt, slots = _setup(cached, tail, t_pad, prior_len)
    out = prefix_flash_attention(
        q, kc, vc, bt, slots, torch.tensor([[cached]], dtype=torch.int32), prior_len, tp_out=True
    )
    assert out.shape == (NH, D, t_pad)
    ref = _dense_reference(q, kc, vc, bt, cached, tail)
    got = out.transpose(1, 2)[:, :tail].double()
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_prefix_flash_matches_segmented_fallback():
    cached, tail, t_pad = 96, 64, 64  # block aligned, as the segmented kernel needs
    q, kc, vc, bt, slots = _setup(cached, tail, t_pad, 128, seed=1)
    vc[torch.isinf(vc)] = 0.0  # the segmented path does not zero stale blocks
    cl = torch.tensor([[cached]], dtype=torch.int32)
    a = prefix_flash_attention(q, kc, vc, bt, slots, cl, 128, tp_out=True)
    b = segmented_attention(
        q, kc, vc, bt, cl.expand(NH, 1), block_size=BS, kv_segment_size=64,
        tp_q=True, tp_out=True,
    )
    torch.testing.assert_close(a[..., :tail], b[..., :tail], rtol=1e-4, atol=1e-4)


def test_gather_zeroes_past_cached_len():
    kc = torch.ones(4, NKV, BS, D)
    out = gather_paged_prior(kc, torch.tensor([[1, 2]]), 64, torch.tensor([[40]]))
    assert out.shape == (NKV, 64, D)
    assert out[:, :40].eq(1).all() and out[:, 40:].eq(0).all()


def test_gather_pads_a_prior_bucket_wider_than_the_table():
    # The last default prior bucket rounds max_model_len up past the table.
    kc = torch.ones(4, NKV, BS, D)
    out = gather_paged_prior(kc, torch.tensor([[1, 2]]), 128, torch.tensor([[50]]))
    assert out.shape == (NKV, 128, D)
    assert out[:, :50].eq(1).all() and out[:, 50:].eq(0).all()
