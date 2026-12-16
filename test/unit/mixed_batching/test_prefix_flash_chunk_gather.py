"""gather_paged_chunk (block readback) equals gather_paged_slots on real rows; padded rows are zero."""

import pytest
import torch

from vllm_neuron.functional.attention.prefix_flash import gather_paged_chunk, gather_paged_slots


@pytest.mark.parametrize("cached, real", [(0, 96), (64, 128), (4096, 4000), (32, 1)])
def test_block_readback_matches_slots(cached, real):
    torch.manual_seed(0)
    bs, nkv, d, T = 32, 2, 16, 128 if real <= 128 else 4096
    num_blocks = 400
    cache = torch.randn(num_blocks, nkv, bs, d)
    table = torch.randperm(num_blocks)[:300].unsqueeze(0)
    pos = cached + torch.arange(T)
    slots = table[0, pos // bs] * bs + pos % bs
    slots = torch.where(torch.arange(T) < real, slots, torch.full_like(slots, -1))
    valid = slots >= 0
    got = gather_paged_chunk(cache, table, torch.tensor([cached]), T, valid)
    ref = gather_paged_slots(cache, slots.clamp(min=0))
    assert got.shape == (nkv, T, d)
    assert torch.equal(got[:, :real], ref[:, :real])
    assert torch.count_nonzero(got[:, real:]) == 0
