# SPDX-License-Identifier: Apache-2.0
"""Runtime-prior chunk attention (CPU reference of the kernel's segment loop)
against a dense fp32 reference and against the static prefix flash path, at
Llama-3.1-8B TP4 per-rank shapes, every prior inside one prior bucket."""

import pytest
import torch

from vllm_neuron.functional.attention.prefix_flash import prefix_flash_attention
from vllm_neuron.functional.attention.runtime_prior import (
    runtime_prior_attention,
    runtime_prior_attention_torch,
)

NH, NKV, D, BS = 8, 2, 128, 32
BUCKET = 9216
SEGMENT = 1024


def _setup(cached, t, seed=0):
    g = torch.Generator().manual_seed(seed)
    width = BUCKET // BS + t // BS
    num_blocks = width + 4
    k_cache = torch.randn(num_blocks, NKV, BS, D, generator=g).bfloat16()
    v_cache = torch.randn(num_blocks, NKV, BS, D, generator=g).bfloat16()
    perm = torch.randperm(num_blocks - 1, generator=g)[:width] + 1
    block_table = perm.view(1, -1).to(torch.int32)
    # Blocks past the chunk hold inf: the kernel must never read them.
    for b in perm[(cached + t) // BS :]:
        k_cache[b] = float("inf")
        v_cache[b] = float("inf")
    q = torch.randn(NH, t, D, generator=g).bfloat16()
    slots = torch.tensor(
        [int(block_table[0, p // BS]) * BS + p % BS for p in range(cached, cached + t)]
    )
    return q, k_cache, v_cache, block_table, slots


def _dense(q, k_cache, v_cache, block_table, cached):
    t = q.shape[1]
    pos = torch.arange(cached + t)
    blk = block_table[0, pos // BS].long()
    k = k_cache[blk, :, pos % BS, :].permute(1, 0, 2).double().repeat_interleave(NH // NKV, 0)
    v = v_cache[blk, :, pos % BS, :].permute(1, 0, 2).double().repeat_interleave(NH // NKV, 0)
    s = q.double() @ k.transpose(1, 2) / D**0.5
    qpos = (cached + torch.arange(t)).view(-1, 1)
    s = s.masked_fill(qpos < pos.view(1, -1), float("-inf"))
    return torch.softmax(s, -1) @ v  # [NH, t, D]


def _rel(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max())


@pytest.mark.parametrize("cached", [0, 32, 1000 // BS * BS, 1024, 4096, 9000 // BS * BS, 9184])
def test_runtime_prior_matches_dense(cached):
    t = 256
    q, kc, vc, bt, _ = _setup(cached, t)
    out = runtime_prior_attention_torch(
        q, kc, vc, bt, torch.tensor([[cached]], dtype=torch.int32), SEGMENT, tp_out=False
    )
    assert torch.isfinite(out.float()).all()
    assert _rel(out, _dense(q, kc, vc, bt, cached)) < 2e-2


@pytest.mark.parametrize("cached", [0, 32, 992, 4096, 8992])
def test_runtime_prior_matches_static_prefix_flash(cached):
    """The flag routes prefix_flash_attention to the runtime path; it must give
    the static bucket's result for every prior inside the one bucket."""
    t = 128
    q, kc, vc, bt, slots = _setup(cached, t, seed=1)
    seq = torch.tensor([[cached]], dtype=torch.int32)
    static = prefix_flash_attention(
        q.float(), kc.float(), vc.float(), bt, slots, seq, prior_len=BUCKET, tp_out=True
    )
    runtime = prefix_flash_attention(
        q, kc, vc, bt, slots, seq, prior_len=BUCKET, tp_out=True, runtime_segment=SEGMENT
    )
    assert runtime.shape == (NH, D, t)
    assert _rel(runtime, static) < 2e-2


def test_runtime_prior_segment_size_does_not_change_result():
    cached, t = 4096 + 512, 128
    q, kc, vc, bt, _ = _setup(cached, t, seed=2)
    seq = torch.tensor([[cached]], dtype=torch.int32)
    outs = [runtime_prior_attention(q, kc, vc, bt, seq, s, tp_out=False) for s in (512, 1024, 2048)]
    for o in outs[1:]:
        assert _rel(o, outs[0]) < 1e-2


def test_runtime_prior_chunk_rollout():
    """A prompt prefilled in consecutive chunks: each chunk writes its K/V to
    the cache and the next chunk reads it back as its prior, up to 9216."""
    t = 1024
    g = torch.Generator().manual_seed(3)
    total = 9216
    width = total // BS
    kc = torch.full((width + 2, NKV, BS, D), float("inf")).bfloat16()
    vc = kc.clone()
    bt = (torch.randperm(width + 1, generator=g)[:width] + 1).view(1, -1).to(torch.int32)
    k_all = torch.randn(NKV, total, D, generator=g).bfloat16()
    v_all = torch.randn(NKV, total, D, generator=g).bfloat16()
    q_all = torch.randn(NH, total, D, generator=g).bfloat16()
    errs = []
    for start in range(0, total, t):
        pos = torch.arange(start, start + t)
        blk = bt[0, pos // BS].long()
        kc[blk, :, pos % BS, :] = k_all[:, pos].permute(1, 0, 2)
        vc[blk, :, pos % BS, :] = v_all[:, pos].permute(1, 0, 2)
        q = q_all[:, start : start + t]
        out = runtime_prior_attention(
            q, kc, vc, bt, torch.tensor([[start]], dtype=torch.int32), SEGMENT, tp_out=False
        )
        errs.append(_rel(out, _dense(q, kc, vc, bt, start)))
    assert max(errs) < 2e-2, errs


def test_paged_token_rows_address_the_cache_rows():
    from vllm_neuron.functional.attention.runtime_prior import paged_token_rows

    q, kc, vc, bt, _ = _setup(64, 128, seed=4)
    rows = paged_token_rows(bt, NKV, BS)
    assert rows.shape == (bt.shape[1] * BS, 1) and rows.dtype == torch.int32
    flat = vc.reshape(-1, D)  # rows of [num_blocks * Nkv * block_size, D]
    for t in (0, 31, 32, 100, 4000):
        for h in range(NKV):
            blk = int(bt[0, t // BS])
            assert torch.equal(flat[int(rows[t, 0]) + h * BS], vc[blk, h, t % BS])


def test_kernel_wrapped_at_import():
    """The kernel wrapper exists before any graph is traced.

    A wrapper built on the first call changes a module global after the stock
    prefill graphs were traced with a guard on it, and the stock segmented
    prefill graph then fails its guard at serving time.
    """
    from vllm_neuron.functional.attention import runtime_prior

    assert runtime_prior._wrapped is not None
    assert runtime_prior._kernel() is runtime_prior._wrapped
