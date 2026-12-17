# SPDX-License-Identifier: Apache-2.0
"""Prefix flash attention: one attention_cte pass over a paged cached prefix
plus the causal chunk.

Segmented prefill (``attention_segmented_cte``) reads the cached prefix block
by block inside the kernel, one small DMA per block and head, and merges the
segments with ``attention_reduce``. This path instead gathers the prefix from
the paged cache in XLA at block granularity and runs ``attention_cte`` once,
with the prefix as ``k_prior`` / ``v_prior`` and ``prior_used_len`` set to the
cached length. The prior length is static (the graph's prior bucket); the
cached length masks the rest at run time, so it needs no block alignment.

With ``runtime_segment`` (``NeuronConfig.prefill_runtime_prior``) the chunk
instead runs the vendored runtime-prior kernel
(``vendored_kernels/runtime_prior``): it reads only the live prior blocks from
the paged cache and loops over ``ceil(cached / runtime_segment)`` prior
segments, a count held in a device register, so the prior bucket only sizes
the block table and a short prior costs only its own length.
"""

import logging
from typing import Optional

import torch
from torch import Tensor

from vllm_neuron.functional.attention.attention_cte import flash_attention
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.functional.attention.runtime_prior import (
    runtime_prior_attention,
    runtime_prior_kernel_usable,
)

logger = logging.getLogger(__name__)
_LOGGED_PATHS: set = set()


def _log_path_once(path: str, q: Tensor, runtime_segment: int, prior_len: int) -> None:
    key = (path, tuple(q.shape), runtime_segment, prior_len)
    if key not in _LOGGED_PATHS:
        _LOGGED_PATHS.add(key)
        log = logger.warning if path == "static-fallback" else logger.info
        log(
            "prefix_flash_attention: %s path, q %s, runtime_segment %d, prior bucket %d",
            path, tuple(q.shape), runtime_segment, prior_len,
        )


def gather_paged_prior(
    cache: Tensor, block_table: Tensor, prior_len: int, cached_seq_len: Tensor
) -> Tensor:
    """Gather the first ``prior_len`` positions of one sequence from a paged cache.

    Args:
        cache: Paged cache ``[num_blocks, num_kv_heads, block_size, D]``.
        block_table: Block table ``[1, max_blocks]`` (or ``[max_blocks]``).
        prior_len: Static prior length, a multiple of ``block_size``.
        cached_seq_len: The cached prefix length, any shape with one element.

    Returns:
        ``[num_kv_heads, prior_len, D]``. Positions at or past the cached
        length are zero, so stale or unwritten blocks cannot reach the output
        through ``0 * inf``.
    """
    num_blocks, nkv, block_size, d = cache.shape
    assert prior_len % block_size == 0, (prior_len, block_size)
    nb = prior_len // block_size
    idx = block_table.reshape(-1)[:nb].to(torch.long).clamp(0, num_blocks - 1)
    if idx.shape[0] < nb:
        # A prior bucket wider than the block table (the last bucket rounds
        # max_model_len up): the extra blocks sit past any cached length and
        # are zeroed below, so block 0 stands in for them.
        idx = torch.cat([idx, idx.new_zeros(nb - idx.shape[0])])
    prior = cache.index_select(0, idx)  # [nb, nkv, bs, d]
    prior = prior.permute(1, 0, 2, 3).reshape(nkv, prior_len, d)
    pos = torch.arange(prior_len, device=cache.device).view(1, prior_len, 1)
    keep = pos < cached_seq_len.reshape(1, 1, 1).to(pos.dtype)
    return torch.where(keep, prior, torch.zeros_like(prior))


def gather_paged_slots(cache: Tensor, slot_mapping: Tensor) -> Tensor:
    """Read the tokens at ``slot_mapping`` from a paged cache.

    Args:
        cache: Paged cache ``[num_blocks, num_kv_heads, block_size, D]``.
        slot_mapping: ``[T]`` slots, already clamped into the cache.

    Returns:
        ``[num_kv_heads, T, D]``.
    """
    block_size = cache.shape[2]
    slots = slot_mapping.reshape(-1).to(torch.long)
    return cache[slots // block_size, :, slots % block_size, :].permute(1, 0, 2)


def gather_paged_chunk(
    cache: Tensor,
    block_table: Tensor,
    cached_seq_len: Tensor,
    num_tokens: int,
    valid: Tensor,
) -> Tensor:
    """Read a block-aligned chunk back from a paged cache, one block per DMA.

    The chunk starts at position ``cached_seq_len``, which must be a multiple
    of the block size (a mixed-step chunk always is; the runner checks it), so
    its tokens fill whole blocks ``block_table[cached // bs : ...]``. This is
    ``num_tokens / block_size`` block reads instead of ``num_tokens`` per-token
    reads (``gather_paged_slots``).

    Args:
        cache: Paged cache ``[num_blocks, num_kv_heads, block_size, D]``.
        block_table: Block table ``[1, max_blocks]`` (or ``[max_blocks]``).
        cached_seq_len: The cached prefix length (one element), a multiple of
            the block size.
        num_tokens: Static chunk width T (padded rows included).
        valid: ``[T]`` bool, the real (not padded) rows. Padded rows read as
            zero so stale cache values cannot reach the output.

    Returns:
        ``[num_kv_heads, T, D]``.
    """
    num_blocks, nkv, block_size, d = cache.shape
    nb = -(-num_tokens // block_size)
    bt = block_table.reshape(-1)
    start = cached_seq_len.reshape(-1)[:1].to(torch.long) // block_size
    pos = (start + torch.arange(nb, device=cache.device)).clamp(0, bt.shape[0] - 1)
    idx = bt.index_select(0, pos).to(torch.long).clamp(0, num_blocks - 1)
    out = cache.index_select(0, idx).permute(1, 0, 2, 3).reshape(nkv, nb * block_size, d)
    out = out[:, :num_tokens]
    keep = valid.reshape(1, num_tokens, 1)
    return torch.where(keep, out, torch.zeros_like(out))


def prefix_flash_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    slot_mapping: Tensor,
    cached_seq_len: Tensor,
    prior_len: int,
    scale: Optional[float] = None,
    k: Optional[Tensor] = None,
    v: Optional[Tensor] = None,
    tp_out: bool = True,
    chunk_valid: Optional[Tensor] = None,
    runtime_segment: int = 0,
) -> Tensor:
    """Causal attention of a chunk over its paged cached prefix and itself.

    The chunk's own K/V come from ``k`` / ``v`` when given, else they are read
    back from the cache at ``slot_mapping`` (the qkv kernel wrote them there).
    Padded chunk rows (past the real tail) give garbage rows that the caller
    drops; causality keeps them out of the real rows.

    Works on any row count T (a stock prefill chunk, or the C chunk rows of a
    mixed step). One sequence per call.

    Args:
        q: ``[Nh, T, D]`` queries of this rank's heads (RoPE applied).
        k_cache: Paged K cache ``[num_blocks, Nkv, block_size, D]`` (bf16).
        v_cache: Paged V cache, same shape.
        block_table: ``[1, max_blocks]`` block table of the sequence.
        slot_mapping: ``[T]`` cache slots of the chunk tokens, clamped in range.
        cached_seq_len: Cached prefix length (one element, int).
        prior_len: Static prior bucket, >= cached_seq_len, a multiple of the
            block size.
        scale: Softmax scale. Default ``1 / sqrt(D)``.
        k: Optional ``[Nkv, T, D]`` chunk keys.
        v: Optional ``[Nkv, T, D]`` chunk values.
        tp_out: Output ``[Nh, D, T]`` when True, else ``[Nh, T, D]``.
        chunk_valid: ``[T]`` bool of real rows. When given (and ``k`` / ``v``
            are not), the chunk is block-aligned and its K/V are read back one
            block per DMA (``gather_paged_chunk``) instead of per token.
        runtime_segment: Positive: run the runtime-prior kernel with this
            prior segment (a multiple of the block size) when the device
            kernel can run; ``prior_len`` then only bounds the prefix. The
            kernel reads the chunk's K/V from the cache, so the chunk must
            start on a KV block, as for segmented prefill. On CPU the torch
            reference of the kernel runs; on device, a shape the kernel does
            not take runs the static path below, which gives the same result.

    Returns:
        Attention output in the ``tp_out`` layout.
    """
    if k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise NotImplementedError("prefix_flash_attention supports a bf16 KV cache only")
    if runtime_segment and (
        not can_run_kernel(q)
        or runtime_prior_kernel_usable(q, runtime_segment, k_cache.shape[2])
    ):
        # On CPU this is the torch reference of the kernel's segment loop.
        _log_path_once("runtime-prior", q, runtime_segment, prior_len)
        return runtime_prior_attention(
            q,
            k_cache,
            v_cache,
            block_table,
            cached_seq_len,
            segment=runtime_segment,
            scale=scale,
            tp_out=tp_out,
        )
    if runtime_segment:
        # The runtime-prior kernel refuses this shape: the masked static
        # kernel over the whole prior bucket gives the same result, slower.
        _log_path_once("static-fallback", q, runtime_segment, prior_len)
    T = q.shape[1]
    if k is None:
        k = (gather_paged_chunk(k_cache, block_table, cached_seq_len, T, chunk_valid)
             if chunk_valid is not None else gather_paged_slots(k_cache, slot_mapping))
    if v is None:
        v = (gather_paged_chunk(v_cache, block_table, cached_seq_len, T, chunk_valid)
             if chunk_valid is not None else gather_paged_slots(v_cache, slot_mapping))
    k_prior = gather_paged_prior(k_cache, block_table, prior_len, cached_seq_len)
    v_prior = gather_paged_prior(v_cache, block_table, prior_len, cached_seq_len)
    prior_used_len = cached_seq_len.reshape(1).to(torch.float32)
    return flash_attention(
        q,
        k.to(q.dtype),
        v.to(q.dtype),
        scale=scale,
        causal_mask=True,
        tp_q=True,
        tp_k=True,
        tp_out=tp_out,
        k_prior=k_prior.to(q.dtype),
        v_prior=v_prior.to(q.dtype),
        prior_used_len=prior_used_len,
        allow_vector_exp=False,
    )
