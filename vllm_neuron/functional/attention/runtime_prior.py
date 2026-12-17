# SPDX-License-Identifier: Apache-2.0
"""Chunk attention over a paged cached prior of runtime length.

``runtime_prior_attention`` runs the vendored runtime-prior kernel
(``vendored_kernels/runtime_prior``) on one sequence: the queries of a prefill
chunk attend over the cached prior and, causally, over the chunk itself. The
prior is read from the paged cache block by block, one prior segment at a time,
and the number of prior segments is ``ceil(cached_seq_len / segment)``, held in
a device register. So a graph serves every prior up to the block table width,
and a short prior costs only its own length.

The chunk's K/V are read from the cache too (the step wrote them before the
attention), from block ``cached_seq_len // block_size``, so the chunk must
start on a KV block. A mixed chunk always does; a stock prefill chunk does
unless a prefix-cache hit ends inside a block, and the runner then refuses the
segmented kernels for the whole process (``set_segmented_kernel_allowed``),
which this path honours.
"""

from typing import Optional

import nki
import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from torch import Tensor

from vllm_neuron.functional.attention.attention_segmented_cte import (
    segmented_kernel_allowed,
    segmented_kernel_supported,
)
from vllm_neuron.functional.vendored_kernels.runtime_prior import (
    attention_runtime_prior_cte,
)
from vllm_neuron.utils.bucket_utils import segmented_prefill_supports_q_len
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# Wrapped once at import, like attention_segmented_cte. A wrapper built on the
# first call puts a guard on this module global into every graph traced before
# that call (for example the stock prefill graphs, which warm up before the
# mixed graphs). The global then changes, and the stock segmented prefill graph
# no longer matches at serving time: torch.compile refuses the recompile.
_wrapped = wrap_nki(nki.jit()(attention_runtime_prior_cte))


def _kernel():
    return _wrapped


def paged_token_rows(block_table: Tensor, num_kv_heads: int, block_size: int) -> Tensor:
    """The cache row of every token position of one sequence, for the kernel's V gather.

    Row ``(block_table[t // block_size] * num_kv_heads) * block_size +
    t % block_size`` of the cache viewed as ``[num_blocks * Nkv * block_size, D]``
    rows (head 0; the kernel adds its KV head).

    Args:
        block_table: ``[1, W]`` block table.
        num_kv_heads: KV heads per rank.
        block_size: KV block size.

    Returns:
        ``[W * block_size, 1]`` int32.
    """
    bt = block_table.reshape(-1).to(torch.int32)
    per_block = bt * (num_kv_heads * block_size)
    lane = torch.arange(block_size, dtype=torch.int32, device=bt.device)
    return (per_block.view(-1, 1) + lane.view(1, -1)).reshape(-1, 1)


def runtime_prior_kernel_usable(q: Tensor, segment: int, block_size: int) -> bool:
    """Whether the runtime-prior kernel can take this call.

    Args:
        q: ``[Nh, T, D]`` queries.
        segment: Prior segment, a supported KV segment size.
        block_size: KV cache block size.

    Returns:
        False on CPU, when the segmented kernels are refused, or for a shape
        the kernel does not take (the caller then runs the static path).
    """
    if not can_run_kernel(q):
        return False
    if not segmented_kernel_allowed():
        return False
    if not segmented_kernel_supported(q.shape[2], segment, block_size, None):
        return False
    return segmented_prefill_supports_q_len(q.shape[1])


def runtime_prior_attention_torch(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    cached_seq_len: Tensor,
    segment: int,
    scale: Optional[float] = None,
    tp_out: bool = True,
) -> Tensor:
    """CPU reference of the runtime-prior kernel, with its loop structure.

    The chunk attends causally over itself, then the live prior segments
    ``ceil(cached / segment)`` are folded in one at a time with an online
    softmax (fp32 running max, sum and output), the last one cut at
    the cached length. Every K/V is read from the paged cache through the
    block table, the chunk from block ``cached // block_size``.

    Args: as ``runtime_prior_attention``.

    Returns:
        Attention output in the ``tp_out`` layout, in ``q.dtype``.
    """
    nh, t, d = q.shape
    num_blocks, nkv, bs, _ = k_cache.shape
    if scale is None:
        scale = 1.0 / d**0.5
    cached = int(cached_seq_len.reshape(-1)[0].item())
    bt = block_table.reshape(-1).to(torch.long)

    def read(cache: Tensor, start: int, length: int) -> Tensor:
        pos = torch.arange(start, start + length)
        blk = bt[(pos // bs).clamp(max=bt.shape[0] - 1)].clamp(0, num_blocks - 1)
        out = cache[blk, :, pos % bs, :].permute(1, 0, 2).float()  # [Nkv, L, D]
        return out.repeat_interleave(nh // nkv, dim=0)

    qf = q.float() * scale
    k = read(k_cache, cached, t)
    v = read(v_cache, cached, t)
    s = qf @ k.transpose(1, 2)
    causal = torch.ones(t, t, dtype=torch.bool).tril()
    s = s.masked_fill(~causal, float("-inf"))
    m = s.amax(-1, keepdim=True)
    p = torch.exp(s - m)
    run_sum = p.sum(-1, keepdim=True)
    acc = p @ v
    for seg in range(-(-cached // segment)):
        start = seg * segment
        # The last segment reads only its live blocks (the kernel's partial
        # segment), so stale blocks past the prior never reach the output.
        live = min(segment, cached - start)
        k = read(k_cache, start, live)
        v = read(v_cache, start, live)
        s = qf @ k.transpose(1, 2)
        m_new = torch.maximum(m, s.amax(-1, keepdim=True))
        corr = torch.exp(m - m_new)
        p = torch.exp(s - m_new)
        run_sum = run_sum * corr + p.sum(-1, keepdim=True)
        acc = acc * corr + p @ v
        m = m_new
    out = (acc / run_sum).to(q.dtype)
    return out.transpose(1, 2) if tp_out else out


def runtime_prior_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    cached_seq_len: Tensor,
    segment: int,
    scale: Optional[float] = None,
    tp_out: bool = True,
) -> Tensor:
    """Causal attention of one chunk over its runtime-length paged prior.

    Args:
        q: ``[Nh, T, D]`` queries of this rank's heads (RoPE applied).
        k_cache: Paged K cache ``[num_blocks, Nkv, block_size, D]`` (bf16).
        v_cache: Paged V cache, same shape.
        block_table: ``[1, max_blocks]`` block table of the sequence.
        cached_seq_len: Cached prior length (one int32 element), a multiple
            of the block size.
        segment: Prior segment of the kernel loop, a multiple of the block
            size.
        scale: Softmax scale. Default ``1 / sqrt(D)``.
        tp_out: Output ``[Nh, D, T]`` when True, else ``[Nh, T, D]``.

    Returns:
        Attention output in the ``tp_out`` layout. Runs
        ``runtime_prior_attention_torch`` when the kernel cannot run.
    """
    if not runtime_prior_kernel_usable(q, segment, k_cache.shape[2]):
        return runtime_prior_attention_torch(
            q, k_cache, v_cache, block_table, cached_seq_len, segment, scale, tp_out
        )
    d = q.shape[2]
    if scale is None:
        scale = 1.0 / d**0.5
    return _kernel()[get_logical_nc_config()](
        token_rows=paged_token_rows(block_table, k_cache.shape[1], k_cache.shape[2]),
        q=q * scale,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_table,
        prior_tokens=cached_seq_len.reshape(1, 1),
        block_size=k_cache.shape[2],
        prior_seg_size=segment,
        scale=1.0,
        tp_q=True,
        tp_out=tp_out,
        num_q_heads=q.shape[0],
        allow_vector_exp=False,
    )
