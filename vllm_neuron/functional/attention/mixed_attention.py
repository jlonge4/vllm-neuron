# SPDX-License-Identifier: Apache-2.0
"""One attention kernel for a mixed step: the prefill chunk and the decode rows.

A mixed step has one prefill chunk of ``C`` tokens, causal over its paged prior
and itself, and ``B`` decode rows, one query each over its own paged context.
Two kernels per layer ran these one after the other: the chunk attention
(tensor-engine bound) and the decode attention (bound by HBM reads of the
decode rows' K/V). ``mixed_attention`` traces both into one NKI kernel, so the
compiler schedules one instruction stream per engine. The decode rows' K/V
loads can then run on the DMA queues while the tensor engine works on the
chunk's tiles.

SBUF is split in two fixed regions so that both parts can be live at once. The
decode core (``attention_block_tkg`` with precomputed post-RoPE Q/K/V rows,
``QKV_in``) allocates its managed buffers in ``[0, decode_sbuf_bytes)``. The
runtime-prior chunk kernel allocates from ``decode_sbuf_bytes`` upward
(``sbuf_base``). A region that overflows fails at trace time.

The cache is read only. The caller writes the chunk's and the decode rows' K/V
into the paged cache before the call (one paged write for all rows, as in
``forward_mixed_shared``).
"""

from typing import Optional

import nki
import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from torch import Tensor

from vllm_neuron.functional.attention.attention_decode import (
    _build_default_active_mask,
    _infer_kv_heads,
    _to_kernel_kv_mapping,
    _torch_compatible_attention_block_tkg_kernel,
    attention_decode,
)
from vllm_neuron.functional.attention.runtime_prior import (
    paged_token_rows,
    runtime_prior_attention,
)
from vllm_neuron.functional.vendored_kernels.runtime_prior import (
    attention_runtime_prior_cte,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# SBUF bytes per partition for the decode core's managed buffers.
DECODE_SBUF_BYTES = 48 * 1024


@nki.jit
def mixed_attention_kernel(
    # -- decode rows
    X,
    W_qkv,
    QKV_in,
    K_cache,
    V_cache,
    active_blocks_table,
    attention_mask,
    pos_ids,
    max_context_len,
    softmax_scale: float,
    X_hidden_dim_actual: int,
    # -- prefill chunk
    q,
    block_tables,
    token_rows,
    prior_tokens,
    block_size: int,
    prior_seg_size: int,
    num_q_heads: int,
    # -- layout
    decode_sbuf_bytes: int = DECODE_SBUF_BYTES,
    decode_first: bool = True,
):
    """Chunk and decode attention of one layer in one kernel.

    Returns:
        ``(chunk_out, decode_out)``: the chunk output ``[Nh, D, C]`` and the
        decode core output ``[B, Nh, D, 1]``.
    """
    decode_kwargs = dict(
        X=X,
        X_hidden_dim_actual=X_hidden_dim_actual,
        W_qkv=W_qkv,
        K_cache_transposed=False,
        active_blocks_table=active_blocks_table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        softmax_scale=softmax_scale,
        pos_ids=pos_ids,
        update_cache=False,
        W_out=None,
        transposed_out=False,
        out_in_sb=False,
        sbm_lower_bound=0 if decode_sbuf_bytes > 0 else None,
        sbm_upper_bound=decode_sbuf_bytes if decode_sbuf_bytes > 0 else None,
        sbm_use_auto_alloc=False,
        sbm_default_stack_alloc=True,
        QKV_in=QKV_in,
        max_context_len=max_context_len,
    )
    chunk_kwargs = dict(
        token_rows=token_rows,
        block_size=block_size,
        prior_seg_size=prior_seg_size,
        scale=1.0,
        tp_q=True,
        tp_out=True,
        num_q_heads=num_q_heads,
        allow_vector_exp=False,
        sbuf_base=decode_sbuf_bytes,
    )
    if decode_first:
        decode_out = _torch_compatible_attention_block_tkg_kernel(**decode_kwargs)
        chunk_out = attention_runtime_prior_cte(
            q, K_cache, V_cache, block_tables, prior_tokens, **chunk_kwargs
        )
    else:
        chunk_out = attention_runtime_prior_cte(
            q, K_cache, V_cache, block_tables, prior_tokens, **chunk_kwargs
        )
        decode_out = _torch_compatible_attention_block_tkg_kernel(**decode_kwargs)
    return chunk_out, decode_out[0]


_wrapped = wrap_nki(mixed_attention_kernel)


def mixed_attention(
    q_chunk: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    chunk_block_table: Tensor,
    cached_seq_len: Tensor,
    segment: int,
    x_decode: Tensor,
    w_qkv: Tensor,
    qkv_decode: Tensor,
    decode_block_table: Tensor,
    decode_positions: Tensor,
    scale: float,
    hidden_size: int,
    decode_first: bool = True,
    decode_sbuf_bytes: Optional[int] = None,
) -> tuple[Tensor, Tensor]:
    """Attention of a mixed step's chunk and decode rows in one kernel.

    Args:
        q_chunk: ``[Nh, C, D]`` chunk queries (RoPE applied, not scaled).
        k_cache: Paged K cache ``[num_blocks, Nkv, block_size, D]`` (bf16),
            already holding the chunk's and the decode rows' K.
        v_cache: Paged V cache, same shape.
        chunk_block_table: ``[1, W]`` block table of the chunk's sequence.
        cached_seq_len: Prior tokens of the chunk (one int32 element), a
            multiple of the block size.
        segment: Prior segment length of the chunk kernel's loop.
        x_decode: ``[B, 1, H]`` decode rows' hidden states (shapes only).
        w_qkv: QKV weights (shapes only).
        qkv_decode: ``[B, I]`` decode rows' post-RoPE Q/K/V.
        decode_block_table: ``[B, W_dec]`` decode block tables.
        decode_positions: ``[B]`` decode positions.
        scale: Softmax scale.
        hidden_size: Model hidden size.
        decode_first: Trace the decode core before the chunk kernel.
        decode_sbuf_bytes: SBUF bytes per partition of the decode region.

    Returns:
        ``(chunk_out [Nh, D, C], decode_out [B, Nh, D, 1])``.
    """
    B = qkv_decode.shape[0]
    block_size = v_cache.shape[2]
    s_ctx = decode_block_table.shape[-1] * block_size
    pos = decode_positions.reshape(B)
    pos_ids = pos.view(B, 1).to(torch.float32)
    max_context_len = (pos.max() + 1).clamp(max=s_ctx).to(torch.int32).reshape(1)
    if not can_run_kernel(q_chunk):
        # CPU: the two torch references, one after the other.
        chunk_out = runtime_prior_attention(
            q_chunk, k_cache, v_cache, chunk_block_table, cached_seq_len,
            segment=segment, scale=scale, tp_out=True,
        )
        decode_out = attention_decode(
            X=x_decode, X_hidden_dim_actual=hidden_size, W_qkv=w_qkv,
            active_blocks_table=decode_block_table, K_cache=k_cache, V_cache=v_cache,
            softmax_scale=scale, update_cache=False, W_out=None, qkv_in=qkv_decode,
            pos_ids=pos_ids, max_context_len=max_context_len,
        )[0]
        return chunk_out, decode_out
    kv_heads = _infer_kv_heads(v_cache)
    q_heads = w_qkv.shape[1] // v_cache.shape[-1] - 2 * kv_heads
    table, _ = _to_kernel_kv_mapping(decode_block_table, None, v_cache, False)
    mask = _build_default_active_mask(B=B, S_tkg=1, q_heads=q_heads, device=x_decode.device)
    if decode_sbuf_bytes is None:
        decode_sbuf_bytes = DECODE_SBUF_BYTES
    return _wrapped[get_logical_nc_config()](
        X=x_decode,
        W_qkv=w_qkv,
        QKV_in=qkv_decode.reshape(-1, qkv_decode.shape[-1]),
        K_cache=k_cache,
        V_cache=v_cache,
        active_blocks_table=table,
        attention_mask=mask,
        pos_ids=pos_ids,
        max_context_len=max_context_len,
        softmax_scale=scale,
        X_hidden_dim_actual=hidden_size,
        q=q_chunk * scale,
        block_tables=chunk_block_table,
        token_rows=paged_token_rows(chunk_block_table, k_cache.shape[1], block_size),
        prior_tokens=cached_seq_len.reshape(1, 1),
        block_size=block_size,
        prior_seg_size=segment,
        num_q_heads=q_chunk.shape[0],
        decode_sbuf_bytes=decode_sbuf_bytes,
        decode_first=decode_first,
    )
