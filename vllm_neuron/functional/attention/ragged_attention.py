# SPDX-License-Identifier: Apache-2.0
"""Ragged paged attention: the prefill chunk and the decode rows in one loop.

One kernel, one flash-attention loop, for every query row of a mixed step. A
query row is one (token, q head) pair. The rows are grouped into work items:

* a chunk item holds up to 128 rows of one q head (128 chunk tokens);
* a decode item holds the ``G = Nh / Nkv`` q heads of one decode token, which
  share one kv head.

Every item runs the same code: gather its Q rows, then loop over 128-key tiles
of its own sequence's K/V, gathered from the paged cache through a per-item
row table in position order, with the mask ``key_pos <= row_pos`` and an online
softmax. A chunk row at position ``p`` sees the prior and the chunk tokens up to
``p``; a decode row at position ``p`` sees its context up to and including its
own token. The caller writes all new K/V into the cache before the call, so the
kernel reads K/V from the cache only.

The two cores of an LNC2 core take alternate items.
"""

import numpy as np
import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

KT = 128  # keys per KV tile
NEG = -30000.0


def _process_item(w, M, ntiles, q_flat, k_flat, v_flat, qrows, qpos, kvblk, block_size, out_flat):
    """Attention of work item ``w`` (``M`` rows, ``ntiles`` KV tiles)."""
    D = q_flat.shape[1]
    bpt = KT // block_size  # blocks per KV tile
    nblk = ntiles * bpt
    blk = nl.ndarray((1, nblk), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=blk, src=kvblk[w : w + 1, 0:nblk])
    qidx = nl.ndarray((M, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qidx, src=qrows[w * M : (w + 1) * M, 0:1])
    qp = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qp, src=qpos[w * M : (w + 1) * M, 0:1])
    q_sb = nl.ndarray((M, D), dtype=q_flat.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=q_sb,
        src=q_flat.ap(pattern=[[D, M], [1, D]], offset=0, vector_offset=qidx, indirect_dim=0),
    )
    qT_ps = nl.ndarray((D, M), dtype=q_flat.dtype, buffer=nl.psum)
    nisa.nc_transpose(dst=qT_ps, data=q_sb)
    qT = nl.ndarray((D, M), dtype=q_flat.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT, src=qT_ps)

    m = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=m, value=NEG)
    l = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=l, value=0.0)
    acc = nl.ndarray((M, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)

    for j in range(ntiles):
        # K/V of this tile: one contiguous hardware DMA per 32-token block.
        k_sb = nl.ndarray((KT, D), dtype=k_flat.dtype, buffer=nl.sbuf)
        v_sb = nl.ndarray((KT, D), dtype=v_flat.dtype, buffer=nl.sbuf)
        for b in range(bpt):
            row = blk.ap(pattern=[[nblk, 1], [1, 1]], offset=j * bpt + b)
            nisa.dma_copy(
                dst=k_sb[b * block_size : (b + 1) * block_size, 0:D],
                src=k_flat.ap(pattern=[[D, block_size], [1, D]], offset=0, scalar_offset=row),
                dge_mode=nisa.dge_mode.hwdge,
            )
            nisa.dma_copy(
                dst=v_sb[b * block_size : (b + 1) * block_size, 0:D],
                src=v_flat.ap(pattern=[[D, block_size], [1, D]], offset=0, scalar_offset=row),
                dge_mode=nisa.dge_mode.hwdge,
            )
        kT_ps = nl.ndarray((D, KT), dtype=k_flat.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=kT_ps, data=k_sb)
        kT = nl.ndarray((D, KT), dtype=k_flat.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kT, src=kT_ps)

        s_ps = nl.ndarray((M, KT), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=s_ps, stationary=qT, moving=kT)
        keypos = nl.ndarray((M, KT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=keypos, pattern=[[1, KT]], offset=j * KT, channel_multiplier=0)
        bias = nl.ndarray((M, KT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias, data=keypos, op0=nl.greater, operand0=qp, op1=nl.multiply, operand1=NEG)
        s = nl.ndarray((M, KT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=s, data1=s_ps, data2=bias, op=nl.add)

        tmax = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tmax, op=nl.maximum, data=s, axis=(1,))
        mnew = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=mnew, data1=m, data2=tmax, op=nl.maximum)
        negm = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=mnew, op0=nl.multiply, operand0=-1.0)
        alpha = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=alpha, op=nl.exp, data=m, bias=negm)
        p = nl.ndarray((M, KT), dtype=v_flat.dtype, buffer=nl.sbuf)
        rs = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=rs, bias=negm)
        nisa.tensor_scalar(dst=l, data=l, op0=nl.multiply, operand0=alpha)
        nisa.tensor_tensor(dst=l, data1=l, data2=rs, op=nl.add)

        pT_ps = nl.ndarray((KT, M), dtype=v_flat.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=pT_ps, data=p)
        pT = nl.ndarray((KT, M), dtype=v_flat.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pT, src=pT_ps)
        pv_ps = nl.ndarray((M, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=pv_ps, stationary=pT, moving=v_sb)
        nisa.tensor_scalar(dst=acc, data=acc, op0=nl.multiply, operand0=alpha)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=pv_ps, op=nl.add)
        nisa.tensor_copy(dst=m, src=mnew)

    inv = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=l)
    o = nl.ndarray((M, D), dtype=out_flat.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=inv)
    nisa.dma_copy(
        dst=out_flat.ap(pattern=[[D, M], [1, D]], offset=0, vector_offset=qidx, indirect_dim=0),
        src=o,
    )


@nki.jit
def ragged_attention_kernel(
    q_flat,
    k_cache,
    v_cache,
    chunk_qrows,
    chunk_qpos,
    chunk_kvblk,
    dec_qrows,
    dec_qpos,
    dec_kvblk,
    n_chunk_items: int,
    chunk_tiles: int,
    n_dec_items: int,
    dec_rows: int,
    dec_tiles: int,
):
    """Paged attention of all query rows of a mixed step.

    Args:
        q_flat: ``[R, D]`` query rows (scaled, RoPE applied), row ``t * Nh + h``;
            the last row is a spare row for padding slots.
        k_cache, v_cache: ``[num_blocks, Nkv, block_size, D]`` paged caches.
        chunk_qrows, chunk_qpos: ``[n_chunk_items * 128, 1]`` q row index
            (int32) and position (fp32) of each chunk item slot.
        chunk_kvblk: ``[n_chunk_items, chunk_tiles * 128 / block_size]``
            int32 first cache row (``(block * Nkv + kv_head) * block_size``)
            of each of an item's KV blocks, in position order.
        dec_qrows, dec_qpos, dec_kvblk: the same for the decode items
            (``dec_rows`` rows each, ``dec_tiles`` KV tiles).

    Returns:
        ``[R, D]`` attention output rows.
    """
    R, D = q_flat.shape
    _, num_shard, shard_id = get_verified_program_sharding_info("ragged_attention", max_sharding=2)
    k_flat = k_cache.reshape((k_cache.shape[0] * k_cache.shape[1] * k_cache.shape[2], D))
    v_flat = v_cache.reshape((v_cache.shape[0] * v_cache.shape[1] * v_cache.shape[2], D))
    out_flat = nl.ndarray((R, D), dtype=q_flat.dtype, buffer=nl.shared_hbm)
    bs = k_cache.shape[2]
    items = [(w, 128, chunk_tiles, chunk_qrows, chunk_qpos, chunk_kvblk) for w in range(n_chunk_items)]
    items += [(w, dec_rows, dec_tiles, dec_qrows, dec_qpos, dec_kvblk) for w in range(n_dec_items)]
    for i, (w, M, nt, qr, qps, kvb) in enumerate(items):
        if i % num_shard == shard_id:
            _process_item(w, M, nt, q_flat, k_flat, v_flat, qr, qps, kvb, bs, out_flat)
    return out_flat


def build_tables(C, prior, chunk_block_table, dec_positions, dec_block_tables, nh, nkv, block_size):
    """Host-side work tables (numpy) for ``ragged_attention_kernel``.

    Rows: chunk tokens ``0..C-1`` then decode tokens ``C..C+B-1``; q row of
    token ``t`` head ``h`` is ``t * nh + h``; row ``(C + B) * nh`` is spare.
    """
    g = nh // nkv
    B = len(dec_positions)
    spare = (C + B) * nh
    big = float(1 << 24)  # spare slots attend everything; their output is discarded

    def kv_rows(bt_row, n, kvh, ntiles):
        # First cache row of each KV block; blocks past the context repeat the
        # first block (in bounds, masked by position).
        nb = ntiles * KT // block_size
        used = -(-n // block_size)
        b = np.where(np.arange(nb) < used, bt_row[np.minimum(np.arange(nb), max(used - 1, 0))], bt_row[0])
        return ((b.astype(np.int64) * nkv + kvh) * block_size).astype(np.int32)

    nct = -(-C // 128)
    chunk_tiles = -(-(prior + C) // KT)
    cq, cp, ckv = [], [], []
    for h in range(nh):
        for blk in range(nct):
            t = np.arange(blk * 128, blk * 128 + 128)
            cq.append(np.where(t < C, t * nh + h, spare))
            cp.append(np.where(t < C, prior + t, big))
            ckv.append(kv_rows(chunk_block_table, prior + C, h // g, chunk_tiles))
    dec_tiles = max(1, -(-(int(max(dec_positions)) + 1) // KT)) if B else 1
    dq, dp, dkv = [], [], []
    for b in range(B):
        for kvh in range(nkv):
            dq.append((C + b) * nh + kvh * g + np.arange(g))
            dp.append(np.full(g, float(dec_positions[b])))
            dkv.append(kv_rows(dec_block_tables[b], int(dec_positions[b]) + 1, kvh, dec_tiles))
    col = lambda xs, dt: np.concatenate(xs).astype(dt).reshape(-1, 1)
    return dict(
        chunk_qrows=col(cq, np.int32), chunk_qpos=col(cp, np.float32), chunk_kvblk=np.stack(ckv),
        dec_qrows=col(dq, np.int32), dec_qpos=col(dp, np.float32), dec_kvblk=np.stack(dkv),
        n_chunk_items=len(cq), chunk_tiles=chunk_tiles, n_dec_items=len(dq), dec_rows=g, dec_tiles=dec_tiles,
    )
