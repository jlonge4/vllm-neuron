# SPDX-License-Identifier: Apache-2.0
"""Ragged paged attention: the prefill chunk and the decode rows in one loop.

One kernel, one flash-attention loop, for every query row of a mixed step. A
query row is one (token, q head) pair. The rows are grouped into work items:

* a chunk item holds up to 128 rows of one q head (128 chunk tokens);
* a decode item holds the ``G = Nh / Nkv`` q heads of one decode token, which
  share one kv head.

Every item runs the same code: gather its Q rows, then loop over folds of 128 KV blocks (one block per partition)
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

NEG = -30000.0


MAX_NBF = 128  # KV blocks per fold at most (one block per partition)
SC = 512  # score columns per QK matmul (one PSUM bank of fp32)


def _process_item(w, M, nfolds, NBF, q_flat, k_blk, v_blk, qrows, qpos, kvblk, out_flat, keypos):
    """Attention of work item ``w`` (``M`` rows, ``nfolds`` folds of ``NBF`` KV blocks).

    A fold holds ``NBF`` cache blocks of the item's sequence, one block per
    partition, ``block_size * NBF`` keys in (offset-in-block, block) order:
    free index ``f = t * NBF + b`` is key position ``(fold * NBF + b) * block_size + t``.
    """
    D = q_flat.shape[1]
    BS = k_blk.shape[1] // D
    FK = BS * NBF  # keys per fold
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

    for fo in range(nfolds):
        bidx = nl.ndarray((NBF, 1), dtype=nl.int32, buffer=nl.sbuf)
        base = (w * nfolds + fo) * NBF
        nisa.dma_copy(dst=bidx, src=kvblk[base : base + NBF, 0:1])
        # K^T of the fold [D, (t, b)] straight from the cache: one descriptor per block.
        kT = nl.ndarray((D, 1, BS, NBF), dtype=k_blk.dtype, buffer=nl.sbuf)
        nisa.dma_transpose(
            dst=kT,
            src=k_blk.ap(
                pattern=[[BS * D, NBF], [1, 1], [D, BS], [1, D]],
                offset=0,
                vector_offset=bidx.view(nl.uint32),
                indirect_dim=0,
            ),
            axes=(3, 1, 2, 0),
            dge_mode=nisa.dge_mode.swdge,
        )
        # V of the fold [b, (t, d)]: one descriptor per block.
        v_sb = nl.ndarray((NBF, BS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=v_sb,
            src=v_blk.ap(pattern=[[BS * D, NBF], [1, BS * D]], offset=0, vector_offset=bidx, indirect_dim=0),
        )
        kT2 = kT.reshape((D, FK))

        s = nl.ndarray((M, FK), dtype=nl.float32, buffer=nl.sbuf)
        qrel = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qrel, data=qp, op0=nl.subtract, operand0=float(fo * FK))
        bias = nl.ndarray((M, FK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias, data=keypos[0:M, 0:FK], op0=nl.greater, operand0=qrel, op1=nl.multiply, operand1=NEG)
        for c in range(FK // SC):
            s_ps = nl.ndarray((M, SC), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=s_ps, stationary=qT, moving=kT2[0:D, c * SC : (c + 1) * SC])
            nisa.tensor_tensor(dst=s[0:M, c * SC : (c + 1) * SC], data1=s_ps, data2=bias[0:M, c * SC : (c + 1) * SC], op=nl.add)

        tmax = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tmax, op=nl.maximum, data=s, axis=(1,))
        mnew = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=mnew, data1=m, data2=tmax, op=nl.maximum)
        negm = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=mnew, op0=nl.multiply, operand0=-1.0)
        alpha = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=alpha, op=nl.exp, data=m, bias=negm)
        p = nl.ndarray((M, FK), dtype=v_blk.dtype, buffer=nl.sbuf)
        rs = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=rs, bias=negm)
        nisa.tensor_scalar(dst=l, data=l, op0=nl.multiply, operand0=alpha)
        nisa.tensor_tensor(dst=l, data1=l, data2=rs, op=nl.add)

        # PV: one matmul per offset-in-block t, contracting over the 128 blocks.
        pv_ps = nl.ndarray((M, D), dtype=nl.float32, buffer=nl.psum)
        for t in range(BS):
            pT_ps = nl.ndarray((NBF, M), dtype=v_blk.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=pT_ps, data=p[0:M, t * NBF : (t + 1) * NBF])
            pT = nl.ndarray((NBF, M), dtype=v_blk.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pT, src=pT_ps)
            nisa.nc_matmul(dst=pv_ps, stationary=pT, moving=v_sb[0:NBF, t * D : (t + 1) * D], accumulate=(t > 0))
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
    chunk_kvrows,
    dec_qrows,
    dec_qpos,
    dec_kvrows,
    n_chunk_items: int,
    chunk_folds: int,
    chunk_nbf: int,
    n_dec_items: int,
    dec_rows: int,
    dec_folds: int,
    dec_nbf: int,
):
    """Paged attention of all query rows of a mixed step.

    Args:
        q_flat: ``[R, D]`` query rows (scaled, RoPE applied), row ``t * Nh + h``;
            the last row is a spare row for padding slots.
        k_cache, v_cache: ``[num_blocks, Nkv, block_size, D]`` paged caches.
        chunk_qrows, chunk_qpos: ``[n_chunk_items * 128, 1]`` q row index
            (int32) and position (fp32) of each chunk item slot.
        chunk_kvrows: ``[n_chunk_items * chunk_folds * 128, 1]`` int32
            ``block * Nkv + kv_head`` of each of an item's KV blocks, in
            position order (``*_nbf`` blocks per fold).
        dec_qrows, dec_qpos, dec_kvrows: the same for the decode items
            (``dec_rows`` rows each, ``dec_folds`` folds).

    Returns:
        ``[R, D]`` attention output rows.
    """
    R, D = q_flat.shape
    _, num_shard, shard_id = get_verified_program_sharding_info("ragged_attention", max_sharding=2)
    # Cache viewed as rows of one (block, kv head): [num_blocks * Nkv, block_size * D].
    k_blk = k_cache.reshape((k_cache.shape[0] * k_cache.shape[1], k_cache.shape[2] * D))
    v_blk = v_cache.reshape((v_cache.shape[0] * v_cache.shape[1], v_cache.shape[2] * D))
    out_flat = nl.ndarray((R, D), dtype=q_flat.dtype, buffer=nl.shared_hbm)
    items = [(w, 128, chunk_folds, chunk_nbf, chunk_qrows, chunk_qpos, chunk_kvrows) for w in range(n_chunk_items)]
    items += [(w, dec_rows, dec_folds, dec_nbf, dec_qrows, dec_qpos, dec_kvrows) for w in range(n_dec_items)]
    # Key position of each fold column relative to the fold start, built once
    # per fold size: fold fo of an item compares it with (row position - fo * fold keys).
    bs = k_cache.shape[2]
    keypos = {}
    for nbf in sorted({chunk_nbf, dec_nbf}):
        keypos[nbf] = nl.ndarray((128, bs * nbf), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=keypos[nbf], pattern=[[1, bs], [bs, nbf]], offset=0, channel_multiplier=0)
    for i, (w, M, nt, nbf, qr, qps, kvr) in enumerate(items):
        if i % num_shard == shard_id:
            _process_item(w, M, nt, nbf, q_flat, k_blk, v_blk, qr, qps, kvr, out_flat, keypos[nbf])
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

    def fold_shape(nblocks):
        # Fewest folds of at most 128 blocks; fold size a multiple of 16.
        nf = max(1, -(-nblocks // MAX_NBF))
        return nf, -(-(-(-nblocks // nf)) // 16) * 16

    def kv_rows(bt_row, n, kvh, nfolds, nbf):
        # block * Nkv + kv_head of each KV block; blocks past the context
        # repeat the first block (in bounds, masked by position).
        nb = nfolds * nbf
        used = -(-n // block_size)
        i = np.arange(nb)
        b = np.where(i < used, bt_row[np.minimum(i, max(used - 1, 0))], bt_row[0])
        return (b.astype(np.int64) * nkv + kvh).astype(np.int32)

    nct = -(-C // 128)
    chunk_folds, chunk_nbf = fold_shape(-(-(prior + C) // block_size))
    cq, cp, ckv = [], [], []
    for h in range(nh):
        for blk in range(nct):
            t = np.arange(blk * 128, blk * 128 + 128)
            cq.append(np.where(t < C, t * nh + h, spare))
            cp.append(np.where(t < C, prior + t, big))
            ckv.append(kv_rows(chunk_block_table, prior + C, h // g, chunk_folds, chunk_nbf))
    dec_folds, dec_nbf = fold_shape(-(-(int(max(dec_positions)) + 1) // block_size)) if B else (1, 16)
    dq, dp, dkv = [], [], []
    for b in range(B):
        for kvh in range(nkv):
            dq.append((C + b) * nh + kvh * g + np.arange(g))
            dp.append(np.full(g, float(dec_positions[b])))
            dkv.append(kv_rows(dec_block_tables[b], int(dec_positions[b]) + 1, kvh, dec_folds, dec_nbf))
    col = lambda xs, dt: np.concatenate(xs).astype(dt).reshape(-1, 1)
    return dict(
        chunk_qrows=col(cq, np.int32), chunk_qpos=col(cp, np.float32), chunk_kvrows=col(ckv, np.int32),
        dec_qrows=col(dq, np.int32), dec_qpos=col(dp, np.float32), dec_kvrows=col(dkv, np.int32),
        n_chunk_items=len(cq), chunk_folds=chunk_folds, chunk_nbf=chunk_nbf, n_dec_items=len(dq), dec_rows=g, dec_folds=dec_folds, dec_nbf=dec_nbf,
    )
