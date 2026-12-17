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
P_ROWS = 128  # query rows per tile


def _process_tile(w, G, nfolds, NBF, q_flat, k_blk, v_blk, qrows, qpos, kvblk, out_flat, keypos):
    """Attention of tile ``w``: 128 query rows in ``G`` groups of ``128 / G`` rows.

    Each group attends to its own sequence's KV (its own block table); a chunk
    tile is one group of 128 rows, a decode tile packs ``G`` decode items. The
    KV of a group comes in ``nfolds`` folds of ``NBF`` cache blocks, one block
    per partition, ``block_size * NBF`` keys in (offset-in-block, block) order:
    free index ``f = t * NBF + b`` is key position
    ``(fold * NBF + b) * block_size + t``.

    QK: a group's Q columns, zero elsewhere, against its K^T, accumulated over
    the groups into one [128, fold keys] score tile. Softmax: two passes over
    all folds (row max, then exp and row sum). PV: computed transposed,
    ``O^T [D, 128]``, each group writing its own columns.
    """
    D = q_flat.shape[1]
    BS = k_blk.shape[1] // D
    FK = BS * NBF  # keys per fold
    r = P_ROWS // G
    NK = nfolds * FK
    qidx = nl.ndarray((P_ROWS, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qidx, src=qrows[w * P_ROWS : (w + 1) * P_ROWS, 0:1])
    qp = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qp, src=qpos[w * P_ROWS : (w + 1) * P_ROWS, 0:1])
    q_sb = nl.ndarray((P_ROWS, D), dtype=q_flat.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=q_sb,
        src=q_flat.ap(pattern=[[D, P_ROWS], [1, D]], offset=0, vector_offset=qidx, indirect_dim=0),
    )
    qT_ps = nl.ndarray((D, P_ROWS), dtype=q_flat.dtype, buffer=nl.psum)
    nisa.nc_transpose(dst=qT_ps, data=q_sb)
    # Per-group stationary: the group's Q^T columns, zero elsewhere.
    qTg = nl.ndarray((D, G * P_ROWS), dtype=q_flat.dtype, buffer=nl.sbuf)
    if G > 1:
        nisa.memset(dst=qTg, value=0.0)
    for g in range(G):
        nisa.tensor_copy(dst=qTg[0:D, g * P_ROWS + g * r : g * P_ROWS + (g + 1) * r], src=qT_ps[0:D, g * r : (g + 1) * r])

    def blocks(g, fo):
        bidx = nl.ndarray((NBF, 1), dtype=nl.int32, buffer=nl.sbuf)
        base = ((w * G + g) * nfolds + fo) * NBF
        nisa.dma_copy(dst=bidx, src=kvblk[base : base + NBF, 0:1])
        return bidx

    # Pass 1: masked scores of all folds.
    s_all = nl.ndarray((P_ROWS, NK), dtype=nl.float32, buffer=nl.sbuf)
    for fo in range(nfolds):
        s_ps = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.psum)
        for g in range(G):
            bidx = blocks(g, fo)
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
            kT2 = kT.reshape((D, FK))
            for c in range(FK // SC):
                nisa.nc_matmul(
                    dst=s_ps[0:P_ROWS, c * SC : (c + 1) * SC],
                    stationary=qTg[0:D, g * P_ROWS : (g + 1) * P_ROWS],
                    moving=kT2[0:D, c * SC : (c + 1) * SC],
                    accumulate=(g > 0),
                )
        qrel = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qrel, data=qp, op0=nl.subtract, operand0=float(fo * FK))
        bias = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias, data=keypos, op0=nl.greater, operand0=qrel, op1=nl.multiply, operand1=NEG)
        nisa.tensor_tensor(dst=s_all[0:P_ROWS, fo * FK : (fo + 1) * FK], data1=s_ps, data2=bias, op=nl.add)

    # Pass 2: row max, exp and row sum over all folds.
    mx = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.maximum, data=s_all, axis=(1,))
    negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=negm, data=mx, op0=nl.multiply, operand0=-1.0)
    p = nl.ndarray((P_ROWS, NK), dtype=v_blk.dtype, buffer=nl.sbuf)
    l = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=p, op=nl.exp, data=s_all, reduce_op=nl.add, reduce_res=l, bias=negm)

    # PV, transposed: O^T[:, group cols] += V_g[:, t]^T-contract P^T[:, t, group cols].
    o_ps = nl.ndarray((D, P_ROWS), dtype=nl.float32, buffer=nl.psum)
    for fo in range(nfolds):
        pT = nl.ndarray((NBF, BS * P_ROWS), dtype=v_blk.dtype, buffer=nl.sbuf)
        for t in range(BS):
            pT_ps = nl.ndarray((NBF, P_ROWS), dtype=v_blk.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=pT_ps, data=p[0:P_ROWS, fo * FK + t * NBF : fo * FK + (t + 1) * NBF])
            nisa.tensor_copy(dst=pT[0:NBF, t * P_ROWS : (t + 1) * P_ROWS], src=pT_ps)
        for g in range(G):
            bidx = blocks(g, fo)
            v_sb = nl.ndarray((NBF, BS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=v_sb,
                src=v_blk.ap(pattern=[[BS * D, NBF], [1, BS * D]], offset=0, vector_offset=bidx, indirect_dim=0),
            )
            for t in range(BS):
                nisa.nc_matmul(
                    dst=o_ps[0:D, g * r : (g + 1) * r],
                    stationary=v_sb[0:NBF, t * D : (t + 1) * D],
                    moving=pT[0:NBF, t * P_ROWS + g * r : t * P_ROWS + (g + 1) * r],
                    accumulate=(fo > 0 or t > 0),
                )

    oT = nl.ndarray((D, P_ROWS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=oT, src=o_ps)
    o_ps2 = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=o_ps2, data=oT)
    inv = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=l)
    o = nl.ndarray((P_ROWS, D), dtype=out_flat.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o, data=o_ps2, op0=nl.multiply, operand0=inv)
    nisa.dma_copy(
        dst=out_flat.ap(pattern=[[D, P_ROWS], [1, D]], offset=0, vector_offset=qidx, indirect_dim=0),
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
    n_chunk_tiles: int,
    chunk_folds: int,
    chunk_nbf: int,
    n_dec_tiles: int,
    dec_groups: int,
    dec_folds: int,
    dec_nbf: int,
):
    """Paged attention of all query rows of a mixed step.

    Args:
        q_flat: ``[R, D]`` query rows (scaled, RoPE applied), row ``t * Nh + h``;
            the last row is a spare row for padding slots.
        k_cache, v_cache: ``[num_blocks, Nkv, block_size, D]`` paged caches.
        chunk_qrows, chunk_qpos: ``[n_chunk_tiles * 128, 1]`` q row index
            (int32) and position (fp32) of each chunk tile row.
        chunk_kvrows: ``[n_chunk_tiles * chunk_folds * chunk_nbf, 1]`` int32
            ``block * Nkv + kv_head`` of each tile's KV blocks, in position order.
        dec_qrows, dec_qpos: ``[n_dec_tiles * 128, 1]``; a decode tile packs
            ``dec_groups`` decode items of ``128 / dec_groups`` rows.
        dec_kvrows: ``[n_dec_tiles * dec_groups * dec_folds * dec_nbf, 1]``.

    Returns:
        ``[R, D]`` attention output rows.
    """
    R, D = q_flat.shape
    _, num_shard, shard_id = get_verified_program_sharding_info("ragged_attention", max_sharding=2)
    # Cache viewed as rows of one (block, kv head): [num_blocks * Nkv, block_size * D].
    k_blk = k_cache.reshape((k_cache.shape[0] * k_cache.shape[1], k_cache.shape[2] * D))
    v_blk = v_cache.reshape((v_cache.shape[0] * v_cache.shape[1], v_cache.shape[2] * D))
    out_flat = nl.ndarray((R, D), dtype=q_flat.dtype, buffer=nl.shared_hbm)
    tiles = [(w, 1, chunk_folds, chunk_nbf, chunk_qrows, chunk_qpos, chunk_kvrows) for w in range(n_chunk_tiles)]
    tiles += [(w, dec_groups, dec_folds, dec_nbf, dec_qrows, dec_qpos, dec_kvrows) for w in range(n_dec_tiles)]
    # Key position of each fold column relative to the fold start, built once
    # per fold size: fold fo compares it with (row position - fo * fold keys).
    bs = k_cache.shape[2]
    keypos = {}
    for nbf in sorted({chunk_nbf, dec_nbf}):
        keypos[nbf] = nl.ndarray((P_ROWS, bs * nbf), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=keypos[nbf], pattern=[[1, bs], [bs, nbf]], offset=0, channel_multiplier=0)
    for i, (w, G, nf, nbf, qr, qps, kvr) in enumerate(tiles):
        if i % num_shard == shard_id:
            _process_tile(w, G, nf, nbf, q_flat, k_blk, v_blk, qr, qps, kvr, out_flat, keypos[nbf])
    return out_flat


def build_tables(C, prior, chunk_block_table, dec_positions, dec_block_tables, nh, nkv, block_size, dec_groups=32):
    """Host-side work tables (numpy) for ``ragged_attention_kernel``.

    Rows: chunk tokens ``0..C-1`` then decode tokens ``C..C+B-1``; q row of
    token ``t`` head ``h`` is ``t * nh + h``; row ``(C + B) * nh`` is spare.
    Chunk tiles: 128 chunk tokens of one q head. Decode tiles: ``dec_groups``
    decode items (one decode token, the ``nh / nkv`` q heads of one kv head)
    of ``128 / dec_groups`` rows each.
    """
    g = nh // nkv
    B = len(dec_positions)
    spare = (C + B) * nh
    big = float(1 << 24)  # spare rows attend everything; their output is discarded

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

    chunk_folds, chunk_nbf = fold_shape(-(-(prior + C) // block_size))
    cq, cp, ckv = [], [], []
    for h in range(nh):
        for blk in range(-(-C // P_ROWS)):
            t = np.arange(blk * P_ROWS, (blk + 1) * P_ROWS)
            cq.append(np.where(t < C, t * nh + h, spare))
            cp.append(np.where(t < C, prior + t, big))
            ckv.append(kv_rows(chunk_block_table, prior + C, h // g, chunk_folds, chunk_nbf))
    r = P_ROWS // dec_groups
    assert r >= g and r % g == 0, "a decode group holds the q heads of one kv head"
    dec_folds, dec_nbf = fold_shape(-(-(int(max(dec_positions)) + 1) // block_size)) if B else (1, 16)
    items = [(b, kvh) for b in range(B) for kvh in range(nkv)]
    n_dec_tiles = -(-len(items) // dec_groups)
    dq, dp, dkv = [], [], []
    for i in range(n_dec_tiles * dec_groups):
        if i < len(items):
            b, kvh = items[i]
            rows = (C + b) * nh + kvh * g + np.arange(r) % g
            rows[g:] = spare
            dq.append(rows)
            dp.append(np.where(np.arange(r) < g, float(dec_positions[b]), big))
            dkv.append(kv_rows(dec_block_tables[b], int(dec_positions[b]) + 1, kvh, dec_folds, dec_nbf))
        else:
            dq.append(np.full(r, spare))
            dp.append(np.full(r, big))
            dkv.append(kv_rows(dec_block_tables[0], 1, 0, dec_folds, dec_nbf))
    col = lambda xs, dt: np.concatenate(xs).astype(dt).reshape(-1, 1)
    return dict(
        chunk_qrows=col(cq, np.int32), chunk_qpos=col(cp, np.float32), chunk_kvrows=col(ckv, np.int32),
        dec_qrows=col(dq, np.int32), dec_qpos=col(dp, np.float32), dec_kvrows=col(dkv, np.int32),
        n_chunk_tiles=len(cq), chunk_folds=chunk_folds, chunk_nbf=chunk_nbf,
        n_dec_tiles=n_dec_tiles, dec_groups=dec_groups, dec_folds=dec_folds, dec_nbf=dec_nbf,
    )
