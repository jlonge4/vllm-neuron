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


MAX_NBF = 96  # KV blocks per fold at most (one per partition; fp32 scores of a fold fit 12 KB of PSUM)
SC = 512  # score columns per QK matmul (one PSUM bank of fp32)
P_ROWS = 128  # query rows per tile


def _tile_steps(w, S, G, folds, load_ids, q_flat, k_blk, v_blk, qrows, qpos, out_flat, keypos):
    """Attention of tile ``w``: ``S`` sub-tiles of 128 query rows sharing KV loads.

    A generator: it yields between steps (``_n_steps`` of them) so the
    kernel can interleave the instructions of a DMA-bound decode tile with
    those of compute-bound chunk tiles in program order.

    Each sub-tile has ``G`` groups of ``128 / G`` rows; group ``g`` of every
    sub-tile attends to the same KV (its own block table). A chunk tile is
    ``S`` q heads of one kv head (``G = 1``); a decode tile packs ``G``
    decode items (``S = 1``). The KV of a group comes in ``folds``, each
    ``(kb0, NBF, masked)``: ``NBF`` cache blocks from block ``kb0`` of the
    sequence, one block per partition, ``block_size * NBF`` keys in
    (offset-in-block, block) order: free index ``f = t * NBF + b`` is key
    position ``(kb0 + b) * block_size + t``. Unmasked folds are fully visible
    to every row of the tile and skip the causal mask. ``load_ids()`` loads
    the block indices and returns ``blocks(g, fold)``, a ``[NBF, 1]`` index AP.

    QK: a group's Q columns, zero elsewhere, against its K^T, accumulated over
    the groups into one [128, fold keys] score tile per sub-tile. Softmax and
    PV per fold (split-K), folds combined at the end. PV: computed transposed,
    ``O^T [D, S * 128]``, one matmul per (group, offset in block) covering the
    group's columns in all sub-tiles.
    """
    D = q_flat.shape[1]
    BS = k_blk.shape[1] // D
    nfolds = len(folds)
    W = S * P_ROWS  # query columns of the tile
    rw = W // G  # columns of one group (G > 1 only with S == 1)
    r = P_ROWS // G
    rows = w * W
    qidx, qp, qTg = [], [], []
    for s in range(S):
        qi = nl.ndarray((P_ROWS, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=qi, src=qrows[rows + s * P_ROWS : rows + (s + 1) * P_ROWS, 0:1])
        pp = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pp, src=qpos[rows + s * P_ROWS : rows + (s + 1) * P_ROWS, 0:1])
        q_sb = nl.ndarray((P_ROWS, D), dtype=q_flat.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=q_sb,
            src=q_flat.ap(pattern=[[D, P_ROWS], [1, D]], offset=0, vector_offset=qi, indirect_dim=0),
        )
        qT_ps = nl.ndarray((D, P_ROWS), dtype=q_flat.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=qT_ps, data=q_sb)
        # Per-group stationary: the group's Q^T columns, zero elsewhere.
        qt = nl.ndarray((D, G * P_ROWS), dtype=q_flat.dtype, buffer=nl.sbuf)
        if G > 1:
            nisa.memset(dst=qt, value=0.0)
        for g in range(G):
            nisa.tensor_copy(dst=qt[0:D, g * P_ROWS + g * r : g * P_ROWS + (g + 1) * r], src=qT_ps[0:D, g * r : (g + 1) * r])
        qidx.append(qi)
        qp.append(pp)
        qTg.append(qt)

    blocks = load_ids()

    def k_fold(g, fo, NBF):
        FK = BS * NBF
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
        return kT.reshape((D, FK))

    # Per fold: masked scores, fold max m_f, P_f = exp(S_f - m_f) with row sum
    # l_f, and O^T_f = V_f^T P_f^T. Folds combine at the end (split-K):
    # O = sum_f O_f * exp(m_f - M) / sum_f l_f * exp(m_f - M), M = max_f m_f.
    m_all = [nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    l_all = [nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    oT_all = nl.ndarray((D, nfolds * W), dtype=nl.float32, buffer=nl.sbuf)
    TB = SC // P_ROWS  # P^T transposes per PSUM tile
    for fo in range(nfolds):
        kb0, NBF, masked = folds[fo]
        FK = BS * NBF  # keys of the fold
        # S > 1 only with G == 1: the one K^T fold serves every sub-tile.
        kT_shared = k_fold(0, fo, NBF) if G == 1 else None
        p = []
        for s in range(S):
            s_ps = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.psum)
            for g in range(G):
                kT2 = kT_shared if G == 1 else k_fold(g, fo, NBF)
                for c in range(FK // SC):
                    nisa.nc_matmul(
                        dst=s_ps[0:P_ROWS, c * SC : (c + 1) * SC],
                        stationary=qTg[s][0:D, g * P_ROWS : (g + 1) * P_ROWS],
                        moving=kT2[0:D, c * SC : (c + 1) * SC],
                        accumulate=(g > 0),
                    )
            if masked:
                qrel = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=qrel, data=qp[s], op0=nl.subtract, operand0=float(kb0 * BS))
                # Masked scores: the causal bias built in place, then the scores added.
                sm = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=sm, data=keypos[NBF], op0=nl.greater, operand0=qrel, op1=nl.multiply, operand1=NEG
                )
                nisa.tensor_tensor(dst=sm, data1=s_ps, data2=sm, op=nl.add)
            else:
                sm = s_ps  # fully visible: softmax straight from PSUM
            nisa.tensor_reduce(dst=m_all[s][0:P_ROWS, fo : fo + 1], op=nl.maximum, data=sm, axis=(1,))
            negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=negm, data=m_all[s][0:P_ROWS, fo : fo + 1], op0=nl.multiply, operand0=-1.0)
            ps = nl.ndarray((P_ROWS, FK), dtype=v_blk.dtype, buffer=nl.sbuf)
            nisa.activation_reduce(
                dst=ps, op=nl.exp, data=sm, reduce_op=nl.add, reduce_res=l_all[s][0:P_ROWS, fo : fo + 1], bias=negm
            )
            p.append(ps)
            yield

        o_ps = nl.ndarray((D, W), dtype=nl.float32, buffer=nl.psum)
        if G == 1:
            # One KV group: per offset t, transpose P of all sub-tiles into one
            # [NBF, W] P^T slice and run its PV matmul (no full P^T buffer).
            bidx = blocks(0, fo)
            v_sb = nl.ndarray((NBF, BS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=v_sb,
                src=v_blk.ap(pattern=[[BS * D, NBF], [1, BS * D]], offset=0, vector_offset=bidx, indirect_dim=0),
            )
            for t in range(BS):
                pT_ps = nl.ndarray((NBF, W), dtype=v_blk.dtype, buffer=nl.psum)
                for s in range(S):
                    nisa.nc_transpose(
                        dst=pT_ps[0:NBF, s * P_ROWS : (s + 1) * P_ROWS],
                        data=p[s][0:P_ROWS, t * NBF : (t + 1) * NBF],
                    )
                pT_t = nl.ndarray((NBF, W), dtype=v_blk.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=pT_t, src=pT_ps)
                nisa.nc_matmul(
                    dst=o_ps,
                    stationary=v_sb[0:NBF, t * D : (t + 1) * D],
                    moving=pT_t,
                    accumulate=(t > 0),
                )
                yield
        else:
            # pT column t * W + row: P^T of offset t (S == 1); TB transposes
            # share one PSUM tile and one copy.
            pT = nl.ndarray((NBF, BS * W), dtype=v_blk.dtype, buffer=nl.sbuf)
            for j0 in range(0, BS, TB):
                pT_ps = nl.ndarray((NBF, TB * P_ROWS), dtype=v_blk.dtype, buffer=nl.psum)
                for jj in range(TB):
                    t = j0 + jj
                    nisa.nc_transpose(
                        dst=pT_ps[0:NBF, jj * P_ROWS : (jj + 1) * P_ROWS],
                        data=p[0][0:P_ROWS, t * NBF : (t + 1) * NBF],
                    )
                nisa.tensor_copy(dst=pT[0:NBF, j0 * P_ROWS : (j0 + TB) * P_ROWS], src=pT_ps)
                yield
            # PV, transposed: O^T_f[:, group cols] = V_g[:, t] contracted with P^T[:, t, group cols].
            for g in range(G):
                bidx = blocks(g, fo)
                v_sb = nl.ndarray((NBF, BS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=v_sb,
                    src=v_blk.ap(pattern=[[BS * D, NBF], [1, BS * D]], offset=0, vector_offset=bidx, indirect_dim=0),
                )
                for t in range(BS):
                    nisa.nc_matmul(
                        dst=o_ps[0:D, g * rw : (g + 1) * rw],
                        stationary=v_sb[0:NBF, t * D : (t + 1) * D],
                        moving=pT[0:NBF, t * W + g * rw : t * W + (g + 1) * rw],
                        accumulate=(t > 0),
                    )
                yield
        nisa.tensor_copy(dst=oT_all[0:D, fo * W : (fo + 1) * W], src=o_ps)

    for s in range(S):
        # Fold weights c_f = exp(m_f - M) / L, L = sum_f l_f exp(m_f - M).
        mx = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=m_all[s], axis=(1,))
        negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=mx, op0=nl.multiply, operand0=-1.0)
        wf = nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=wf, op=nl.exp, data=m_all[s], bias=negm)
        lw = nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lw, data1=l_all[s], data2=wf, op=nl.multiply)
        L = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=L, op=nl.add, data=lw, axis=(1,))
        inv = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=L)
        cf = nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cf, data=wf, op0=nl.multiply, operand0=inv)
        acc = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.sbuf)
        for fo in range(nfolds):
            o_ps2 = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.psum)
            c0 = fo * W + s * P_ROWS
            nisa.nc_transpose(dst=o_ps2, data=oT_all[0:D, c0 : c0 + P_ROWS])
            if fo == 0:
                nisa.tensor_scalar(dst=acc, data=o_ps2, op0=nl.multiply, operand0=cf[0:P_ROWS, 0:1])
            else:
                term = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=term, data=o_ps2, op0=nl.multiply, operand0=cf[0:P_ROWS, fo : fo + 1])
                nisa.tensor_tensor(dst=acc, data1=acc, data2=term, op=nl.add)
        o = nl.ndarray((P_ROWS, D), dtype=out_flat.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o, src=acc)
        nisa.dma_copy(
            dst=out_flat.ap(pattern=[[D, P_ROWS], [1, D]], offset=0, vector_offset=qidx[s], indirect_dim=0),
            src=o,
        )
        yield


def _chunk_folds(prior, C, blk, BS):
    """Folds ``(kb0, nbf, masked)`` of chunk query block ``blk`` (causal tiling).

    Blocks before the block's first query position, in whole 16-block units,
    form unmasked folds; the rest up to its last query position form one
    masked fold. Blocks past that are skipped.
    """
    q0 = prior + blk * P_ROWS
    q1 = min(q0 + P_ROWS, prior + C) - 1
    U = (q0 // BS) // 16 * 16
    folds, kb = [], 0
    units = U // 16
    nf = -(-U // MAX_NBF)
    for f in range(nf):
        size = (units // nf + (1 if f < units % nf else 0)) * 16
        folds.append((kb, size, False))
        kb += size
    nm = q1 // BS - U + 1
    folds.append((U, -(-nm // 16) * 16, True))
    return folds


def _n_steps(S, G, nfolds, BS):
    """Number of yields of ``_tile_steps``."""
    # No yield while a score tile is in PSUM: two streams' tiles would not fit.
    if G == 1:
        return nfolds * (S + BS) + S
    return nfolds * (S + BS // (SC // P_ROWS) + G) + S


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
    chunk_heads: int,
    chunk_prior: int,
    chunk_len: int,
    n_dec_tiles: int,
    dec_groups: int,
    dec_folds: int,
    dec_nbf: int,
):
    """Paged attention of all query rows of a mixed step (one ragged loop over tiles, split-K folds, interleaved streams, causal chunk folds).

    Args:
        q_flat: ``[R, D]`` query rows (scaled, RoPE applied), row ``t * Nh + h``;
            the last row is a spare row for padding slots.
        k_cache, v_cache: ``[num_blocks, Nkv, block_size, D]`` paged caches.
        chunk_qrows, chunk_qpos: ``[n_chunk_tiles * chunk_heads * 128, 1]`` q
            row index (int32) and position (fp32) of each chunk tile row; a
            chunk tile is 128 tokens of the ``chunk_heads`` q heads of one kv head.
        chunk_kvrows: ``[n_blocks, Nkv]`` int32 ``block * Nkv + kv_head`` of
            block ``j`` (row) of the chunk sequence, padded past its end.
        chunk_prior, chunk_len: tokens before the chunk and in it; chunk tile
            ``kvh * n_qblocks + blk`` is query block ``blk`` of kv head ``kvh``.
        dec_qrows, dec_qpos: ``[n_dec_tiles * 128, 1]``; a decode tile packs
            ``dec_groups`` decode items of ``128 / dec_groups`` rows.
        dec_kvrows: ``[n_dec_tiles * dec_nbf, dec_groups * dec_folds]``, column
            ``group * dec_folds + fold``.

    Returns:
        ``[R, D]`` attention output rows.
    """
    R, D = q_flat.shape
    _, num_shard, shard_id = get_verified_program_sharding_info("ragged_attention", max_sharding=2)
    # Cache viewed as rows of one (block, kv head): [num_blocks * Nkv, block_size * D].
    k_blk = k_cache.reshape((k_cache.shape[0] * k_cache.shape[1], k_cache.shape[2] * D))
    v_blk = v_cache.reshape((v_cache.shape[0] * v_cache.shape[1], v_cache.shape[2] * D))
    out_flat = nl.ndarray((R, D), dtype=q_flat.dtype, buffer=nl.shared_hbm)
    bs = k_cache.shape[2]
    nqb = -(-chunk_len // P_ROWS)
    dec_plan = [(fo * dec_nbf, dec_nbf, True) for fo in range(dec_folds)]
    tiles = []
    for w in range(n_chunk_tiles):
        kvh, blk = divmod(w, nqb)
        plan = _chunk_folds(chunk_prior, chunk_len, blk, bs)

        def load_chunk_ids(plan=plan, kvh=kvh):
            ts = []
            for kb0, nbf, _ in plan:
                t = nl.ndarray((nbf, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=chunk_kvrows[kb0 : kb0 + nbf, kvh : kvh + 1])
                ts.append(t)
            return lambda g, fo: ts[fo]

        tiles.append((w, chunk_heads, 1, plan, load_chunk_ids, chunk_qrows, chunk_qpos))
    for w in range(n_dec_tiles):

        def load_dec_ids(w=w):
            G, NBF = dec_groups, dec_nbf
            ids = nl.ndarray((NBF, G * dec_folds), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ids, src=dec_kvrows[w * NBF : (w + 1) * NBF, 0 : G * dec_folds])
            return lambda g, fo: ids[0:NBF, g * dec_folds + fo : g * dec_folds + fo + 1]

        tiles.append((w, 1, dec_groups, dec_plan, load_dec_ids, dec_qrows, dec_qpos))
    # Key position of each fold column relative to the fold start, built once
    # per masked fold size: a fold from block kb0 compares it with
    # (row position - kb0 * block_size).
    keypos = {}
    for nbf in sorted({nbf for t in tiles for _, nbf, m in t[3] if m}):
        keypos[nbf] = nl.ndarray((P_ROWS, bs * nbf), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=keypos[nbf], pattern=[[1, bs], [bs, nbf]], offset=0, channel_multiplier=0)
    # This core's tiles in two streams, decode and chunk, advanced in
    # proportion so decode KV DMA runs under chunk compute.
    streams = [[], []]
    for i, (w, S, G, plan, load_ids, qr, qps) in enumerate(tiles):
        if i % num_shard == shard_id:
            gen = _tile_steps(w, S, G, plan, load_ids, q_flat, k_blk, v_blk, qr, qps, out_flat, keypos)
            streams[int(G > 1)].append((gen, _n_steps(S, G, len(plan), bs)))
    total = [sum(n for _, n in st) for st in streams]
    done = [0, 0]
    while any(streams):
        live = [k for k in (0, 1) if streams[k]]
        k = min(live, key=lambda k: done[k] / total[k])
        gen, _ = streams[k][0]
        try:
            next(gen)
            done[k] += 1
        except StopIteration:
            streams[k].pop(0)
    return out_flat


def build_tables(C, prior, chunk_block_table, dec_positions, dec_block_tables, nh, nkv, block_size, dec_groups=32):
    """Host-side work tables (numpy) for ``ragged_attention_kernel``.

    Rows: chunk tokens ``0..C-1`` then decode tokens ``C..C+B-1``; q row of
    token ``t`` head ``h`` is ``t * nh + h``; row ``(C + B) * nh`` is spare.
    Chunk tiles: 128 chunk tokens of the ``nh / nkv`` q heads of one kv head. Decode tiles: ``dec_groups``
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

    cq, cp = [], []
    for kvh in range(nkv):
        for blk in range(-(-C // P_ROWS)):
            t = np.arange(blk * P_ROWS, (blk + 1) * P_ROWS)
            for h in range(kvh * g, (kvh + 1) * g):
                cq.append(np.where(t < C, t * nh + h, spare))
                cp.append(np.where(t < C, prior + t, big))
    # Chunk blocks by sequence position, padded (block 0, masked) past the
    # end for the last masked fold.
    used = -(-(prior + C) // block_size)
    cb = np.full(used + 32, chunk_block_table[0], dtype=np.int64)
    cb[:used] = chunk_block_table[:used]
    ckv = (cb[:, None] * nkv + np.arange(nkv)[None, :]).astype(np.int32)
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

    def tile_ids(xs, G, nfolds, nbf):
        # Per tile [nbf, G * nfolds]: row b, column g * nfolds + fo.
        a = np.stack(xs).reshape(-1, G * nfolds, nbf)
        return np.ascontiguousarray(a.transpose(0, 2, 1).reshape(-1, G * nfolds)).astype(np.int32)

    return dict(
        chunk_qrows=col(cq, np.int32), chunk_qpos=col(cp, np.float32), chunk_kvrows=ckv,
        dec_qrows=col(dq, np.int32), dec_qpos=col(dp, np.float32), dec_kvrows=tile_ids(dkv, dec_groups, dec_folds, dec_nbf),
        n_chunk_tiles=nkv * -(-C // P_ROWS), chunk_heads=g, chunk_prior=prior, chunk_len=C,
        n_dec_tiles=n_dec_tiles, dec_groups=dec_groups, dec_folds=dec_folds, dec_nbf=dec_nbf,
    )
