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
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

NEG = -30000.0


MAX_NBF = 128  # KV blocks per fold at most (one block per partition)
SC = 512  # score columns per QK matmul (one PSUM bank of fp32)
P_ROWS = 128  # query rows per tile
DEC_FOLD_KEYS = 3072  # keys per decode fold at most (fp32 scores fit 12 KB of PSUM, like KT_MAX)
DEC_KEY_COST = 10  # chunk (row, key) pairs per decode-tile (row, key) pair, for the core split (profile, TP8 C=8192)


def dec_max_nbf(block_size):
    """KV blocks per decode fold at most: a multiple of 16, at most ``MAX_NBF``.

    A decode fold's [128, block_size * nbf] fp32 score tile must leave PSUM
    banks free; a full 16 KB tile (4096 keys) makes the compiler share banks
    between accumulation groups (NCC_ILMM003).
    """
    return max(16, min(MAX_NBF, DEC_FOLD_KEYS // block_size) // 16 * 16)


def _tile_steps(w, S, G, nfolds, NBF, q_flat, k_blk, v_blk, qrows, qpos, kvblk, out_flat, keypos, vis):
    """Attention of tile ``w``: ``S`` sub-tiles of 128 query rows sharing KV loads.

    A generator: it yields between steps (``_n_steps`` of them) so the
    kernel can interleave the instructions of a DMA-bound decode tile with
    those of compute-bound chunk tiles in program order.

    Each sub-tile has ``G`` groups of ``128 / G`` rows; group ``g`` of every
    sub-tile attends to the same KV (its own block table). A chunk tile is
    ``S`` q heads of one kv head (``G = 1``); a decode tile packs ``G``
    decode items (``S = 1``). The KV of a group comes in ``nfolds`` folds of
    ``NBF`` cache blocks, one block per partition, ``block_size * NBF`` keys in
    (offset-in-block, block) order: free index ``f = t * NBF + b`` is key
    position ``(fold * NBF + b) * block_size + t``. ``vis[fold]``: ``None``
    skips a fold past every row of the tile, ``True`` marks it fully visible
    to every row (no causal mask), ``False`` masks it.

    QK: a group's Q columns, zero elsewhere, against its K^T, accumulated over
    the groups into one [128, fold keys] score tile per sub-tile. Softmax and
    PV per fold (split-K), folds combined at the end. PV: computed transposed,
    ``O^T [D, S * 128]``, one matmul per (group, offset in block) covering the
    group's columns in all sub-tiles.
    """
    D = q_flat.shape[1]
    BS = k_blk.shape[1] // D
    FK = BS * NBF  # keys per fold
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

    # KV block rows of the whole tile in one load: column g * nfolds + fo.
    ids = nl.ndarray((NBF, G * nfolds), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids, src=kvblk[w * NBF : (w + 1) * NBF, 0 : G * nfolds])

    def blocks(g, fo):
        return ids[0:NBF, g * nfolds + fo : g * nfolds + fo + 1]

    def k_fold(g, fo):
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
    active = [fo for fo in range(nfolds) if vis[fo] is not None]
    nact = len(active)
    m_all = [nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    l_all = [nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    oT_all = nl.ndarray((D, nact * W), dtype=nl.float32, buffer=nl.sbuf)
    TB = SC // P_ROWS  # P^T transposes per PSUM tile
    for j, fo in enumerate(active):
        masked = not vis[fo]
        # S > 1 only with G == 1: the one K^T fold serves every sub-tile.
        kT_shared = k_fold(0, fo) if G == 1 else None
        # Causal bias of the fold, once: the sub-tiles of a tile share query
        # positions (same tokens, different q heads).
        if masked:
            qrel = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qrel, data=qp[0], op0=nl.subtract, operand0=float(fo * FK))
            bias = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=bias, data=keypos, op0=nl.greater, operand0=qrel, op1=nl.multiply, operand1=NEG)
        p = []
        for s in range(S):
            s_ps = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.psum)
            for g in range(G):
                kT2 = kT_shared if G == 1 else k_fold(g, fo)
                for c in range(FK // SC):
                    nisa.nc_matmul(
                        dst=s_ps[0:P_ROWS, c * SC : (c + 1) * SC],
                        stationary=qTg[s][0:D, g * P_ROWS : (g + 1) * P_ROWS],
                        moving=kT2[0:D, c * SC : (c + 1) * SC],
                        accumulate=(g > 0),
                    )
            sm = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
            if masked:
                nisa.tensor_tensor(dst=sm, data1=s_ps, data2=bias, op=nl.add)
                nisa.tensor_reduce(dst=m_all[s][0:P_ROWS, j : j + 1], op=nl.maximum, data=sm, axis=(1,))
            else:
                # Fully visible: leave PSUM and take the row max in one Vector pass.
                nisa.tensor_scalar_reduce(
                    dst=sm, data=s_ps, op0=nl.multiply, operand0=1.0,
                    reduce_op=nl.maximum, reduce_res=m_all[s][0:P_ROWS, j : j + 1],
                )
            negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=negm, data=m_all[s][0:P_ROWS, j : j + 1], op0=nl.multiply, operand0=-1.0)
            ps = nl.ndarray((P_ROWS, FK), dtype=v_blk.dtype, buffer=nl.sbuf)
            nisa.activation_reduce(
                dst=ps, op=nl.exp, data=sm, reduce_op=nl.add, reduce_res=l_all[s][0:P_ROWS, j : j + 1], bias=negm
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
        nisa.tensor_copy(dst=oT_all[0:D, j * W : (j + 1) * W], src=o_ps)

    for s in range(S):
        # Fold weights c_f = exp(m_f - M) / L, L = sum_f l_f exp(m_f - M).
        mx = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=m_all[s], axis=(1,))
        negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=mx, op0=nl.multiply, operand0=-1.0)
        wf = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=wf, op=nl.exp, data=m_all[s], bias=negm)
        lw = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lw, data1=l_all[s], data2=wf, op=nl.multiply)
        L = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=L, op=nl.add, data=lw, axis=(1,))
        inv = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=L)
        cf = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cf, data=wf, op0=nl.multiply, operand0=inv)
        acc = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.sbuf)
        for fo in range(nact):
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


KT_MAX = 24  # 128-key tiles per chunk fold at most (fp32 scores fit 12 KB of PSUM)


def _chunk_kv_steps(w0, nfolds, NBF, k_blk, v_blk, kvblk, D, out):
    """Load one kv head's chunk-sequence KV once, in key order (a generator).

    ``out["KT"]``: K^T ``[D, keys]``; ``out["V"]``: V token-major, key tile
    ``k`` at columns ``k * D`` of ``[128, keys / 128 * D]``. The KV blocks are
    those of chunk tile ``w0`` (every chunk tile of the head has the same).
    Gathered per fold of ``NBF`` blocks in (offset, block) order, then put in
    key order by one strided copy; V is then transposed per 128 keys.
    """
    BS = k_blk.shape[1] // D
    FK = BS * NBF
    KT = nl.ndarray((D, nfolds * FK), dtype=k_blk.dtype, buffer=nl.sbuf)
    VT = nl.ndarray((P_ROWS, nfolds * FK // P_ROWS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
    ids = nl.ndarray((NBF, nfolds), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids, src=kvblk[w0 * NBF : (w0 + 1) * NBF, 0:nfolds])
    for fo in range(nfolds):
        bidx = ids[0:NBF, fo : fo + 1].view(nl.uint32)
        for src_blk, is_k in ((k_blk, True), (v_blk, False)):
            g = nl.ndarray((D, 1, BS, NBF), dtype=src_blk.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(
                dst=g,
                src=src_blk.ap(
                    pattern=[[BS * D, NBF], [1, 1], [D, BS], [1, D]], offset=0, vector_offset=bidx, indirect_dim=0
                ),
                axes=(3, 1, 2, 0),
                dge_mode=nisa.dge_mode.swdge,
            )
            # (offset t, block b) -> key order b * BS + t.
            src_ko = g.reshape((D, FK)).ap(pattern=[[FK, D], [1, NBF], [NBF, BS]], offset=0)
            if is_k:
                nisa.tensor_copy(dst=KT[0:D, fo * FK : (fo + 1) * FK], src=src_ko)
            else:
                vT = nl.ndarray((D, FK), dtype=v_blk.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vT, src=src_ko)
                for k in range(FK // P_ROWS):
                    v_ps = nl.ndarray((P_ROWS, D), dtype=v_blk.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=v_ps, data=vT[0:D, k * P_ROWS : (k + 1) * P_ROWS])
                    kt = fo * FK // P_ROWS + k
                    nisa.tensor_copy(dst=VT[0:P_ROWS, kt * D : (kt + 1) * D], src=v_ps)
        yield
    out["KT"], out["V"] = KT, VT


def _chunk_folds(prior, C, qb):
    """Key-tile folds ``(a, b)`` of chunk query block ``qb`` (causal: up to its last position)."""
    q1 = min(prior + (qb + 1) * P_ROWS, prior + C) - 1
    kt_end = q1 // P_ROWS + 1
    nf = -(-kt_end // KT_MAX)
    folds, a = [], 0
    for f in range(nf):
        n = kt_end // nf + (1 if f < kt_end % nf else 0)
        folds.append((a, a + n))
        a += n
    return folds


def _chunk_tile_steps(w, qb, S, nh, prior, C, q_flat, qpos, kv, out_flat, zero, s_dma):
    """Causal flash attention of chunk tile ``w``: query block ``qb`` of ``S`` q
    heads of one kv head, over that head's key-ordered KV ``kv`` (a generator).

    ``prior`` is the static prior bucket: key tiles past the block's last
    position for that prior are skipped. The runtime prior (at most the
    bucket) enters only through the row positions ``qpos``: every key tile is
    masked to ``key <= position`` by ``range_select``, in the same Vector pass
    as the row max. Softmax and PV per fold of key tiles, folds combined
    (split-K).
    """
    D = q_flat.shape[1]
    W = S * P_ROWS
    folds = _chunk_folds(prior, C, qb)
    nact = len(folds)
    # Static rows: chunk token t, q head h is row t * nh + h; the S heads of
    # kv head kvh are contiguous, so one strided DMA moves all S heads.
    kvh = w // -(-C // P_ROWS)
    nrow = min(P_ROWS, C - qb * P_ROWS)
    row0 = ((qb * P_ROWS) * nh + kvh * S) * D
    q4 = nl.ndarray((P_ROWS, S * D), dtype=q_flat.dtype, buffer=nl.sbuf)
    if nrow < P_ROWS:
        nisa.memset(dst=q4, value=0.0)
    nisa.dma_copy(dst=q4[0:nrow, 0 : S * D], src=q_flat.ap(pattern=[[nh * D, nrow], [1, S * D]], offset=row0))
    # Runtime positions of the block's rows (the same for all S heads).
    qp0 = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qp0, src=qpos[w * W : w * W + P_ROWS, 0:1])
    qT = []
    for s in range(S):
        qT_ps = nl.ndarray((D, P_ROWS), dtype=q_flat.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=qT_ps, data=q4[0:P_ROWS, s * D : (s + 1) * D])
        qt = nl.ndarray((D, P_ROWS), dtype=q_flat.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qt, src=qT_ps)
        qT.append(qt)
    KT, VT = kv["KT"], kv["V"]
    m_all = [nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    l_all = [nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    oT_all = nl.ndarray((D, nact * W), dtype=nl.float32, buffer=nl.sbuf)
    for j, (a, b) in enumerate(folds):
        FKf = (b - a) * P_ROWS
        nkt = b - a
        # P^T of the fold for PV: key tile k, sub-tile s at columns k * W + s * 128.
        pTb = nl.ndarray((P_ROWS, nkt * W), dtype=q_flat.dtype, buffer=nl.sbuf)
        p = []
        for s in range(S):
            # QK and row max per 512-key piece, one PSUM bank each, so the next
            # piece's QK overlaps this piece's max; partial maxima reduced after.
            nch = -(-FKf // SC)
            mpart = nl.ndarray((P_ROWS, nch), dtype=nl.float32, buffer=nl.sbuf)
            sm = nl.ndarray((P_ROWS, FKf), dtype=nl.float32, buffer=nl.sbuf)
            for ci in range(nch):
                c = ci * SC
                n = min(SC, FKf - c)
                s_ps = nl.ndarray((P_ROWS, SC), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=s_ps[0:P_ROWS, 0:n],
                    stationary=qT[s],
                    moving=KT[0:D, a * P_ROWS + c : a * P_ROWS + c + n],
                )
                nisa.range_select(
                    dst=sm[0:P_ROWS, c : c + n], on_true_tile=s_ps[0:P_ROWS, 0:n],
                    comp_op0=nl.greater_equal, comp_op1=nl.less_equal, bound0=zero, bound1=qp0,
                    reduce_op=nl.maximum, reduce_res=mpart[0:P_ROWS, ci : ci + 1], range_start=a * P_ROWS + c,
                )
            nisa.tensor_reduce(dst=m_all[s][0:P_ROWS, j : j + 1], op=nl.maximum, data=mpart, axis=(1,))
            negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=negm, data=m_all[s][0:P_ROWS, j : j + 1], op0=nl.multiply, operand0=-1.0)
            ps = nl.ndarray((P_ROWS, FKf), dtype=q_flat.dtype, buffer=nl.sbuf)
            nisa.activation_reduce(
                dst=ps, op=nl.exp, data=sm, reduce_op=nl.add, reduce_res=l_all[s][0:P_ROWS, j : j + 1], bias=negm
            )
            # DMA transpose of P in 512-key pieces (as nkilib CTE): no PE transposes, no PSUM copies.
            for c4 in range(0, nkt if s < s_dma else 0, SC // P_ROWS):
                m4 = min(SC // P_ROWS, nkt - c4)
                nisa.dma_transpose(
                    dst=pTb.ap([[nkt * W, P_ROWS], [1, 1], [W, m4], [1, P_ROWS]], offset=c4 * W + s * P_ROWS),
                    src=ps.ap([[FKf, P_ROWS], [1, 1], [P_ROWS, m4], [1, P_ROWS]], offset=c4 * P_ROWS),
                )
            p.append(ps)
            yield
        # PV, transposed: O^T[:, all sub-tiles] += V_k^T contracted with P^T_k, per key tile.
        o_ps = nl.ndarray((D, W), dtype=nl.float32, buffer=nl.psum)
        for k in range(nkt):
            kt = a + k
            if s_dma < S:
                # Remaining sub-tiles: PE transposes into PSUM, copied into pTb.
                pT_ps = nl.ndarray((P_ROWS, W), dtype=q_flat.dtype, buffer=nl.psum)
                for s in range(s_dma, S):
                    nisa.nc_transpose(
                        dst=pT_ps[0:P_ROWS, s * P_ROWS : (s + 1) * P_ROWS], data=p[s][0:P_ROWS, k * P_ROWS : (k + 1) * P_ROWS]
                    )
                c0 = k * W + s_dma * P_ROWS
                nisa.tensor_copy(dst=pTb[0:P_ROWS, c0 : (k + 1) * W], src=pT_ps[0:P_ROWS, s_dma * P_ROWS : W])
            nisa.nc_matmul(
                dst=o_ps, stationary=VT[0:P_ROWS, kt * D : (kt + 1) * D], moving=pTb[0:P_ROWS, k * W : (k + 1) * W],
                accumulate=(k > 0),
            )
            yield
        nisa.tensor_copy(dst=oT_all[0:D, j * W : (j + 1) * W], src=o_ps)
    o4 = nl.ndarray((P_ROWS, S * D), dtype=out_flat.dtype, buffer=nl.sbuf)
    yield from _combine_folds(S, nact, W, D, m_all, l_all, oT_all, None, out_flat, o4)
    nisa.dma_copy(dst=out_flat.ap(pattern=[[nh * D, nrow], [1, S * D]], offset=row0), src=o4[0:nrow, 0 : S * D])


def _chunk_n_steps(S, prior, C, qb):
    folds = _chunk_folds(prior, C, qb)
    return sum(S + b - a for a, b in folds) + S


def _combine_folds(S, nact, W, D, m_all, l_all, oT_all, qidx, out_flat, o4=None):
    direct = qidx is None
    """O = sum_f O_f exp(m_f - M) / sum_f l_f exp(m_f - M), rows scattered (one yield per sub-tile)."""
    for s in range(S):
        mx = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=m_all[s], axis=(1,))
        negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=mx, op0=nl.multiply, operand0=-1.0)
        wf = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=wf, op=nl.exp, data=m_all[s], bias=negm)
        lw = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lw, data1=l_all[s], data2=wf, op=nl.multiply)
        L = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=L, op=nl.add, data=lw, axis=(1,))
        inv = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=L)
        cf = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cf, data=wf, op0=nl.multiply, operand0=inv)
        acc = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.sbuf)
        for f in range(nact):
            o_ps2 = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.psum)
            c0 = f * W + s * P_ROWS
            nisa.nc_transpose(dst=o_ps2, data=oT_all[0:D, c0 : c0 + P_ROWS])
            if f == 0:
                nisa.tensor_scalar(dst=acc, data=o_ps2, op0=nl.multiply, operand0=cf[0:P_ROWS, 0:1])
            else:
                term = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=term, data=o_ps2, op0=nl.multiply, operand0=cf[0:P_ROWS, f : f + 1])
                nisa.tensor_tensor(dst=acc, data1=acc, data2=term, op=nl.add)
        if direct:
            # Rows stored by the caller in one strided DMA.
            nisa.tensor_copy(dst=o4[0:P_ROWS, s * D : (s + 1) * D], src=acc)
        else:
            o = nl.ndarray((P_ROWS, D), dtype=out_flat.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o, src=acc)
            nisa.dma_copy(
                dst=out_flat.ap(pattern=[[D, P_ROWS], [1, D]], offset=0, vector_offset=qidx[s], indirect_dim=0),
                src=o,
            )
        yield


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
    chunk_folds: int,
    chunk_nbf: int,
    chunk_prior: int,
    chunk_len: int,
    n_dec_tiles: int,
    dec_groups: int,
    dec_folds: int,
    dec_nbf: int,
):
    """Paged attention of all query rows of a mixed step (one ragged loop over tiles, split-K folds, interleaved streams, shared fold bias, key-ordered causal chunk tiles, static chunk row DMAs, DMA-transposed chunk P).

    Args:
        q_flat: ``[R, D]`` query rows (scaled, RoPE applied), row ``t * Nh + h``;
            the last row is a spare row for padding slots.
        k_cache, v_cache: ``[num_blocks, Nkv, block_size, D]`` paged caches.
        chunk_qrows, chunk_qpos: ``[n_chunk_tiles * chunk_heads * 128, 1]`` q
            row index (int32) and position (fp32) of each chunk tile row; a
            chunk tile is 128 tokens of the ``chunk_heads`` q heads of one kv head.
        chunk_kvrows: ``[n_chunk_tiles * chunk_nbf, chunk_folds]`` int32
            ``block * Nkv + kv_head`` of each tile's KV blocks: row
            ``tile * nbf + b``, column ``fold`` is block ``fold * nbf + b``.
        chunk_prior, chunk_len: tokens before the chunk and in it (chunk tile
            ``kv_head * n_qblocks + qblock``); they set which chunk folds a tile
            skips (past its last position) or leaves unmasked (before its first).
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
    zero = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    keypos = nl.ndarray((P_ROWS, bs * dec_nbf), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=keypos, pattern=[[1, bs], [bs, dec_nbf]], offset=0, channel_multiplier=0)
    # This core's work in two streams, decode and chunk, advanced in proportion
    # so decode KV DMA runs under chunk compute. Chunk tiles go to the core of
    # their kv head, which loads that head's chunk KV once. With fewer kv heads
    # than cores (TP8: one kv head per rank) every core loads the head's chunk
    # KV and the q blocks are split so the cores' work (chunk plus decode) is equal.
    nkvh = n_chunk_tiles // nqb if nqb else 0
    split_q = nkvh % num_shard != 0

    # Split q blocks: the longest first, each to the core with the least work,
    # a core's decode tiles counted as starting work (a decode key costs about
    # DEC_KEY_COST chunk key rows, measured on trn2). Static, so every core
    # computes the same plan.
    owner = {}
    if split_q:
        load = [DEC_KEY_COST * P_ROWS * dec_folds * dec_nbf * bs * len(range(c, n_dec_tiles, num_shard))
                for c in range(num_shard)]
        cost = {qb: min(P_ROWS, chunk_len - qb * P_ROWS) * (chunk_prior + min((qb + 1) * P_ROWS, chunk_len))
                for qb in range(nqb)}
        for qb in sorted(range(nqb), key=lambda qb: (-cost[qb], qb)):
            c = min(range(num_shard), key=lambda c: (load[c], c))
            owner[qb] = c
            load[c] += cost[qb] * chunk_heads

    def my_qbs(kvh):
        if not split_q:
            return list(range(nqb)) if kvh % num_shard == shard_id else []
        return [qb for qb in range(nqb) if owner[qb] == shard_id]

    # Chunk P^T by DMA transpose (SWDGE, the queue of the decode KV gathers)
    # when this core's chunk P bytes exceed its decode KV bytes; by PE otherwise.
    p_bytes = chunk_heads * sum(
        min(P_ROWS, chunk_len - qb * P_ROWS) * (chunk_prior + min((qb + 1) * P_ROWS, chunk_len))
        for kvh in range(nkvh) for qb in my_qbs(kvh)
    ) * 2
    dec_bytes = -(-n_dec_tiles // num_shard) * dec_groups * dec_folds * dec_nbf * bs * D * 2 * 2
    s_dma = chunk_heads if p_bytes > dec_bytes else 0
    streams = [[], []]
    for kvh in range(nkvh):
        qbs = my_qbs(kvh)
        if not qbs:
            continue
        kv = {}
        streams[0].append((_chunk_kv_steps(kvh * nqb, chunk_folds, chunk_nbf, k_blk, v_blk, chunk_kvrows, D, kv), chunk_folds))
        for qb in qbs:
            w = kvh * nqb + qb
            gen = _chunk_tile_steps(w, qb, chunk_heads, chunk_heads * k_cache.shape[1], chunk_prior, chunk_len, q_flat, chunk_qpos, kv, out_flat, zero, s_dma)
            streams[0].append((gen, _chunk_n_steps(chunk_heads, chunk_prior, chunk_len, qb)))
    for w in range(n_dec_tiles):
        if w % num_shard == shard_id:
            gen = _tile_steps(
                w, 1, dec_groups, dec_folds, dec_nbf, q_flat, k_blk, v_blk, dec_qrows, dec_qpos, dec_kvrows,
                out_flat, keypos, [False] * dec_folds,
            )
            streams[1].append((gen, _n_steps(1, dec_groups, dec_folds, bs)))
    total = [max(1, sum(n for _, n in st)) for st in streams]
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


def build_tables(
    C, prior, chunk_block_table, dec_positions, dec_block_tables, nh, nkv, block_size, dec_groups=32, prior_bucket=None
):
    """Host-side work tables (numpy) for ``ragged_attention_kernel``.

    Rows: chunk tokens ``0..C-1`` then decode tokens ``C..C+B-1``; q row of
    token ``t`` head ``h`` is ``t * nh + h``; row ``(C + B) * nh`` is spare.
    Chunk tiles: 128 chunk tokens of the ``nh / nkv`` q heads of one kv head. Decode tiles: ``dec_groups``
    decode items (one decode token, the ``nh / nkv`` q heads of one kv head)
    of ``128 / dec_groups`` rows each. ``prior_bucket`` (at least ``prior``,
    default ``prior``) is the static prior the chunk plan is built for; the
    runtime ``prior`` enters only the positions.
    """
    if prior_bucket is None:
        prior_bucket = prior
    assert prior_bucket >= prior
    g = nh // nkv
    B = len(dec_positions)
    spare = (C + B) * nh
    big = float(1 << 24)  # spare rows attend everything; their output is discarded

    def fold_shape(nblocks, max_nbf=MAX_NBF):
        # Fewest folds of at most max_nbf blocks; fold size a multiple of 16.
        nf = max(1, -(-nblocks // max_nbf))
        return nf, -(-(-(-nblocks // nf)) // 16) * 16

    def kv_rows(bt_row, n, kvh, nfolds, nbf):
        # block * Nkv + kv_head of each KV block; blocks past the context
        # repeat the first block (in bounds, masked by position).
        nb = nfolds * nbf
        used = -(-n // block_size)
        i = np.arange(nb)
        b = np.where(i < used, bt_row[np.minimum(i, max(used - 1, 0))], bt_row[0])
        return (b.astype(np.int64) * nkv + kvh).astype(np.int32)

    chunk_folds, chunk_nbf = fold_shape(-(-(prior_bucket + C) // block_size))
    cq, cp, ckv = [], [], []
    for kvh in range(nkv):
        for blk in range(-(-C // P_ROWS)):
            t = np.arange(blk * P_ROWS, (blk + 1) * P_ROWS)
            for h in range(kvh * g, (kvh + 1) * g):
                cq.append(np.where(t < C, t * nh + h, spare))
                cp.append(np.where(t < C, prior + t, big))
            ckv.append(kv_rows(chunk_block_table, prior + C, kvh, chunk_folds, chunk_nbf))
    r = P_ROWS // dec_groups
    assert r >= g and r % g == 0, "a decode group holds the q heads of one kv head"
    dec_folds, dec_nbf = fold_shape(-(-(int(max(dec_positions)) + 1) // block_size), dec_max_nbf(block_size)) if B else (1, 16)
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
    if not dq:
        # No decode rows: zero decode tiles; one-row placeholder tables (never read).
        dq, dp = [np.full(1, spare)], [np.full(1, big)]
        dkv = [kv_rows(chunk_block_table, 1, 0, dec_folds, dec_nbf)] * dec_groups

    def tile_ids(xs, G, nfolds, nbf):
        # Per tile [nbf, G * nfolds]: row b, column g * nfolds + fo.
        a = np.stack(xs).reshape(-1, G * nfolds, nbf)
        return np.ascontiguousarray(a.transpose(0, 2, 1).reshape(-1, G * nfolds)).astype(np.int32)

    return dict(
        chunk_qrows=col(cq, np.int32), chunk_qpos=col(cp, np.float32), chunk_kvrows=tile_ids(ckv, 1, chunk_folds, chunk_nbf),
        dec_qrows=col(dq, np.int32), dec_qpos=col(dp, np.float32), dec_kvrows=tile_ids(dkv, dec_groups, dec_folds, dec_nbf),
        n_chunk_tiles=len(ckv), chunk_heads=g, chunk_folds=chunk_folds, chunk_nbf=chunk_nbf, chunk_prior=prior_bucket, chunk_len=C,
        n_dec_tiles=n_dec_tiles, dec_groups=dec_groups, dec_folds=dec_folds, dec_nbf=dec_nbf,
    )


def _fold_shape(nblocks, max_nbf=MAX_NBF):
    """Fewest folds of at most ``max_nbf`` blocks; fold size a multiple of 16 (at least 16)."""
    nblocks = max(1, nblocks)
    nf = max(1, -(-nblocks // max_nbf))
    return nf, -(-(-(-nblocks // nf)) // 16) * 16


def build_tables_torch(C, prior_bucket, cached_seq_len, chunk_block_table, dec_positions, dec_block_tables, nh, nkv,
                       block_size, num_blocks, dec_groups=32):
    """Work tables of ``ragged_attention_kernel`` built from step tensors (traceable).

    Same layout as ``build_tables``. Static: ``C``, ``prior_bucket``, the head
    counts, the table widths and ``B``. Runtime: the prior ``cached_seq_len``
    (at most ``prior_bucket``), the block tables and the decode positions.
    Decode folds cover the decode table width; keys past a row's position are
    masked by position, and block ids are clamped into the cache.

    Returns:
        ``(tensors, ints)``: the six table tensors in kernel order and the
        kernel's static int arguments.
    """
    import torch

    dev = dec_positions.device if dec_positions is not None else chunk_block_table.device
    g = nh // nkv
    B = 0 if dec_positions is None else int(dec_positions.shape[0])
    spare = (C + B) * nh
    big = float(1 << 24)
    i32, f32 = torch.int32, torch.float32

    def ids(bt_row, nb, kvh):
        # bt_row [W] -> [nb] ids block * Nkv + kv_head, index clamped to the width.
        idx = torch.arange(nb, device=dev).clamp(max=bt_row.shape[-1] - 1)
        return bt_row[..., idx].to(torch.int64).clamp(0, num_blocks - 1) * nkv + kvh

    # Chunk tiles (kv head, q block): positions of the 128 rows, for each of the g heads.
    nqb = -(-C // P_ROWS) if C else 0
    chunk_folds, chunk_nbf = _fold_shape(-(-(prior_bucket + C) // block_size))
    if C:
        t = torch.arange(nqb * P_ROWS, device=dev)
        p = cached_seq_len.reshape(-1)[0].to(f32)
        pos_t = torch.where(t < C, p + t.to(f32), torch.full_like(t, big, dtype=f32))
        chunk_qpos = pos_t.view(1, nqb, 1, P_ROWS).expand(nkv, nqb, g, P_ROWS).reshape(-1, 1).contiguous()
        bt = chunk_block_table.reshape(-1)
        per_kvh = torch.stack([ids(bt, chunk_folds * chunk_nbf, h) for h in range(nkv)])  # [nkv, nb]
        # Tile rows [nbf, nfolds]: row b, column fo is block fo * nbf + b.
        per_kvh = per_kvh.view(nkv, chunk_folds, chunk_nbf).transpose(1, 2)
        chunk_kvrows = per_kvh.unsqueeze(1).expand(nkv, nqb, chunk_nbf, chunk_folds).reshape(-1, chunk_folds).to(i32)
        n_chunk_tiles = nkv * nqb
    else:
        chunk_qpos = torch.full((1, 1), big, dtype=f32, device=dev)
        chunk_kvrows = torch.zeros((chunk_nbf, chunk_folds), dtype=i32, device=dev)
        n_chunk_tiles = 0
    chunk_qrows = torch.zeros((1, 1), dtype=i32, device=dev)  # chunk rows are static in the kernel

    # Decode tiles: dec_groups items (decode row b, kv head) of r = 128 / dec_groups rows.
    r = P_ROWS // dec_groups
    assert r >= g and r % g == 0, "a decode group holds the q heads of one kv head"
    n_items = B * nkv
    n_dec_tiles = -(-n_items // dec_groups)
    if B:
        dec_folds, dec_nbf = _fold_shape(int(dec_block_tables.shape[-1]), dec_max_nbf(block_size))
        n_slots = n_dec_tiles * dec_groups
        rows = np.full((n_slots, r), spare, np.int64)
        for i in range(n_items):
            b, kvh = divmod(i, nkv)
            rows[i, :g] = (C + b) * nh + kvh * g + np.arange(g)
        dec_qrows = torch.tensor(rows.reshape(-1, 1), dtype=i32, device=dev)
        live = torch.tensor(np.arange(n_slots) < n_items, device=dev)
        item_b = torch.tensor(np.minimum(np.arange(n_slots), n_items - 1) // nkv, device=dev)
        item_h = torch.tensor(np.minimum(np.arange(n_slots), n_items - 1) % nkv, device=dev)
        rowmask = torch.tensor(np.arange(r) < g, device=dev)
        pos_item = dec_positions.reshape(-1).to(f32)[item_b]
        dp = torch.where(live.view(-1, 1) & rowmask.view(1, -1), pos_item.view(-1, 1), torch.full((1, 1), big, device=dev))
        dec_qpos = dp.reshape(-1, 1).to(f32).contiguous()
        nb = dec_folds * dec_nbf
        idx = torch.arange(nb, device=dev).clamp(max=dec_block_tables.shape[-1] - 1)
        blk = dec_block_tables[item_b][:, idx].to(torch.int64).clamp(0, num_blocks - 1)  # [n_slots, nb]
        kvr = blk * nkv + item_h.view(-1, 1)  # pad items repeat the last item (rows spare, masked)
        # Tile [nbf, G * nfolds]: row j, column g * nfolds + fo is block fo * nbf + j of group g.
        kvr = kvr.view(n_dec_tiles, dec_groups, dec_folds, dec_nbf).permute(0, 3, 1, 2)
        dec_kvrows = kvr.reshape(-1, dec_groups * dec_folds).to(i32).contiguous()
    else:
        dec_folds, dec_nbf = 1, 16
        dec_qrows = torch.full((1, 1), spare, dtype=i32, device=dev)
        dec_qpos = torch.full((1, 1), big, dtype=f32, device=dev)
        dec_kvrows = torch.zeros((dec_nbf, dec_groups * dec_folds), dtype=i32, device=dev)
    ints = dict(
        n_chunk_tiles=n_chunk_tiles, chunk_heads=g, chunk_folds=chunk_folds, chunk_nbf=chunk_nbf,
        chunk_prior=prior_bucket, chunk_len=C, n_dec_tiles=n_dec_tiles, dec_groups=dec_groups,
        dec_folds=dec_folds, dec_nbf=dec_nbf,
    )
    return (chunk_qrows, chunk_qpos, chunk_kvrows, dec_qrows, dec_qpos, dec_kvrows), ints


def ragged_attention_reference(q, k_cache, v_cache, C, cached_seq_len, chunk_block_table, dec_positions,
                               dec_block_tables, nh, nkv, scale):
    """Torch reference of ``ragged_attention`` (CPU path): ``[T, nh * D]`` from ``q [T, nh * D]``."""
    import torch

    T = q.shape[0]
    D = k_cache.shape[-1]
    bs = k_cache.shape[2]
    g = nh // nkv
    qh = q.view(T, nh, D).float() * scale
    out = torch.zeros(T, nh, D, dtype=torch.float32, device=q.device)

    def attend(qrows, bt, n_keys, row_pos):
        # qrows [n, nh, D]; keys 0..n_keys-1 of table bt; row i sees keys <= row_pos[i].
        t = torch.arange(n_keys, device=q.device)
        blk = bt.reshape(-1)[t // bs].long()
        k = k_cache[blk, :, t % bs].float()  # [n_keys, nkv, D]
        v = v_cache[blk, :, t % bs].float()
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)
        s = torch.einsum("nhd,khd->hnk", qrows, k)
        s = s.masked_fill(t.view(1, 1, -1) > row_pos.view(1, -1, 1), float("-inf"))
        return torch.einsum("hnk,khd->nhd", s.softmax(-1), v)

    if C:
        p = int(cached_seq_len.reshape(-1)[0])
        pos = p + torch.arange(C, device=q.device)
        out[:C] = attend(qh[:C], chunk_block_table, p + C, pos)
    for b in range(T - C):
        pb = int(dec_positions.reshape(-1)[b])
        out[C + b : C + b + 1] = attend(qh[C + b : C + b + 1], dec_block_tables[b], pb + 1, torch.tensor([pb], device=q.device))
    return out.reshape(T, nh * D).to(q.dtype)


def ragged_attention(q, k_cache, v_cache, C, prior_bucket, cached_seq_len, chunk_block_table, dec_positions,
                     dec_block_tables, nh, nkv, scale):
    """Attention of every row of a mixed step in one ragged kernel.

    Args:
        q: ``[C + B, nh * D]`` queries (RoPE applied, not scaled): the chunk
            rows, then one row per decode sequence.
        k_cache, v_cache: ``[num_blocks, nkv, block_size, D]`` paged caches,
            already holding every row's K/V.
        C: Chunk rows (static; 0 for none). ``prior_bucket``: static upper
            bound of the chunk's prior. ``cached_seq_len``: runtime prior.
        chunk_block_table: ``[1, W]`` block table of the chunk's sequence.
        dec_positions: ``[B]`` decode positions; ``dec_block_tables``: ``[B, W_dec]``.
        nh, nkv: q and kv heads per rank. ``scale``: softmax scale.

    Returns:
        ``[C + B, nh * D]`` attention output.
    """
    import torch

    if not can_run_kernel(q):
        return ragged_attention_reference(
            q, k_cache, v_cache, C, cached_seq_len, chunk_block_table, dec_positions, dec_block_tables, nh, nkv, scale
        )
    T = q.shape[0]
    D = k_cache.shape[-1]
    tables, ints = build_tables_torch(
        C, prior_bucket, cached_seq_len, chunk_block_table, dec_positions if T > C else None, dec_block_tables,
        nh, nkv, k_cache.shape[2], k_cache.shape[0],
    )
    q_flat = torch.cat([(q * scale).to(q.dtype).reshape(T * nh, D), q.new_zeros(1, D)])
    out = _ragged_wrapped[get_logical_nc_config()](q_flat, k_cache, v_cache, *tables, **ints)
    return out[: T * nh].reshape(T, nh * D)


# Created once at import: a module global set inside the traced forward would
# become a torch.compile guard and force a recompile on the next step.
_ragged_wrapped = wrap_nki(ragged_attention_kernel)
