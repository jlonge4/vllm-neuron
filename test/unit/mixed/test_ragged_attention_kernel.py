# SPDX-License-Identifier: Apache-2.0
"""The ragged mixed-step attention kernel under the NKI simulator (LNC2) at
Llama-3.1-8B TP4 per-rank head shapes, against a dense fp32 reference: one
prefill chunk over its paged prior plus B decode rows over their own pages."""

import numpy as np
import pytest

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

from vllm_neuron.functional.attention.ragged_attention import (  # noqa: E402
    build_tables,
    ragged_attention_kernel,
)

NH, NKV, D, BS = 8, 2, 128, 32
G = NH // NKV


def _case(C, prior, B, ctx, seed):
    rng = np.random.default_rng(seed)
    bf = ml_dtypes.bfloat16
    wc, wd = (prior + C) // BS, ctx // BS
    nb = 1 + wc + B * wd
    kc = rng.standard_normal((nb, NKV, BS, D)).astype(bf)
    vc = rng.standard_normal((nb, NKV, BS, D)).astype(bf)
    perm = rng.permutation(nb - 1) + 1
    cbt = perm[:wc].astype(np.int32)
    dbt = perm[wc:].reshape(B, wd).astype(np.int32)
    pos = rng.integers(0, ctx, B)
    pos[0] = ctx - 1
    q = (rng.standard_normal((C + B, NH, D)) / D**0.5).astype(bf)
    return kc, vc, cbt, dbt, pos, q


def _attend(qrow, kc, vc, bt, n, kvh):
    t = np.arange(n)
    k = kc[bt[t // BS], kvh, t % BS].astype(np.float32)
    v = vc[bt[t // BS], kvh, t % BS].astype(np.float32)
    s = k @ qrow.astype(np.float32)
    e = np.exp(s - s.max())
    return (e / e.sum()) @ v


def _reference(C, prior, kc, vc, cbt, dbt, pos, q):
    out = np.zeros((q.shape[0], NH, D), np.float32)
    for t in range(C):
        for h in range(NH):
            out[t, h] = _attend(q[t, h], kc, vc, cbt, prior + t + 1, h // G)
    for b in range(len(pos)):
        for h in range(NH):
            out[C + b, h] = _attend(q[C + b, h], kc, vc, dbt[b], pos[b] + 1, h // G)
    return out


@pytest.mark.parametrize("C,prior,B,ctx", [(128, 0, 4, 256), (256, 64, 8, 512), (256, 1056, 32, 2048)])
def test_ragged_attention_simulated(C, prior, B, ctx, monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    kc, vc, cbt, dbt, pos, q = _case(C, prior, B, ctx, seed=C + prior + B)
    tab = build_tables(C, prior, cbt, pos, dbt, NH, NKV, BS)
    q_flat = np.concatenate([q.reshape(-1, D), np.zeros((1, D), q.dtype)])
    out = nki.simulate(ragged_attention_kernel)(
        q_flat, kc, vc, tab["chunk_qrows"], tab["chunk_qpos"], tab["chunk_kvrows"],
        tab["dec_qrows"], tab["dec_qpos"], tab["dec_kvrows"],
        n_chunk_items=tab["n_chunk_items"], chunk_folds=tab["chunk_folds"], chunk_nbf=tab["chunk_nbf"],
        n_dec_items=tab["n_dec_items"], dec_rows=tab["dec_rows"], dec_folds=tab["dec_folds"], dec_nbf=tab["dec_nbf"],
    )
    out = np.asarray(out).astype(np.float32)[:-1].reshape(C + B, NH, D)
    ref = _reference(C, prior, kc, vc, cbt, dbt, pos, q)
    assert np.isfinite(out).all()
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    assert rel(out[:C], ref[:C]) < 1e-2, rel(out[:C], ref[:C])
    for b in range(B):
        assert rel(out[C + b], ref[C + b]) < 1e-2, (b, rel(out[C + b], ref[C + b]))
