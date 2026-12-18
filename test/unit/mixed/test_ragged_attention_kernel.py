# SPDX-License-Identifier: Apache-2.0
"""The ragged mixed-step attention kernel under the NKI simulator (LNC2) at
Llama-3.1-8B TP4 per-rank head shapes, against a dense fp32 reference: one
prefill chunk over its paged prior plus B decode rows over their own pages.

Shapes follow the nkilib test method: pairwise coverage over the shape axes
(every pair of axis values appears in some case) with invalid combinations
filtered out, plus the model-config vectors this kernel serves."""

import itertools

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
    wc, wd = -(-(prior + C) // BS), -(-ctx // BS)
    nb = 1 + wc + B * wd
    kc = rng.standard_normal((nb, NKV, BS, D)).astype(bf)
    vc = rng.standard_normal((nb, NKV, BS, D)).astype(bf)
    perm = rng.permutation(nb - 1) + 1
    cbt = perm[:wc].astype(np.int32)
    dbt = perm[wc:].reshape(B, wd).astype(np.int32)
    pos = rng.integers(0, ctx, B)
    if B:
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


# Shape axes. C: chunk tokens (1, partial tile, one tile, several, a serving
# chunk); prior: tokens before the chunk (none, mid-block, block-aligned, long);
# B: decode rows (none, one, partial and full 32-group tiles, one over);
# ctx: longest decode context (one token, under/over a block, long).
AXES = dict(
    C=[1, 100, 128, 300, 1024],
    prior=[0, 5, 32, 1000, 2048],
    B=[0, 1, 7, 32, 33],
    ctx=[1, 31, 33, 700, 2048],
)


def _valid(C, prior, B, ctx):
    return C > 0 or B > 0


def _pairs(axes, valid):
    """Greedy pairwise covering set: each step takes the valid case that covers
    the most not-yet-covered (axis value, axis value) pairs."""
    names = list(axes)
    combos = [c for c in itertools.product(*axes.values()) if valid(*c)]
    pairs_of = lambda c: {(i, c[i], j, c[j]) for i, j in itertools.combinations(range(len(names)), 2)}
    todo = set().union(*(pairs_of(c) for c in combos))
    cases = []
    while todo:
        best = max(combos, key=lambda c: len(pairs_of(c) & todo))
        cases.append(best)
        todo -= pairs_of(best)
    return cases


# Model-config vectors (Hermes-3-Llama-3.1-8B, TP4, block 32): serving mixed steps.
MODEL_CONFIG = [(128, 0, 4, 256), (256, 64, 8, 512), (256, 1056, 32, 2048)]


# Runtime prior below the static prior bucket (C, prior, B, ctx, bucket): the
# graph is built for the bucket, the positions carry the real prior.
BUCKETED = [(100, 0, 1, 33, 512), (300, 5, 7, 700, 1024), (128, 32, 0, 1, 1056), (1024, 1000, 32, 2048, 2048)]


@pytest.mark.parametrize(
    "C,prior,B,ctx,bucket", [c + (None,) for c in MODEL_CONFIG + _pairs(AXES, _valid)] + BUCKETED
)
def test_ragged_attention_simulated(C, prior, B, ctx, bucket, monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    kc, vc, cbt, dbt, pos, q = _case(C, prior, B, ctx, seed=C + prior + B)
    tab = build_tables(C, prior, cbt, pos, dbt, NH, NKV, BS, prior_bucket=bucket)
    q_flat = np.concatenate([q.reshape(-1, D), np.zeros((1, D), q.dtype)])
    ints = {k: tab[k] for k in ("n_chunk_tiles", "chunk_heads", "chunk_folds", "chunk_nbf", "chunk_prior", "chunk_len", "n_dec_tiles", "dec_groups", "dec_folds", "dec_nbf")}
    out = nki.simulate(ragged_attention_kernel)(
        q_flat, kc, vc, tab["chunk_qrows"], tab["chunk_qpos"], tab["chunk_kvrows"],
        tab["dec_qrows"], tab["dec_qpos"], tab["dec_kvrows"], **ints,
    )
    out = np.asarray(out).astype(np.float32)[:-1].reshape(C + B, NH, D)
    ref = _reference(C, prior, kc, vc, cbt, dbt, pos, q)
    assert np.isfinite(out).all()
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    if C:
        assert rel(out[:C], ref[:C]) < 1e-2, rel(out[:C], ref[:C])
    for b in range(B):
        assert rel(out[C + b], ref[C + b]) < 1e-2, (b, rel(out[C + b], ref[C + b]))


# Device-side tables (torch, traceable) driving the kernel, against the numpy
# reference and the torch CPU reference (C, prior, B, ctx, bucket).
TORCH_CASES = [(128, 0, 4, 256, 0), (300, 5, 7, 700, 1024), (1, 1000, 33, 2048, 1024), (256, 1056, 32, 2048, 1056), (0, 0, 3, 31, 0)]


@pytest.mark.parametrize("C,prior,B,ctx,bucket", TORCH_CASES)
def test_ragged_attention_torch_tables(C, prior, B, ctx, bucket, monkeypatch):
    import torch

    from vllm_neuron.functional.attention.ragged_attention import build_tables_torch, ragged_attention_reference

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    kc, vc, cbt, dbt, pos, q = _case(C, prior, B, ctx, seed=7 + C + B)
    if not C:
        cbt = np.zeros(1, np.int32)
    tabs, ints = build_tables_torch(
        C, bucket, torch.tensor([[prior]], dtype=torch.int32), torch.tensor(cbt).view(1, -1),
        torch.tensor(pos) if B else None, torch.tensor(dbt), NH, NKV, BS, kc.shape[0],
    )
    q_flat = np.concatenate([q.reshape(-1, D), np.zeros((1, D), q.dtype)])
    out = nki.simulate(ragged_attention_kernel)(q_flat, kc, vc, *[x.numpy() for x in tabs], **ints)
    out = np.asarray(out).astype(np.float32)[:-1].reshape(C + B, NH, D)
    ref = _reference(C, prior, kc, vc, cbt, dbt, pos, q)
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    assert np.isfinite(out).all()
    assert rel(out, ref) < 1e-2, rel(out, ref)
    tq = torch.tensor(q.astype(np.float32)).reshape(C + B, NH * D)
    tref = ragged_attention_reference(
        tq, torch.tensor(kc.astype(np.float32)), torch.tensor(vc.astype(np.float32)), C,
        torch.tensor([[prior]]), torch.tensor(cbt).view(1, -1), torch.tensor(pos), torch.tensor(dbt), NH, NKV, 1.0,
    ).reshape(C + B, NH, D).numpy()
    assert rel(tref, ref) < 1e-3, rel(tref, ref)


# TP8 per-rank heads (4 q heads, 1 kv head): fewer kv heads than LNC2 cores, so
# both cores split the chunk's q blocks (C, prior, B, ctx).
TP8_CASES = [(1024, 0, 7, 700), (300, 5, 33, 2048), (128, 1000, 1, 33), (100, 0, 0, 1), (1, 0, 32, 2048), (1024, 1000, 32, 2048)]


@pytest.mark.parametrize("C,prior,B,ctx", TP8_CASES)
def test_ragged_attention_simulated_tp8(C, prior, B, ctx, monkeypatch):
    import sys

    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "NH", 4)
    monkeypatch.setattr(mod, "NKV", 1)
    monkeypatch.setattr(mod, "G", 4)
    test_ragged_attention_simulated(C, prior, B, ctx, None, monkeypatch)
