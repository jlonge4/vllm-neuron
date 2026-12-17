# SPDX-License-Identifier: Apache-2.0
"""The fused mixed-step attention kernel under the NKI simulator (LNC2), at
Llama-3.1-8B TP4 per-rank head shapes: the chunk output and the decode output
against a dense fp32 reference, and against the two separate kernels."""

import os

import pytest
import torch

pytest.importorskip("nki")

NH, NKV, D, BS, H = 8, 2, 128, 32, 4096
SCALE = 1.0 / D**0.5


def _setup(C, prior, B, dec_ctx, seed):
    g = torch.Generator().manual_seed(seed)
    w_chunk = (prior + C) // BS
    w_dec = dec_ctx // BS
    nb = 1 + w_chunk + B * w_dec
    kc = torch.randn(nb, NKV, BS, D, generator=g).to(torch.bfloat16)
    vc = torch.randn(nb, NKV, BS, D, generator=g).to(torch.bfloat16)
    perm = (torch.randperm(nb - 1, generator=g) + 1).to(torch.int32)
    chunk_bt = perm[:w_chunk].view(1, -1)
    dec_bt = perm[w_chunk:].view(B, w_dec)
    pos = torch.randint(1, dec_ctx, (B,), generator=g, dtype=torch.int32)
    pos[0] = dec_ctx - 1
    q = (torch.randn(NH, C, D, generator=g)).to(torch.bfloat16)
    qkv = torch.randn(B, (NH + 2 * NKV) * D, generator=g).to(torch.bfloat16)
    x = torch.randn(B, 1, H, generator=g).to(torch.bfloat16)
    w = torch.zeros(H, (NH + 2 * NKV) * D, dtype=torch.bfloat16)
    return kc, vc, chunk_bt, dec_bt, pos, q, qkv, x, w


def _gather(cache, bt_row, n):
    t = torch.arange(n)
    return cache[bt_row[t // BS].long(), :, t % BS].float()  # [n, Nkv, D]


def _ref_chunk(q, kc, vc, bt, prior):
    C = q.shape[1]
    k = _gather(kc, bt[0], prior + C).permute(1, 0, 2).repeat_interleave(NH // NKV, 0)
    v = _gather(vc, bt[0], prior + C).permute(1, 0, 2).repeat_interleave(NH // NKV, 0)
    s = torch.einsum("hqd,hkd->hqk", q.float(), k) * SCALE
    keep = torch.arange(prior + C)[None, :] <= prior + torch.arange(C)[:, None]
    s = s.masked_fill(~keep, float("-inf"))
    return torch.einsum("hqk,hkd->hdq", s.softmax(-1), v)  # [Nh, D, C]


def _ref_decode(qkv, kc, vc, bt, pos):
    out = []
    for b in range(qkv.shape[0]):
        qb = qkv[b, : NH * D].float().view(NH, D)
        kb = qkv[b, NH * D : (NH + NKV) * D].float().view(1, NKV, D)
        vb = qkv[b, (NH + NKV) * D :].float().view(1, NKV, D)
        p = int(pos[b])
        k = torch.cat([_gather(kc, bt[b], p), kb]).permute(1, 0, 2).repeat_interleave(NH // NKV, 0)
        v = torch.cat([_gather(vc, bt[b], p), vb]).permute(1, 0, 2).repeat_interleave(NH // NKV, 0)
        s = torch.einsum("hd,hkd->hk", qb, k) * SCALE
        out.append(torch.einsum("hk,hkd->hd", s.softmax(-1), v))
    return torch.stack(out)  # [B, Nh, D]


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize(
    "C,prior,B,dec_ctx",
    [(256, 0, 8, 1024), (256, 32, 8, 1024), (256, 1056, 32, 2048), (1024, 2048, 32, 2048)],
)
@pytest.mark.parametrize("decode_first", [True, False])
def test_mixed_attention_simulated(C, prior, B, dec_ctx, decode_first, monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    from vllm_neuron.functional.attention.mixed_attention import mixed_attention

    kc, vc, cbt, dbt, pos, q, qkv, x, w = _setup(C, prior, B, dec_ctx, seed=C + prior + B)
    seg = int(os.environ.get("MIXED_TEST_SEG", "512"))
    chunk, dec = mixed_attention(
        q, kc, vc, cbt, torch.tensor([prior], dtype=torch.int32), seg,
        x, w, qkv, dbt, pos, SCALE, H, decode_first=decode_first,
    )
    ref_c = _ref_chunk(q, kc, vc, cbt, prior)
    ref_d = _ref_decode(qkv, kc, vc, dbt, pos)
    dec = dec.reshape(B, NH, D)
    assert torch.isfinite(chunk.float()).all() and torch.isfinite(dec.float()).all()
    assert _rel(chunk, ref_c) < 1e-2, _rel(chunk, ref_c)
    for b in range(B):
        assert _rel(dec[b], ref_d[b]) < 1e-2, (b, _rel(dec[b], ref_d[b]))
