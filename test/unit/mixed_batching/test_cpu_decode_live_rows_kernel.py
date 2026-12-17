# SPDX-License-Identifier: Apache-2.0
"""The per-row live KV decode kernel (row_context_lens) in the NKI simulator.

One attention_decode call at the per-rank shapes of Llama-3.1-8B at TP4 (8 Q
heads, 2 KV heads, head_dim 128, hidden 4096, block 32) in a 9216-token
context, against the torch fallback. The rows include a full window (9215
prior tokens: the active token takes the last slot of the context) and the
lengths at which a flash-tile trip count rounds (multiples of the 1024 and
2048-token tile spans, plus one). The kernel writes the active K/V into the
last slot of the last tile it reads, at or after the row's own position, so
no live prior token is overwritten: these rows would show it.

Both LNC2 layouts run: 4 rows (context-sharded) and 16 rows (batch-sharded).

Run with (Linux x86_64, Neuron packages installed, no device needed):
    VLLM_NEURON_CPU_MODE=1 NEURON_LOGICAL_NC_CONFIG=2 pytest \
        test/unit/mixed_batching/test_cpu_decode_live_rows_kernel.py -v
"""

import importlib.util
import os

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("libtorch_neuronx_lite") is None
        or importlib.util.find_spec("nkilib") is None,
        reason="needs the Neuron packages (libtorch-neuronx-lite, nkilib)",
    ),
]

CTX, BLOCK, HIDDEN, NQ, NKV, D = 9216, 32, 4096, 8, 2, 128
# Prior tokens per row (cycled over the batch). 9215 is a full window.
PRIORS = [9215, 40, 2048, 4096, 1024, 2047, 9000, 6144]


def _inputs(B, seed=0):
    g = torch.Generator().manual_seed(seed)
    nblk = CTX // BLOCK
    K = (0.5 * torch.randn(B * nblk + 1, NKV, BLOCK, D, generator=g)).to(torch.bfloat16)
    V = (0.5 * torch.randn(B * nblk + 1, NKV, BLOCK, D, generator=g)).to(torch.bfloat16)
    perm = torch.randperm(B * nblk, generator=g).to(torch.int32) + 1
    table = perm.view(B, nblk).contiguous()
    pos = torch.tensor([PRIORS[b % len(PRIORS)] for b in range(B)], dtype=torch.int32)
    slots = torch.stack(
        [table[b, pos[b] // BLOCK].long() * BLOCK + pos[b] % BLOCK for b in range(B)]
    )
    X = (0.5 * torch.randn(B, 1, HIDDEN, generator=g)).to(torch.bfloat16)
    Wqkv = (0.02 * torch.randn(HIDDEN, D * (NQ + 2 * NKV), generator=g)).to(torch.bfloat16)
    Wout = (0.02 * torch.randn(NQ * D, HIDDEN, generator=g)).to(torch.bfloat16)
    half = D // 2
    inv = 1.0 / (500000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
    ang = pos.float()[:, None] * inv[None, :]
    cos = ang.cos().T.reshape(half, B, 1).to(torch.bfloat16).contiguous()
    sin = ang.sin().T.reshape(half, B, 1).to(torch.bfloat16).contiguous()
    return dict(K=K, V=V, table=table, pos=pos, slots=slots, X=X, Wqkv=Wqkv, Wout=Wout, cos=cos, sin=sin)


def _decode(s, rows, monkeypatch):
    import vllm_neuron.functional as NF

    B = s["X"].shape[0]
    kw = {}
    mask = None
    if rows:
        kw = dict(
            pos_ids=s["pos"].view(B, 1).to(torch.float32),
            row_context_lens=(s["pos"] + 1).clamp(max=CTX).to(torch.int32),
            live_seqs_per_tile=8,
        )
    else:
        mask = NF.gen_attention_decode_mask(
            pos_ids=s["pos"].view(1, B).to(torch.float32), bs=B, q_head=NQ, s_active=1,
            s_prior=CTX, start_pos=None, block_len=BLOCK, kv_heads=NKV,
            local_filled_slots=None, dcp_active_mask=None,
        )
    monkeypatch.setenv("NKI_SIMULATOR", "1" if rows else "0")
    o, K, V = NF.attention_decode(
        X=s["X"], X_hidden_dim_actual=HIDDEN, rmsnorm_X_enabled=False,
        W_qkv=s["Wqkv"], bias_qkv=None, cos=s["cos"], sin=s["sin"], rope_contiguous_layout=True,
        K_cache_transposed=False, active_blocks_table=s["table"], K_cache=s["K"].clone(),
        V_cache=s["V"].clone(), attention_mask=mask, softmax_scale=D**-0.5, sink=None,
        update_cache=True, return_updated_kv=True,
        kv_cache_update_idx=s["slots"].view(B, 1).to(torch.uint32), fp8_packed=False,
        W_out=s["Wout"], bias_out=None, transposed_out=False, out_in_sb=False, **kw,
    )
    return o.float(), K.float(), V.float()


def _rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-12))


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("B", [4, 16])
def test_live_rows_kernel_matches_torch(B, monkeypatch):
    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.skip("runs the CPU paths (VLLM_NEURON_CPU_MODE=1)")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    s = _inputs(B)
    ref = _decode(s, rows=False, monkeypatch=monkeypatch)
    got = _decode(s, rows=True, monkeypatch=monkeypatch)
    for b in range(B):
        r = _rel(got[0][b], ref[0][b])
        assert r < 2e-2, f"row {b} (prior {int(s['pos'][b])}): rel err {r:.3e}"
    assert _rel(got[1], ref[1]) < 1e-3 and _rel(got[2], ref[2]) < 1e-3, "written KV cache"
