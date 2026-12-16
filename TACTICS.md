# Mixed batching: tactics log

Every direction tried on the mixed step, kept or dropped, with its prediction, floor, measured result
and basis. The method follows an entitle, measure, attribute, change one thing loop.

Setup for all rows unless noted:
- Model: NousResearch/Hermes-3-Llama-3.1-8B. It has the same shapes as Llama-3.1-8B and is used as a
  substitute for it.
- Hardware: trn2.3xlarge, TP4, LNC2, bf16, block size 32.
- Neuron SDK 2.34, vllm 0.32.0 with the V2 Neuron model runner.

## Entitlement (floor_ideal = max(sum W / P, mandatory Q / BW) + collectives)

Roofs per LNC2 rank:
- P = 158 TFLOP/s bf16 (spec).
- BW = 622 GB/s. This is 2 physical cores at the measured all-core copy roof of 311 GB/s.
- Link = 200 GB/s. This is the ring-model fit of nccom-test at 8 MB, TP4 LNC2 (T6). It was 85 GB/s, the LNC1 TP8 fit, before T6.
- All-reduce latency = 8 us.

Decode KV length is 1536 tokens. The mixed program is the prefill program plus the decode program,
with the weights read once.

| program | 32 layers | 2 layers | 4 layers |
|---|---|---|---|
| prefill_s1024 | 27.6 ms | 1.73 ms | 3.45 ms |
| decode_b4 | 6.89 ms | 0.83 ms | 1.24 ms |
| mixed_c1024_b4 | 27.7 ms | 1.74 ms | 3.48 ms |

These floors use the 200 GB/s link from T6. With the earlier 85 GB/s link they were 33.0, 6.9 and 33.2 ms at 32 layers. Rows below that were logged before T6 keep the floors of that time.

## Baseline (1c0f41f), 2-layer and 4-layer isolation

Device time per graph, median of the live trace (nc_exec_running, rank 0):

| graph | 2 layers | 4 layers | per layer | fixed |
|---|---|---|---|---|
| prefill_s1024 | 3.96 ms | 6.86 ms | 1.446 ms | 1.07 ms |
| decode_b4 | 1.50 ms | 2.10 ms | 0.298 ms | 0.91 ms |
| mixed_c1024_b4 | 48.34 ms | 52.09 ms | 1.874 ms | 44.6 ms |

What the profile shows for the mixed step:
- About 43 ms of each step is whole-KV-cache copies (nki_hop.py DMA). There are 4 per layer, and each
  moves 888 MB per physical core.
- The KV pool is 6.62 GiB per rank at every depth, so the per-layer cache shrinks as layers are added.
  The total copy bytes, and so the copy time, stay the same at every depth.
- The cause: the chunk's in-kernel K/V write creates a cache version. Two users then take that
  version: the chunk's segmented attention, which reads it, and the decode attention_block_tkg, which
  writes it in place. The compiler copies the cache to keep the version the attention reads.

## Directions

| id | direction | class | mechanism | predicted | floor | measured | outcome |
|---|---|---|---|---|---|---|---|
| T1 | Fix 1: first-segment chunk uses the stock prefill attention (flash plus the paged K/V write); decode rows keep attention_block_tkg (7d9c16a) | between | The chunk attention no longer reads the cache, so no cache version has a reader and a later in-place writer, and the copies go away | 2-layer mixed from 48.3 to about 5 ms (fixed cost from 44.6 to about 1 ms) | 2.09 ms (2 layers) | 2-layer mixed_c1024_b4 48.34 to 5.10 ms (n=11, p90 5.81); prefill 3.95, decode 1.50 in the same run | Kept at 32 layers: parity 2/2 identical vs stockB; p90 vs stockA (TTFT / TPOT / tok/s): 1024/4 233.2 vs 209.4 / 10.6 vs 10.6 / 370.7 vs 372.8; 1024/8 251.7 vs 400.8 / 12.1 vs 12.1 / 651.2 vs 656.6; 3500/4 660.1 vs 726.3 / 12.0 vs 11.8 / 321.9 vs 328.8; 3500/8 956.9 vs 1575.9 / 15.0 vs 14.8 / 513.7 vs 525.6 (bench/mixedf1_*) |
| T2 | D2: decode rows run before the chunk (c7245e2, WIP) | between | One writer per cache version, so the segmented chunk path (cached prefix) also avoids the copies | Copies go away for chunks after a cached prefix | 2.09 ms (2 layers) | CPU tests only (62 passed); not device-verified | Pending |
| T3 | Fix 2: sequence-parallel rows (reduce-scatter and all-gather instead of all-reduce) | between | Norms and residual adds on (C+B)/TP rows | About 0 for collectives (same ring bytes); at most the norm and residual time | | Not built | Ranked after T1 and T2 |
| D5a | Decode context bucket 4096 at max_model_len 8192 instead of 2048 at 4096 | decode | Larger KV block_len for the decode attention (8 to 16) | decode_b4 2-layer -1.1 ms over 32 layers (about -35 us per layer) | 175 us per layer | 2-layer decode_b4 1504 to 1528 us; logprob median rel 0.002 | Dropped: slower |
| D5b | Fuse both RMSNorms into the decode kernels (attention_block_tkg and mlp_tkg, bf16) (31352f7) | decode | Two separate norm passes and one residual add leave the graph | decode_b4 -0.8 ms over 32 layers (about -25 us per layer) | 175 us per layer | 2-layer decode_b4 1504 to 1471 us; logprob median rel 0.0008, max abs 0.069 | Kept |
| D5f | Decode weight DMA in vendored nkilib TKG kernels | decode | Profile (2-layer decode_b4, one layer): each 3.67 MB gate/up DMA runs at 255 to 335 GB/s on 16 engines, and the 512 KB down DMAs reach 235 GB/s overall. The loss is idle queue time: gate tiles 1 to 3 wait for attention and the o_proj all-reduce (about 85 us per layer with no weight DMA in flight) | -1.5 to -2.1 ms over 32 layers | 175 us per layer | Analysis only | Deferred until after T9 (review order) |
| T4 | Parity on natural-language prompts: 100 staggered requests at c=4 and c=8, stock A vs mixed Fix 1 + T2, token IDs kept. Control: stock A run twice | correctness | Batch shapes differ between arms, so bf16 rounding can flip a near-tie token late in a sequence | At least 90 of 100 identical per cell, and any divergence after token 20. The stock A control shows the run-to-run noise floor | | | Pending |
| T5 | Bench method: p50/p90/p99, max ITL and mean ITL, at least 32 requests per cell, mixed at c=1 | method | At c=1 nothing mixes, so the mixed flag must cost nothing | Mixed at c=1 within 2% of stock A on TTFT and TPOT | | | Pending |
| T6 | Link roof at TP4 LNC2 (nccom-test all_reduce, all_gather and reduce_scatter, bf16, 8 KB to 32 MB) | roof | Replaces the TP8 LNC1 ring fit of 85 GB/s | 70 to 100 GB/s per rank; the floors move by less than 1 ms at 32 layers if it lands in that range | | all_reduce 8 MB 70.5 us, all_gather 8 MB 35.7 us, reduce_scatter 8 MB 45.0 us: a ring-model link of about 200 GB/s per rank (alpha 8 us). New 32-layer floors: prefill_s1024 27.6 ms, decode_b4 6.89 ms, mixed_c1024_b4 27.7 ms; mixed per layer 0.87 ms | Prediction missed: the link is 2.4x the TP8 LNC1 value. Entitlement now uses 200 GB/s |
| T7 | 4-layer mixed_c1024_b4 after Fix 1 (7d9c16a), same session as 2 layers | measure | Per-layer slope of the mixed step | 1.744 ms per layer (prefill 1.446 plus decode 0.298, since projections are not shared), 4-layer about 8.6 ms | 1.04 ms per layer (4-layer floor minus 2-layer floor) | | Pending |
| T2v | Device check of T2 (c7245e2): mixed steps whose chunk has a cached prefix | between | One writer per cache version | 2-layer segmented-prefix mixed step near the first-segment step (about 5.3 ms), not 48 ms | 2.09 ms (2 layers) | | Pending |
| T8 | Small chunks, no new code: C=512 and C=256 with Fix 1 + T2 | serving | A smaller chunk shortens the longest mixed step, so tail ITL drops | p99 and max ITL fall to about the C-sized mixed step (about 35 ms at C=512, 25 ms at C=256, 32 layers). 3500-token TTFT rises by about (steps - 1) times the per-step fixed cost | | | Pending. Stop if tail ITL does not drop |
| T9 | Shared projections over C+B rows: one qkv_proj with fused RoPE, one paged KV write over the joined slot mapping, flash or segmented attention on the chunk rows and attention_tkg core on the decode rows, one o_proj, one all-reduce | between | Attention weights read once; one KV writer, then readers, so no cache copies without T2's ordering | About 1.446 ms per layer plus a small decode-attention term (about 0.05 ms), against the T7 slope | 1.04 ms per layer | | Pending |
| T10 | Chunk size from a latency budget: while decodes run, the largest C whose mixed step stays within k decode steps, from a measured step-time-vs-C curve; single-shot stock prefill when no decodes run | serving | Bounds ITL by construction | Set after T8 and the step-time curve | | | Pending |

Order from the review: T4, T5 and T6, T7, T2v, T8, T9, T10, then D5f, D5c, the MLP tile edge and T3 last.
