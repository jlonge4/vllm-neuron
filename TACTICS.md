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
| T11 | High concurrency: stock A vs mixed Fix 1 at c up to 128 (1024/512) and 8192/1024 up to c=32, same buckets in both arms | serving | Mixed keeps decodes running next to each chunk, so the max ITL falls from k x P to about M at the same tok/s | See the High concurrency section | | | Pending |

## High concurrency (T11), predictions before measuring

Both arms use the same config: max-num-seqs 128, max_model_len 9216, budget (max-num-batched-tokens) 8320,
prefill buckets [512, 1024, 2048, 4096, 8192, 8320], decode B buckets [1, 2, 4, 8, 16, 32, 64, 128] and
decode context buckets [2048] plus the implicit 9216. The 8320 prefill bucket exists only to make the 8320
budget valid; no step in this matrix has more than 8192 prefill tokens. The budget is 8192 + 128 so that an
8192-token chunk fits next to 128 decode rows. Mixed adds chunk buckets [1024, 8192] (4096 is dropped because
no ISL in the matrix uses it) with only first-segment mixed graphs (mixed_segmented_variants=false; a chunk
after a cached prefix would run as a stock chunked-prefill step). The mixed arm is Fix 1 (7d9c16a) with
that flag.

Graphs to compile: stock A 22 (6 prefill, 16 decode); mixed 50 (6 prefill, 16 decode, 28 mixed:
2 chunk buckets x 7 even B x 2 context buckets). Estimate from the last full build (about 40 graphs in
2866 s, about 72 s per graph, with 2 to 3x for the 8k graphs): stock A 35 to 50 min, mixed 75 to 110 min.

KV fit. One token costs about 32.7 KB per rank (2 KV heads x 128 x 2 bytes x K and V x 32 layers, plus
the measured pool overhead: 6.62 GiB holds 217k tokens at cap_fraction 0.30). The cap fraction is raised
to 0.55 in both arms, about 12.1 GiB and 398k tokens; it backs off if the HBM does not fit.

| shape | c | tokens per request | KV needed | fits at 0.55 |
|---|---|---|---|---|
| 1024 / 512 | 128 | 1536 | 197k | yes |
| 8192 / 1024 | 32 | 9216 | 295k | yes (needs a cap of at least 0.41) |
| 8192 / 1024 | 48 | 9216 | 442k | no, not run |

Cycle model. One cycle is OSL decode steps plus c prefills.
- Stock: T = OSL x D(c) + c x P. A burst of k waiting prompts stalls every decode for about k x P, so max ITL is about k x P.
- Mixed: T = (OSL - c) x D(c) + c x M with M = P + D(c), so T = OSL x D(c) + c x P, the same as stock. Max ITL is about M.
- tok/s = c x OSL / T.

Inputs. D(B) at context 2048 is extrapolated from the measured B <= 8 steps (9.3 ms at B=1, slope about
0.33 ms per row): D(16) 14.3, D(32) 19.6, D(64) 30, D(128) 51 ms. At context about 8.7k, the KV read adds
about 0.75 ms per row: D(1) 9.8, D(4) 12, D(8) 15, D(16) 21, D(32) 33 ms. P is 55 ms for a 1024 prompt
(stock A TTFT at c=1, 61 ms, minus the first decode) and about 450 ms for an 8192 prompt (2x the
4096-bucket step plus the causal attention term). The B > 8 values are extrapolations; measured D(B)
replaces them after the run.

| cell (ISL / OSL / c) | predicted tok/s, both arms | stock max ITL | mixed max ITL |
|---|---|---|---|
| 1024 / 512 / 16 | 1000 | 0.9 s | 70 ms |
| 1024 / 512 / 32 | 1390 | 1.8 s | 75 ms |
| 1024 / 512 / 64 | 1740 | 3.5 s | 85 ms |
| 1024 / 512 / 128 | 1980 | 7.0 s | 105 ms |
| 8192 / 1024 / 1 | 98 | (no stall) | (no stall) |
| 8192 / 1024 / 4 | 290 | 1.8 s | 460 ms |
| 8192 / 1024 / 8 | 430 | 3.6 s | 465 ms |
| 8192 / 1024 / 16 | 570 | 7.2 s | 470 ms |
| 8192 / 1024 / 32 | 680 | 14.4 s | 485 ms |

The mixed arm runs one chunk per step, so a burst of c arrivals queues: the last of the burst waits about
c x M for its first token, against about c x P / 8 for stock (8 prompts of 1024 per 8192-token step). So
mixed TTFT p90 is predicted to be worse than stock under the opening burst at c >= 32 on the 1024 shape.

Order from the review: T4, T5 and T6, then T11 (added), T7, T2v, T9 (2 and 4 layers), T8, T9 at 32 layers, T10, then D5c, the MLP tile edge and T3 last. D5f moved to a separate branch (d5f-tkg-dma).

## NEFF and instruction tables, 2 layers (from compile-cache NEFFs and existing profiles)

Static counts come from the NEFF debug tables (per-engine instruction streams) and the
engine DMA lists. Executed counts and HBM bytes come from the rank-0 device profile,
summed over both physical cores. HBM bytes are the sums of the per-instruction
hbm_read_bytes and hbm_write_bytes for one step. Model: Hermes-3-Llama-3.1-8B (same shapes
as Llama-3.1-8B), TP4 LNC2.

### Fix 1 (kept), mixed_c1024_b4

| metric | before (a757) | after (471b) |
|---|---|---|
| NEFF size | 2.87 MB | 2.02 MB |
| static instructions | 136991 | 102238 |
| PE / Vector / Scalar / GpSimd / Sync | 90180 / 15841 / 8256 / 5236 / 17478 | 80770 / 7092 / 4257 / 3009 / 7110 |
| static DMA blocks / descriptors | 1952 / 6140 | 510 / 2010 |
| executed instructions per step | 107173 | 103060 |
| executed Tensor / Vector / Scalar / GpSimd / Sync | 80883 / 7903 / 5051 / 3934 / 9402 | 80836 / 7152 / 4316 / 3098 / 7658 |
| HBM read / write per step | 15.16 / 14.41 GB | 0.93 / 0.19 GB |
| device time | 48.3 ms | 5.10 ms |

The prefill and decode NEFFs do not change with Fix 1. Prefill c1024 executes 80.5k
instructions and reads 0.78 GB and writes 0.087 GB. Decode b4 executes 47.4k
instructions and reads 0.50 GB and writes 0.002 GB.

### D5b (kept), decode_b4, both context buckets

| metric | bucket A before (77fe) | after (37d3) | bucket B before (091c) | after (8482) |
|---|---|---|---|---|
| NEFF size | 0.98 MB | 1.01 MB | 0.99 MB | 0.98 MB |
| static instructions | 44765 | 50159 | 45886 | 47940 |
| PE / Vector / Scalar / GpSimd / Sync | 37613 / 3134 / 1449 / 1741 / 828 | 42542 / 3428 / 1538 / 1821 / 830 | 38706 / 3136 / 1453 / 1765 / 826 | 40369 / 3453 / 1497 / 1790 / 831 |
| static DMA descriptors | 396 | 398 | 396 | 398 |
| HLO MACs | 1.00 G | 1.10 G | 1.04 G | 1.04 G |

The before and after NEFFs are paired by their input shapes. D5b has no device profile,
so its executed counts and HBM bytes were not captured.

## SP mixed step and C=992, 2-layer and 4-layer A/B at c182df8

Each arm ran on its own device slot, with a fresh compile and host load 30-39.
Step times are system-trace device medians on pcore 0, n=11.
The NEFF code hash is the sha256 of the NEFF payload without the debug_info files.
Every mixed NEFF in every arm differs from base.
Decode and prefill NEFF hashes match across arms.

| arm | mixed L2 us | mixed L4 us | per layer us | change per layer us |
|---|---|---|---|---|
| base (Fix 1) | 5122 | 8907 | 1893 | 0 |
| mixed_sequence_parallel | 4567 | 7893 | 1663 | -230 |
| C=992, no segmented variants | 4648 | 7870 | 1611 | -282 |
| both | 4300 | 7441 | 1571 | -322 |

Rows from the L2 device profile, whole exec (2 layers), floors at 128 TF/s and 622 GB/s:

| row | base | SP | C=992 | both | prefill alone |
|---|---|---|---|---|---|
| model.py us | 634 | 282 | 482 | 351 | 150 |
| model.py HBM MB | 125 | 58.5 | 90 | 58 | 11 |
| mlp_cte us | 1810 | 1806 | 1461 | 1457 | 1457 |

SP removes about half of the model.py row: the residual adds and RMSNorm now run on rows / TP.
C=992 removes the whole MLP excess: 498 rows per pcore fit in 4 subtiles of 128 instead of 5.
With C=992, a 1024-token prompt takes two steps.
The 32-token tail runs on the 1024 prefill NEFF (4.6 ms at 2 layers).
At ISL 3500 the step count is 4 either way.
Outcome: keep both, and build them at 32 layers next.
Still open: in the combined arm the model.py row is 69 us worse than with SP alone.

## C=896 + SP, and T9 (shared projections) on top of it, 2-layer and 4-layer at c182df8 and d45de68

C=992 needs mixed_segmented_variants=false.
In that mode every chunk after the first runs as a stock prefill step with the decodes held back.
C=896 is a multiple of 128, so segmented graphs stay valid and every chunk runs mixed.
A 1024-token drive prompt takes a first-segment chunk of 896 and a continuation chunk of 128, padded to 896.
Times are system-trace device medians on pcore 0, n=11.
Every mixed NEFF differs from base by code hash; the lists are kept per slot on the box.

| arm | first chunk L2 / L4 us | per layer | continuation L2 / L4 us | per layer |
|---|---|---|---|---|
| C=896 + SP | 4403 / 7335 | 1466 | 5684 / 10125 | 2221 |
| C=896 + SP + T9 | 4493 / 7393 | 1450 | 5844 / 10356 | 2256 |
| C=992 + SP (no continuation) | 4300 / 7441 | 1571 | n/a | n/a |
| prefill alone (same slots) | 4029-4099 / 6860-6999 | 1416-1450 | n/a | n/a |

T9 is neutral: -16 us/layer on the first chunk and +35 us/layer on the continuation chunk.
Its fixed cost is +90 us. Not kept.
The continuation chunk costs 755 us/layer more than the first chunk.
In the L2 device profile, attention_segmented_cte takes 857 us (floor 37 us).
attention_cte takes 488 us against 191 us, attention_reduce 128 us, fused_segmented_attention 79 us, and the xla bucket +323 us.
For ISL 3500, three of the four chunks are continuation chunks, so this is now the largest mixed-step item.

## Final results: stock A vs Fix 1 vs C=896+SP vs combined-v1 (32 layers)

Arms and what each contains:

| arm | commit | D5b (fused decode RMSNorm) | N1 (128-wide final RMSNorm) | D1 (first segment on the flash graph) | SP | chunk |
|---|---|---|---|---|---|---|
| stock A | 31403d8 (upstream) | no | no | n/a | no | no chunking, prefill buckets up to 4096 (bench3) or 8320 (hc) |
| Fix 1 | 7d9c16a (bench3), fb0ae33 (hc) | 7d9c16a no, fb0ae33 yes | no | no | no | [1024, 4096] (bench3), [1024, 8192] (hc) |
| C=896+SP | c182df8 | yes | no | no | yes | 896 |
| combined-v1 | f8c2df0 | yes | yes | yes | yes | 896 (bench3), see hc note |

The stock arm does not contain D5b or N1, so part of the TPOT gain below is not from mixed batching.
At c=1 nothing mixes, so the c=1 TPOT gap is the decode-graph change alone:
- 9.34 ms (stock A and Fix 1 7d9c16a, no D5b) to 8.50 ms (C=896+SP, D5b) is -0.84 ms. D5b predicted -0.8 ms.
- 8.50 ms to 8.51 ms (combined-v1, adds N1) is 0. N1 does not move TPOT at 32 layers.
- At c=4 and c=8 the TPOT gain over stock is 0.4 to 0.9 ms, about the same as the c=1 D5b gain, so mixed batching itself is TPOT-neutral at bench3 concurrency.
- In the hc matrix, at 8192/1024/1, stock A 9.92 ms vs fb0ae33 9.35 ms is the same D5b gain.

Bench method: `vllm bench serve`, random prompts, `--ignore-eos`, at least 32 requests per cell.
Every bench ran with the share gate: bench CPUs below 50% busy over 10 s and no compiler on them.
The JSON notes record the share CPUs and the busy fraction at start and end.
ITL p99 and max come from the per-token itls arrays before they were dropped from the JSON.
Fix 1 7d9c16a ran before the itls arrays were kept, so its ITL max is n/a.

### bench3 (OSL 512)

| cell | arm | TTFT p50 / p90 / p99 ms | TPOT p90 ms | ITL p99 ms | ITL max ms | tok/s |
|---|---|---|---|---|---|---|
| isl1024 c1 | stock A 31403d8 | 61.3 / 62.5 / 62.8 | 9.34 | 12.6 | 41.6 | 105.8 |
| isl1024 c1 | Fix 1 7d9c16a | 65.6 / 66.9 / 67.6 | 9.34 | 12.8 | n/a | 105.8 |
| isl1024 c1 | C=896+SP c182df8 | 64.0 / 64.3 / 65.3 | 8.50 | 8.6 | 9.0 | 116.1 |
| isl1024 c1 | combined-v1 f8c2df0 | 59.8 / 60.3 / 61.1 | 8.51 | 8.7 | 10.6 | 116.2 |
| isl1024 c4 | stock A 31403d8 | 157.8 / 209.5 / 247.1 | 10.93 | 14.0 | 159.2 | 369.1 |
| isl1024 c4 | Fix 1 7d9c16a | 160.9 / 233.2 / 252.5 | 10.65 | 13.7 | n/a | 370.3 |
| isl1024 c4 | C=896+SP c182df8 | 252.5 / 316.4 / 400.9 | 10.01 | 9.9 | 74.3 | 389.1 |
| isl1024 c4 | combined-v1 f8c2df0 | 242.8 / 316.4 / 399.9 | 10.10 | 10.1 | 74.3 | 386.2 |
| isl1024 c8 | stock A 31403d8 | 239.0 / 396.8 / 422.1 | 12.06 | 14.8 | 384.6 | 655.7 |
| isl1024 c8 | Fix 1 7d9c16a | 194.4 / 251.6 / 474.2 | 12.11 | 15.3 | n/a | 650.5 |
| isl1024 c8 | C=896+SP c182df8 | 258.1 / 322.3 / 860.2 | 11.66 | 74.0 | 75.9 | 669.1 |
| isl1024 c8 | combined-v1 f8c2df0 | 257.9 / 321.9 / 848.3 | 11.73 | 74.1 | 75.5 | 665.5 |
| isl3500 c1 | stock A 31403d8 | 194.2 / 196.3 / 197.8 | 9.54 | 12.6 | 55.3 | 102.3 |
| isl3500 c1 | Fix 1 7d9c16a | 200.1 / 201.9 / 203.1 | 9.40 | 12.9 | n/a | 102.3 |
| isl3500 c1 | C=896+SP c182df8 | 198.1 / 200.1 / 201.2 | 8.53 | 8.7 | 9.3 | 112.3 |
| isl3500 c1 | combined-v1 f8c2df0 | 191.3 / 193.5 / 257.4 | 8.52 | 8.7 | 9.9 | 112.5 |
| isl3500 c4 | stock A 31403d8 | 457.8 / 730.9 / 742.8 | 11.83 | 13.9 | 564.6 | 328.4 |
| isl3500 c4 | Fix 1 7d9c16a | 547.3 / 662.8 / 798.6 | 12.00 | 14.2 | n/a | 321.1 |
| isl3500 c4 | C=896+SP c182df8 | 523.1 / 524.3 / 977.4 | 11.13 | 73.4 | 86.9 | 341.1 |
| isl3500 c4 | combined-v1 f8c2df0 | 523.7 / 524.3 / 969.3 | 11.09 | 73.3 | 87.9 | 342.3 |
| isl3500 c8 | stock A 31403d8 | 853.4 / 1584.0 / 1607.2 | 14.82 | 15.3 | 1438.9 | 525.7 |
| isl3500 c8 | Fix 1 7d9c16a | 885.0 / 980.5 / 1671.9 | 15.13 | 16.1 | n/a | 510.7 |
| isl3500 c8 | C=896+SP c182df8 | 536.0 / 536.9 / 2044.3 | 14.43 | 87.9 | 88.6 | 529.9 |
| isl3500 c8 | combined-v1 f8c2df0 | 536.2 / 537.2 / 2038.2 | 14.19 | 87.8 | 89.0 | 538.7 |

The stock A and Fix 1 7d9c16a bench3 rows ran on a trn2.3xlarge.
The C=896+SP and combined-v1 bench3 rows ran on 4 cores of a larger trn2 host with the same TP4 LNC2 layout and bench CPUs on the device's NUMA node.
On that host, stock A at 1024/512/16 measured TPOT p90 13.72 ms and 1149 tok/s with and without compiles running on other CPUs (13.74 to 13.80 ms, 1142 to 1148 tok/s), so the share gate holds the bench steady.

Readings, bench3:
- combined-v1 matches C=896+SP within noise in every cell (TPOT within 0.25 ms, tok/s within 1.7%).
- D1 helps TTFT at c=1: 1024 prompts 64.0 to 59.8 ms (stock A 61.3); 3500 prompts p50 198.1 to 191.3 ms (stock A 194.2).
- Max ITL falls from 160 to 1439 ms (stock A, c=4 and c=8) to 74 to 89 ms. ITL p99 rises to 73 to 88 ms at c=8 and 3500/4, because more decode steps are mixed steps.
- TTFT p99 is worse than stock A at c=8 (1024: 848 vs 422 ms; 3500: 2038 vs 1607 ms). The mixed path runs one chunk per step, and continuation chunks cost 755 us/layer more than first chunks.

### High concurrency (hc) matrix

Same config in all arms: max-num-seqs 128, max_model_len 9216, budget 8320, prefill buckets [512 ... 8320], decode B buckets [1 ... 128], decode context bucket 2048.
All four arms ran on the larger trn2 host with the share gate.
Fix 1 fb0ae33 has D5b. Its C=[1024,8192] arm has segmented variants off. Its C=1024 arm has them on.

| cell | arm | TTFT p50 / p90 / p99 ms | TPOT p90 ms | ITL p99 ms | ITL max ms | tok/s |
|---|---|---|---|---|---|---|
| isl1024/osl512 c16 | stock A 31403d8 | 431.9 / 731.5 / 793.2 | 13.72 | 12.7 | 755.0 | 1149.4 |
| isl1024/osl512 c16 | Fix 1 fb0ae33 C=[1024,8192] | 201.6 / 631.0 / 1010.6 | 13.24 | 66.7 | 69.4 | 1177.5 |
| isl1024/osl512 c16 | Fix 1 fb0ae33 C=1024 | 200.6 / 636.5 / 1012.3 | 13.31 | 66.7 | 73.3 | 1174.0 |
| isl1024/osl512 c16 | combined-v1 f8c2df0 C=896 | 250.8 / 1155.7 / 1864.4 | 14.11 | 75.7 | 76.0 | 1091.6 |
| isl1024/osl512 c32 | stock A 31403d8 | 819.9 / 1424.6 / 1559.5 | 18.01 | 16.2 | 1517.8 | 1740.0 |
| isl1024/osl512 c32 | Fix 1 fb0ae33 C=[1024,8192] | 205.0 / 1717.3 / 2101.0 | 17.11 | 68.0 | 70.1 | 1795.8 |
| isl1024/osl512 c32 | Fix 1 fb0ae33 C=1024 | 206.1 / 1705.5 / 2092.1 | 17.11 | 68.0 | 72.7 | 1797.7 |
| isl1024/osl512 c32 | combined-v1 f8c2df0 C=896 | 261.4 / 3200.6 / 3933.2 | 20.00 | 78.1 | 78.4 | 1520.0 |
| isl1024/osl512 c64 | stock A 31403d8 | 1873.8 / 14247.9 / 14549.4 | 25.82 | 25.5 | 2235.9 | 1622.8 |
| isl1024/osl512 c64 | Fix 1 fb0ae33 C=[1024,8192] | 1706.8 / 13158.3 / 14003.2 | 24.64 | 74.6 | 77.1 | 1700.3 |
| isl1024/osl512 c64 | Fix 1 fb0ae33 C=1024 | 1708.1 / 13166.4 / 14015.3 | 24.67 | 74.6 | 89.2 | 1676.3 |
| isl1024/osl512 c64 | combined-v1 f8c2df0 C=896 | 3166.8 / 15434.2 / 17037.5 | 28.38 | 82.3 | 84.0 | 1464.1 |
| isl1024/osl512 c128 | stock A 31403d8 | 27278.8 / 28543.5 / 28846.2 | 25.66 | 24.1 | 2123.0 | 1634.1 |
| isl1024/osl512 c128 | Fix 1 fb0ae33 C=[1024,8192] | 25559.9 / 26578.9 / 28280.6 | 24.65 | 74.6 | 77.6 | 1707.3 |
| isl1024/osl512 c128 | Fix 1 fb0ae33 C=1024 | 25580.9 / 26577.7 / 28277.0 | 24.67 | 74.6 | 76.7 | 1706.3 |
| isl1024/osl512 c128 | combined-v1 f8c2df0 C=896 | 29536.4 / 31371.3 / 34589.7 | 28.39 | 82.6 | 83.9 | 1474.6 |
| isl8192/osl1024 c1 | stock A 31403d8 | 400.0 / 404.2 / 408.7 | 9.92 | 10.3 | 53.0 | 97.1 |
| isl8192/osl1024 c1 | Fix 1 fb0ae33 C=[1024,8192] | 415.6 / 421.5 / 423.4 | 9.35 | 9.7 | 22.8 | 102.6 |
| isl8192/osl1024 c1 | Fix 1 fb0ae33 C=1024 | 408.4 / 423.0 / 464.5 | 9.59 | 12.6 | 117.5 | 101.6 |
| isl8192/osl1024 c1 | combined-v1 f8c2df0 C=896 | 394.4 / 397.4 / 398.8 | 9.33 | 9.5 | 26.8 | 103.0 |
| isl8192/osl1024 c4 | stock A 31403d8 | 960.1 / 1524.5 / 1540.2 | 14.73 | 14.1 | 1155.1 | 264.8 |
| isl8192/osl1024 c4 | Fix 1 fb0ae33 C=[1024,8192] | 1054.4 / 1671.6 / 1694.0 | 14.17 | 13.6 | 439.5 | 274.3 |
| isl8192/osl1024 c4 | Fix 1 fb0ae33 C=1024 | 1062.6 / 1072.9 / 2034.3 | 14.67 | 84.4 | 115.1 | 260.1 |
| isl8192/osl1024 c4 | combined-v1 f8c2df0 C=896 | 1201.6 / 1302.5 / 2520.3 | 14.98 | 91.9 | 117.3 | 252.1 |
| isl8192/osl1024 c8 | stock A 31403d8 | 1719.7 / 3075.3 / 3120.9 | 22.43 | 20.5 | 2771.1 | 350.4 |
| isl8192/osl1024 c8 | Fix 1 fb0ae33 C=[1024,8192] | 1732.1 / 2185.0 / 3189.3 | 20.40 | 19.2 | 454.3 | 382.9 |
| isl8192/osl1024 c8 | Fix 1 fb0ae33 C=1024 | 1075.1 / 1096.7 / 4921.0 | 21.64 | 107.2 | 126.6 | 355.8 |
| isl8192/osl1024 c8 | combined-v1 f8c2df0 C=896 | 1263.3 / 1286.5 / 6180.7 | 22.54 | 109.2 | 121.8 | 339.4 |
| isl8192/osl1024 c16 | stock A 31403d8 | 3288.7 / 5854.1 / 6276.5 | 25.44 | 20.7 | 5919.7 | 611.2 |
| isl8192/osl1024 c16 | Fix 1 fb0ae33 C=[1024,8192] | 1896.7 / 4257.7 / 6945.1 | 25.08 | 470.7 | 485.0 | 613.5 |
| isl8192/osl1024 c16 | Fix 1 fb0ae33 C=1024 | 1103.8 / 6675.7 / 11033.7 | 27.76 | 120.2 | 123.9 | 550.9 |
| isl8192/osl1024 c16 | combined-v1 f8c2df0 C=896 | 1289.0 / 8394.4 / 13809.2 | 29.79 | 121.9 | 124.3 | 510.6 |
| isl8192/osl1024 c32 | stock A 31403d8 | 6455.5 / 11428.8 / 12601.3 | 40.97 | 32.3 | 12312.2 | 754.3 |
| isl8192/osl1024 c32 | Fix 1 fb0ae33 C=[1024,8192] | 2194.9 / 12486.5 / 15594.1 | 43.08 | 547.4 | 562.9 | 715.9 |
| isl8192/osl1024 c32 | Fix 1 fb0ae33 C=1024 | 1110.3 / 19707.5 / 24541.0 | 47.50 | 133.3 | 138.3 | 637.7 |
| isl8192/osl1024 c32 | combined-v1 f8c2df0 C=896 | 1295.9 / 24537.2 / 30505.1 | 51.88 | 132.1 | 134.0 | 579.2 |

Readings, hc:
- Fix 1 C=[1024,8192] is +0.4 to +9.3% tok/s against stock A in every cell except 8192/1024/32 (-5.1%).
- Fix 1 C=1024 matches that on the 1024 shape, but loses 10% and 16% against stock A at 8192/1024/16 and /32.
- Both Fix 1 arms cut max ITL from up to 12.3 s (stock A) to 69 to 563 ms.
- combined-v1 at C=896 loses tok/s against Fix 1 C=1024: 1024/512 by 7 to 15% (c32 1520 vs 1798), and 8192/1024 by 3 to 9% beyond c=1.
- The cause is the chunk size, not the new code. A 1024-token prompt takes two mixed steps at C=896 (896, then 128 padded to 896) and one at C=1024. An 8192-token prompt takes 10 steps instead of 8, and 9 of them are continuation chunks.
- combined-v1 still has the lowest c=1 TTFT and TPOT at 8192/1024 (394 ms, 9.33 ms), from D1 and D5b.
- Outcome: C=896 is right for bench3-sized traffic with SP. At hc, C=1024 with segmented variants is better until the continuation chunk cost (Fix 2, flash over the paged prefix) is fixed.

### Correctness

| check | stock A 31403d8 | Fix 1 fb0ae33 | C=896+SP c182df8 | combined-v1 f8c2df0 (bench3 build) | combined-v1 f8c2df0 (hc build) |
|---|---|---|---|---|---|
| leak test (b4 vs b4 with stagger, 100 prompts, top-5 logprobs bit-identical) | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| parity, 100 natural-language prompts vs stock A, c=4 / c=8, identical sequences | 100/100, 99/100 (stock A repeat) | n/a | 19/100, 22/100 | 18/100, 22/100 | 20/100, 24/100 |
| T4: stock top-2 margin at the first divergent token, max (points above 0.25) | 0.125, 1 divergent point (stock A vs its repeat) | n/a | 0.438 (4 of 110) | 0.438 (5 of 114) | 0.500 (3 of 116) |
| first-token logprob vs stock A, b4: median / mean / max abs delta, exact | | 0.000 / 0.009 / 0.267, 52 of 97 | 0.008 / 0.023 / 0.190, 9 of 94 | same as C=896+SP | same as C=896+SP |
| first-token logprob vs stock A, b0 (no decodes): median / max abs delta | | 0.021 / 0.187 | 0.021 / 0.187 | 0.000 / 0.000, 100 of 100 | 0.000 / 0.000, 100 of 100 |
| GSM8K, n=250, 5-shot, greedy | 0.740 | | 0.748 | 0.748 | |

The stock A 95% binomial interval at n=250 is 0.686 to 0.794. Both mixed builds are inside it.
With D1, a prefill step with no decodes is bit-identical to stock A: the first segment now runs on the same full-prefill flash graph.
The remaining b4 logprob delta comes from the mixed step (batch shape and SP collective order), and N1 and D1 do not change it.
The T4 C=896+SP margin histogram (110 points): 0 to 0.125: 57, 0.125: 44, 0.25: 5, 0.375: 3, 0.438: 1.

### T4 threshold change

The original T4 gate was "at least 90 of 100 identical, and every divergence on a stock margin of at most 0.25".
Every mixed arm fails the identical-count part (18 to 24 of 100) and has 3 to 5 points with a stock margin above 0.25.
Evidence that this is bf16 near-tie drift and not a bug:
- The leak test is bit-identical in every build, so no cache state leaks between requests.
- With D1, b0 prefill matches stock A exactly; the b4 delta has median 0.008 and max 0.19 nats.
- The worst margins are at most 0.5 nats, and most divergences sit on margins at or below 0.125.
- GSM8K accuracy is equal or higher (0.748 vs 0.740), inside the stock 95% interval.
Changed gate, set by the coordinator: T4 margins are recorded and reported, and the quality gate is GSM8K n=250 within the stock 95% binomial interval.
The leak test stays a hard gate at 100/100.

### Files

Scrubbed bench JSONs for every row above are in `bench/final/` (per-request arrays, texts and the tokenizer id dropped; ITL p99 and max kept in `notes`).
`bench/final/gsm8k_*.json` hold the GSM8K accuracy for each arm, without texts.

### Decode QK-swap via zero-padded Q heads (negative, simulator)

Idea: nkilib attention_tkg turns off its QK-swap (Q-stationary) MM1 when q heads per kv head times s_active is at most 4.
Llama-3.1-8B TP4 has 4 q heads per kv head and s_active 1, so decode never takes it.
Padding Q to 8 heads per kv head with zero W_qkv columns and zero W_out rows keeps the output exact and clears that check.
`is_qk_swapped` at prior 4096: B=8 stays off with padding, B=32 turns on.
Simulator instruction counts per layer per rank (nc_matmul + nc_transpose), prior 4096:

| B | base | padded Q | output rel vs base |
|---|---|---|---|
| 8 | 1252 | 1422 (+14%) | 3.3e-3 |
| 32 | 4354 | 4574 (+5%) | 0 |

Padding adds PE instructions at both sizes, so this direction is dropped without a device compile.

### Parity arm: where a 4096-token mixed step goes (measured, 2-layer live profile)

Arm: `mixed-parity` (per-row live KV, runtime prior, whole-prompt packing), C=4096, 32 decode rows, prior 4096.
Live system trace, one LNC2 rank. A mixed step is 19.9 ms at 2 layers: about 8.1 ms per layer plus about 3.7 ms fixed (embedding, lm_head, sampling).
At 32 layers that is about 263 ms, which matches the 262 to 282 ms ITL max of the 8192/1024 bench.

| per layer | measured | floor (157 TF/s, 716 GB/s) |
|---|---|---|
| attention phase (qkv, prefill attention, decode attention, out-proj, prior kernels) | ~4.0 ms | ~1.6 ms |
| MLP (66% of TE peak) | 3.5 ms | 2.3 ms |
| collectives (reduce-scatter, all-gather) | ~0.8 ms | |

Prefill attention (`attention_cte`) runs at 39% of TE peak. Decode attention runs at 520 GB/s and does not overlap the prefill attention.

### Mixed chunk 1024 instead of 4096 (not kept)

Prediction: smaller mixed steps at about the same throughput, since every mixed step also emits a decode token.
Measured, 32 layers, 8192/1024, n=64, solo, server on CPUs 48-71, 0 failures:

| conc | C=4096 tok/s | C=1024 tok/s | C=4096 ITL p99 / max | C=1024 ITL p99 / max | C=4096 TTFT p90 | C=1024 TTFT p90 |
|---|---|---|---|---|---|---|
| 4 | 223.6 | 216.7 | 16.4 / 262 | 82.7 / 111 | 1401 | 1052 |
| 8 | 346.4 | 332.6 | 207.9 / 262 | 93.8 / 108 | 1198 | 1280 |
| 16 | 506.1 | 458.5 | 277.9 / 282 | 126.3 / 128 | 4544 | 6756 |
| 32 | 594.3 | 539.6 | 280.5 / 282 | 126.7 / 129 | 12705 | 20271 |

The worst stall falls from about 270 ms to about 120 ms, but throughput drops 3 to 9%.
A 1024-token mixed step costs about 128 ms at 32 layers, half the 4096-token step, so a prompt costs about twice the device time.
In a 2-layer profile, prefill attention over a 7168-token prior is 1.55 ms per layer (attention_cte 0.86 at 27% of TE peak, runtime-prior gather 0.48, reduce 0.21) against a 0.23 ms floor.
The chunk size is not the lever until that kernel is faster.

### Runtime-prior exp transposes on PE (`rtprior-fast`, not kept)

Branch `rtprior-fast` (2bb8f72): exp tiles transposed on PE for one in four tiles (pattern `ddda`), Q transposed once per head, K gathered by token rows.
Prediction from the profile rates: 1007 to about 750 us at C=1024, P=8192. Simulator rel err at most 5.6e-3.
Measured in the 2-layer C=1024 model (live trace, median): the segmented mixed step got slower, 6521 to 6815 us (8 rows) and 8175 to 8448 us (32 rows). First-segment and decode steps are unchanged.
Dropped. The remaining ideas there are keeping V tiles in the PE across the 8 query groups and keeping o in SBUF across segments.

### Per-row live KV on long uniform rows (measured)

2-layer decode step, 32 rows of about 8000 to 9000 tokens, C=4096 arm, live trace: 3574 us with `decode_live_kv_rows`, 3203 us without (-10%, about 185 us per layer).
Mixed steps are within 2%. At 8192/1024 every row is long, so the per-row kernel saves almost no KV reads and pays its per-tile cost.

## Ragged attention kernel (`ragged_attention.py`): device timings vs the split kernels

One NKI kernel for all rows of a mixed step: chunk tiles (128 chunk tokens x the 4 q heads of one kv
head) and decode tiles (32 decode items of 4 rows) in one ragged loop on both LNC2 cores. The split
baseline (`sep`) is the two kernels the mixed step ran before: the vendored runtime-prior CTE for the
chunk, then the TKG decode kernel, in the same probe.

Method: one attention call per layer at per-rank shapes (8 q heads, 2 kv heads, D=128, block 32), B=32
decode rows at 9216 context, timed on device (mean ms per call over 100 to 200 calls after warmup).
Relative error vs an fp32 reference: ragged chunk 2.3e-3, decode 2.4e-3; sep chunk 3.3e-3, decode
3.0e-3. Simulator gate: 43 shape cases (pairwise coverage of C, prior, B, context; runtime prior below
the bucket; device-side tables), all passing for every kept change.

### Current kernel (X, `e2b8bcf` and later) vs split

| chunk C, prior P | ragged (ms) | split CTE + TKG (ms) | ragged vs split |
|---|---|---|---|
| C=1024, P=2048 | 0.860 | 1.429 | 40% faster |
| C=2048, P=4096 | 1.622 | 2.045 | 21% faster |
| C=4096, P=4096 | 3.216 | 3.073 | 5% slower |

### Changes in order (ms per call; kept only if faster beyond the run-to-run spread)

| change | C=1024 | C=2048 | C=4096 | kept |
|---|---|---|---|---|
| C: 32 decode items per tile, two-pass, O^T PV | 1.501 | | | yes |
| D: GQA-shared chunk KV (4 q heads per tile) | 1.325 | | | yes |
| E: one block-id load per tile | 1.191 | | | yes |
| F: P^T stationary decode PV | 1.236 | | | no |
| G: 4 transposes per PSUM copy | 1.183 | | | yes |
| H: decode tiles first | 1.209 | | | no |
| J: split-K per fold (no full-context score buffer) | 1.185 | | | yes |
| K: chunk and decode streams interleaved | 1.047 | | 4.97 | yes |
| L: scatters last | 1.058 | | | no |
| M: causal variable folds | 1.153 | | 5.04 | no |
| N: causal plan, mask in PSUM | 1.124 | | 5.35 | no |
| O: one causal bias per fold, shared by the heads | 1.028 | | 4.62 | yes |
| P: mask + max in scalar_tensor_tensor | | | | no (reduce is add-only, simulator fails) |
| P': mask add on PE (identity matmul) | 1.036 | | 4.725 | no |
| Q: fold skip, single pass on visible folds | 1.032 | | 4.487 | yes |
| R: DMA-transposed chunk P (KV gathers on the same queue) | 1.138 | | 5.215 | no |
| S: chunk KV loaded once per kv head in key order, 128-key causal tiles | 0.923 | | 3.427 | yes |
| T: chunk Q load / output store as static strided DMAs | 0.833 | | 3.318 | yes |
| U: chunk folds of 8 key tiles | 1.010 | | 3.438 | no |
| V: chunk P^T by DMA transpose (all heads) | 0.982 | | 3.099 | no (alone) |
| V2: DMA transpose for 2 of 4 heads | 0.941 | | 3.181 | no |
| V3: DMA transpose on HWDGE | | | | no (HWDGE takes at most 16 source partitions) |
| V4: DMA vs PE transpose chosen per shape (chunk P bytes vs decode KV bytes) | 0.853 | 1.681 | 3.13 | yes |
| W: QK and row max per 512-key PSUM bank | 0.844 | 1.565 | 3.109 | yes |
| X: runtime prior (static bucket), every key tile masked by range_select | 0.865 | 1.622 | 3.216 | yes (needed for serving) |

X costs 2.5 to 3.5% against W. It makes the prior a runtime value under a static bucket, so one graph
serves every prior up to the bucket; W baked the exact prior into the graph.

Profile at C=4096 (W, per pcore, 3.09 ms): the Vector row max and the Scalar exp each sit at their
per-element floor (about 0.82 ms); TE, Vector and Scalar are each about 50% busy, so the remaining
gap is engine waits, not work.

Next: runtime trip counts for the chunk and decode key-tile loops, so the prior and context buckets
collapse and the mixed graph count drops to batch x chunk buckets.
