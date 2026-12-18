# Mixed batching vs vanilla vllm-neuron, Llama-3.1-8B shapes

Model NousResearch/Hermes-3-Llama-3.1-8B (a Llama-3.1-8B fine-tune, identical shapes), trn2, TP4 LNC2, bf16,
max_model_len 9216, max-num-seqs 128, block size 32. `vllm bench serve`, random prompts, `--ignore-eos`,
closed loop at the given concurrency. All arms on the same trn2.48xlarge host, each on its own device and
bench CPU share, with the share-busy gate.

- **vanilla (stock A)**: upstream vllm-neuron 31403d8, unmodified. No chunked prefill; prefill buckets
  [512 ... 8320], decode B [1 ... 128], decode context buckets [2048] + 9216. 22 graphs.
- **stock + D5b**: vanilla plus only the fused decode RMSNorm (branch `stock-d5b`). Separates the decode-kernel
  gain from mixed batching.
- **mixed C=4096** (branch `mixed-lean`): the policy picked by the calibrated step simulator for 8192/1024
  (`usmith vnsim`, tok/s within 4% of measured on every hc cell). Each step holds every running decode plus
  one prompt chunk of up to 4096 tokens; a prompt that arrives with no decodes running is prefilled whole.
  Kernels: SP mixed step, flash attention over the cached prefix (Fix 2), fused decode RMSNorm (D5b), and
  the continuation chunk's K/V read back per KV block (e3fd754). 40 graphs. KV cap fraction 0.42.
- **mixed C=4096, before readback fix**: the same arm before e3fd754 (chunk K/V read back per token).
- **mixed C=4096 shared proj**: `mixed_shared_projections` (51d3106): one QKV projection, one K/V write and
  one o_proj over all chunk and decode rows; the chunk's K/V go to prefix flash directly from the projection.
- **mixed C=4096 live KV**: `mixed_decode_live_kv` on the split path (c78cc16): the decode rows mask from
  their positions and the decode kernel's flash loop stops at the longest live context of the batch.
- **mixed C=1024**: same code with 1024-token chunks (the 1024/512 pick). 44 graphs.

Gates (leak bit-identical, GSM8K n=250 inside the vanilla 95% interval, long-prompt logprob parity): **leak 62/62 and 63/63 valid probes bit-identical (mixed C=1024); GSM8K n=250 mixed C=1024 0.732 vs vanilla 0.740 (inside the 95% interval 0.686 to 0.794); long-prompt logprob parity pending (live KV arm)**.

## 8192 / 1024

| cell (ISL/OSL/conc) | arm | TTFT p50 / p90 / p99 ms | TPOT p90 ms | ITL p99 ms | ITL max ms | tok/s | tok/s vs vanilla |
|---|---|---|---|---|---|---|---|
| 8192/1024/c1 | vanilla (stock A) | 401.0 / 404.6 / 406.7 | 9.88 | 10.3 | 12.5 | 97.5 |  |
| 8192/1024/c1 | stock + D5b | 392.7 / 397.9 / 402.8 | 9.29 | 9.6 | 29.5 | 103.5 | +6.2% |
| 8192/1024/c1 | mixed C=4096, before readback fix | 427.9 / 431.2 / 435.7 | 9.34 | 9.6 | 15.9 | 102.6 | +5.3% |
| 8192/1024/c1 | mixed C=4096 | 436.9 / 459.1 / 715.5 | 16.93 | 49.3 | 826.6 | 88.2 | -9.5% |
| 8192/1024/c1 | mixed C=4096 shared proj | 435.0 / 480.9 / 696.0 | 16.43 | 49.6 | 1211.8 | 88.4 | -9.3% |
| 8192/1024/c4 | vanilla (stock A) | 961.6 / 1628.5 / 1650.8 | 14.81 | 14.1 | 1267.2 | 263.8 |  |
| 8192/1024/c4 | stock + D5b | 935.1 / 1475.4 / 1484.8 | 13.95 | 13.3 | 1101.2 | 279.2 | +5.8% |
| 8192/1024/c4 | mixed C=4096, before readback fix | 1953.6 / 2584.5 / 2747.1 | 15.20 | 13.1 | 667.3 | 249.2 | -5.5% |
| 8192/1024/c4 | mixed C=4096 | 1314.1 / 1988.7 / 1992.6 | 13.94 | 13.7 | 246.2 | 272.9 | +3.5% |
| 8192/1024/c4 | mixed C=4096 shared proj | 1480.7 / 2205.4 / 2207.1 | 14.13 | 13.2 | 276.4 | 268.4 | +1.7% |
| 8192/1024/c8 | vanilla (stock A) | 1770.6 / 3184.6 / 3245.5 | 22.50 | 20.2 | 2887.3 | 349.1 |  |
| 8192/1024/c8 | stock + D5b | 1671.8 / 2961.0 / 3011.2 | 20.00 | 17.9 | 2646.8 | 392.2 | +12.3% |
| 8192/1024/c8 | mixed C=4096, before readback fix | 2386.0 / 2592.5 / 5921.9 | 23.01 | 194.1 | 667.5 | 335.1 | -4.0% |
| 8192/1024/c8 | mixed C=4096 | 1115.6 / 1331.9 / 3241.3 | 20.10 | 196.1 | 246.4 | 387.6 | +11.0% |
| 8192/1024/c8 | mixed C=4096 shared proj | 1273.5 / 1530.9 / 3675.6 | 20.57 | 247.6 | 265.8 | 377.7 | +8.2% |
| 8192/1024/c16 | vanilla (stock A) | 3356.1 / 6042.8 / 6480.1 | 25.64 | 20.5 | 6145.9 | 607.1 |  |
| 8192/1024/c16 | stock + D5b | 3174.7 / 5622.6 / 6024.1 | 23.99 | 19.4 | 5680.5 | 647.1 | +6.6% |
| 8192/1024/c16 | mixed C=4096, before readback fix | 2453.7 / 7967.8 / 13009.0 | 30.41 | 675.1 | 680.9 | 498.7 | -17.8% |
| 8192/1024/c16 | mixed C=4096 | 1182.5 / 4268.7 / 6901.9 | 24.53 | 249.9 | 278.6 | 626.1 | +3.1% |
| 8192/1024/c16 | mixed C=4096 shared proj | 1243.9 / 4863.0 / 7659.2 | 25.06 | 255.3 | 265.3 | 613.7 | +1.1% |
| 8192/1024/c32 | vanilla (stock A) | 6672.1 / 11855.8 / 13085.2 | 41.38 | 30.8 | 12783.8 | 747.0 |  |
| 8192/1024/c32 | stock + D5b | 6182.4 / 10952.4 / 12069.5 | 39.18 | 31.9 | 11795.8 | 789.0 | +5.6% |
| 8192/1024/c32 | mixed C=4096, before readback fix | 1781.2 / 22181.8 / 27216.7 | 53.26 | 678.3 | 681.2 | 578.6 | -22.5% |
| 8192/1024/c32 | mixed C=4096 | 933.8 / 11729.0 / 14353.9 | 40.80 | 253.6 | 258.4 | 757.6 | +1.4% |
| 8192/1024/c32 | mixed C=4096 shared proj | 993.9 / 12780.5 / 15582.9 | 41.70 | 257.7 | 266.7 | 739.1 | -1.1% |

## 8192 / 1024, ragged attention (2026-12-17)

New host and arms. trn2.3xlarge, public vllm-neuron image 0.32.0.1.3.0 (SDK 2.34), TP4 LNC2, bf16,
max_model_len 9216, **max-num-seqs 8**, block size 32, decode context buckets [4096], batch buckets
[1, 2, 4, 8]. `vllm bench serve` random 8192/1024 `--ignore-eos`, one discarded warm pass per cell, then
8 x concurrency prompts. One server at a time; vanilla ran last, alone.

- **vanilla 0.32**: the image's own vllm-neuron, unmodified. Chunked prefill, 4096 batched tokens,
  token buckets [1024, 2048, 4096], default segmented prefill. Its c1/c8 tok/s (97.1 / 349.7) match the
  older vanilla rows above (97.5 / 349.1).
- **mixed ragged C=1024** (branch `mixed-fused-attn` f27dd9e): `mixed_ragged_attention`. One
  `ragged_attention` kernel runs the chunk rows and all decode rows in one loop between the shared
  projections. Chunk bucket 1024 only, prior buckets [2048, 8192], 4096 batched tokens, long-prefill
  threshold 1024. 18 mixed graphs. Every mixed graph ran under load; no recompile.

| conc | arm | TTFT p90 / p99 ms | TPOT p90 / p99 ms | ITL p90 / p99 ms | E2E p90 / p99 s | out tok/s | vs vanilla |
|---|---|---|---|---|---|---|---|
| 1 | vanilla 0.32 | 422.7 / 423.3 | 9.90 / 9.90 | 10.03 / 12.26 | 10.55 / 10.55 | 97.1 | |
| 1 | mixed ragged C=1024 | 1291.1 / 1291.7 | 9.33 / 9.33 | 9.47 / 11.76 | 10.83 / 10.83 | 94.6 | -2.6% |
| 4 | vanilla 0.32 | 1588.8 / 1592.8 | 14.70 / 14.70 | 13.71 / 15.93 | 15.46 / 15.46 | 265.0 | |
| 4 | mixed ragged C=1024 | 1278.6 / 3256.0 | 14.59 / 14.60 | 12.93 / 97.57 | 16.18 / 17.84 | 259.1 | -2.2% |
| 8 | vanilla 0.32 | 3162.3 / 3195.8 | 22.47 / 22.50 | 19.94 / 21.85 | 23.44 / 23.45 | 349.7 | |
| 8 | mixed ragged C=1024 | 1804.1 / 5939.2 | 21.43 / 21.45 | 17.66 / 99.66 | 23.54 / 27.62 | 358.0 | +2.4% |

Readings:

- Ragged mixed does not beat vanilla yet. It wins TPOT at every concurrency and tok/s at c8 (+2.4%),
  and loses tok/s at c1 and c4 and E2E p90/p99 everywhere.
- The loss is prefill. A lone prompt takes 4096-token steps as in vanilla, but each step is about 3x
  slower (TTFT 1291 vs 423 ms at c1). Under load the mixed step with a 1024 chunk is about 98 ms
  (ITL p99), so the prompt that arrives behind a running one waits longer (TTFT p99 3256 / 5939 ms).
- The split mixed C=4096 arm above beat vanilla by +11.0% at c8 with 4096 chunks. The next ragged run
  needs chunk bucket 4096, which also needs the runtime key-tile trip counts so the graph count stays small.
- Greedy text parity (16 real-text prompts of 1K to 8K tokens, 128 tokens each): 2 of 16 identical to
  vanilla, first divergence at tokens 7 to 110. Vanilla prefills in 4096 chunks and ragged in 1024
  chunks, so bf16 sums differ; two runs of the same mixed arm also diverged from token 11 at 2 layers.
  Text is coherent. This is not an accuracy gate; a logprob comparison is still needed.

Files: `bench/final/ragged32L_f27dd9e_*`, `bench/final/vanilla32L_vn0.32.0.1.3.0_*`.

Second ragged run, **mixed ragged C=4096**: same code, chunk bucket 4096, 4224 batched tokens (a 4096 chunk
next to 8 decodes), long-prefill threshold 4096, prior buckets [4096, 8192], token buckets
[1024, 2048, 4096, 4224]. 18 mixed graphs; every one ran under load; no recompile.

| conc | arm | TTFT p90 / p99 ms | TPOT p90 / p99 ms | ITL p90 / p99 ms | E2E p90 / p99 s | out tok/s | vs vanilla |
|---|---|---|---|---|---|---|---|
| 1 | mixed ragged C=4096 | 1358.7 / 1359.2 | 9.31 / 9.31 | 9.45 / 11.73 | 10.88 / 10.88 | 94.1 | -3.1% |
| 4 | mixed ragged C=4096 | 1526.8 / 2727.4 | 14.14 / 14.15 | 12.89 / 15.19 | 15.78 / 16.24 | 270.7 | +2.1% |
| 8 | mixed ragged C=4096 | 1719.0 / 4600.9 | 20.61 / 20.63 | 17.55 / 220.93 | 22.47 / 24.95 | 376.0 | +7.5% |

- C=4096 beats vanilla tok/s at c4 and c8 and TPOT at every concurrency; E2E p90 at c8 is 22.47 vs
  23.44 s. E2E p99 at c4/c8 and ITL p99 at c8 (221 ms, a decode token in a 4096-chunk step) are worse.
- c1 loses on prefill speed, not chunking: a lone prompt takes 4096-token steps as in vanilla (bucket
  counts), and a lone 4096-token prompt has TTFT 638 ms (one step, no prior) against about 211 ms per
  vanilla step. The fork's own stock arm prefilled 8192 whole in about 404 ms. The prefill path with
  segmented / prefix-flash buckets is the next gap.

Files: `bench/final/ragged32Lc4096_f27dd9e_*`.

Third ragged run, **mixed ragged C=4096 + first-seg flash** (ab44073): chunk bucket 4096 next to decodes,
8192 batched tokens and long-prefill threshold 8192 (a lone prompt prefills whole; the scheduler fix in
ab44073 allows a threshold above the chunk bucket), token buckets [1024, 2048, 4096, 8192],
`prefill_first_segment_flash` on (a prompt with no cached prefix runs flash attention with no prior
segment), prior buckets [4096, 8192].

| conc | arm | TTFT p90 / p99 ms | TPOT p90 ms | ITL p90 / p99 ms | E2E p90 / p99 s | out tok/s | vs vanilla |
|---|---|---|---|---|---|---|---|
| 1 | 8192 budget, no first-seg flash | 1297.1 / 1297.3 | 9.30 | 9.44 / 11.71 | 10.81 / 10.81 | 94.7 | -2.5% |
| 4 | 8192 budget, no first-seg flash | 1526.6 / 2670.4 | 14.12 | 12.87 / 15.24 | 15.68 / 16.37 | 271.2 | +2.3% |
| 8 | 8192 budget, no first-seg flash | 1670.6 / 4555.0 | 20.61 | 17.54 / 221.09 | 22.42 / 25.18 | 376.2 | +7.6% |
| 1 | + first-seg flash | 394.8 / 395.9 | 9.31 | 9.45 / 11.76 | 9.92 / 9.92 | 103.3 | +6.3% |
| 4 | + first-seg flash | 1525.4 / 1810.7 | 14.14 | 12.88 / 15.28 | 15.03 / 15.50 | 272.9 | +3.0% |
| 8 | + first-seg flash | 1310.1 / 3645.6 | 20.60 | 17.56 / 221.19 | 21.68 / 24.26 | 378.2 | +8.1% |

- Beats vanilla tok/s at c1, c4 and c8, and TTFT p90, TPOT p90 and E2E p90 at every concurrency.
  Worse: E2E p99 at c8 (24.26 vs 23.45 s, c4 about equal), ITL p99 at c8 (221 vs 22 ms: a decode token
  in a step with a 4096-token chunk).
- The c1 gap was the prefill graph, not chunking: every prefill graph carried a prior segment of at
  least 4096, so a prompt with no cache paid for a masked 4096-token prior (lone 8192 prompt 1289 ms in
  one step). With first-seg flash the same prompt takes 387 ms (4096: 186 ms).
- Greedy text parity (same 16 prompts as vanilla, 128 tokens): 4 of 16 identical, first divergence at
  tokens 7 to 91 on the others (C=1024 arm: 2 of 16). Text is coherent. Logprob comparison still needed.

Files: `bench/final/ragged32Lc4096fs_ab44073_*`, `bench/final/ragged32Lc4096b8k_ab44073_*`.

## 8192 / 1024, TP8, same config both arms, c1 to c64 (2026-12-18)

trn2.48xlarge, public image 0.32.0.1.3.0, TP8 (two chips) LNC2, bf16, max_model_len 9216, block 32,
max-num-seqs 64, 8192 batched tokens, KV cap fraction 0.42: 607,744 tokens (66 full requests) in both
arms, so no cell is KV bound. Ragged is 570239c: at TP8 each rank has one kv head, and both LNC2 cores
now split the chunk's q blocks (kernel 3.11 -> 1.76 ms at C=4096, prior 4096, B=8). Coherence checked
before the bench: 8 greedy chat prompts, 2 of them ~7800-token documents chunked next to decodes, all
answers correct.

| conc | vanilla tok/s | ragged tok/s | gain | TTFT p90 ms (van / rag) | TPOT p90 ms (van / rag) | ITL p99 ms (van / rag) |
|---|---|---|---|---|---|---|
| 1 | 148.8 | 163.9 | +10.1% | 285 / 273 | 6.45 / 5.84 | 6.6 / 6.0 |
| 2 | 249.0 | 279.0 | +12.1% | 531 / 616 | 7.77 / 6.91 | 7.7 / 6.7 |
| 4 | 401.9 | 420.9 | +4.7% | 1020 / 1423 | 9.68 / 9.08 | 9.1 / 8.3 |
| 8 | 619.2 | 624.5 | +0.9% | 2004 / 1077 | 12.65 / 12.42 | 11.2 / 154.8 |
| 16 | 829.1 | 795.9 | -4.0% | 3728 / 1104 | 18.80 / 19.40 | 15.6 / 193.8 |
| 32 | 1247.3 | 1160.5 | -7.0% | 7199 / 2255 | 24.71 / 26.76 | 18.2 / 196.0 |
| 64 | 1429.6 | 1357.5 | -5.0% | 14316 / 4542 | 43.12 / 46.17 | 29.7 / 199.4 |

Live system trace of the ragged server (rank 0, decode graphs only; the 524,288-event buffer filled
before any mixed step): decode step device time 10.13 / 14.96 / 17.38 / 27.89 ms at B = 8 / 16 / 32 / 64,
equal to the bench median ITL. The mixed step (ITL p99) is 155 to 199 ms and nearly flat in B. Vanilla
prefills an 8192 prompt in one ~270 ms step; ragged spends two ~195 ms mixed steps on it.

Files: `bench/final/s64tp8vanilla_*`, `bench/final/s64tp8ragged_*`, chart
`docs/images/ragged_vs_vanilla_tp8_c1-64.png`.

## 8192 / 1024, TP8, 8192-token chunk variant, c1 to c64 (2026-12-18, not kept)

Same box type, image, TP8 LNC2 config, KV cap and kernel (570239c) as the TP8 section above. Only the
chunk changes: largest mixed chunk 8192 (long_prefill_token_threshold 8192, max_num_batched_tokens
8320, batched-token buckets 1024 / 2048 / 4096 / 8192 / 8320), so one mixed step carries a whole
8192 prompt. Coherence: the same 8 greedy prompts give the same outputs as the 4096-chunk run.
1,016 requests, 0 failed. Vanilla column is the TP8 vanilla run above.

| conc | vanilla tok/s | ragged c8192 tok/s | gain | TTFT p90 ms (van / rag) | TPOT p90 ms (van / rag) | ITL p99 ms (van / rag) |
|---|---|---|---|---|---|---|
| 1 | 148.8 | 164.8 | +10.7% | 285 / 275 | 6.45 / 5.81 | 6.6 / 5.9 |
| 2 | 249.0 | 281.4 | +13.0% | 531 / 588 | 7.77 / 6.85 | 7.7 / 6.7 |
| 4 | 401.9 | 433.0 | +7.7% | 1020 / 1214 | 9.68 / 8.98 | 9.1 / 8.3 |
| 8 | 619.2 | 636.5 | +2.8% | 2004 / 1609 | 12.65 / 12.22 | 11.2 / 10.4 |
| 16 | 829.1 | 809.7 | -2.3% | 3728 / 1288 | 18.80 / 19.11 | 15.6 / 318.6 |
| 32 | 1247.3 | 1188.9 | -4.7% | 7199 / 2057 | 24.71 / 25.92 | 18.2 / 320.3 |
| 64 | 1429.6 | 1365.5 | -4.5% | 14316 / 4129 | 43.12 / 45.82 | 29.7 / 330.1 |

Result: throughput is higher than the 4096 chunk at every concurrency, but still below vanilla from
c16 up, and the mixed step grows from ~195 ms to ~320 ms (ITL p99). Vanilla's prefill_s8192 step is
~270 ms, so a c8192 mixed step costs ~50 ms more than the prefill it replaces, and the one decode
token it adds per sequence is worth ~17 ms of decode time. Kernel probe on the box, TP8 head shapes:
chunk 8192 with no prior, B=32 decodes is 2.34 ms per layer (~75 ms per step over 32 layers); the
causal FLOP floor is ~0.46 ms, so the chunk tiles run at ~20% of TE peak. Next lever: chunk-tile
speed inside the same ragged kernel. The flash kernel time inside prefill_s8192 is not measured yet.

Graph counts (x8 ranks): mixed_c8192_b2 / b4 / b8 / b16 / b32 / b64 = 360 / 496 / 416 / 1264 / 2288 /
4080, prefill_s8192 280.

Files: `bench/final/s64tp8c8k_570239c_tp8lnc2_*`.

## 8192 / 1024, same config both arms, c1 to c64 (2026-12-17)

trn2.3xlarge, public image 0.32.0.1.3.0, TP4 LNC2, bf16, max_model_len 9216, block 32. Both arms:
**max-num-seqs 64**, 8192 batched tokens, KV cap fraction 0.42 (9495 blocks, about 33 full requests),
batch buckets [1 ... 64]. `vllm bench serve` random 8192/1024 `--ignore-eos`, one discarded warm pass,
then 8 x concurrency prompts. One server at a time.

- **vanilla 0.32**: the image's own vllm-neuron, unmodified, token buckets [1024, 2048, 4096, 8192].
- **ragged** (branch `mixed-fused-attn` e87a01a): `mixed_ragged_attention`, chunk bucket 4096,
  long-prefill threshold 8192, decode folds capped at 3072 keys (fixes NCC_ILMM003 at B >= 48).

| conc | vanilla tok/s | ragged tok/s | gain | TTFT p90 ms (van / rag) | TPOT p90 ms (van / rag) | ITL p99 ms (van / rag) |
|---|---|---|---|---|---|---|
| 1 | 97.2 | 103.3 | +6.2% | 402 / 396 | 9.91 / 9.31 | 12.3 / 12.3 |
| 2 | 161.6 | 178.8 | +10.7% | 772 / 888 | 12.00 / 10.81 | 14.0 / 12.9 |
| 4 | 266.1 | 272.7 | +2.5% | 1533 / 1525 | 14.65 / 14.15 | 15.9 / 15.4 |
| 8 | 351.0 | 378.3 | +7.8% | 3116 / 1310 | 22.40 / 20.60 | 21.8 / 220.8 |
| 16 | 609.0 | 609.3 | 0.0% | 5991 / 1570 | 25.54 / 25.21 | 22.0 / 286.6 |
| 32 | 751.8 | 736.2 | -2.1% | 11691 / 3210 | 41.16 / 42.40 | 31.1 / 292.6 |
| 64 | 752.0 | 737.8 | -1.9% | 55285 / 45179 | 41.15 / 42.58 | 31.8 / 290.5 |

Median ITL (a plain decode step at that batch), vanilla / ragged: c16 20.03 / 18.76 ms, c32 29.97 /
28.92 ms. Ragged's decode steps are faster, but each mixed step costs more than a separate prefill plus a
decode step: about 8 ms per extra decode row in the mixed step against about 0.18 ms per row in the plain
decode graph. That is why the gain ends at c16 (inferred from step times; profile pending).

Files: `bench/final/s64vanilla_*`, `bench/final/s64ragged_*`, bucket counts
`bench/final/s64ragged_e87a01a_buckets.txt`, chart `docs/images/ragged_vs_vanilla_c1-64.png`
(`bench/final/plot_frontier.py`).

## 1024 / 512

| cell (ISL/OSL/conc) | arm | TTFT p50 / p90 / p99 ms | TPOT p90 ms | ITL p99 ms | ITL max ms | tok/s | tok/s vs vanilla |
|---|---|---|---|---|---|---|---|
| 1024/512/c16 | vanilla (stock A) | 452.3 / 784.1 / 849.8 | 13.78 | 13.0 | 806.8 | 1142.5 |  |
| 1024/512/c16 | stock + D5b | 429.2 / 729.9 / 794.4 | 13.03 | 12.1 | 748.1 | 1209.5 | +5.9% |
| 1024/512/c16 | mixed C=1024 | 181.0 / 569.9 / 911.1 | 12.55 | 60.2 | 61.3 | 1245.4 | +9.0% |
| 1024/512/c32 | vanilla (stock A) | 844.5 / 1471.8 / 1612.5 | 18.10 | 16.0 | 1575.5 | 1731.1 |  |
| 1024/512/c32 | stock + D5b | 816.4 / 1417.6 / 1548.7 | 16.63 | 14.5 | 1515.3 | 1880.4 | +8.6% |
| 1024/512/c32 | mixed C=1024 | 181.9 / 1537.3 / 1877.9 | 16.59 | 60.4 | 61.3 | 1854.6 | +7.1% |
| 1024/512/c64 | vanilla (stock A) | 1809.9 / 14128.7 / 14413.8 | 25.70 | 22.6 | 2144.4 | 1633.2 |  |
| 1024/512/c64 | stock + D5b | 1738.3 / 13145.8 / 13422.0 | 23.83 | 21.2 | 2046.5 | 1758.8 | +7.7% |
| 1024/512/c64 | mixed C=1024 | 8765.7 / 9821.0 / 10509.2 | 16.70 | 60.3 | 62.0 | 1873.9 | +14.7% |
| 1024/512/c128 | vanilla (stock A) | 27283.9 / 28554.8 / 28856.9 | 25.78 | 23.0 | 2138.8 | 1631.7 |  |
| 1024/512/c128 | stock + D5b | 25327.1 / 26542.3 / 26846.7 | 23.92 | 21.4 | 2067.2 | 1758.2 | +7.8% |
| 1024/512/c128 | mixed C=1024 | 26064.5 / 26390.5 / 27775.5 | 16.70 | 60.4 | 62.3 | 1882.7 | +15.4% |

## Readings

- 8192/1024 at TP8 (not KV bound), ragged 570239c vs vanilla: +10.1%, +12.1%, +4.7%, +0.9% (c1 to c8),
  -4.0%, -7.0%, -5.0% (c16, c32, c64) tok/s. The loss comes from prefilling each prompt as two 4096-token
  mixed steps (~390 ms) instead of one 8192-token step (~270 ms).
- 8192/1024 at the same config (64 seqs, 8192 budget), ragged e87a01a vs vanilla: +6.2% (c1), +10.7% (c2),
  +2.5% (c4), +7.8% (c8), 0.0% (c16), -2.1% (c32), -1.9% (c64) tok/s. TTFT p90 3.8x better at c16; ITL p99
  about 290 ms vs 22 to 32 ms from c8 up.
- 8192/1024, mixed C=4096 vs vanilla: +3.4% (c4), +11.0% (c8), +3.1% (c16), +1.4% (c32) tok/s. TTFT p50
  at c32 934 ms vs 6672 ms; max ITL about 250 ms vs 1.3 to 12.8 s. Against stock + D5b (same decode kernel,
  no mixing) it is -2.3%, -1.2%, -3.2%, -4.0%: the throughput gain over vanilla is the D5b kernel, and
  mixing pays for itself while removing the prefill stalls.
- 8192/1024/c1 has no mixed step (one request in flight). The c1 cells of the fixed m4k and m4ks arms ran
  while other servers compiled on the same host: TPOT p50 is 9.3 ms (as stock + D5b) but p90 is about
  17 ms, and the same arm before the fix measured 102.6 tok/s on a quiet host. A quiet-host rerun is pending.
- Readback fix (e3fd754): per-layer cost of a continuation chunk (C=4096 after a 4096 prior), from 2-layer
  vs 4-layer TTFT slopes, fell from about 27 ms to 6.6 ms, the cost of a first chunk. c32 went from 578.6 to
  757.6 tok/s.
- Remaining cost: the decode rows add about 1 ms per layer to a 7 ms chunk step, about one decode step's
  time, because their attention runs after the chunk attention instead of during it (usmith issue 40). A
  fused chunk + decode-row attention kernel is the next kernel work.
- Shared projections cost 2 to 3% tok/s against the split path: the decode rows lose the fused decode
  kernel (its QKV projection and K/V write) for the decode attention core on precomputed QKV, and the probe
  slopes show the shared step 2 to 5 ms per layer slower per chunk.
- Live KV: the vendored decode kernel (attention_tkg_live.py) uses 512 to 2048-token flash tiles so its
  dynamic early exit stops at the longest live context; nkilib's 8K tiles cannot at these buckets. On the
  shared path it is 0.5 to 1 ms per layer faster than without at an 8100-token probe. At 8192/1024 every live
  context is 8192 to 9216 tokens, so the bound on its gain is small.
- 1024/512: mixed C=1024 beats vanilla by 7 to 15% tok/s and cuts max ITL from 0.8 to 2.1 s to 62 ms.
  Against stock + D5b it is +3.0% (c16), -1.4% (c32), +6.5% (c64), +7.1% (c128).

## Ragged kernel at TP8: the two cores balanced (2026-12-18, branch ragged-core-balance)

Profile of 570239c at chunk 8192, no prior, TP8 shapes: core 0 ran 2139 us, core 1 1823 us. The
difference is the decode tile: one tile (up to 32 decodes, padded to the context bucket) runs on core
0, while the chunk q blocks were split evenly, so core 1 waited ~300 us. Within each core, DMA was
hidden under compute (some compute engine busy 90 to 100% of the time after the first tenth).
Change: q blocks go longest first to the core with the least work, a core's decode tiles counted as
starting work (DEC_KEY_COST = 10 chunk (row, key) pairs per decode (row, key) pair, from the profile).

Kernel time per call, device probe on trn2, TP8 head shapes (4 q heads, 1 kv head), same box and
inputs both arms, error vs fp32 reference identical:

| chunk | prior | decodes | context | 570239c ms | balanced ms | change |
|---|---|---|---|---|---|---|
| 8192 | 0 | 1 | 9216 | 2.343 | 2.181 | -6.9% |
| 8192 | 0 | 32 | 9216 | 2.339 | 2.187 | -6.5% |
| 4096 | 0 | 32 | 9216 | 1.018 | 0.898 | -11.8% |
| 4096 | 4096 | 8 | 9216 | 1.756 | 1.626 | -7.4% |
| 4096 | 4096 | 64 | 9216 | 1.867 | 1.877 | +0.5% (two decode tiles, already even) |
| 1024 | 0 | 32 | 2048 | 0.284 | 0.254 | -10.6% |

Tried and not kept (same probe, chunk 8192, 32 decodes): chunk P^T by DMA transpose for all 4 heads
2.51 ms, for 2 heads 2.32 ms (engine work drops, but the kernel becomes wait-bound); smaller chunk
folds of 8 / 12 / 16 key tiles 2.42 to 2.81 ms. Reference: nkilib attention_cte (the vanilla prefill
kernel) takes 1.21 ms at chunk 8192 with no decodes; the remaining gap is its diagonal-only masking
and its pipelined tile schedule.

Simulator: 49 kernel tests pass. Serving coherence (TP8, 8192 chunk, same 8 greedy prompts): same
answers as 570239c. No serving bench yet on this branch.
