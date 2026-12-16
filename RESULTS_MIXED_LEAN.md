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
  Kernels: SP mixed step, flash attention over the cached prefix (Fix 2), fused decode RMSNorm (D5b).
  40 graphs. KV cap fraction 0.42.
- **mixed C=1024**: same code with 1024-token chunks (the 1024/512 pick). 44 graphs.

Gates (leak bit-identical, GSM8K n=250 inside the vanilla 95% interval, long-prompt logprob parity): **leak 62/62 and 63/63 valid probes bit-identical; GSM8K n=250 mixed C=1024 0.732 vs vanilla 0.740 (inside the 95% interval 0.686 to 0.794); long-prompt logprob parity not run yet**.

## 8192 / 1024

| cell (ISL/OSL/conc) | arm | TTFT p50 / p90 / p99 ms | TPOT p90 ms | ITL p99 ms | ITL max ms | tok/s | tok/s vs vanilla |
|---|---|---|---|---|---|---|---|
| 8192/1024/c1 | vanilla (stock A) | 401.0 / 404.6 / 406.7 | 9.88 | 10.3 | 12.5 | 97.5 |  |
| 8192/1024/c1 | stock + D5b | 392.7 / 397.9 / 402.8 | 9.29 | 9.6 | 29.5 | 103.5 | +6.2% |
| 8192/1024/c1 | mixed C=4096 | 427.9 / 431.2 / 435.7 | 9.34 | 9.6 | 15.9 | 102.6 | +5.3% |
| 8192/1024/c4 | vanilla (stock A) | 961.6 / 1628.5 / 1650.8 | 14.81 | 14.1 | 1267.2 | 263.8 |  |
| 8192/1024/c4 | stock + D5b | 935.1 / 1475.4 / 1484.8 | 13.95 | 13.3 | 1101.2 | 279.2 | +5.8% |
| 8192/1024/c4 | mixed C=4096 | 1953.6 / 2584.5 / 2747.1 | 15.20 | 13.1 | 667.3 | 249.2 | -5.5% |
| 8192/1024/c8 | vanilla (stock A) | 1770.6 / 3184.6 / 3245.5 | 22.50 | 20.2 | 2887.3 | 349.1 |  |
| 8192/1024/c8 | stock + D5b | 1671.8 / 2961.0 / 3011.2 | 20.00 | 17.9 | 2646.8 | 392.2 | +12.3% |
| 8192/1024/c8 | mixed C=4096 | 2386.0 / 2592.5 / 5921.9 | 23.01 | 194.1 | 667.5 | 335.1 | -4.0% |
| 8192/1024/c16 | vanilla (stock A) | 3356.1 / 6042.8 / 6480.1 | 25.64 | 20.5 | 6145.9 | 607.1 |  |
| 8192/1024/c16 | stock + D5b | 3174.7 / 5622.6 / 6024.1 | 23.99 | 19.4 | 5680.5 | 647.1 | +6.6% |
| 8192/1024/c16 | mixed C=4096 | 2453.7 / 7967.8 / 13009.0 | 30.41 | 675.1 | 680.9 | 498.7 | -17.8% |
| 8192/1024/c32 | vanilla (stock A) | 6672.1 / 11855.8 / 13085.2 | 41.38 | 30.8 | 12783.8 | 747.0 |  |
| 8192/1024/c32 | stock + D5b | 6182.4 / 10952.4 / 12069.5 | 39.18 | 31.9 | 11795.8 | 789.0 | +5.6% |
| 8192/1024/c32 | mixed C=4096 | 1781.2 / 22181.8 / 27216.7 | 53.26 | 678.3 | 681.2 | 578.6 | -22.5% |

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

- 1024/512: mixed C=1024 beats vanilla by 7 to 15% tok/s and cuts max ITL from 0.8 to 2.1 s to 62 ms. Against
  stock + D5b (same decode kernels, no mixing) it is +3.0% at c16, -1.4% at c32, +6.5% at c64, +7.1% at c128,
  so most of the c16/c32 tok/s gain is D5b; the ITL tail gain is all mixing.
- 8192/1024: D5b alone gives +6 to +12%. Mixed C=4096 loses tok/s at c >= 4 (c32: 579 vs 747). It cuts
  TTFT p50 at c16/c32 and max ITL from 6 to 13 s to about 680 ms.
- Why C=4096 loses (2-layer vs 4-layer TTFT slopes, ms per layer): prefill-only 4096 6.2; mixed first chunk
  C=4096 at B=8 6.95, at B=31 7.35 (decode rows add about 37 ms per step at 32 layers); mixed continuation
  chunk (C=4096 after a 4096 prefix, Fix 2 prefix flash) about 27. The continuation's prefix attention is
  about 50x its FLOP time; that is the first fix. The decode-row cost (usmith issue 40) is second.
- The mixed step is one NEFF per (chunk, decode rows, context, prior), but its chunk and decode-row
  attention run as two kernels in sequence with separate QKV / o_proj weight reads. A single varlen
  attention pass over chunk and decode rows is the planned kernel work.
