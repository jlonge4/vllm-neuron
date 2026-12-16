# Mixed batching (mixed-lean) vs stock vllm-neuron

Model NousResearch/Hermes-3-Llama-3.1-8B (Llama-3.1-8B shapes), trn2, TP4 LNC2, bf16, max_model_len 9216,
max-num-seqs 128, block size 32, `vllm bench serve` random prompts with `--ignore-eos`. Both arms ran on the same
trn2.48xlarge host with the same bench CPU share gate.

- **stock A**: upstream vllm-neuron 31403d8, no chunked prefill, prefill buckets [512 ... 8320],
  decode B [1 ... 128], decode context buckets [2048] + 9216. 22 graphs.
- **mlean**: branch `mixed-lean`. Chunked prefill C=1024 with mixed steps (prefill chunk + all running decodes
  in one graph), sequence-parallel mixed step, flash attention over the cached prefix, fused decode RMSNorm.
  Mixed decode rows {8, 32, 128}, prefix priors {2048, 4096, 9216}. 44 graphs (16 decode, 4 prefill, 24 mixed).
  KV cap fraction 0.42.
- **stock+D5b**: stock A plus the fused decode RMSNorm (D5b, branch `stock-d5b`), so the mlean vs stock+D5b
  column isolates mixed batching. Same config and graphs as stock A.

Gates (leak, GSM8K n=250, long-prompt logprob parity vs stock A): **pending**.

| cell (ISL/OSL/conc) | arm | TTFT p50 / p90 / p99 ms | TPOT p90 ms | ITL p99 ms | ITL max ms | tok/s | tok/s vs stock+D5b |
|---|---|---|---|---|---|---|---|
| 1024/512/c16 | stock A | 452.3 / 784.1 / 849.8 | 13.78 | 13.0 | 806.8 | 1142.5 |  |
| 1024/512/c16 | stock+D5b | running | | | | | |
| 1024/512/c16 | mlean | 181.0 / 569.9 / 911.1 | 12.55 | 60.2 | 61.3 | 1245.4 |  |
| 1024/512/c32 | stock A | 844.5 / 1471.8 / 1612.5 | 18.10 | 16.0 | 1575.5 | 1731.1 |  |
| 1024/512/c32 | stock+D5b | running | | | | | |
| 1024/512/c32 | mlean | 181.9 / 1537.3 / 1877.9 | 16.59 | 60.4 | 61.3 | 1854.6 |  |
| 1024/512/c64 | stock A | 1809.9 / 14128.7 / 14413.8 | 25.70 | 22.6 | 2144.4 | 1633.2 |  |
| 1024/512/c64 | stock+D5b | running | | | | | |
| 1024/512/c64 | mlean | 8765.7 / 9821.0 / 10509.2 | 16.70 | 60.3 | 62.0 | 1873.9 |  |
| 1024/512/c128 | stock A | 27283.9 / 28554.8 / 28856.9 | 25.78 | 23.0 | 2138.8 | 1631.7 |  |
| 1024/512/c128 | stock+D5b | running | | | | | |
| 1024/512/c128 | mlean | 26064.5 / 26390.5 / 27775.5 | 16.70 | 60.4 | 62.3 | 1882.7 |  |
| 8192/1024/c1 | stock A | 401.0 / 404.6 / 406.7 | 9.88 | 10.3 | 12.5 | 97.5 |  |
| 8192/1024/c1 | stock+D5b | running | | | | | |
| 8192/1024/c1 | mlean | 1530.5 / 1534.0 / 1539.8 | 9.34 | 9.5 | 11.1 | 92.4 |  |
| 8192/1024/c4 | stock A | 961.6 / 1628.5 / 1650.8 | 14.81 | 14.1 | 1267.2 | 263.8 |  |
| 8192/1024/c4 | stock+D5b | running | | | | | |
| 8192/1024/c4 | mlean | running | | | | | |
| 8192/1024/c8 | stock A | 1770.6 / 3184.6 / 3245.5 | 22.50 | 20.2 | 2887.3 | 349.1 |  |
| 8192/1024/c8 | stock+D5b | running | | | | | |
| 8192/1024/c8 | mlean | running | | | | | |
| 8192/1024/c16 | stock A | 3356.1 / 6042.8 / 6480.1 | 25.64 | 20.5 | 6145.9 | 607.1 |  |
| 8192/1024/c16 | stock+D5b | running | | | | | |
| 8192/1024/c16 | mlean | running | | | | | |
| 8192/1024/c32 | stock A | 6672.1 / 11855.8 / 13085.2 | 41.38 | 30.8 | 12783.8 | 747.0 |  |
| 8192/1024/c32 | stock+D5b | running | | | | | |
| 8192/1024/c32 | mlean | running | | | | | |
