# Benchmark results

All runs use `vllm bench serve` with random prompts, OSL 512 and `--ignore-eos` on trn2.3xlarge at TP4 LNC2.
The model is NousResearch/Hermes-3-Llama-3.1-8B. It has the same architecture and shapes as Llama-3.1-8B and
substitutes for it here. Per-request detail arrays were dropped from the JSON files to keep them small.

| prefix | arm |
|---|---|
| stockA | stock chunked prefill off, prefill buckets up to 4096 |
| stockB | stock chunked prefill, 1024-token chunks |
| mixed512 | mixed batching, chunk 512, before the attention fix |
| mixedsm | mixed batching, size-matched chunks [1024, 4096], before the attention fix (1c0f41f) |
| mixedf1 | mixed batching, size-matched chunks [1024, 4096], first-segment chunks on the stock prefill attention (7d9c16a) |

`parity2_*.json` hold the 2-prompt greedy outputs (ISL 1024 and 3500, 512 tokens) compared against stockB.
`*_buckets.txt` hold the bucket counters at the end of each run.

`final/` holds the final four-arm runs reported at the end of `TACTICS.md`: stockA_31403d8, stockB_31403d8, mixedf1m_7d9c16a,
mixed896sp_c182df8, comb1_f8c2df0 (bench3, ISL 1024 and 3500), and stockAhc_31403d8, mixedhc_fb0ae33, mixedhc1k_fb0ae33,
comb1hc_f8c2df0 (high-concurrency matrix), plus the GSM8K summaries. The file name carries the commit sha of each arm.
