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
