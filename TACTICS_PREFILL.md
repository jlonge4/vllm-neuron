# Prefill (CTE) layer: tactics log

Every prefill direction, kept or dropped, with its prediction, floor, measured result and basis.

Setup for all rows unless noted:
- Model: NousResearch/Hermes-3-Llama-3.1-8B (Llama-3.1-8B shapes), bf16, TP4, LNC2, block size 32.
- Hardware: trn2.48xlarge, one device (4 LNC2 cores) per run, SDK 2.34, vllm 0.32.0, V2 Neuron model runner.
- Isolation graph: 2-layer prefill_s1024 (`--hf-overrides num_hidden_layers=2`), prefill bucket 1024,
  segment bucket 1024 unless noted. Timing: rank-0 nc_exec_running from the system trace, 12 prefills after
  3 warmups, load below 40 and no compile running on the host.
- Floors use the measured sustained PE roof of 128 TF/s bf16 per rank (158 x 13/16 power throttle; see
  methodology/hw/trn2.md in the harness repo) and 622 GB/s HBM per rank.

## Baseline attribution (P0), layer 1 of the 2-layer NEFF, rank 0, pcore 0

Exact partition of the 1485 us layer (every 0.1 us goes to one class: NKI kernel > collective > XLA
compute > semaphore wait > idle). Measured on base NEFF 494494fc (this setup); the earlier vn profile
(NEFF 3c7b4c69) gives 1481 us with the same split.

| region | measured us | floor us (128 TF/s) | gap us | main cause |
|---|---|---|---|---|
| attention (qkv end to o_proj start) | 231 | 34 | 197 | segmented attention on a first segment; about 100 us of semaphore waits around the custom call |
| 4 collectives (AG, RS, AG, RS) with trigger idle | 249 | 161 serial, 0 overlapped | 88 to 249 | strict data dependence; no independent work to overlap |
| XLA RMSNorm and residual adds | 54 | 7 | 47 | XLA norm reduces on the Tensor engine |
| MLP CTE | 742 | 710 | 32 | at 96% of the throttled roof (power_1 13/16 for the whole kernel) |
| o_proj CTE | 85 | 67 | 18 | |
| qkv CTE | 113 | 101 | 12 | |

## Directions

| id | direction | class | mechanism | predicted | floor | measured | NEFF (base / new) | outcome |
|---|---|---|---|---|---|---|---|---|
| P1 | D1: first-segment prefill on the flash path (attention_cte plus paged K/V write) instead of segmented (`prefill_first_segment_flash`) | between | No segmented custom call and its barriers when the step has no cached prefix | attention region 231 to about 100 us, about -130 us per layer | 34 us (attention) | 2-layer exec median 4251 to 3798 us (p10 4011 to 3735); layer 1 1484.5 to 1378.8 us; attention region (attention_cte + segmented + fused_segmented + semaphore) 211.7 to 105.5 us; XLA model.py +30 us (paged K/V write) | 494494fc / 3a00bccd | Speed kept; parity gate not met (one point over the limit, see below). Code d681e95, f12c9fa, 180d312, flag off by default |
| P2 | D3a: post-attention RMSNorm inside the stock MLP CTE kernel | kernel | Norm on the gathered rows inside the PE-bound kernel; one XLA norm and its boundary leave the layer | -15 to -25 us per layer | 7 us (norm) | 2-layer median 4064 us (p10 4001), inside spread; layer 1 1485 to 1523 us: the kernel norm path adds mlp_cte_basic_norm 31, tensor_io +26 and a PE transpose +16 as a serial prologue | 494494fc / 7d2e0b83 | Dropped. Redesign (gamma on the DMA-transposed x^T tiles, 1/rms as the PSUM-eviction scale) not built |
| P3 | D3b: D3a plus the input RMSNorm inside qkv_cte | kernel | Same for the pre-attention norm | a further -15 to -25 us per layer | 7 us (norm) | not run | | Not run (D3a dropped first) |
| P4 | D2: all-reduce instead of RS+AG, full-row residual, norms fused | between | Half the collectives, no SP | about -65 us per layer against SP plus D3 only if the residual adds also leave XLA; about 0 otherwise | | not built | | Parked by coordinator decision (SP plus D3 chosen for prefill and mixed) |
| P5 | Row-chunked collective pipelining at XLA level (K=2) | between | AG(k+1) and RS(k) overlap MLP(k) | about -10 us per layer net | | analysis only | | Not built: predicted gain below spread |
| P6 | Fix 2: prefix flash attention (`prefill_prefix_flash`): gather the cached prefix from the paged cache in XLA at block granularity, then one attention_cte pass with k_prior/v_prior, prior_used_len = cached length, static prior bucket per graph | kernel call structure | Removes attention_segmented_cte, attention_reduce and fused_segmented_attention from a continuation chunk | attention region of a continuation chunk (prefix 896, 896 rows) about 925 to about 270 us per layer (-650, range -550 to -700); about 390 + 40 us at prefix 3072 | 36 us (attention, 128 TF/s); about 72 us under the 50% activity throttle | not compiled (boxes stopped) | | Code and CPU tests in 1213b00; device measurement pending |

## P6 attribution: continuation chunk (mixed step, prefix 896, 896 rows) vs first chunk, layer 1

Window: end of the pre-qkv all_gather to the start of the o_proj reduce_scatter. Continuation 1212 us, first
chunk 484 us.

| part | continuation us | first chunk us |
|---|---|---|
| attention_segmented_cte | 428 | 0 |
| attention_cte (active plus partial prior call) | 161 | 98 |
| attention_reduce | 51 | 0 |
| fused_segmented_attention | 34 | 0 |
| semaphore wait | 106 | 17 |
| idle | 145 | 67 |

Cause: 370 of the 428 us are Sync-engine DMAs in load_kv_cache, one per 32-token block per KV head. V takes
the small-block path (240 DMAs at 0.63 us plus a 0.30 us TENSOR_LOAD each). K takes the per-block dma_copy
plus nc_transpose fallback (112 DMAs) because 28 blocks is not a multiple of 16, so the DMA-transpose gather
path is off. That is about 13 GB/s effective against 622 GB/s. attention_reduce is 84 small serial DMAs.

Graph cost of P6: one prefill graph per (token bucket, prior bucket). The default prior buckets are the
multiples of the largest prefill bucket up to max_model_len - 1. The stock chunked config (token buckets
512 and 1024, max_model_len 4096) goes from 2 segmented graphs (plus 2 flash graphs with P1) to 2 x 4 prior
graphs plus 2 flash graphs. For max_model_len 9216 with an 896 chunk, the k*C buckets give 11 prior buckets
per token bucket. A capped list (1, 2, 4, 8 and 11 x C) gives 5, and at the worst prefix (3585 tokens in
the 7168 bucket) the attention cost rises about 1.9x. Compile times are not measured yet.

Fallback if the static prior bucket is too costly: vendor attention_segmented_cte and replace the per-block
K/V loads with one indirect gather per tile (predicted about -450 us per layer; reduce and fused parts stay).

## P1 parity: 100 prompts, full 32-layer model, stock chunked config (MNBT 1024, segment 1024)

Prompt file md5 65b58fc0 (the mixed-agent set), greedy, 256 output tokens; base 63d3927 against 180d312 with
`prefill_first_segment_flash`.

| check | c4 | c8 |
|---|---|---|
| base vs base repeat | 100/100 identical | 100/100 identical |
| base vs D1 | 15/100 identical | 16/100 identical |

T4 (base top-2 margin at each first divergence, from the base server alone, 88 distinct points): median
0.125, 87 of 88 at or below 0.25. One point fails: prompt 66 (2512 tokens), output token 0, base margin 0.375
('#' -1.010 against 'Tutorial' -1.385). Stock is deterministic here, so every divergence comes from D1. The
first chunk runs flash attention with the XLA paged K/V write instead of segmented attention with the
in-kernel K/V write, and that changes the K/V the later chunks read. Not yet checked: whether the bf16 values
in the cache differ between the two write paths (the likely cause at token 0).
