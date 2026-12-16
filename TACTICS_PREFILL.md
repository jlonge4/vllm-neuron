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
| P6 | Fix 2: prefix flash attention (`prefill_prefix_flash`): gather the cached prefix from the paged cache in XLA at block granularity, then one attention_cte pass with k_prior/v_prior, prior_used_len = cached length, static prior bucket per graph | kernel call structure | Removes attention_segmented_cte, attention_reduce and fused_segmented_attention from a continuation chunk | attention region of a continuation chunk (prefix 896, 896 rows) about 925 to about 270 us per layer (-650, range -550 to -700); about 390 + 40 us at prefix 3072 | 36 us (attention, 128 TF/s); about 72 us under the 50% activity throttle | mixed continuation at prefix 896: attention region 853 to 190 us (-663), step -656 us/layer; prefill continuation -430 (896) and -390 (3072) us/layer from the layer partition | bf278cb05482 / 2eda1dcdb8ad (prefill, prior 896); d0bfbb1069cc / 4b0cc318b2c6 (mixed, prior 896) | Kept. 32L gates pass (leak 100/100, GSM8K 0.732). Branch fix2; results below |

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

## P6 device results: Fix 2 at 2 and 4 layers (fix2 235958c against combined-v1 62306dc)

Setup: C=896 mixed chunk with SP, `prefill_first_segment_flash`, prefill bucket 1024, segment bucket 1024 (base),
prior buckets [896, 3072] (fix2), decode buckets [4, 8], max_model_len 4096. Prefix caching gives an exact prefix:
a cached prefix P (896 or 3072 tokens) plus a fresh 896-token chunk. Mixed steps run next to 4 decode rows (B=4).
Times are rank-0 nc_exec_running medians from the system trace, n=8. Per layer is (L4 - L2) / 2.

| step | prefix | base L2 / L4 us | fix2 L2 / L4 us | base per layer | fix2 per layer | change per layer |
|---|---|---|---|---|---|---|
| mixed continuation | 896 | 5631 / 10024 | 4231 / 7311 | 2196 | 1540 | -656 |
| mixed continuation | 3072 | 5421 / 9580 | 4509 / 7866 | 2080 | 1679 | -401 |
| prefill continuation | 896 | 4747 / 8584 | 3941 / 6758 | 1918 | 1409 | -509 |
| prefill continuation | 3072 | 4940 / 9050 | 4466 / 7351 | 2055 | 1443 | -612 |

The (L4 - L2) / 2 medians move by about 100 us per layer between runs on this shared host. A repeat run of the
prefill continuation (n=16, fresh servers, cached NEFFs) gave -380 (896) and -383 (3072). The device profile
partition below is the per-layer number to use. It agrees with the mixed row at 896 (-663 against -656).

Layer-1 attention region (end of the qkv kernel to the start of the o_proj kernel) from the L2 device profiles, rank 0,
pcore 0. It is an exact partition: NKI kernel > XLA > semaphore wait > idle.

| step, prefix | base window us | base parts | fix2 window us | fix2 parts |
|---|---|---|---|---|
| mixed, 896 | 853 | segmented 390, attention_cte 193, idle 80, semaphore 79, xla 48, reduce 43, fused 20 | 190 | attention_cte 127, prefix gather (xla) 27, xla 20, idle 8, semaphore 3 |
| prefill, 896 | 620 | attention_cte 242, segmented 188, semaphore 71, xla 44, reduce 43, idle 17, fused 15 | 187 | attention_cte 128, prefix gather 30, xla 22, idle 6, semaphore 1 |
| prefill, 3072 | 722 | attention_cte 405, segmented 157, semaphore 60, xla 54, idle 34, fused 12 | 330 | attention_cte 279, prefix gather 26, idle 10, xla 9, semaphore 2 |

The whole layer 1 partition (end of the layer-0 o_proj to the end of the layer-1 o_proj) gives prefill 896 1866 to
1437 us (-429) and prefill 3072 1961-1973 to 1576-1579 us (-390). The part outside the attention window changes
by about 0 (o_proj float +20, idle -23, o_proj tensor_io -7). Base at prefix 3072 is cheaper than at 896 in the
segmented kernel because 96 blocks is a multiple of 16, so the K load takes the DMA-transpose gather path.

Prediction against measured: attention region 925 to 270 predicted at prefix 896 (-650). Measured mixed 853 to 190
(-663). At prefix 3072, 430 was predicted and 330 measured.

NEFF code hash (sha256 of the NEFF payload without debug_info) and static instruction counts, L2:

| graph | base hash, instructions | fix2 hash, instructions |
|---|---|---|
| decode | 2ba1d57d1b36, 44435 | 2ba1d57d1b36, 44435 (same) |
| prefill first segment | c2d2713020ee, 75764 | c2d2713020ee, 75764 (same) |
| mixed first segment | 30fea3b1ccc1, 80891 | 30fea3b1ccc1, 80891 (same) |
| prefill continuation | bf278cb05482, 110907 (kv1024) | 2eda1dcdb8ad, 81078 (prior 896); 887fa00ddadf, 87815 (prior 3072) |
| mixed continuation | d0bfbb1069cc, 116119 (kv1024) | 4b0cc318b2c6, 85076 (prior 896) |

## P6 at 32 layers: graphs, compile time and gates (fix2 235958c against combined-v1 62306dc)

Config for both arms: C=896 mixed chunk with SP, `prefill_first_segment_flash`, prefill buckets [512, 1024], segment
bucket 1024, decode buckets [1, 2, 4, 8], decode context bucket 2048, max_model_len 4096, max-num-batched-tokens
1024, long-prefill threshold 896, no prefix caching. fix2 adds `prefill_prefix_flash` with prior buckets
[896, 1792, 2688, 3584]. These are the chunked prefixes that occur with an 896 chunk below 4096 tokens.

| item | combined-v1 | fix2 |
|---|---|---|
| prefill graphs | 4 (2 buckets x {kv1024, flash}) | 10 (2 buckets x {4 priors, flash}) |
| mixed graphs | 8 (4 decode targets x {first segment, segmented}) | 20 (4 decode targets x {first segment, 4 priors}) |
| decode graphs | 8 | 8 |
| total graphs | 20 | 38 (+18) |
| graph extraction, compile and warmup | 1432 s | 2566 s (+1134 s) |

The two builds compiled at the same time on the same 48 compile CPUs, so each time is an upper bound.
With the default prior buckets (multiples of the mixed chunk up to max_model_len - 1), fix2 would also compile the
4480 bucket: 2 more prefill graphs and 4 more mixed graphs.
In serving, the mixed continuation graphs run at every prior (mixed_c896_b4: kv896 1120, kv1792 792 and kv2688 332
executions during the gates).

| gate | result |
|---|---|
| leak test: 100 prompts of 1100 to 3500 tokens at c=1 next to 4 running decodes, two different filler sets, first-token top-5 logprobs | fix2 100/100 bit-identical; combined-v1 100/100 |
| parity, 100 natural-language prompts, fix2 vs combined-v1, identical sequences | c4 24/100, c8 22/100 (combined-v1 against its own repeat at c4: 37/100) |
| T4: combined-v1 top-2 margin at the first divergent token | c4: 76 points, median 0.125, max 0.375, 1 above 0.25; c8: 78 points, median 0.125, max 0.375, 2 above 0.25 |
| GSM8K n=250, 5-shot, greedy, max_tokens 400 | fix2 0.732, combined-v1 0.732 (stock 95% interval 0.686 to 0.794) |

combined-v1 is not repeatable against itself (37/100 identical at c4), because the batch composition of a mixed step
depends on the request timing. The fix2 identical counts and margins are in the range of the earlier mixed arms
(18 to 24 of 100, max margin 0.438 to 0.500).
The JSONs are in `bench/fix2/`. They hold GSM8K accuracy with the correct item indices and the T4 rows, without texts.

Predicted against measured, 32-layer continuation chunk at prefix 896: -650 us/layer predicted, about -21 ms per
step; measured -656 to -663 us/layer, so about -21 ms per mixed continuation step.
