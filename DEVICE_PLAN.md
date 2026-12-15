# Device plan: mixed batching for Llama-3.1-8B on trn2.3xlarge

This plan runs the device checks for `neuron_config.mixed_batching` on branch
`mixed-batching`. With mixed batching on, one model step runs one prefill chunk
of up to C tokens and all running decode rows. Nothing below has run on a
device yet. The CPU tests are listed at the end.

## 0. Setup

All arms use the same commit, compiler and weights. They also share
`max_model_len` 4096, block size 32 and `max_num_seqs` 8. Async scheduling and
greedy on-device sampling stay on, and prefix caching stays off.

```bash
git clone -b mixed-batching https://github.com/jlonge4/vllm-neuron.git
cd vllm-neuron
python -m venv .venv && . .venv/bin/activate
pip install -e .            # pins vllm==0.32.0 and the Neuron packages
git rev-parse HEAD          # record in every result file

export MODEL=meta-llama/Llama-3.1-8B-Instruct    # or a local copy of it
export RESULTS=$PWD/results && mkdir -p "$RESULTS"
```

The options below are shared by every arm.

```bash
COMMON=(--tensor-parallel-size "$TP" --max-model-len 4096 --max-num-seqs 8
        --block-size 32 --dtype bfloat16 --no-enable-prefix-caching
        --async-scheduling --port 8000)
```

### TP and LNC

The design names TP4 at LNC2 as stock's best layout. That layout uses all 8
physical cores of the Trainium2. The plugin default is LNC1. Section 1 times
stock at TP4 LNC2 and at TP8 LNC1. If TP8 LNC1 is faster for stock, run every
arm at TP8 LNC1. Both arms always use the same layout.

```bash
# TP4 at LNC2 (default plan)
export TP=4 LNC=2
# TP8 at LNC1 (only if section 1 shows stock is faster there)
# export TP=8 LNC=1
```

## 1. Compile and serve

Each `vllm serve` compiles all of its graphs before it listens. Start it once
to fill the compile cache, wait for `Application startup complete`, and stop
it. Then start it again for the measured runs. Run one server at a time.

### Stock A: single-shot prefill

```bash
vllm serve "$MODEL" "${COMMON[@]}" \
  --max-num-batched-tokens 4096 \
  --additional-config "{\"logical_nc_config\": $LNC, \"neuron_config\": {
      \"num_batched_tokens_buckets\": [512, 1024, 2048, 4096],
      \"num_seqs_buckets\": [1, 2, 4, 8],
      \"decode_context_length_buckets\": [2048]}}"
```

### Stock B: segmented prefill, 1024 chunks

```bash
vllm serve "$MODEL" "${COMMON[@]}" \
  --enable-chunked-prefill --max-num-batched-tokens 1024 \
  --additional-config "{\"logical_nc_config\": $LNC, \"neuron_config\": {
      \"num_batched_tokens_buckets\": [512, 1024],
      \"kv_segment_size_buckets\": [1024],
      \"num_seqs_buckets\": [1, 2, 4, 8],
      \"decode_context_length_buckets\": [2048]}}"
```

"Stock" in each bench cell is the better of A and B by p90 E2E latency.

### Mixed C=512

```bash
vllm serve "$MODEL" "${COMMON[@]}" \
  --enable-chunked-prefill --max-num-batched-tokens 4096 \
  --long-prefill-token-threshold 512 \
  --additional-config "{\"logical_nc_config\": $LNC, \"neuron_config\": {
      \"mixed_batching\": true,
      \"mixed_chunk_buckets\": [512],
      \"num_batched_tokens_buckets\": [512, 1024, 2048, 4096],
      \"kv_segment_size_buckets\": [1024],
      \"num_seqs_buckets\": [1, 2, 4, 8],
      \"decode_context_length_buckets\": [2048]}}"
```

### Mixed C=1024

This is the C=512 command with these two changes:
`--long-prefill-token-threshold 1024` and `"mixed_chunk_buckets": [1024]`.

### Startup checks for the mixed arms

- The log shows `Extracting N mixed compile targets` and
  `Warming up mixed (chunk=C, batch=B, seq=S)` for every mixed decode
  bucket B and S in {2048, 4096}. At LNC2 the mixed decode buckets are the
  even `num_seqs_buckets` values (2, 4, 8), because the nkilib CTE MLP splits
  the C + B rows across the 2 cores. That makes 6 mixed graphs per C at LNC2
  and 8 at LNC1. One decode row next to a chunk runs in the B=2 graph.
- No graph compiles after startup. During the bench, grep the server log for
  new compile lines. A compile while serving means a missed bucket, and every
  request stalls for minutes.
- If the platform rejects the config, the error names the item it does not
  support. Fix the config; do not patch the check.

## 2. Greedy parity against stock

Run this at TP4 LNC2 (or the layout chosen in section 0). Compare Stock B and
Mixed C=512 first, then Mixed C=1024. Requests use temperature 0, 512 output
tokens and `ignore_eos`. Arrivals are staggered so that prompts land while
other rows decode, which is when mixed steps happen.

Save this as `parity.py` outside the repo:

```python
import asyncio, json, random, sys
import httpx
from transformers import AutoTokenizer

url, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(model)
rng = random.Random(0)
prompts = []
for i in range(100):
    isl = 1024 if i % 2 == 0 else 3500
    ids = [rng.randrange(1000, tok.vocab_size - 1000) for _ in range(isl)]
    prompts.append(ids)

async def one(client, i, ids, sem, delay):
    await asyncio.sleep(delay)
    async with sem:
        r = await client.post(f"{url}/v1/completions", json={
            "model": model, "prompt": ids, "max_tokens": 512,
            "temperature": 0, "ignore_eos": True, "return_token_ids": True},
            timeout=600)
        choice = r.json()["choices"][0]
        return i, choice.get("token_ids") or choice["text"]

async def main(concurrency):
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:
        tasks = [one(client, i, p, sem, 0.5 * i) for i, p in enumerate(prompts)]
        return dict(await asyncio.gather(*tasks))

result = {c: asyncio.run(main(c)) for c in (4, 8)}
json.dump(result, open(out, "w"))
```

Run it once per server, then compare the two files.

```bash
python parity.py http://localhost:8000 "$MODEL" "$RESULTS/parity_stockB.json"
python parity.py http://localhost:8000 "$MODEL" "$RESULTS/parity_mixed512.json"
curl -s localhost:8000/metrics | grep 'vllm_neuron:num_batched_tokens_padding_count' \
  > "$RESULTS/buckets_mixed512.txt"
```

```python
import json
a = json.load(open("results/parity_stockB.json"))
b = json.load(open("results/parity_mixed512.json"))
for c in a:
    same = sum(a[c][i] == b[c][i] for i in a[c])
    print(f"c={c}: {same}/{len(a[c])} identical")
    for i in a[c]:
        if a[c][i] != b[c][i]:
            first = next(k for k, (x, y) in enumerate(zip(a[c][i], b[c][i])) if x != y)
            print(f"  prompt {i}: first divergence at output token {first}")
```

Pass:
- The bucket metric shows `mixed_c512_b*` entries with a nonzero count. This
  proves mixed steps ran.
- Every request decodes 512 tokens, so each decodes at least 256 steps across
  mixed steps (the repo rule for stateful kernels).
- Most sequences are identical. For each one that differs, the first
  divergence sits at a near-tie of stock's top-2 logits. Divergences are not
  concentrated on tokens produced in mixed steps.

To check a near-tie, rerun the diverging prompt on both servers with
`"logprobs": 5` up to the first divergent token. Use `--no-async-scheduling`
and `"max_logprobs": 5` in `neuron_config` for this run, because logprobs are
not returned with async scheduling plus on-device sampling. Compare the top-5
logprobs at (a) the last token of a multi-chunk prefill and (b) decode tokens
from mixed steps. Also run the three-way FP32/BF16/Neuron check in
`examples/vllm_neuron/accuracy/run_logit_validation_online.py` against the
mixed server.

## 3. Bench

Use `vllm bench serve` from vLLM 0.32 against each running server. Run one
warm pass per cell first and discard it. Keep every result JSON.

```bash
ARM=mixed512    # stockA | stockB | mixed512 | mixed1024
for ISL in 1024 3500; do
  for C in 1 4 8; do
    vllm bench serve --backend vllm --model "$MODEL" \
      --base-url http://localhost:8000 \
      --dataset-name random --random-input-len "$ISL" --random-output-len 512 \
      --ignore-eos --max-concurrency "$C" --num-prompts $((C * 8)) \
      --request-rate inf --seed 0 \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90 \
      --save-result --result-dir "$RESULTS" \
      --result-filename "${ARM}_tp${TP}_lnc${LNC}_isl${ISL}_c${C}.json"
  done
done
curl -s localhost:8000/metrics | grep 'vllm_neuron:num_batched_tokens_padding_count' \
  > "$RESULTS/${ARM}_buckets.txt"
```

For each cell, report p50 and p90 of TTFT, TPOT, ITL and E2E, and output
tokens/s. At c=1 nothing is mixed, so the two arms should match there. A gap
at c=1 points at the flag-on graphs, not at mixing.

Expected at c=4 and c=8: mixed lowers p90 ITL and p90 TPOT, because decodes
no longer wait for a whole prefill. Mixed may raise p90 TTFT for prompts that
arrive while others decode, because those prompts prefill in C-token chunks.
A mixed result better than its entitlement is a measurement or roof error.

## 4. Items to verify on device

These come from section 8 ("Not verified") of the design, plus the parts of
this branch that could not run on a laptop.

1. One graph with CTE and TKG kernels and three in-place cache users per
   layer: the qkv write, the segmented read, and the decode read and write.
   `wrap_nki` and the FX aliasing pass live in `libtorch_neuronx_lite`. Check
   that the mixed graph compiles, and that the NEFF or a profile has no
   whole-KV-cache copies per layer.
2. How kernel-internal `shared_hbm` is allocated at LNC1 on the XLA path. This
   matters only for the TP8 LNC1 layout.
3. Row counts `C + B` (for example 513, 516, 520) for nkilib `mlp` and the
   RMSNorm kernel, and `B + 1` (for example 9) for the on-device sampler.
   Stock shapes are powers of 2 or `T / TP`. If one of them refuses a shape,
   pad the decode part so `C + B` and `B + 1` hit accepted sizes.
4. The kernel predicates (`_can_use_segmented_kernel`,
   `_can_use_attention_block_kernel`) must pick the NKI kernels for the mixed
   shapes, not the torch fallback. The segmented fallback reads all
   `max_model_len` positions and is slow without an error. Check the compile
   log or a profile.
5. The vLLM 0.32 scheduler was read in source, and tested here only through
   its Python loop with a fake runner. On device, confirm that every mixed
   step has one chunk of at most C tokens plus one token per running decode,
   and that every chunk start is a multiple of 32. The scheduler raises on an
   unaligned start.
6. Model Runner V1 was not studied. Mixed mode refuses V1 at startup.
7. The mixed attention all-reduce uses the stock decode pattern
   (`attn_tp_group.all_reduce` in place). Check the HLO for one all-reduce per
   layer on `[C + B, H]`, and no extra reduce-scatter on the chunk part.
8. Flag-off parity. With the flag off the code computes the same ops as
   upstream main, but changed source lines can change HLO metadata and so
   NEFF cache keys. Compare Stock A and Stock B HLO from this branch against
   upstream main with metadata stripped, and compare Stock B greedy outputs
   against upstream main. They should be identical.
9. The CPU-mode model test `test/unit/mixed_batching/test_cpu_llama_mixed_step.py`
   needs the Neuron CPU-mode packages (linux x86_64). Run it on the device
   host first:
   `VLLM_NEURON_CPU_MODE=1 pytest test/unit/mixed_batching -v`.
   It checks that one mixed step gives the same logits and KV rows as a
   segmented prefill step followed by a decode step.
10. Preemption under KV pressure at c=8, now that decodes stay visible to the
    base scheduler. Check the server log for preemptions and errors.
11. Async scheduling: mixed steps read the decode carry on device. Confirm the
    async drain does not fire on mixed steps.

## 5. CPU tests on this branch

Run on a laptop (macOS arm64, no Neuron packages):

```bash
pytest test/unit/mixed_batching -v
```

- `test_scheduler_mixed.py`: scheduler step shapes, chunk alignment, the
  token cap, padding and bucket names, and a trace comparison against the
  scheduler of upstream main with the flag off.
- `test_mixed_inputs.py`: host input building, mixed attention metadata, and
  the forward adapter's input ids and state commit.
- `test_platform_mixed.py`: config validation and the V1 refusal.
- `test_cpu_llama_mixed_step.py`: skipped without the Neuron CPU-mode
  packages (item 9 above).
