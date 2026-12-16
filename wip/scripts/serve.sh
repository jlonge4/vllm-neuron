#!/bin/bash
# usage: serve.sh ARM TP LNC   ARM in stockA stockB mixed256 mixed512 mixed1024 mixedsm stockAhc mixedhc
: "${W:?set W to the work dir}"; . "$W/env.sh"
unset PIP_CONSTRAINT
export MODEL=$V/models/Hermes-3-Llama-3.1-8B
ARM=$1 TP=$2 LNC=$3
MML=4096 MNS=8
DEC='"num_seqs_buckets": [1, 2, 4, 8], "decode_context_length_buckets": [2048]'
case $ARM in
  stockA) EXTRA=(--max-num-batched-tokens 4096)
          NC="\"num_batched_tokens_buckets\": [512, 1024, 2048, 4096], $DEC";;
  stockB) EXTRA=(--enable-chunked-prefill --max-num-batched-tokens 1024)
          NC="\"num_batched_tokens_buckets\": [512, 1024], \"kv_segment_size_buckets\": [1024], $DEC";;
  mixed256|mixed512|mixed1024) C=${ARM#mixed}
          EXTRA=(--enable-chunked-prefill --max-num-batched-tokens 4096 --long-prefill-token-threshold $C)
          NC="\"mixed_batching\": true, \"mixed_chunk_buckets\": [$C], \"num_batched_tokens_buckets\": [512, 1024, 2048, 4096], \"kv_segment_size_buckets\": [1024], $DEC";;
  mixedsm) EXTRA=(--enable-chunked-prefill --max-num-batched-tokens 4096 --long-prefill-token-threshold 4096)
          NC="\"mixed_batching\": true, \"mixed_chunk_buckets\": [1024, 4096], \"num_batched_tokens_buckets\": [512, 1024, 2048, 4096], \"kv_segment_size_buckets\": [1024], $DEC";;
  # High concurrency: same buckets in both arms. The 8320 prefill bucket only makes the 8320 budget valid.
  stockAhc|mixedhc)
          MML=9216 MNS=128
          export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=${KVFRAC:-0.55}
          HC='"num_batched_tokens_buckets": [512, 1024, 2048, 4096, 8192, 8320], "num_seqs_buckets": [1, 2, 4, 8, 16, 32, 64, 128], "decode_context_length_buckets": [2048]'
          if [ $ARM = stockAhc ]; then EXTRA=(--max-num-batched-tokens 8320); NC="$HC"
          else EXTRA=(--enable-chunked-prefill --max-num-batched-tokens 8320 --long-prefill-token-threshold 8192)
               NC="\"mixed_batching\": true, \"mixed_chunk_buckets\": [1024, 8192], \"mixed_segmented_variants\": false, $HC"; fi;;
  *) echo bad arm; exit 2;;
esac
AC="{\"logical_nc_config\": $LNC, \"neuron_config\": {$NC}}"
echo "ARM=$ARM TP=$TP LNC=$LNC MML=$MML MNS=$MNS KVFRAC=${VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION:-default} AC=$AC"
cd $V
exec $V/venv/bin/vllm serve $MODEL --served-model-name NousResearch/Hermes-3-Llama-3.1-8B \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size $TP --max-model-len $MML --max-num-seqs $MNS \
  --block-size 32 --dtype bfloat16 --no-enable-prefix-caching --async-scheduling \
  "${EXTRA[@]}" --additional-config "$AC"
