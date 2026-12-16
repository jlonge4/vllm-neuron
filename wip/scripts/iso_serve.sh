#!/bin/bash
# usage: iso_serve.sh NLAYERS TAG ACTIVITIES   (activities: sys | dev)
: "${W:?set W to the work dir}"; . "$W/env.sh"
unset PIP_CONSTRAINT
export MODEL=$V/models/Hermes-3-Llama-3.1-8B
N=$1 TAG=$2 ACT=$3; shift 3; XTRA=("$@")
export XLA_IR_DEBUG=1 XLA_HLO_DEBUG=1 NEURON_FRAMEWORK_DEBUG=1
OUT=$V/prof/$TAG/L$N/$ACT; mkdir -p $OUT
if [ "$ACT" = dev ]; then A='["device_profile", "system_profile"]'; MI=80; else A='["system_profile"]'; MI=5000; fi
MI=${MI_OVR:-$MI}; DI=${DI:-0}
NC="\"mixed_batching\": true, \"mixed_chunk_buckets\": [1024], \"num_batched_tokens_buckets\": [1024, 2048], \"kv_segment_size_buckets\": [1024], \"num_seqs_buckets\": [4, 8], \"decode_context_length_buckets\": [${DCB:-2048}]${NCX}"
AC="{\"logical_nc_config\": 2, \"neuron_config\": {$NC}, \"neuron_profiler\": {\"output_dir\": \"$OUT\", \"activities\": $A}}"
echo "N=$N TAG=$TAG ACT=$ACT AC=$AC"
cd $V
exec $V/venv/bin/vllm serve $MODEL --served-model-name NousResearch/Hermes-3-Llama-3.1-8B \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 4 --max-model-len ${MML:-4096} --max-num-seqs 8 \
  --block-size 32 --dtype bfloat16 --no-enable-prefix-caching --async-scheduling \
  --enable-chunked-prefill --max-num-batched-tokens 2048 --long-prefill-token-threshold 1024 \
  --hf-overrides "{\"num_hidden_layers\": $N}" \
  --profiler-config "{\"profiler\": \"cuda\", \"delay_iterations\": $DI, \"max_iterations\": $MI}" \
  "${XTRA[@]}" --additional-config "$AC"
