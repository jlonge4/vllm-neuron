#!/bin/bash
# usage: bench3.sh LABEL  (server already up on 127.0.0.1:8000). p50/p90/p99, at least 32 requests per cell.
: "${W:?set W to the work dir}"; . "$W/env.sh"
unset PIP_CONSTRAINT
export MODEL=$V/models/Hermes-3-Llama-3.1-8B
LABEL=$1; R=$V/results; mkdir -p $R
ISLS=${ISLS:-"1024 3500"}; CS=${CS:-"1 4 8"}
SLOG=${SLOG:-$(ls -t $V/logs/serve_*.log | head -1)}
c0=$(grep -ciE "compil" $SLOG)
for ISL in $ISLS; do for C in $CS; do
  for pass in warm run; do
    n=$((C * 8)); [ $n -lt 32 ] && n=32; [ $pass = warm ] && n=$C
    $V/venv/bin/vllm bench serve --backend vllm --model NousResearch/Hermes-3-Llama-3.1-8B --tokenizer $MODEL \
      --base-url http://127.0.0.1:8000 --dataset-name random --random-input-len $ISL --random-output-len 512 \
      --ignore-eos --max-concurrency $C --num-prompts $n --request-rate inf --seed 0 \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
      $( [ $pass = run ] && echo --save-result --save-detailed --result-dir $R --result-filename ${LABEL}_isl${ISL}_c${C}.json ) \
      > $V/logs/bench_${LABEL}_isl${ISL}_c${C}_${pass}.log 2>&1
    echo "$LABEL isl=$ISL c=$C $pass rc=$?"
  done
done; done
c1=$(grep -ciE "compil" $SLOG)
echo "COMPILE_LINES before=$c0 after=$c1"
curl -s 127.0.0.1:8000/metrics | grep 'vllm_neuron:num_batched_tokens_padding_count' > $R/${LABEL}_buckets.txt
echo BENCH_DONE
