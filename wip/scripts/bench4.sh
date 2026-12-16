#!/bin/bash
# usage: CELLS="ISL:OSL:C ..." bench4.sh LABEL   (server up on 127.0.0.1:8000). n = max(64, 2c); p50/p90/p99.
: "${W:?set W to the work dir}"; . "$W/env.sh"
unset PIP_CONSTRAINT
export MODEL=$V/models/Hermes-3-Llama-3.1-8B
LABEL=$1; R=$V/results; mkdir -p $R
SLOG=${SLOG:-$(ls -t $V/logs/serve_*.log | head -1)}
c0=$(grep -ciE "compil" $SLOG)
for cell in $CELLS; do IFS=: read ISL OSL C <<< "$cell"
  for pass in warm run; do
    n=$((2 * C)); [ $n -lt 64 ] && n=64; [ $pass = warm ] && n=$C
    $V/venv/bin/vllm bench serve --backend vllm --model NousResearch/Hermes-3-Llama-3.1-8B --tokenizer $MODEL \
      --base-url http://127.0.0.1:8000 --dataset-name random --random-input-len $ISL --random-output-len $OSL \
      --ignore-eos --max-concurrency $C --num-prompts $n --request-rate inf --seed 0 \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
      $( [ $pass = run ] && echo --save-result --save-detailed --result-dir $R --result-filename ${LABEL}_isl${ISL}_osl${OSL}_c${C}.json ) \
      > $V/logs/bench_${LABEL}_isl${ISL}_osl${OSL}_c${C}_${pass}.log 2>&1
    echo "$LABEL isl=$ISL osl=$OSL c=$C $pass rc=$?"
  done
  [ -f $R/${LABEL}_isl${ISL}_osl${OSL}_c${C}.json ] && $V/venv/bin/python $V/summ3.py $R/${LABEL}_isl${ISL}_osl${OSL}_c${C}.json
done
c1=$(grep -ciE "compil" $SLOG)
echo "COMPILE_LINES before=$c0 after=$c1"
curl -s 127.0.0.1:8000/metrics | grep 'vllm_neuron:num_batched_tokens_padding_count' > $R/${LABEL}_buckets.txt
echo BENCH_DONE
