#!/bin/bash
# usage: pipe7.sh ARM REV LABEL [PATCH]   high-concurrency matrix on a fresh server
: "${W:?set W to the work dir}"; . "$W/env.sh"
unset PIP_CONSTRAINT
ARM=$1 REV=$2 LABEL=$3 PATCH=$4
cd $V/vllm-neuron && git checkout -q . && git clean -fdq -- vllm_neuron test && git checkout -q $REV && echo "REV $(git log -1 --oneline)"
if [ -n "$PATCH" ]; then git apply $PATCH || { echo "PATCH_FAILED $PATCH"; exit 1; }; echo "PATCH $PATCH applied"; fi
bash $V/switch.sh $ARM 4 2
L=$V/logs/serve_${ARM}_tp4.log
sleep 30
until grep -q "Application startup complete" $L; do
  if grep -q "Engine core initialization failed\|EngineCore failed\|Error" $L && [ "$(pgrep -f '[v]llm serve' | wc -l)" = 0 ]; then echo "SERVER_FAILED"; grep -m5 -E "Error|error" $L | cut -c1-300; tail -20 $L | cut -c1-300; exit 1; fi
  [ "$(pgrep -f '[v]llm serve' | wc -l)" = 0 ] && { echo "SERVER_FAILED (exited)"; tail -30 $L | cut -c1-300; exit 1; }
  sleep 30; done
echo "READY $(date +%H:%M:%S)"; grep -m1 "Graph extraction, compilation, and warmup completed" $L | cut -c1-200
grep -m3 -iE "KV cache budget|num_gpu_blocks|GPU KV cache size|Maximum concurrency" $L | cut -c1-250
CELLS="1024:512:16 1024:512:32 1024:512:64 1024:512:128 8192:1024:1 8192:1024:4 8192:1024:8 8192:1024:16 8192:1024:32" SLOG=$L $V/bench4.sh ${LABEL}_tp4lnc2 | grep -v BENCH_DONE
echo PIPE7_DONE $LABEL
