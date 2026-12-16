#!/bin/bash
# usage: iso_pipe.sh TAG REV "N1 N2" DEVN   -> timing captures at each N, device capture at DEVN
: "${W:?set W to the work dir}"; . "$W/env.sh"
TAG=$1 REV=$2 NS=$3 DEVN=$4; shift 4; XTRA=("$@")
PY=$V/venv/bin/python
cd $V/vllm-neuron && git checkout -q . && git clean -fdq -- vllm_neuron test && git fetch -q origin && git checkout -q $REV && echo "REV $(git log -1 --oneline)"
if [ -n "$PATCH" ]; then git apply $PATCH || { echo "PATCH_FAILED $PATCH"; exit 1; }; echo "PATCH $PATCH applied"; fi
git status --short | head -8
stop() { pkill -f "[v]llm serve"; for i in $(seq 1 60); do [ "$(pgrep -f '[v]llm serve' | wc -l)" = 0 ] && break; sleep 2; done
  pkill -9 -f "[v]llm serve"; sleep 5; pgrep -f "[E]ngineCore\|[V]llmWorker\|[V]LLM::" | xargs -r kill -9
  $V/usvenv/bin/usmith memguard drop $V/models $V/cache >/dev/null; $V/usvenv/bin/usmith memguard wait --below-gib 60 || echo MEM_WAIT_TIMEOUT; }
run() { N=$1 ACT=$2 MODE=$3; L=$V/logs/iso_${TAG}_L${N}_${ACT}.log
  stop; setsid nohup $V/iso_serve.sh $N $TAG $ACT "${XTRA[@]}" > $L 2>&1 < /dev/null &
  sleep 30
  until grep -q "Application startup complete" $L; do
    if grep -q "Engine core initialization failed\|EngineCore failed" $L || [ "$(pgrep -f '[v]llm serve' | wc -l)" = 0 ]; then echo "SERVER_FAILED $N $ACT"; tail -30 $L; return 1; fi
    sleep 15; done
  echo "READY L$N $ACT $(date +%H:%M:%S)"; grep -m1 "Graph extraction, compilation, and warmup completed" $L | cut -c1-200
  timeout 900 $PY $V/iso_drive.py $MODE 2>&1 | tail -20
  [ "$ACT" = sys ] && $PY $V/lp.py $V/results/lp_${TAG}_L${N}.json
  sleep 10; echo "CAPTURE_DONE L$N $ACT"; }
for N in $NS; do run $N sys ${DRIVE:-timing}; done
[ "$DEVN" != 0 ] && run $DEVN dev ${DEVMODE:-dev}
stop
echo ISO_PIPE_DONE $TAG
